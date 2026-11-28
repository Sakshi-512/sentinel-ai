"""Frame -> structured description, using Claude as the vision-language model (VLM).

Design points (each is testable):
* Output is strict JSON; anything malformed gets ONE repair attempt, then an empty analysis flagged as failed.
* Results are cached on disk by image content, so re-running the same clip costs nothing.
* Transient API errors are retried with backoff.
* The previous analysed frame's summary is passed in as context ("what changed?").
"""
import base64
import hashlib
import json
import re
import time
from pathlib import Path
from typing import List, Optional, Protocol

import cv2

from .models import Detection, FrameAnalysis
from .normalize import norm

PROMPT_VERSION = "v3"

PROMPT = """You are a security-camera analyst for a docked drone that watches one property. Look at the frame and reply with JSON ONLY, no other text:
{
  "visibility": "good | poor | very_poor",
  "scene": "one short sentence about the place",
  "objects": [
    {
      "kind": "person | vehicle | animal | other",
      "description": "short plain description, e.g. 'blue Ford F-150 pickup' or 'person in orange hoodie on a kick scooter'",
      "color": "main colour of the vehicle or clothing, or null",
      "vtype": "truck | car | van | suv | motorcycle | scooter | bicycle | other | null (vehicles only)",
      "make": "manufacturer if you can tell, else null",
      "model": "model if you can tell, else null",
      "plate": "licence plate text ONLY if clearly legible, else null",
      "action": "entering | exiting | parked | standing | walking | riding | driving | other",
      "position": "e.g. 'centre, near gate'",
      "box": [x1, y1, x2, y2],
      "confidence": "low | medium | high"
    }
  ],
  "uncertainties": ["things you cannot tell from this frame"]
}
Rules: "box" is the approximate bounding box as fractions of image width and height (0 to 1). Only list people, vehicles and animals ({"kind":"other"} only for things relevant to security). If nothing relevant is visible return an empty objects list. Never guess: use null and low confidence when unsure. Do not state anyone's intent."""

KINDS = {"person", "vehicle", "animal", "other"}
VIS = {"good", "poor", "very_poor"}
CONF = {"low", "medium", "high"}
ACTIONS = {"entering", "exiting", "parked", "standing", "walking", "riding", "driving", "other"}


class Analyzer(Protocol):
    def analyze(self, frame_bgr, context: str = "") -> FrameAnalysis: ...


def _s(v) -> Optional[str]:
    if v is None:
        return None
    v = str(v).strip()
    return None if v.lower() in ("", "null", "none", "unknown", "n/a") else v


def _box(v) -> Optional[List[float]]:
    try:
        b = [float(x) for x in v]
        if len(b) != 4:
            return None
        b = [min(1.0, max(0.0, x)) for x in b]
        return b if b[2] > b[0] and b[3] > b[1] else None
    except Exception:
        return None


def parse_analysis(text: str) -> FrameAnalysis:
    """Turn Claude's text into a validated FrameAnalysis. Raises ValueError if it is not usable."""
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        raise ValueError("no JSON object in reply")
    try:
        data = json.loads(text[a:b + 1])
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON: {e}")
    if not isinstance(data, dict):
        raise ValueError("JSON is not an object")
    vis = str(data.get("visibility", "good")).lower()
    out = FrameAnalysis(visibility=vis if vis in VIS else "poor",
                        scene=str(data.get("scene", ""))[:300],
                        uncertainties=[str(u)[:200] for u in (data.get("uncertainties") or [])][:10])
    for o in data.get("objects") or []:
        if not isinstance(o, dict):
            continue
        kind = str(o.get("kind", "other")).lower()
        kind = kind if kind in KINDS else "other"
        action = str(o.get("action", "other")).lower()
        conf = str(o.get("confidence", "medium")).lower()
        out.objects.append(Detection(
            kind=kind, description=str(o.get("description", ""))[:200],
            color=norm(_s(o.get("color"))), vtype=norm(_s(o.get("vtype"))), make=norm(_s(o.get("make"))),
            model=norm(_s(o.get("model"))), plate=_s(o.get("plate")),
            action=action if action in ACTIONS else "other",
            position=str(o.get("position", ""))[:100], box=_box(o.get("box")),
            confidence=conf if conf in CONF else "low"))
    return out


def encode_frame(frame_bgr, max_side: int = 1024) -> bytes:
    h, w = frame_bgr.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        frame_bgr = cv2.resize(frame_bgr, (int(w * s), int(h * s)))
    ok, jpg = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise RuntimeError("could not encode frame")
    return jpg.tobytes()


class ClaudeAnalyzer:
    def __init__(self, model: str = "claude-sonnet-5-5", cache_dir: str = ".cache", client=None,
                 max_retries: int = 3, sleep=time.sleep):
        self.model = model
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.client = client
        self.max_retries = max_retries
        self.sleep = sleep
        self.calls = self.cache_hits = self.failures = 0
        self.input_tokens = self.output_tokens = 0

    def _client(self):
        if self.client is None:
            import anthropic                      # imported lazily so tests run without the package
            self.client = anthropic.Anthropic()
        return self.client

    def _ask(self, content, prior: Optional[list] = None):
        messages = [{"role": "user", "content": content}] + (prior or [])
        last = None
        for attempt in range(self.max_retries):
            try:
                r = self._client().messages.create(model=self.model, max_tokens=2500, messages=messages)
                self.calls += 1
                self.input_tokens += r.usage.input_tokens
                self.output_tokens += r.usage.output_tokens
                return "".join(b.text for b in r.content if getattr(b, "type", "") == "text"), r.usage
            except Exception as e:                # network / rate limit / overload: back off and retry
                last = e
                self.sleep(2 ** attempt)
        raise RuntimeError(f"Claude API failed after {self.max_retries} tries: {last}")

    def analyze(self, frame_bgr, context: str = "") -> FrameAnalysis:
        jpg = encode_frame(frame_bgr)
        key = hashlib.sha256(jpg + PROMPT_VERSION.encode() + self.model.encode() + context.encode()).hexdigest()
        path = self.cache / f"{key}.json"
        if path.exists():
            self.cache_hits += 1
            a = parse_analysis(path.read_text())
            a.cached = True
            return a
        prompt = PROMPT + (f"\n\nContext from the previous analysed frame: {context}\nUse it to judge what changed, but describe only what you see now." if context else "")
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                 "data": base64.standard_b64encode(jpg).decode()}},
                   {"type": "text", "text": prompt}]
        text, usage = self._ask(content)
        try:
            a = parse_analysis(text)
        except ValueError as err:                 # one repair attempt
            repair = [{"role": "assistant", "content": text or "(empty)"},
                      {"role": "user", "content": f"That was not valid ({err}). Reply with the JSON object only."}]
            text, usage2 = self._ask(content, repair)
            usage.input_tokens += usage2.input_tokens
            usage.output_tokens += usage2.output_tokens
            try:
                a = parse_analysis(text)
            except ValueError:
                self.failures += 1
                return FrameAnalysis(visibility="poor", scene="(analysis failed)",
                                     uncertainties=["model reply could not be parsed"])
        path.write_text(text[text.find("{"): text.rfind("}") + 1])
        a.input_tokens, a.output_tokens = usage.input_tokens, usage.output_tokens
        return a

    def usage_summary(self) -> dict:
        return {"api_calls": self.calls, "cache_hits": self.cache_hits, "failures": self.failures,
                "input_tokens": self.input_tokens, "output_tokens": self.output_tokens}


def context_line(prev: Optional[FrameAnalysis], seconds_ago: float) -> str:
    """Short note about the previous analysed frame (design choice A: give the model memory)."""
    if prev is None:
        return ""
    if not prev.objects:
        return f"{seconds_ago:.0f}s earlier nothing relevant was visible."
    parts = [f"{o.description or o.kind} ({o.action}, {o.position})" for o in prev.objects[:4]]
    return f"{seconds_ago:.0f}s earlier: " + "; ".join(parts) + "."

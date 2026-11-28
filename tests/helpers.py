"""Stand-ins used ONLY by tests and the offline demo fixture. They never run in the real product."""
import json
from types import SimpleNamespace

import cv2
import numpy as np

from sentinel.models import Detection, FrameAnalysis
from sentinel.normalize import norm
from sentinel.sampler import Pick


def det(kind="person", color=None, vtype=None, action="standing", box=(0.4, 0.3, 0.6, 0.9), conf="high", **kw):
    return Detection(kind=kind, description=kw.pop("description", f"{color or ''} {vtype or kind}".strip()), color=norm(color), vtype=norm(vtype),
                     action=action, box=list(box) if box else None, confidence=conf, **{k: norm(v) if k in ('make','model') else v for k, v in kw.items()})


class ScriptedAnalyzer:
    """Returns a prepared FrameAnalysis for each call, in order, or by the current time `t`."""
    def __init__(self, script):
        self.script, self.i, self.t, self.contexts = script, 0, None, []

    def analyze(self, frame, context=""):
        self.contexts.append(context)
        if callable(self.script):
            return self.script(self.t)
        a = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        return a


def scripted_picker(times, analyzer=None, size=(1280, 720)):
    """A picker that yields blank frames at chosen times (so no real video file is needed)."""
    def picker(path, profile):
        for i, t in enumerate(times):
            if analyzer is not None:
                analyzer.t = t
            frame = np.full((size[1], size[0], 3), 40 + (i * 7) % 60, np.uint8)
            yield Pick(t, "first" if i == 0 else "change", 0.05, frame)
    return picker


def make_video(path, frames=60, fps=10):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 180))
    for i in range(frames):
        f = np.full((180, 320, 3), 25, np.uint8)
        if i < 40:
            cv2.rectangle(f, (10 + i * 6, 60), (70 + i * 6, 110), (230, 120, 0), -1)
        w.write(f)
    w.release()


class FakeUsage:
    def __init__(self, i=100, o=50):
        self.input_tokens, self.output_tokens = i, o


class FakeClient:
    """Mimics anthropic.Anthropic().messages.create with prepared replies (strings or content-block lists)."""
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append({**kw, "messages": list(kw.get("messages", []))})   # snapshot: the caller keeps appending to its list
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        blocks = [SimpleNamespace(type="text", text=r)] if isinstance(r, str) else r
        return SimpleNamespace(content=blocks, usage=FakeUsage())

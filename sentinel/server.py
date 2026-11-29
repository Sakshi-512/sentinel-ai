"""Local web server: serves the dashboard and a small JSON API. Standard library only."""
import json
import os
import re
import threading
import traceback
import time
from collections import OrderedDict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

from .agent import OfflineAnalyst, make_agent
from .config import load_config
from .models import hhmm, hhmmss
from .store import Store

STATIC = Path(__file__).parent / "static"


def frame_cards(store: Store, frames) -> list:
    objs = {}
    for o in store.objects_for_frames([f["id"] for f in frames]):
        objs.setdefault(o["frame_id"], []).append({"entity_id": o["entity_id"], "kind": o["kind"], "what": o["description"],
                                                   "action": o["action"], "confidence": o["confidence"], "motion": o["motion"]})
    return [{"id": f["id"], "clip": f["clip_id"], "t": f["t_clock"], "time": hhmmss(f["t_clock"]), "video_t": round(f["t_video"], 1),
             "zone": f["zone"], "scene": f["scene"], "visibility": f["visibility"], "reason": f["reason"],
             "thumb": f["thumb"], "objects": objs.get(f["id"], []), "battery": f["battery_pct"], "altitude": f["altitude_m"]}
            for f in sorted(frames, key=lambda f: f["id"])]


PAGE = 200


def build_state(store: Store, cfg) -> dict:
    clips = {c.id: {"id": c.id, "zone": c.zone, "synthetic": c.synthetic, "note": c.note, "profile": c.profile,
                    "time_scale": c.time_scale} for c in (cfg.clips if cfg else [])}
    page = store.frames_page(PAGE)
    frames = frame_cards(store, page)
    return {"site": cfg.site.name if cfg else "", "stats": store.stats(), "clips": list(clips.values()), "frames": frames, "has_more": len(page) == PAGE,
            "alerts": [dict(a, time=hhmmss(a["t_clock"])) for a in store.alerts()[-200:]],
            "entities": [dict(e, first=hhmm(e["first_seen"]), last=hhmm(e["last_seen"])) for e in store.entities()],
            "events": [dict(e, time=hhmmss(e["t_clock"])) for e in store.events(500)]}


class Limiter:
    """Caps on AI calls for a public deployment: per visitor IP per hour, and per day overall.
    Over the cap, questions are answered by the offline keyword search instead (no cost)."""

    def __init__(self, per_ip_hour: int = 20, per_day: int = 150, clock=time.time):
        self.per_ip_hour, self.per_day, self.clock = per_ip_hour, per_day, clock
        self.ip_hits = {}
        self.day_hits = deque()
        self.lock = threading.Lock()

    def allow(self, ip: str) -> bool:
        now = self.clock()
        with self.lock:
            while self.day_hits and now - self.day_hits[0] > 86400:
                self.day_hits.popleft()
            hits = self.ip_hits.setdefault(ip, deque())
            while hits and now - hits[0] > 3600:
                hits.popleft()
            if len(hits) >= self.per_ip_hour or len(self.day_hits) >= self.per_day:
                return False
            hits.append(now)
            self.day_hits.append(now)
            return True


def make_handler(store: Store, out_dir: str, cfg, agent_factory, limiter: "Limiter" = None, note: str = "",
                 ai_enabled: bool = None):
    """agent_factory() -> a new agent. Each visitor session gets its own agent, so conversations
    (follow-up memory) never mix between visitors. One AI call runs at a time."""
    agents = OrderedDict()
    offline = OfflineAnalyst(store)
    ai_lock = threading.Lock()
    cache = {}

    def agent_for(session: str):
        if session not in agents:
            agents[session] = agent_factory()
            while len(agents) > 50:                  # keep memory bounded
                agents.popitem(last=False)
        agents.move_to_end(session)
        return agents[session]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _ip(self) -> str:
            fwd = self.headers.get("X-Forwarded-For", "")
            return fwd.split(",")[0].strip() or self.client_address[0]

        def _send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode())

        def do_GET(self):
            try:
                self._get()
            except Exception as e:                  # report, never drop the connection silently
                traceback.print_exc()
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)

        def _get(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self._send(200, (STATIC / "dashboard.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/healthz":
                return self._send(200, b"ok", "text/plain")
            if path == "/api/state":
                st = build_state(store, cfg)
                if ai_enabled is None:
                    st["mode"] = "offline" if isinstance(agent_for("probe"), OfflineAnalyst) else "ai"
                else:
                    st["mode"] = "ai" if ai_enabled else "offline"
                st["note"] = note
                return self._json(st)
            m = re.match(r"^/thumbs/(\d+)\.jpg$", path)
            if m:
                f = Path(out_dir) / "thumbs" / f"{m.group(1)}.jpg"
                return self._send(200, f.read_bytes(), "image/jpeg") if f.exists() else self._send(404, b"not found", "text/plain")
            m = re.match(r"^/api/frame/(\d+)$", path)
            if m:
                f = store.frame(int(m.group(1)))
                return self._json(f) if f else self._json({"error": "not found"}, 404)
            if path == "/api/frames":
                m = re.search(r"[?&]before=(\d+)", self.path)
                page = store.frames_page(PAGE, int(m.group(1)) if m else None)
                return self._json({"frames": frame_cards(store, page), "has_more": len(page) == PAGE})
            if path == "/api/search":
                q = re.search(r"[?&]q=([^&]*)", self.path)
                from urllib.parse import unquote_plus
                return self._json(store.search_frames(unquote_plus(q.group(1)) if q else "", 30))
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            try:
                n = min(int(self.headers.get("Content-Length", 0)), 10000)
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError
            except Exception:
                return self._json({"error": "bad request"}, 400)
            session = re.sub(r"[^A-Za-z0-9_-]", "", str(body.get("session", "")))[:64] or "default"
            try:
                if self.path == "/api/ask":
                    q = str(body.get("question", "")).strip()[:500]
                    if not q:
                        return self._json({"error": "empty question"}, 400)
                    ag = agent_for(session)
                    limited = not isinstance(ag, OfflineAnalyst) and limiter is not None and not limiter.allow(self._ip())
                    if limited:
                        ag = offline
                    with ai_lock:
                        answer = ag.ask(q)
                        ids = list(getattr(ag, "last_frames", []) or [])[:12]
                    if limited:
                        answer = "(The AI usage limit for this demo has been reached for now, so this answer comes from offline keyword search.)\n\n" + answer
                    frames = [{"id": f["id"], "time": hhmmss(f["t_clock"]), "zone": f["zone"], "thumb": f["thumb"]}
                              for f in store.frames_by_ids(ids)]
                    return self._json({"answer": answer, "frames": frames})
                if self.path == "/api/summary":
                    key = store.stats()["frames"], store.stats()["alerts"]
                    if cache.get("summary_key") != key:              # the data rarely changes: one AI call, then reuse
                        ag = agent_for(session)
                        if not isinstance(ag, OfflineAnalyst) and limiter is not None and not limiter.allow(self._ip()):
                            return self._json({"summary": offline.summarize()})
                        with ai_lock:
                            cache["summary"], cache["summary_key"] = ag.summarize(), key
                    return self._json({"summary": cache["summary"]})
            except Exception as e:          # never let one bad question kill the server
                traceback.print_exc()
                return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
            self._send(404, b"not found", "text/plain")

    return H


def serve(db: str, out: str, config: str, port: int = 8000, backend: str = "langchain", host: str = "127.0.0.1"):
    cfg = load_config(config) if os.path.exists(config) else None
    store = Store(db)
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    if not has_key:
        print("No ANTHROPIC_API_KEY: the dashboard will answer in offline (keyword) mode.")

    def factory():
        if has_key:
            return make_agent(store, cfg.site.model if cfg else "claude-sonnet-5-5", backend)
        return OfflineAnalyst(store)

    public = host != "127.0.0.1"
    limiter = Limiter(int(os.environ.get("SENTINEL_ASKS_PER_IP_HOUR", 20)), int(os.environ.get("SENTINEL_ASKS_PER_DAY", 150))) if public else None
    note = os.environ.get("SENTINEL_DEMO_NOTE", "")
    try:
        srv = ThreadingHTTPServer((host, port), make_handler(store, out, cfg, factory, limiter, note, has_key))
    except OSError:
        raise SystemExit(f"Port {port} is already in use by another program. Try:  python -m sentinel serve --port {port + 501}")
    print(f"Dashboard: http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}   (Ctrl+C to stop)" +
          (f"   public mode: AI limited to {limiter.per_ip_hour}/hour per visitor, {limiter.per_day}/day" if limiter else ""), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass

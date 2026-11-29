"""Local web server: serves the dashboard and a small JSON API. Standard library only."""
import json
import os
import re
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


def make_handler(store: Store, out_dir: str, cfg, agent_factory):
    state = {"agent": None}

    def agent():
        if state["agent"] is None:
            state["agent"] = agent_factory()
        return state["agent"]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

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
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self._send(200, (STATIC / "dashboard.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/api/state":
                st = build_state(store, cfg)
                st["mode"] = "offline" if isinstance(agent(), OfflineAnalyst) else "ai"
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
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                return self._json({"error": "bad request"}, 400)
            try:
                if self.path == "/api/ask":
                    q = str(body.get("question", "")).strip()[:500]
                    if not q:
                        return self._json({"error": "empty question"}, 400)
                    ag = agent()
                    answer = ag.ask(q)
                    ids = list(getattr(ag, "last_frames", []) or [])[:12]
                    frames = [{"id": f["id"], "time": hhmmss(f["t_clock"]), "zone": f["zone"], "thumb": f["thumb"]}
                              for f in store.frames_by_ids(ids)]
                    return self._json({"answer": answer, "frames": frames})
                if self.path == "/api/summary":
                    return self._json({"summary": agent().summarize()})
            except Exception as e:          # never let one bad question kill the server
                return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
            self._send(404, b"not found", "text/plain")

    return H


def serve(db: str, out: str, config: str, port: int = 8000, backend: str = "langchain"):
    cfg = load_config(config) if os.path.exists(config) else None
    store = Store(db)

    def factory():
        if os.environ.get("ANTHROPIC_API_KEY"):
            return make_agent(store, cfg.site.model if cfg else "claude-sonnet-5-5", backend)
        print("No ANTHROPIC_API_KEY: the dashboard will answer in offline (keyword) mode.")
        return OfflineAnalyst(store)

    try:
        srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(store, out, cfg, factory))
    except OSError:
        raise SystemExit(f"Port {port} is already in use by another program. Try:  python -m sentinel serve --port {port + 501}")
    print(f"Dashboard: http://127.0.0.1:{port}   (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass

"""Tests for: frames shown with answers, presence-aware heartbeat, live (latest-frame) mode, paging, retention."""
import json
import sqlite3
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from sentinel.agent import NativeAgent, OfflineAnalyst
from sentinel.config import Clip, Config, Site, parse_hhmm
from sentinel.models import FrameAnalysis, Telemetry
from sentinel.pipeline import Pipeline
from sentinel.sampler import live_picks, pick_frames
from sentinel.server import make_handler
from sentinel.store import Store
from tests.helpers import FakeClient, ScriptedAnalyzer, det, make_video, scripted_picker


def still_video(path, seconds=13, fps=10):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 180))
    for _ in range(seconds * fps):
        w.write(np.full((180, 320, 3), 60, np.uint8))
    w.release()


@pytest.fixture
def populated(tmp_path):
    clip = Clip("c", "x", "driveway", start=parse_hhmm("12:00"), time_scale=30)
    cfg = Config(Site(), [clip])
    an = ScriptedAnalyzer(lambda t: FrameAnalysis("good", "driveway", [det("vehicle", "blue", "pickup", description="blue pickup")]))
    p = Pipeline(cfg, an, Store(), str(tmp_path), picker=scripted_picker([0, 1, 2], an))
    p.run_clip(clip)
    return cfg, p.store, tmp_path


# ---------- frames behind an answer ----------
def test_offline_answer_reports_its_frames(populated):
    a = OfflineAnalyst(populated[1])
    a.ask("show all truck events")
    assert a.last_frames == [1, 2, 3]
    a.ask("alerts?")
    assert a.last_frames == []                                 # reset per question


def test_agent_answer_reports_frames_its_tools_returned(populated):
    tool = [SimpleNamespace(type="tool_use", id="t1", name="find_objects", input={"vehicle_type": "truck"})]
    ag = NativeAgent(populated[1], "m", client=FakeClient([tool, [SimpleNamespace(type="text", text="A blue truck.")]]))
    ag.ask("trucks?")
    assert ag.last_frames == [1, 2, 3]


def test_ask_endpoint_returns_frame_cards(populated):
    cfg, store, out = populated
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store, str(out), cfg, lambda: OfflineAnalyst(store)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    req = urllib.request.Request(url + "/api/ask", json.dumps({"question": "show all truck events"}).encode())
    with urllib.request.urlopen(req) as r:
        body = json.loads(r.read())
    srv.shutdown()
    assert [f["id"] for f in body["frames"]] == [1, 2, 3] and body["frames"][0]["thumb"] == "thumbs/1.jpg"


# ---------- presence-aware heartbeat ----------
def test_empty_scene_uses_the_slow_heartbeat(tmp_path):
    p = tmp_path / "still.mp4"
    still_video(p)
    assert [x.reason for x in pick_frames(str(p), "day", is_active=lambda: True)] == ["first", "heartbeat", "heartbeat"]
    assert [x.reason for x in pick_frames(str(p), "day", is_active=lambda: False)] == ["first"]


def test_pipeline_switches_heartbeat_off_when_nothing_is_seen(tmp_path):
    p = tmp_path / "still.mp4"
    still_video(p)
    cfg = Config(Site(), [Clip("c", str(p), "gate")])
    empty = Pipeline(cfg, ScriptedAnalyzer(lambda t: FrameAnalysis()), Store(), str(tmp_path / "o1"))
    busy = Pipeline(cfg, ScriptedAnalyzer(lambda t: FrameAnalysis(objects=[det("person")])), Store(), str(tmp_path / "o2"))
    assert empty.run_clip(cfg.clips[0]) == 1 and busy.run_clip(cfg.clips[0]) == 3


# ---------- live mode: never falls behind ----------
def test_live_mode_skips_stale_frames_instead_of_queueing(tmp_path):
    p = tmp_path / "v.mp4"
    make_video(p, frames=40, fps=10)                            # 4 s of video, played in real time
    stats, picks, lags = {}, [], []
    start = time.monotonic()
    for pick in live_picks(str(p), "day", look_every_s=0.05, stats=stats):
        lags.append((time.monotonic() - start) - pick.t)        # how far behind real time is this frame?
        picks.append(pick.t)
        time.sleep(0.6)                                         # a slow model call
    assert picks == sorted(picks) and len(picks) >= 3
    assert max(lags) < 0.5                                      # each judged frame is fresh, not from a backlog
    assert stats["frames_read"] == 40 and stats["frames_looked_at"] < 40


def test_pipeline_runs_in_live_mode(tmp_path):
    p = tmp_path / "v.mp4"
    make_video(p, frames=30, fps=10)
    cfg = Config(Site(), [Clip("c", str(p), "gate")])

    class Slow:
        def analyze(self, frame, context=""):
            time.sleep(0.3)
            return FrameAnalysis(objects=[det("vehicle", "blue", "truck")])
    pipe = Pipeline(cfg, Slow(), Store(), str(tmp_path / "o"), live=True)
    n = pipe.run_clip(cfg.clips[0])
    assert n >= 2 and pipe.live_stats["frames_read"] == 30


def test_bad_live_source_fails_clearly():
    with pytest.raises(RuntimeError, match="cannot open"):
        list(live_picks("/no/such/file.mp4"))


# ---------- paging ----------
def add_frames(store, n, clip="c"):
    tel = Telemetry(0, "gate", 0, 0, 30, 80)
    for i in range(n):
        store.add_frame(clip, i, Telemetry(i, "gate", 0, 0, 30, 80), FrameAnalysis(scene=f"frame {i}"), "change", f"thumbs/{i + 1}.jpg")
    store.commit()


def test_frames_page_newest_first_and_continues():
    s = Store()
    add_frames(s, 450)
    first = s.frames_page(200)
    assert first[0]["id"] == 450 and first[-1]["id"] == 251
    nxt = s.frames_page(200, before_id=251)
    assert nxt[0]["id"] == 250 and nxt[-1]["id"] == 51
    assert [r["id"] for r in s.frames_page(200, before_id=51)] == list(range(50, 0, -1))


def test_dashboard_state_is_paged(tmp_path):
    s = Store()
    add_frames(s, 450)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(s, str(tmp_path), None, lambda: OfflineAnalyst(s)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    st = json.loads(urllib.request.urlopen(url + "/api/state").read())
    older = json.loads(urllib.request.urlopen(url + "/api/frames?before=" + str(st["frames"][0]["id"])).read())
    srv.shutdown()
    assert len(st["frames"]) == 200 and st["has_more"] and st["stats"]["frames"] == 450
    assert st["frames"][0]["id"] == 251 and older["frames"][-1]["id"] == 250 and older["has_more"]


# ---------- retention ----------
def test_prune_deletes_old_frames_thumbs_and_search_entries(tmp_path):
    now = [1_000_000.0]
    s = Store(clock=lambda: now[0])
    (tmp_path / "thumbs").mkdir()
    s.add_frame("c", 0, Telemetry(0, "gate", 0, 0, 30, 80), FrameAnalysis(scene="old hoodie"), "first", "thumbs/1.jpg")
    (tmp_path / "thumbs" / "1.jpg").write_bytes(b"x")
    now[0] += 10 * 86400
    s.add_frame("c", 1, Telemetry(1, "gate", 0, 0, 30, 80), FrameAnalysis(scene="new truck"), "change", "thumbs/2.jpg")
    from sentinel.models import Alert
    s.add_alert(Alert(0, "critical", "loitering", "old alert"))
    s.commit()
    assert s.prune(7 * 86400, str(tmp_path)) == 1
    assert [f["id"] for f in s.frames()] == [2] and not (tmp_path / "thumbs" / "1.jpg").exists()
    assert s.search_frames("hoodie") == [] and s.search_frames("truck")
    assert s.db.execute("SELECT count(*) FROM frames_fts WHERE frames_fts MATCH 'hoodie'").fetchone()[0] == 0
    assert len(s.alerts()) == 1                                  # alerts are kept


def test_old_database_gets_the_new_column(tmp_path):
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE frames(id INTEGER PRIMARY KEY AUTOINCREMENT, clip_id TEXT, t_video REAL, t_clock REAL, zone TEXT, lat REAL, lon REAL,"
                " altitude_m REAL, battery_pct REAL, visibility TEXT, scene TEXT, uncertainties TEXT, text TEXT, reason TEXT, thumb TEXT,"
                " input_tokens INTEGER, output_tokens INTEGER, cached INTEGER)")
    con.commit()
    con.close()
    s = Store(str(db))
    assert "created_at" in {r[1] for r in s.db.execute("PRAGMA table_info(frames)")}
    assert s.prune(1) == 0                                        # rows without a date are kept

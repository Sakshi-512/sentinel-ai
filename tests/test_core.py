import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sentinel.analyzer import ClaudeAnalyzer, context_line, parse_analysis
from sentinel.config import Site, Clip, is_night, load_config, parse_hhmm
from sentinel.models import FrameAnalysis, Telemetry
from sentinel.normalize import norm
from sentinel.sampler import pick_frames
from sentinel.telemetry import telemetry_at
from tests.helpers import FakeClient, det, make_video
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


# ---------- normalisation, config, telemetry ----------
def test_norm_merges_synonyms():
    assert norm("Pickup Truck") == "truck" and norm("Grey") == "gray" and norm("F-150") == "f150" and norm("") is None and norm(None) is None


def test_night_window_wraps_midnight():
    s = Site()
    for t, want in (("21:59", False), ("22:00", True), ("00:01", True), ("04:59", True), ("05:00", False), ("12:00", False)):
        assert is_night(parse_hhmm(t), s) is want, t


def test_shipped_cameras_toml_loads():
    cfg = load_config(str(ROOT / "cameras.toml"))
    assert len(cfg.clips) >= 3 and cfg.site.restricted_zones == ("back path",)
    assert {c.id for c in cfg.clips} >= {"gate-night", "path-night", "driveway-day"}


def test_telemetry_clock_scales_and_battery_drains():
    clip = Clip("c", "x.mp4", "gate", start=parse_hhmm("00:01"), time_scale=30, battery_start=40, battery_drain_per_min=0.5)
    a, b = telemetry_at(clip, 0), telemetry_at(clip, 8)
    assert a.t_clock == 60 and b.t_clock == 60 + 240
    assert a.battery_pct == 40 and b.battery_pct == pytest.approx(38.0, abs=0.1)
    assert telemetry_at(clip, 8) == b                                    # deterministic


def test_battery_never_negative():
    clip = Clip("c", "x", "g", time_scale=100, battery_start=5, battery_drain_per_min=10)
    assert telemetry_at(clip, 1000).battery_pct == 0.0


# ---------- analyzer: parsing ----------
GOOD = json.dumps({"visibility": "good", "scene": "driveway", "objects": [
    {"kind": "vehicle", "description": "blue pickup", "color": "Blue", "vtype": "Pickup", "make": "Ford", "model": "F-150",
     "plate": None, "action": "parked", "position": "centre", "box": [0.1, 0.2, 0.5, 0.9], "confidence": "high"}], "uncertainties": ["plate"]})


def test_parse_normalises_fields():
    a = parse_analysis("here you go:\n" + GOOD + "\nthanks")
    o = a.objects[0]
    assert (o.color, o.vtype, o.make, o.model) == ("blue", "truck", "ford", "f150") and o.box == [0.1, 0.2, 0.5, 0.9]


def test_parse_clamps_bad_enums_and_boxes():
    t = json.dumps({"visibility": "great", "objects": [{"kind": "dragon", "action": "flying", "confidence": "certain",
                                                         "box": [0.9, 0.9, 0.1, 0.1]}, "junk", {"kind": "person", "box": [-1, 0, 2, 1]}]})
    a = parse_analysis(t)
    assert a.visibility == "poor" and len(a.objects) == 2
    assert (a.objects[0].kind, a.objects[0].action, a.objects[0].confidence, a.objects[0].box) == ("other", "other", "low", None)
    assert a.objects[1].box == [0.0, 0.0, 1.0, 1.0]


@pytest.mark.parametrize("bad", ["", "no json here", "{not json}", "[1,2,3]"])
def test_parse_rejects_unusable(bad):
    with pytest.raises(ValueError):
        parse_analysis(bad)


def test_null_strings_become_none():
    a = parse_analysis(json.dumps({"objects": [{"kind": "vehicle", "plate": "unknown", "make": "null", "color": ""}]}))
    assert (a.objects[0].plate, a.objects[0].make, a.objects[0].color) == (None, None, None)


# ---------- analyzer: API behaviour ----------
FRAME = np.full((120, 200, 3), 80, np.uint8)


def analyzer(tmp_path, replies, **kw):
    return ClaudeAnalyzer("m", cache_dir=str(tmp_path), client=FakeClient(replies), sleep=lambda s: None, **kw)


def test_analyze_ok_counts_tokens(tmp_path):
    an = analyzer(tmp_path, [GOOD])
    a = an.analyze(FRAME)
    assert a.objects[0].kind == "vehicle" and (a.input_tokens, a.output_tokens) == (100, 50) and an.usage_summary()["api_calls"] == 1


def test_cache_makes_second_run_free(tmp_path):
    an = analyzer(tmp_path, [GOOD])
    an.analyze(FRAME)
    b = an.analyze(FRAME)                      # no reply left: would crash if it called the API
    assert b.cached and an.cache_hits == 1 and an.calls == 1


def test_different_context_is_a_different_cache_entry(tmp_path):
    an = analyzer(tmp_path, [GOOD, GOOD])
    an.analyze(FRAME, "")
    an.analyze(FRAME, "1s earlier: nothing relevant was visible.")
    assert an.calls == 2


def test_one_repair_attempt_then_success(tmp_path):
    an = analyzer(tmp_path, ["Sorry, here is a description: a truck.", GOOD])
    a = an.analyze(FRAME)
    assert a.objects and an.calls == 2 and an.failures == 0
    assert "not valid" in an.client.calls[1]["messages"][-1]["content"]


def test_two_bad_replies_fail_safe_not_crash(tmp_path):
    an = analyzer(tmp_path, ["nope", "still nope"])
    a = an.analyze(FRAME)
    assert a.objects == [] and a.visibility == "poor" and an.failures == 1 and "failed" in a.scene


def test_transient_error_is_retried(tmp_path):
    an = analyzer(tmp_path, [ConnectionError("blip"), GOOD])
    assert an.analyze(FRAME).objects and an.calls == 1


def test_api_down_raises_clear_error(tmp_path):
    an = analyzer(tmp_path, [ConnectionError("x")] * 3)
    with pytest.raises(RuntimeError, match="failed after 3 tries"):
        an.analyze(FRAME)


def test_context_is_sent_to_the_model(tmp_path):
    an = analyzer(tmp_path, [GOOD])
    an.analyze(FRAME, "4s earlier: blue truck (parked, centre).")
    text = an.client.calls[0]["messages"][0]["content"][1]["text"]
    assert "4s earlier: blue truck" in text


def test_context_line():
    assert context_line(None, 3) == ""
    assert "nothing relevant" in context_line(FrameAnalysis(), 5)
    assert "blue truck" in context_line(FrameAnalysis(objects=[det("vehicle", "blue", "truck", description="blue truck")]), 2)


def test_failed_analysis_is_not_cached(tmp_path):
    an = analyzer(tmp_path, ["nope", "nope", GOOD])
    an.analyze(FRAME)
    assert not list(Path(tmp_path).glob("*.json"))
    assert an.analyze(FRAME).objects


# ---------- sampler ----------
def test_sampler_sends_on_change_and_respects_min_gap(tmp_path):
    p = tmp_path / "v.mp4"
    make_video(p)
    picks = list(pick_frames(str(p), "day"))
    ts = [x.t for x in picks]
    assert picks[0].reason == "first" and len(picks) >= 4
    assert all(b - a >= 0.99 for a, b in zip(ts, ts[1:]))            # cooldown holds
    assert len(picks) < 20                                           # far fewer than 60 frames


def test_sampler_heartbeat_when_nothing_changes(tmp_path):
    import cv2
    p = tmp_path / "still.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    for _ in range(130):
        w.write(np.full((180, 320, 3), 60, np.uint8))
    w.release()
    picks = list(pick_frames(str(p), "day"))
    assert [x.reason for x in picks] == ["first", "heartbeat", "heartbeat"]
    assert picks[1].t == pytest.approx(5.0, abs=0.3)


def test_sampler_night_profile_is_more_sensitive(tmp_path):
    import cv2
    p = tmp_path / "dim.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
    for i in range(60):
        f = np.full((360, 640, 3), 20, np.uint8)
        if i >= 20:
            cv2.rectangle(f, (300, 150), (330, 210), (45, 45, 45), -1)      # small, dim object appears at 2 s
        w.write(f)
    w.release()
    day = [x.reason for x in pick_frames(str(p), "day")]
    night = [x.reason for x in pick_frames(str(p), "night")]
    assert "change" not in day and "change" in night

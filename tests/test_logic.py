import json

import pytest

from sentinel.config import Config, Clip, Site, parse_hhmm
from sentinel.models import FrameAnalysis, Telemetry
from sentinel.pipeline import Pipeline
from sentinel.store import Store
from sentinel.tracker import Tracker
from tests.helpers import ScriptedAnalyzer, det, scripted_picker

T = parse_hhmm


# ---------- tracker ----------
def test_same_vehicle_described_differently_is_one_entity():
    tr = Tracker(Site())
    a = tr.update(0, "gate", [det("vehicle", "blue", "pickup", make="Ford")])
    b = tr.update(1, "gate", [det("vehicle", "Blue", "truck", model="F-150")])
    assert a[0].entity_id == b[0].entity_id == 1 and tr.entities[1].label == "Blue Ford F-150 Truck"


def test_different_colour_is_a_different_vehicle():
    tr = Tracker(Site())
    tr.update(0, "gate", [det("vehicle", "blue", "truck")])
    s = tr.update(1, "gate", [det("vehicle", "red", "truck")])
    assert s[0].entity_id == 2


def test_matching_plates_override_other_doubts():
    tr = Tracker(Site())
    tr.update(0, "gate", [det("vehicle", "white", "van", plate="MH12AB1234")])
    s = tr.update(1, "gate", [det("vehicle", "white", "van", plate="MH12AB1234")])
    assert s[0].entity_id == 1
    s2 = tr.update(2, "gate", [det("vehicle", "white", "van", plate="MH14ZZ0001")])
    assert s2[0].entity_id == 2                          # same look, different plate = different van


def test_two_identical_vehicles_in_one_frame_get_two_entities():
    tr = Tracker(Site())
    s = tr.update(0, "gate", [det("vehicle", "blue", "truck"), det("vehicle", "blue", "truck")])
    assert len({x.entity_id for x in s}) == 2


def test_visit_ends_after_gap_and_return_is_visit_two():
    tr = Tracker(Site(visit_gap_s=90))
    tr.update(0, "g", [det("vehicle", "blue", "truck")])
    s = tr.update(60, "g", [det("vehicle", "blue", "truck")])
    assert s[0].visit_no == 1 and not s[0].new_visit
    s = tr.update(500, "g", [det("vehicle", "blue", "truck")])
    assert s[0].visit_no == 2 and s[0].new_visit
    assert [(e.id) for e, v in tr.ended_visits(500)] == []          # visit 2 just started; visit 1 was already closed by the new one


def test_measured_motion_overrides_model_guess():
    tr = Tracker(Site())
    tr.update(0, "g", [det("vehicle", "blue", "truck", action="parked", box=(0.1, 0.5, 0.3, 0.7))])
    s = tr.update(1, "g", [det("vehicle", "blue", "truck", action="parked", box=(0.3, 0.5, 0.5, 0.7))])[0]
    assert s.motion == "moving" and s.action == "driving"                # model said parked; the box moved
    s = tr.update(2, "g", [det("vehicle", "blue", "truck", action="driving", box=(0.3, 0.5, 0.5, 0.7))])[0]
    assert s.motion == "stationary" and s.action == "parked"


def test_person_in_same_zone_is_one_entity_and_other_zone_is_another():
    tr = Tracker(Site())
    a = tr.update(0, "gate", [det("person")])[0].entity_id
    assert tr.update(30, "gate", [det("person")])[0].entity_id == a
    assert tr.update(40, "path", [det("person")])[0].entity_id != a


def test_person_after_long_absence_is_a_new_entity():
    tr = Tracker(Site(person_memory_s=1800))
    a = tr.update(0, "gate", [det("person")])[0].entity_id
    assert tr.update(5000, "gate", [det("person")])[0].entity_id != a


def test_other_kind_is_ignored():
    assert Tracker(Site()).update(0, "g", [det("other")]) == []


# ---------- full pipeline with scripted analyses (rules end to end) ----------
def run(frames, times, site=None, clip=None, store=None):
    """frames: {t: FrameAnalysis-or-list-of-detections}"""
    site = site or Site()
    clip = clip or Clip("c", "x.mp4", "main gate", start=T("00:01"), time_scale=30, battery_start=80, battery_drain_per_min=0.1)
    cfg = Config(site, [clip])
    an = ScriptedAnalyzer(lambda t: frames[t] if isinstance(frames[t], FrameAnalysis) else FrameAnalysis(objects=frames[t]))
    p = Pipeline(cfg, an, store or Store(), "/tmp/sentinel_test_out", picker=scripted_picker(times, an))
    p.run_clip(clip)
    return p


def rules_of(p):
    return [a.rule for a in p.alerts]


def test_loitering_at_night_is_critical_and_fires_once():
    times = list(range(0, 10))
    p = run({t: [det("person")] for t in times}, times)          # 9 s * 30 = 270 s on site
    loiter = [a for a in p.alerts if a.rule == "loitering"]
    assert len(loiter) == 1 and loiter[0].severity == "critical" and "main gate" in loiter[0].message


def test_short_visit_is_not_loitering():
    times = [0, 1, 2]
    p = run({t: [det("person")] for t in times}, times)
    assert "loitering" not in rules_of(p)


def test_daytime_loitering_is_only_a_warning():
    clip = Clip("c", "x", "driveway", start=T("13:00"), time_scale=30)
    times = list(range(0, 10))
    p = run({t: [det("person")] for t in times}, times, clip=clip)
    assert [a.severity for a in p.alerts if a.rule == "loitering"] == ["warning"]
    assert "after_hours" not in rules_of(p)


def test_roaming_person_returning_three_times_is_flagged():
    # present, gone for >visit_gap, present... x3
    times = [0, 1, 6, 7, 12, 13]
    frames = {0: [det("person")], 1: [det("person")], 6: [det("person")], 7: [det("person")], 12: [det("person")], 13: [det("person")]}
    p = run(frames, times, site=Site(visit_gap_s=90))
    assert "roaming" in rules_of(p)


def test_vehicle_arriving_twice_triggers_repeat_alert_only_on_second():
    clip = Clip("c", "x", "driveway", start=T("12:00"), time_scale=30)
    times = [0, 1, 20, 21]
    p = run({t: [det("vehicle", "blue", "truck")] for t in times}, times, clip=clip)
    rep = [a for a in p.alerts if a.rule == "repeat_vehicle"]
    assert len(rep) == 1 and "twice" in rep[0].message


def test_vehicle_at_night_triggers_after_hours():
    times = [0, 1]
    p = run({t: [det("vehicle", "red", "car")] for t in times}, times)
    assert "after_hours" in rules_of(p)


def test_restricted_zone_alert_once_per_entity():
    clip = Clip("c", "x", "back path", start=T("12:00"), time_scale=1)
    p = run({t: [det("person")] for t in (0, 1, 2)}, [0, 1, 2], site=Site(restricted_zones=("back path",)), clip=clip)
    assert rules_of(p).count("restricted_zone") == 1


def test_low_battery_fires_once_and_altitude_alert_works():
    clip = Clip("c", "x", "g", start=T("12:00"), time_scale=60, battery_start=21, battery_drain_per_min=0.5, altitude_m=90)
    times = list(range(0, 8))
    p = run({t: [] for t in times}, times, clip=clip)
    r = rules_of(p)
    assert r.count("low_battery") == 1 and r.count("altitude") == 1


def test_poor_visibility_alert_after_three_bad_frames_not_before():
    bad = FrameAnalysis(visibility="very_poor")
    p2 = run({0: bad, 1: bad}, [0, 1])
    assert "low_visibility" not in rules_of(p2)
    p3 = run({0: bad, 1: bad, 2: bad, 3: bad}, [0, 1, 2, 3])
    assert rules_of(p3).count("low_visibility") == 1


def test_empty_scene_makes_no_alerts_and_no_entities():
    p = run({t: [] for t in (0, 1, 2)}, [0, 1, 2], clip=Clip("c", "x", "gate", start=T("12:00")))
    assert p.alerts == [] and p.store.stats()["entities"] == 0


def test_activity_log_has_arrival_and_departure_lines():
    times = [0, 1]
    p = run({t: [det("vehicle", "blue", "truck", make="Ford", model="F-150")] for t in times}, times, clip=Clip("c", "x", "garage", start=T("12:00"), time_scale=30))
    msgs = [e["message"] for e in p.store.events()]
    assert "Blue Ford F-150 Truck spotted at garage, 12:00." in msgs and any("left view" in m for m in msgs)


def test_motion_correction_is_stored():
    times = [0, 1, 2]
    boxes = {0: (0.1, .5, .3, .7), 1: (0.3, .5, .5, .7), 2: (0.3, .5, .5, .7)}
    p = run({t: [det("vehicle", "blue", "truck", action="parked", box=boxes[t])] for t in times}, times)
    rows = p.store.find_objects(vtype="truck")
    assert [r["action"] for r in rows] == ["parked", "driving", "parked"] and rows[1]["model_action"] == "parked"


def test_previous_frame_context_reaches_the_analyzer():
    cfg = Config(Site(), [Clip("c", "x", "gate")])
    an = ScriptedAnalyzer(lambda t: FrameAnalysis(objects=[det("person", description="person in hoodie")]))
    p = Pipeline(cfg, an, Store(), "/tmp/sentinel_test_out", picker=scripted_picker([0, 4], an))
    p.run_clip(cfg.clips[0])
    assert an.contexts[0] == "" and "person in hoodie" in an.contexts[1] and an.contexts[1].startswith("4s earlier")


def test_thumbnails_are_written(tmp_path):
    cfg = Config(Site(), [Clip("c", "x", "gate")])
    an = ScriptedAnalyzer(lambda t: FrameAnalysis())
    p = Pipeline(cfg, an, Store(), str(tmp_path), picker=scripted_picker([0, 1], an))
    p.run_clip(cfg.clips[0])
    assert (tmp_path / "thumbs" / "1.jpg").exists() and p.store.frame(1)["thumb"] == "thumbs/1.jpg"


# ---------- store ----------
def test_store_search_and_filters():
    p = run({0: [det("vehicle", "blue", "truck", description="blue Ford pickup")], 1: [det("person", description="person in hoodie")]}, [0, 1],
            clip=Clip("c", "x", "gate", start=T("12:00")))
    s = p.store
    assert len(s.find_objects(kind="vehicle")) == 1 and len(s.find_objects(color="blue")) == 1
    assert len(s.find_objects(start=T("12:00") + 1000)) == 0
    assert s.search_frames("hoodie") and s.search_frames("pickup")


@pytest.mark.parametrize("q", ['" OR (', "AND NOT", "*", "a'b", "", "   ", "truck; DROP TABLE frames"])
def test_search_input_cannot_break_the_index(q):
    s = Store()
    s.search_frames(q)
    assert s.stats()["frames"] == 0


def test_clear_empties_everything_including_search_index():
    p = run({0: [det("person", description="hoodie")]}, [0])
    p.store.clear()
    assert p.store.stats()["frames"] == 0 and p.store.search_frames("hoodie") == []

"""Builds a demo database from the REAL clips using hand-written analyses (no API call).
Purpose: let the dashboard be previewed and screenshotted offline. The real product uses `python -m sentinel run`.
The analyses below were written from looking at the frames of the three sample clips."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sentinel.config import load_config
from sentinel.models import FrameAnalysis
from sentinel.pipeline import Pipeline
from sentinel.sampler import pick_frames, Pick
from sentinel.store import Store
from tests.helpers import ScriptedAnalyzer, det
import cv2


def build(cfg_path, out, video_override):
    cfg = load_config(cfg_path)
    for c in cfg.clips:
        c.path = video_override[c.id]
    an = ScriptedAnalyzer(lambda t: None)
    scripts = {
        "gate-night": (list(range(0, 8)), lambda t: FrameAnalysis("poor", "Night scene at a brick-pillar gate with heavy speckle.",
            [det("person", action="standing", box=(0.40 + 0.01 * (t % 2), 0.2, 0.62, 0.98), description="person in dark hoodie, face covered")],
            ["colour cannot be confirmed in black and white"])),
        "path-night": ([0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40], lambda t: FrameAnalysis("very_poor", "Dark wooded path at night in rain.",
            [] if t in (0, 24) else [det("person", action="riding", box=(0.5 + 0.02 * (t % 8), 0.55, 0.58 + 0.02 * (t % 8), 0.85),
                                           description="person in orange hoodie on a kick scooter", conf="medium")],
            ["rain or snow", "true colours unclear"])),
        "driveway-day": (list(range(0, 8)), lambda t: FrameAnalysis("good", "Driveway of a brick house with an iron gate, daytime.",
            [det("vehicle", color="blue", vtype="pickup", make="Ford", model="F-150", action="parked",
                 box=(0.45 - 0.04 * min(t, 4), 0.35 + 0.04 * min(t, 4), 0.75 - 0.05 * min(t, 4), 0.95 - 0.02 * min(t, 4)) if t < 5 else (0.35, 0.45, 0.5, 0.6),
                 description="blue Ford F-150 pickup")], [])),
    }
    store = Store(os.path.join(out, "sentinel.db"))
    store.clear()
    current = {}

    def picker(path, profile):
        cid = current["id"]
        times, fn = scripts[cid]
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        for i, t in enumerate(times):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
            ok, frame = cap.read()
            if ok:
                an.script = fn
                an.t = t
                yield Pick(float(t), "first" if i == 0 else "change", 0.05, frame)

    pipe = Pipeline(cfg, an, store, out, picker=picker, on_alert=lambda a: print("ALERT", a), on_log=print)
    for clip in sorted(cfg.clips, key=lambda c: c.start):
        current["id"] = clip.id
        pipe.run_clip(clip)
    return store


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], dict(a.split("=") for a in sys.argv[3:]))

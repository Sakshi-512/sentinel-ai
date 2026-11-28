"""Scalability check without spending API money: push many synthetic frames through tracker + rules + index.

   python scripts/scale_test.py 20000 [tokens_per_frame]

Reports throughput and query latency, then projects a 24-hour token bill from the tokens/frame you measured
on your real run (printed by `python -m sentinel run`). The model call, not our code, is the bottleneck.
"""
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sentinel.config import Clip, Config, Site
from sentinel.models import FrameAnalysis
from sentinel.pipeline import Pipeline
from sentinel.store import Store
from tests.helpers import ScriptedAnalyzer, det, scripted_picker


def main(n=20000, tokens_per_frame=1400):
    random.seed(1)
    times = list(range(n))
    colors = ["blue", "red", "white", "black", "silver"]

    def script(t):
        r = random.random()
        if r < 0.15:
            return FrameAnalysis(objects=[det("vehicle", random.choice(colors), random.choice(["truck", "car", "van"]))])
        if r < 0.25:
            return FrameAnalysis(objects=[det("person")])
        return FrameAnalysis()

    cfg = Config(Site(), [Clip("scale", "x", "main gate", start=0, time_scale=20)])
    an = ScriptedAnalyzer(script)
    out = "/tmp/sentinel_scale"
    p = Pipeline(cfg, an, Store(), out, picker=scripted_picker(times, an, size=(64, 36)))
    t0 = time.time()
    p.run_clip(cfg.clips[0])
    dt = time.time() - t0
    s = p.store.stats()
    print(f"{n} frames through tracker + rules + index in {dt:.1f}s = {n / dt:,.0f} frames/s; "
          f"{s['objects']} objects, {s['entities']} entities, {s['alerts']} alerts")
    for name, fn in (("search 'person'", lambda: p.store.search_frames("person")),
                     ("find blue trucks", lambda: p.store.find_objects(kind="vehicle", color="blue", vtype="truck")),
                     ("list alerts", lambda: p.store.alerts())):
        t1 = time.time()
        rows = fn()
        print(f"  {name}: {len(rows)} rows in {(time.time() - t1) * 1000:.1f} ms")
    # token projection: frames sent per day under different strategies (seconds of video per frame sent)
    print(f"\nProjected model tokens for 24 h of video at {tokens_per_frame} tokens/frame:")
    for label, every in (("every frame at 24 fps", 1 / 24), ("one frame per second", 1), ("one per 5 s (heartbeat only)", 5)):
        frames = 86400 / every
        print(f"  {label:32} {frames:>10,.0f} frames  {frames * tokens_per_frame / 1e6:>8.1f} M tokens")
    print("  change-triggered sampling lands between the last two rows, depending on how busy the scene is.")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20000, int(sys.argv[2]) if len(sys.argv) > 2 else 1400)

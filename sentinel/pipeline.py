"""One frame at a time: pick -> analyse -> track -> rules -> store. Works the same for a live stream and a recorded clip."""
from pathlib import Path
from typing import Callable, List, Optional

import cv2

from .analyzer import Analyzer, context_line
from .config import Config, Clip
from .models import Alert, hhmm, hhmmss
from .rules import Ctx, default_rules
from .sampler import live_picks, pick_frames
from .store import Store
from .telemetry import telemetry_at
from .tracker import Tracker


class Pipeline:
    def __init__(self, cfg: Config, analyzer: Analyzer, store: Store, out_dir: str = "out",
                 rules=None, on_alert: Optional[Callable[[Alert], None]] = None,
                 on_log: Optional[Callable[[str], None]] = None, picker=pick_frames, live: bool = False):
        self.cfg, self.analyzer, self.store = cfg, analyzer, store
        self.out = Path(out_dir)
        (self.out / "thumbs").mkdir(parents=True, exist_ok=True)
        self.rules = rules if rules is not None else default_rules()
        self.tracker = Tracker(cfg.site)
        self.on_alert = on_alert or (lambda a: None)
        self.on_log = on_log or (lambda m: None)
        self.picker = picker
        self.live = live                    # True: real-time source, always the newest frame (see sampler.live_picks)
        self.active = True                  # was anything in view in the last analysed frame? drives the heartbeat
        self.live_stats: dict = {}
        self.alerts: List[Alert] = []

    def _log(self, t, kind, msg, entity_id=None, frame_id=None):
        self.store.add_event(t, kind, msg, entity_id, frame_id)
        self.on_log(f"{hhmmss(t)}  {msg}")

    def _close_visits(self, done, zone):
        for e, v in done:
            dur = int(v.last - v.start)
            self._log(v.last, "visit_end", f"{e.label} left view at {e.zone}, {hhmm(v.last)} (stayed {dur // 60} min {dur % 60} s).", e.id)

    def process_frame(self, clip: Clip, t_video: float, frame, reason: str, prev) -> "FrameAnalysis":
        tel = telemetry_at(clip, t_video)
        analysis = self.analyzer.analyze(frame, context_line(prev[0], t_video - prev[1]) if prev else "")
        fid = self.store.add_frame(clip.id, t_video, tel, analysis, reason)
        h, w = frame.shape[:2]
        thumb = cv2.resize(frame, (480, int(480 * h / w)))
        rel = f"thumbs/{fid}.jpg"
        cv2.imwrite(str(self.out / rel), thumb, [cv2.IMWRITE_JPEG_QUALITY, 80])
        self.store.set_thumb(fid, rel)

        self.active = any(o.kind in ("person", "vehicle", "animal") for o in analysis.objects)
        sightings = self.tracker.update(tel.t_clock, clip.zone, analysis.objects)
        for s in sightings:
            self.store.add_object(fid, s, tel.t_clock, clip.zone)
            e = self.tracker.entities[s.entity_id]
            if s.new_visit:
                self._log(tel.t_clock, "visit_start", f"{e.label} spotted at {clip.zone}, {hhmm(tel.t_clock)}.", e.id, fid)
        for eid in {s.entity_id for s in sightings}:
            self.store.upsert_entity(self.tracker.entities[eid])

        ctx = Ctx(tel.t_clock, clip.zone, fid, tel, analysis, sightings, self.tracker.entities, self.cfg.site)
        for rule in self.rules:
            for a in rule.on_frame(ctx):
                self.alerts.append(a)
                self.store.add_alert(a)
                self.on_alert(a)
        self._close_visits(self.tracker.ended_visits(tel.t_clock), clip.zone)
        self.store.commit()
        return analysis

    def run_clip(self, clip: Clip) -> int:
        src = clip.path
        if "://" not in src and not Path(src).is_absolute():      # stream URLs are used as they are
            src = str(self.cfg.base / src)
        self.active = True
        if self.live or "://" in src:
            picks = live_picks(src, clip.profile, is_active=lambda: self.active, stats=self.live_stats)
        elif self.picker is pick_frames:
            picks = pick_frames(src, clip.profile, is_active=lambda: self.active)
        else:
            picks = self.picker(src, clip.profile)                 # custom pickers (tests, demo fixture)
        prev, n = None, 0
        for pick in picks:
            a = self.process_frame(clip, pick.t, pick.frame, pick.reason, prev)
            prev, n = (a, pick.t), n + 1
        self._close_visits(self.tracker.flush(), clip.zone)
        for e in self.tracker.entities.values():
            self.store.upsert_entity(e)
        self.store.commit()
        return n

    def run_all(self) -> int:
        total = 0
        for clip in sorted(self.cfg.clips, key=lambda c: c.start):   # a day plays in clock order
            total += self.run_clip(clip)
        return total

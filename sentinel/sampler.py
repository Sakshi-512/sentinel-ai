"""Decide which video frames are worth sending to the model.

Look at the video ~4 times a second (cheap pixel maths). Send a frame to the model only if
  (1) the picture changed enough since the last frame we SENT, or
  (2) heartbeat: nothing was sent for a while. While something is in view (a person, a vehicle) the
      heartbeat is short (5 s) so a person standing still is not forgotten; when the scene is empty it is
      long (60 s), so a quiet night costs almost nothing,
and never two frames closer than `min_gap_s`.

Two sources:
  pick_frames  a recorded file, read as fast as possible (batch analysis, demos, tests)
  live_picks   a live stream URL (e.g. rtsp://...) or a file played back in real time. A background
               thread keeps ONLY the newest frame, so if the model is slow the system skips stale frames
               instead of falling behind.
"""
import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterator, Optional

import cv2
import numpy as np

# Per-camera profiles. A bright scene needs a high bar; a dark scene with a small subject needs a low one.
PROFILES = {
    "day":   dict(pixel_delta=25, change_threshold=0.02,  heartbeat_s=5.0, idle_heartbeat_s=60.0, min_gap_s=1.0),
    "night": dict(pixel_delta=12, change_threshold=0.003, heartbeat_s=5.0, idle_heartbeat_s=60.0, min_gap_s=1.0),
}


@dataclass
class Pick:
    t: float          # seconds into the video (or since a live stream started)
    reason: str       # "first" | "change" | "heartbeat"
    change: float     # fraction of pixels that changed (0..1)
    frame: np.ndarray # full-size frame (BGR)


def _small_gray(frame):
    g = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5, 5), 0)      # blur so rain / sensor noise does not count as change


class Decider:
    """The send / skip rule, shared by recorded and live sources."""

    def __init__(self, profile: str = "day", is_active: Optional[Callable[[], bool]] = None, **overrides):
        cfg = {**PROFILES[profile], **overrides}
        self.threshold, self.delta = cfg["change_threshold"], cfg["pixel_delta"]
        self.heartbeat, self.idle_heartbeat = cfg["heartbeat_s"], cfg["idle_heartbeat_s"]
        self.min_gap = cfg["min_gap_s"]
        self.is_active = is_active             # None = always treat the scene as active (old behaviour)
        self.ref, self.last_t = None, None

    def decide(self, t: float, frame) -> Optional[Pick]:
        g = _small_gray(frame)
        if self.ref is None:
            self.ref, self.last_t = g, t
            return Pick(t, "first", 0.0, frame)
        if t - self.last_t < self.min_gap:      # cooldown: never send two frames closer than min_gap
            return None
        change = float(np.mean(cv2.absdiff(g, self.ref) > self.delta))
        active = True if self.is_active is None else bool(self.is_active())
        beat = self.heartbeat if active else self.idle_heartbeat
        if change >= self.threshold:
            reason = "change"
        elif t - self.last_t >= beat:
            reason = "heartbeat"
        else:
            return None
        self.ref, self.last_t = g, t
        return Pick(t, reason, change, frame)


def pick_frames(path: str, profile: str = "day", look_every_s: float = 0.25,
                is_active: Optional[Callable[[], bool]] = None, **overrides) -> Iterator[Pick]:
    """Recorded file, read in order as fast as possible."""
    d = Decider(profile, is_active, **overrides)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps * look_every_s)))
    i = -1
    while cap.grab():                           # read forward in order: much faster than jumping around
        i += 1
        if i % step:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        p = d.decide(i / fps, frame)
        if p:
            yield p
    cap.release()


class LatestFrameReader:
    """Background reader that keeps only the newest frame. For a file it plays at real speed."""

    def __init__(self, source: str, realtime: bool = True):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video source: {source}")
        self.is_stream = "://" in source
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.realtime = realtime
        self.lock = threading.Lock()
        self.latest = None                      # (seq, t, frame)
        self.done = False
        self.frames_read = 0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.started = time.monotonic()
        self.thread.start()
        return self

    def _run(self):
        seq = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            t = (time.monotonic() - self.started) if self.is_stream else seq / self.fps
            if not self.is_stream and self.realtime:
                wait = self.started + t - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            with self.lock:
                self.latest = (seq, t, frame)
            seq += 1
            self.frames_read = seq
        self.cap.release()
        self.done = True

    def get(self):
        with self.lock:
            return self.latest


def live_picks(source: str, profile: str = "day", look_every_s: float = 0.25,
               is_active: Optional[Callable[[], bool]] = None, realtime: bool = True,
               stats: Optional[dict] = None, **overrides) -> Iterator[Pick]:
    """Live stream (or real-time playback). While the caller is busy analysing a frame, newer frames
    replace older ones in the reader; on the next look we judge the NEWEST frame. Nothing queues up."""
    d = Decider(profile, is_active, **overrides)
    reader = LatestFrameReader(source, realtime).start()
    seen = -1
    looked = 0
    while True:
        item = reader.get()
        if item is not None and item[0] != seen:
            seen, t, frame = item
            looked += 1
            p = d.decide(t, frame)
            if p:
                yield p
        elif reader.done:
            break
        time.sleep(look_every_s)
    if stats is not None:
        stats.update(frames_read=reader.frames_read, frames_looked_at=looked)

"""Decide which video frames are worth sending to the model.

Rule: look at the video ~4 times a second (cheap). Send a frame to the model only if
  (1) the picture changed enough since the last frame we SENT, or
  (2) heartbeat: nothing was sent for `heartbeat_s` seconds (so a person standing still is not forgotten).
"""
from dataclasses import dataclass
from typing import Iterator
import cv2
import numpy as np


# Per-camera profiles. A bright scene needs a high bar; a dark scene with a small subject needs a low one.
PROFILES = {
    "day":   dict(pixel_delta=25, change_threshold=0.02,  heartbeat_s=5.0, min_gap_s=1.0),
    "night": dict(pixel_delta=12, change_threshold=0.003, heartbeat_s=5.0, min_gap_s=1.0),
}


@dataclass
class Pick:
    t: float          # seconds into the video
    reason: str       # "first" | "change" | "heartbeat"
    change: float     # fraction of pixels that changed (0..1)
    frame: np.ndarray # full-size frame (BGR)


def _small_gray(frame):
    g = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5, 5), 0)      # blur so rain / sensor noise does not count as change


def pick_frames(path: str, profile: str = "day", look_every_s: float = 0.25, **overrides) -> Iterator[Pick]:
    cfg = {**PROFILES[profile], **overrides}
    change_threshold, pixel_delta = cfg["change_threshold"], cfg["pixel_delta"]
    heartbeat_s, min_gap_s = cfg["heartbeat_s"], cfg["min_gap_s"]
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(fps * look_every_s)))
    ref, last_sent_t = None, None
    for i in range(n):
        if not cap.grab():                     # read forward in order: much faster than jumping around
            break
        if i % step:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        t = i / fps
        g = _small_gray(frame)
        if ref is None:
            ref, last_sent_t = g, t
            yield Pick(t, "first", 0.0, frame)
            continue
        change = float(np.mean(cv2.absdiff(g, ref) > pixel_delta))
        if t - last_sent_t < min_gap_s:         # cooldown: never send two frames closer than min_gap_s
            continue
        if change >= change_threshold:
            reason = "change"
        elif t - last_sent_t >= heartbeat_s:
            reason = "heartbeat"
        else:
            continue
        ref, last_sent_t = g, t
        yield Pick(t, reason, change, frame)

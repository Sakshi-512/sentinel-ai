"""Simulated drone telemetry. The brief allows simulating it; the values are deterministic so tests can rely on them."""
import math
from .config import Clip
from .models import Telemetry


def telemetry_at(clip: Clip, video_t: float) -> Telemetry:
    clock = clip.start + video_t * clip.time_scale
    minutes = (video_t * clip.time_scale) / 60.0
    battery = max(0.0, clip.battery_start - clip.battery_drain_per_min * minutes)
    # a small, repeatable hover wobble so the numbers look like a real drone, not constants
    wobble = 0.4 * math.sin(video_t * 1.3)
    return Telemetry(t_clock=clock, zone=clip.zone, lat=clip.lat, lon=clip.lon,
                     altitude_m=round(clip.altitude_m + wobble, 2), battery_pct=round(battery, 1))

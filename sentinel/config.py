"""Settings live in cameras.toml so nothing is hard-coded in the logic."""
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple


def parse_hhmm(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 3600 + int(m) * 60


@dataclass
class Site:
    name: str = "Property"
    night_start: int = 22 * 3600
    night_end: int = 5 * 3600
    loiter_s: int = 180               # a person staying this long (simulated clock) is loitering
    revisit_count: int = 3            # ...or coming back this many times
    visit_gap_s: int = 90             # unseen for this long = the visit is over
    person_memory_s: int = 1800       # a person seen again within this long is treated as the same person
    restricted_zones: Tuple[str, ...] = ()
    min_altitude_m: float = 5.0
    max_altitude_m: float = 60.0
    low_battery_pct: float = 20.0
    poor_visibility_frames: int = 3
    model: str = "claude-sonnet-5-5"


@dataclass
class Clip:
    id: str
    path: str
    zone: str
    profile: str = "day"              # sampler profile: day | night
    start: int = 0                    # simulated clock at the start of the clip (seconds since midnight)
    time_scale: float = 1.0           # simulated seconds per video second (clips are short; real days are not)
    altitude_m: float = 30.0
    battery_start: float = 100.0
    battery_drain_per_min: float = 0.1
    lat: float = 18.5204
    lon: float = 73.8567
    synthetic: bool = False           # True for AI-generated footage: shown in the UI and report
    note: str = ""


@dataclass
class Config:
    site: Site
    clips: List[Clip]
    base: Path = Path(".")


def load_config(path: str) -> Config:
    p = Path(path)
    raw = tomllib.loads(p.read_text())
    s = dict(raw.get("site", {}))
    for k in ("night_start", "night_end"):
        if k in s:
            s[k] = parse_hhmm(s[k])
    if "restricted_zones" in s:
        s["restricted_zones"] = tuple(s["restricted_zones"])
    site = Site(**s)
    clips = []
    for c in raw.get("clip", []):
        c = dict(c)
        c["start"] = parse_hhmm(c.get("start", "00:00"))
        clips.append(Clip(**c))
    return Config(site, clips, p.parent)


def is_night(t_clock: float, site: Site) -> bool:
    t = int(t_clock) % 86400
    if site.night_start > site.night_end:           # e.g. 22:00 -> 05:00 wraps midnight
        return t >= site.night_start or t < site.night_end
    return site.night_start <= t < site.night_end

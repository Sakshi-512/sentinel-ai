"""Plain data shapes shared by every part of the system."""
from dataclasses import dataclass, field
from typing import List, Optional


def hhmm(seconds: float) -> str:
    s = int(seconds) % 86400
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}"


def hhmmss(seconds: float) -> str:
    s = int(seconds) % 86400
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


@dataclass
class Telemetry:
    """What the drone itself reports with each frame (simulated, as the brief allows)."""
    t_clock: float          # simulated wall-clock, seconds since midnight
    zone: str
    lat: float
    lon: float
    altitude_m: float
    battery_pct: float


@dataclass
class Detection:
    """One object Claude saw in one frame."""
    kind: str                       # person | vehicle | animal | other
    description: str = ""
    color: Optional[str] = None
    vtype: Optional[str] = None     # truck | car | van | suv | motorcycle | scooter | bicycle ...
    make: Optional[str] = None
    model: Optional[str] = None
    plate: Optional[str] = None
    action: str = "other"           # what Claude says it is doing
    position: str = ""
    box: Optional[List[float]] = None   # [x1, y1, x2, y2] as 0..1 fractions, approximate
    confidence: str = "medium"      # low | medium | high


@dataclass
class FrameAnalysis:
    visibility: str = "good"        # good | poor | very_poor
    scene: str = ""
    objects: List[Detection] = field(default_factory=list)
    uncertainties: List[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False


@dataclass
class Sighting:
    """A detection after the tracker linked it to an entity and worked out its motion."""
    entity_id: int
    det: Detection
    motion: str                     # moving | stationary | unknown
    action: str                     # final action (model's action corrected by measured motion)
    visit_no: int
    new_visit: bool


@dataclass
class Alert:
    t: float                        # simulated clock seconds
    severity: str                   # info | warning | critical
    rule: str
    message: str
    zone: str = ""
    frame_id: Optional[int] = None
    entity_id: Optional[int] = None

    def __str__(self) -> str:
        return f"[{self.severity.upper()}] {self.message}, {hhmm(self.t)}"

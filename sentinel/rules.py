"""Alert rules. Each rule is a small class that keeps its own state, so rules can be added,
removed or tuned without touching the pipeline. Rules see one analysed frame at a time."""
from dataclasses import dataclass
from typing import Dict, List, Set

from .config import Site, is_night
from .models import Alert, FrameAnalysis, Sighting, Telemetry, hhmm


@dataclass
class Ctx:
    t: float
    zone: str
    frame_id: int
    tel: Telemetry
    analysis: FrameAnalysis
    sightings: List[Sighting]
    entities: Dict[int, object]
    site: Site

    @property
    def night(self) -> bool:
        return is_night(self.t, self.site)


class Rule:
    def on_frame(self, c: Ctx) -> List[Alert]:
        return []


class LoiteringRule(Rule):
    """A person who stays in one visit for loiter_s, or who keeps coming back (roaming)."""
    def __init__(self):
        self.fired: Set = set()

    def on_frame(self, c):
        out = []
        for s in c.sightings:
            if s.det.kind != "person":
                continue
            e = c.entities[s.entity_id]
            v = e.visits[-1]
            stay = v.last - v.start
            key = ("stay", e.id, len(e.visits))
            if stay >= c.site.loiter_s and key not in self.fired:
                self.fired.add(key)
                sev = "critical" if c.night else "warning"
                out.append(Alert(c.t, sev, "loitering",
                                 f"Person loitering at {c.zone} for {int(stay // 60)} min {int(stay % 60)} s",
                                 c.zone, c.frame_id, e.id))
            rkey = ("revisit", e.id, len(e.visits))
            if len(e.visits) >= c.site.revisit_count and rkey not in self.fired and s.new_visit:
                self.fired.add(rkey)
                out.append(Alert(c.t, "critical" if c.night else "warning", "roaming",
                                 f"Person returned to {c.zone} {len(e.visits)} times", c.zone, c.frame_id, e.id))
        return out


class AfterHoursRule(Rule):
    """A person or vehicle arrives during night hours (once per visit)."""
    def on_frame(self, c):
        if not c.night:
            return []
        out = []
        for s in c.sightings:
            if s.new_visit and s.det.kind in ("person", "vehicle"):
                e = c.entities[s.entity_id]
                out.append(Alert(c.t, "warning", "after_hours",
                                 f"{e.label} detected at {c.zone} after hours", c.zone, c.frame_id, e.id))
        return out


class RepeatVehicleRule(Rule):
    """'A blue Ford F-150 entered twice today.'"""
    def on_frame(self, c):
        out = []
        for s in c.sightings:
            if s.det.kind == "vehicle" and s.new_visit and s.visit_no >= 2:
                e = c.entities[s.entity_id]
                word = {2: "twice", 3: "3 times"}.get(s.visit_no, f"{s.visit_no} times")
                out.append(Alert(c.t, "info", "repeat_vehicle", f"{e.label} has arrived {word} today",
                                 c.zone, c.frame_id, e.id))
        return out


class RestrictedZoneRule(Rule):
    def __init__(self):
        self.seen: Set = set()

    def on_frame(self, c):
        out = []
        if c.zone in c.site.restricted_zones:
            for s in c.sightings:
                if s.det.kind in ("person", "vehicle") and s.entity_id not in self.seen:
                    self.seen.add(s.entity_id)
                    out.append(Alert(c.t, "warning", "restricted_zone",
                                     f"{c.entities[s.entity_id].label} in restricted area: {c.zone}", c.zone, c.frame_id, s.entity_id))
        return out


class TelemetryRule(Rule):
    """Drone health: fires once when a condition starts, re-arms when it clears."""
    def __init__(self):
        self.active: Set = set()

    def _edge(self, name, bad, c, sev, msg):
        if bad and name not in self.active:
            self.active.add(name)
            return [Alert(c.t, sev, name, msg, c.zone, c.frame_id)]
        if not bad:
            self.active.discard(name)
        return []

    def on_frame(self, c):
        t, s = c.tel, c.site
        out = self._edge("low_battery", t.battery_pct < s.low_battery_pct, c, "warning",
                         f"Drone battery low ({t.battery_pct:.0f}%)")
        out += self._edge("altitude", not (s.min_altitude_m <= t.altitude_m <= s.max_altitude_m), c, "warning",
                          f"Drone altitude {t.altitude_m:.0f} m outside {s.min_altitude_m:.0f}-{s.max_altitude_m:.0f} m")
        return out


class VisibilityRule(Rule):
    """Be honest when the picture is too poor to trust: alert after N bad frames in a row."""
    def __init__(self):
        self.run = 0
        self.fired = False

    def on_frame(self, c):
        if c.analysis.visibility == "very_poor":
            self.run += 1
            if self.run >= c.site.poor_visibility_frames and not self.fired:
                self.fired = True
                return [Alert(c.t, "info", "low_visibility",
                              f"Camera visibility very poor at {c.zone}: detections may be missed", c.zone, c.frame_id)]
        else:
            self.run, self.fired = 0, False
        return []


def default_rules() -> List[Rule]:
    return [LoiteringRule(), AfterHoursRule(), RepeatVehicleRule(), RestrictedZoneRule(), TelemetryRule(), VisibilityRule()]

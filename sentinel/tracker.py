"""Link detections across frames into entities (this vehicle, that person) and visits.

Design choice B from our discussion: code, not the model, decides whether something is
moving (from how its box shifted between frames) and whether a vehicle is "the same" one.
"""
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from collections import Counter

from .config import Site
from .models import Detection, Sighting
from .normalize import norm

MOVE_THRESHOLD = 0.03          # box centre shift (fraction of frame width) that counts as movement


@dataclass
class Visit:
    start: float
    last: float
    closed: bool = False


@dataclass
class Entity:
    id: int
    kind: str
    zone: str
    first: float
    last: float
    closed: bool = False
    visits: List[Visit] = field(default_factory=list)
    attrs: Dict[str, Counter] = field(default_factory=lambda: {k: Counter() for k in ("color", "vtype", "make", "model", "plate")})
    last_box: Optional[List[float]] = None
    last_box_t: Optional[float] = None
    still_since: Optional[float] = None
    sightings: int = 0

    def best(self, key: str) -> Optional[str]:
        c = self.attrs[key]
        return c.most_common(1)[0][0] if c else None

    @property
    def label(self) -> str:
        if self.kind == "vehicle":
            parts = [self.best("color"), self.best("make"), (self.best("model") or "").upper() or None, self.best("vtype")]
            text = " ".join(p for p in parts if p) or "vehicle"
            return text.title().replace("F150", "F-150")
        if self.kind == "person":
            return "Person"
        return self.kind.title()


def match_score(e: Entity, d: Detection) -> int:
    """How well does this detection fit this known vehicle? Higher is better; <4 means 'different vehicle'."""
    score = 0
    for key, good, bad in (("color", 3, -4), ("vtype", 2, -4), ("make", 2, -3), ("model", 2, -3), ("plate", 6, -6)):
        a, b = e.best(key), norm(getattr(d, key))
        if key == "color" and a == "gray" and b == "silver":
            b = "gray"
        if a and b:
            score += good if a == b else bad
    return score


class Tracker:
    def __init__(self, site: Site):
        self.site = site
        self.entities: Dict[int, Entity] = {}
        self._next = 1

    # ---------- helpers ----------
    def _new(self, d: Detection, zone: str, t: float) -> Entity:
        e = Entity(self._next, d.kind, zone, t, t)
        self._next += 1
        self.entities[e.id] = e
        return e

    def _learn(self, e: Entity, d: Detection):
        for key in ("color", "vtype", "make", "model", "plate"):
            v = norm(getattr(d, key))
            if v:
                e.attrs[key][v] += (2 if d.confidence == "high" else 1)

    def _find_vehicle(self, d: Detection, zone: str, taken: set) -> Optional[Entity]:
        best, best_s = None, 3
        for e in self.entities.values():
            if e.kind != "vehicle" or e.id in taken:
                continue
            s = match_score(e, d)
            if s > best_s:
                best, best_s = e, s
        return best

    def _find_other(self, d: Detection, zone: str, t: float, taken: set) -> Optional[Entity]:
        """People and animals have no reliable identity: treat 'a person in this zone, recently' as the same one."""
        cands = [e for e in self.entities.values()
                 if e.kind == d.kind and e.zone == zone and e.id not in taken
                 and t - e.last <= self.site.person_memory_s]
        if not cands:
            return None
        if d.box:
            cx = (d.box[0] + d.box[2]) / 2
            cands.sort(key=lambda e: abs(cx - ((e.last_box[0] + e.last_box[2]) / 2)) if e.last_box else 1)
        else:
            cands.sort(key=lambda e: -e.last)
        return cands[0]

    @staticmethod
    def _centre(b):
        return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)

    # ---------- main entry ----------
    def update(self, t: float, zone: str, dets: List[Detection]) -> List[Sighting]:
        out, taken = [], set()
        for d in dets:
            if d.kind == "other":
                continue
            e = self._find_vehicle(d, zone, taken) if d.kind == "vehicle" else self._find_other(d, zone, t, taken)
            if e is None:
                e = self._new(d, zone, t)
            taken.add(e.id)
            self._learn(e, d)
            # visit bookkeeping
            new_visit = False
            if not e.visits or t - e.visits[-1].last > self.site.visit_gap_s:
                e.visits.append(Visit(t, t))
                new_visit = True
                e.still_since = None
            else:
                e.visits[-1].last = t
            # measured motion
            motion = "unknown"
            if d.box and e.last_box and not new_visit:
                (x0, y0), (x1, y1) = self._centre(e.last_box), self._centre(d.box)
                moved = math.hypot(x1 - x0, y1 - y0)
                motion = "moving" if moved >= MOVE_THRESHOLD else "stationary"
            if motion == "stationary":
                e.still_since = e.still_since if e.still_since is not None else (e.last_box_t or t)
            elif motion == "moving":
                e.still_since = None
            if d.box:
                e.last_box, e.last_box_t = d.box, t
            e.last, e.sightings = t, e.sightings + 1
            out.append(Sighting(e.id, d, motion, self._final_action(d, motion), len(e.visits), new_visit))
        return out

    @staticmethod
    def _final_action(d: Detection, motion: str) -> str:
        """Measured motion beats the model's guess (a single frame cannot show movement)."""
        if motion == "moving":
            return d.action if d.action in ("entering", "exiting", "walking", "riding", "driving") else \
                ("driving" if d.kind == "vehicle" else "walking")
        if motion == "stationary":
            return "parked" if d.kind == "vehicle" else "standing"
        return d.action

    def ended_visits(self, now: float) -> List[Tuple[Entity, Visit]]:
        """Visits whose last sighting is older than the gap. Each is returned once (then marked closed)."""
        done = []
        for e in self.entities.values():
            if e.visits and not e.visits[-1].closed and now - e.visits[-1].last > self.site.visit_gap_s:
                e.visits[-1].closed = True
                done.append((e, e.visits[-1]))
        return done

    def flush(self) -> List[Tuple[Entity, Visit]]:
        done = []
        for e in self.entities.values():
            if e.visits and not e.visits[-1].closed:
                e.visits[-1].closed = True
                done.append((e, e.visits[-1]))
        return done

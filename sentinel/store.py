"""The frame-by-frame index: SQLite, with a full-text index (FTS5) over what each frame shows.

Everything the agent, dashboard and tests ask goes through this one class, so the rest of the
system never writes SQL.
"""
import json
import os
import re
import sqlite3
import time
from typing import Dict, List, Optional

from .models import Alert, Detection, FrameAnalysis, Telemetry

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames(
  id INTEGER PRIMARY KEY AUTOINCREMENT, clip_id TEXT, t_video REAL, t_clock REAL, zone TEXT,
  lat REAL, lon REAL, altitude_m REAL, battery_pct REAL,
  visibility TEXT, scene TEXT, uncertainties TEXT, text TEXT, reason TEXT, thumb TEXT,
  input_tokens INTEGER, output_tokens INTEGER, cached INTEGER, created_at REAL);
CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(text, content='frames', content_rowid='id');
CREATE TABLE IF NOT EXISTS objects(
  id INTEGER PRIMARY KEY AUTOINCREMENT, frame_id INTEGER, entity_id INTEGER, kind TEXT, description TEXT,
  color TEXT, vtype TEXT, make TEXT, model TEXT, plate TEXT, action TEXT, model_action TEXT, motion TEXT,
  position TEXT, confidence TEXT, t_clock REAL, zone TEXT);
CREATE INDEX IF NOT EXISTS obj_kind ON objects(kind, vtype);
CREATE INDEX IF NOT EXISTS obj_t ON objects(t_clock);
CREATE INDEX IF NOT EXISTS obj_entity ON objects(entity_id);
CREATE TABLE IF NOT EXISTS entities(
  id INTEGER PRIMARY KEY, kind TEXT, label TEXT, zone TEXT, first_seen REAL, last_seen REAL,
  visits INTEGER, sightings INTEGER);
CREATE TABLE IF NOT EXISTS alerts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, t_clock REAL, severity TEXT, rule TEXT, message TEXT,
  zone TEXT, frame_id INTEGER, entity_id INTEGER);
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY AUTOINCREMENT, t_clock REAL, kind TEXT, message TEXT, entity_id INTEGER, frame_id INTEGER);
"""


def _fts_query(q: str) -> str:
    words = re.findall(r"[A-Za-z0-9\-]+", q)
    return " OR ".join('"%s"' % w for w in words)      # quoted terms: user text can never break FTS syntax


class Store:
    def __init__(self, path: str = ":memory:", clock=time.time):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.clock = clock
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(frames)")}
        if "created_at" not in cols:                       # databases made before this column existed
            self.db.execute("ALTER TABLE frames ADD COLUMN created_at REAL")
        self.db.execute("CREATE INDEX IF NOT EXISTS frames_created ON frames(created_at)")

    # ---------------- writes ----------------
    def add_frame(self, clip_id: str, t_video: float, tel: Telemetry, a: FrameAnalysis, reason: str, thumb: str = "") -> int:
        text = " ".join([a.scene] + [f"{o.kind} {o.description} {o.color or ''} {o.vtype or ''} {o.make or ''} {o.model or ''} {o.action}"
                                      for o in a.objects])
        cur = self.db.execute(
            "INSERT INTO frames(clip_id,t_video,t_clock,zone,lat,lon,altitude_m,battery_pct,visibility,scene,uncertainties,text,reason,thumb,"
            "input_tokens,output_tokens,cached,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (clip_id, t_video, tel.t_clock, tel.zone, tel.lat, tel.lon, tel.altitude_m, tel.battery_pct, a.visibility, a.scene,
             json.dumps(a.uncertainties), text, reason, thumb, a.input_tokens, a.output_tokens, int(a.cached), self.clock()))
        fid = cur.lastrowid
        self.db.execute("INSERT INTO frames_fts(rowid,text) VALUES(?,?)", (fid, text))
        return fid

    def set_thumb(self, frame_id: int, thumb: str):
        self.db.execute("UPDATE frames SET thumb=? WHERE id=?", (thumb, frame_id))

    def add_object(self, frame_id: int, s, t_clock: float, zone: str):
        d = s.det
        self.db.execute(
            "INSERT INTO objects(frame_id,entity_id,kind,description,color,vtype,make,model,plate,action,model_action,motion,position,"
            "confidence,t_clock,zone) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (frame_id, s.entity_id, d.kind, d.description, d.color, d.vtype, d.make, d.model, d.plate, s.action, d.action,
             s.motion, d.position, d.confidence, t_clock, zone))

    def upsert_entity(self, e):
        self.db.execute("INSERT OR REPLACE INTO entities VALUES(?,?,?,?,?,?,?,?)",
                        (e.id, e.kind, e.label, e.zone, e.first, e.last, len(e.visits), e.sightings))

    def add_alert(self, a: Alert) -> int:
        return self.db.execute("INSERT INTO alerts(t_clock,severity,rule,message,zone,frame_id,entity_id) VALUES(?,?,?,?,?,?,?)",
                               (a.t, a.severity, a.rule, a.message, a.zone, a.frame_id, a.entity_id)).lastrowid

    def add_event(self, t: float, kind: str, message: str, entity_id=None, frame_id=None):
        self.db.execute("INSERT INTO events(t_clock,kind,message,entity_id,frame_id) VALUES(?,?,?,?,?)",
                        (t, kind, message, entity_id, frame_id))

    def commit(self):
        self.db.commit()

    # ---------------- reads ----------------
    def _rows(self, sql, args=()) -> List[Dict]:
        return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def search_frames(self, query: str, limit: int = 20) -> List[Dict]:
        q = _fts_query(query)
        if not q:
            return []
        return self._rows("SELECT f.id,f.clip_id,f.t_clock,f.t_video,f.zone,f.scene,f.visibility,f.thumb FROM frames_fts "
                          "JOIN frames f ON f.id=frames_fts.rowid WHERE frames_fts MATCH ? ORDER BY bm25(frames_fts) LIMIT ?", (q, limit))

    def find_objects(self, kind=None, color=None, vtype=None, zone=None, start=None, end=None, entity_id=None,
                     limit: int = 100) -> List[Dict]:
        sql, args = "SELECT * FROM objects WHERE 1=1", []
        for col, val in (("kind", kind), ("color", color and color.lower()), ("vtype", vtype and vtype.lower()),
                         ("zone", zone), ("entity_id", entity_id)):
            if val is not None:
                sql += f" AND {col}=?"
                args.append(val)
        if start is not None:
            sql += " AND t_clock>=?"
            args.append(start)
        if end is not None:
            sql += " AND t_clock<=?"
            args.append(end)
        return self._rows(sql + " ORDER BY t_clock, id LIMIT ?", args + [limit])

    def frames(self, start=None, end=None, limit: int = 1000) -> List[Dict]:
        sql, args = "SELECT * FROM frames WHERE 1=1", []
        if start is not None:
            sql += " AND t_clock>=?"
            args.append(start)
        if end is not None:
            sql += " AND t_clock<=?"
            args.append(end)
        return self._rows(sql + " ORDER BY t_clock, id LIMIT ?", args + [limit])

    def frames_page(self, limit: int = 200, before_id: Optional[int] = None) -> List[Dict]:
        """Newest frames first, one page at a time (the dashboard never loads a whole day at once)."""
        if before_id is not None:
            return self._rows("SELECT * FROM frames WHERE id<? ORDER BY id DESC LIMIT ?", (int(before_id), int(limit)))
        return self._rows("SELECT * FROM frames ORDER BY id DESC LIMIT ?", (int(limit),))

    def objects_for_frames(self, ids: List[int]) -> List[Dict]:
        ids = [int(i) for i in ids]
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        return self._rows(f"SELECT * FROM objects WHERE frame_id IN ({marks}) ORDER BY id", ids)

    def prune(self, older_than_s: float, out_dir: Optional[str] = None) -> int:
        """Retention: delete frames (rows, search entries, objects, thumbnails) older than the cutoff.
        Alerts, the activity log and entities are kept. Frames with no created_at (old databases) are kept."""
        cutoff = self.clock() - older_than_s
        rows = self._rows("SELECT id, text, thumb FROM frames WHERE created_at IS NOT NULL AND created_at < ?", (cutoff,))
        for r in rows:
            self.db.execute("INSERT INTO frames_fts(frames_fts, rowid, text) VALUES('delete', ?, ?)", (r["id"], r["text"]))
            if out_dir and r["thumb"]:
                try:
                    os.remove(os.path.join(out_dir, r["thumb"]))
                except FileNotFoundError:
                    pass
        ids = [r["id"] for r in rows]
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            marks = ",".join("?" * len(chunk))
            self.db.execute(f"DELETE FROM objects WHERE frame_id IN ({marks})", chunk)
            self.db.execute(f"DELETE FROM frames WHERE id IN ({marks})", chunk)
        self.db.commit()
        return len(ids)

    def frames_by_ids(self, ids: List[int]) -> List[Dict]:
        """Small cards for frames, in time order (used to show the frames behind an answer)."""
        ids = [int(i) for i in ids][:200]
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        return self._rows(f"SELECT id,clip_id,t_clock,t_video,zone,scene,thumb FROM frames WHERE id IN ({marks}) ORDER BY t_clock,id", ids)

    def frame(self, frame_id: int) -> Optional[Dict]:
        r = self._rows("SELECT * FROM frames WHERE id=?", (frame_id,))
        if not r:
            return None
        r[0]["objects"] = self._rows("SELECT * FROM objects WHERE frame_id=?", (frame_id,))
        return r[0]

    def entities(self, kind=None) -> List[Dict]:
        if kind:
            return self._rows("SELECT * FROM entities WHERE kind=? ORDER BY first_seen", (kind,))
        return self._rows("SELECT * FROM entities ORDER BY first_seen")

    def alerts(self, severity=None) -> List[Dict]:
        if severity:
            return self._rows("SELECT * FROM alerts WHERE severity=? ORDER BY t_clock,id", (severity,))
        return self._rows("SELECT * FROM alerts ORDER BY t_clock,id")

    def events(self, limit: int = 500) -> List[Dict]:
        return self._rows("SELECT * FROM events ORDER BY t_clock,id LIMIT ?", (limit,))

    def stats(self) -> Dict:
        q = lambda s: self.db.execute(s).fetchone()[0]
        return {"frames": q("SELECT COUNT(*) FROM frames"), "objects": q("SELECT COUNT(*) FROM objects"),
                "entities": q("SELECT COUNT(*) FROM entities"), "alerts": q("SELECT COUNT(*) FROM alerts"),
                "critical": q("SELECT COUNT(*) FROM alerts WHERE severity='critical'"),
                "input_tokens": q("SELECT COALESCE(SUM(input_tokens),0) FROM frames"),
                "output_tokens": q("SELECT COALESCE(SUM(output_tokens),0) FROM frames")}

    def clear(self):
        for t in ("frames", "objects", "entities", "alerts", "events"):
            self.db.execute(f"DELETE FROM {t}")
        self.db.execute("INSERT INTO frames_fts(frames_fts) VALUES('delete-all')")
        self.db.commit()

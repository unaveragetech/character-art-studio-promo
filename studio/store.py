"""SQLite-backed library: images, projects (storyboards) and presets."""

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from .config import LIB, ROOT
IMG_DIR = LIB / "images"
THUMB_DIR = LIB / "thumbs"
EXPORT_DIR = LIB / "exports"
TRASH_DIR = LIB / "trash"
for _d in (IMG_DIR, THUMB_DIR, EXPORT_DIR, TRASH_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SCHEMA = """
create table if not exists images(
  id text primary key, file text, thumb text, created real, kind text,
  prompt text, negative text, seed integer, w integer, h integer,
  fav integer default 0, rating integer default 0, tags text default '[]',
  project text, parent text, params text default '{}', gen_ms integer default 0,
  note text default ''
);
create index if not exists idx_images_created on images(created desc);
create index if not exists idx_images_project on images(project);
create table if not exists projects(
  id text primary key, name text, created real, updated real, data text
);
create table if not exists presets(name text primary key, data text);
create table if not exists characters(id text primary key, name text, created real, data text);
"""

_COLS = ("id file thumb created kind prompt negative seed w h fav rating tags "
         "project parent params gen_ms note").split()


def new_id() -> str:
    return uuid.uuid4().hex[:12]


class Store:
    def __init__(self, path: Path = LIB / "studio.db"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock:
            self.db.executescript(SCHEMA)
            self.db.commit()

    # ------------------------------------------------------------ images
    @staticmethod
    def _img(row) -> dict:
        d = dict(row)
        d["tags"] = json.loads(d["tags"] or "[]")
        d["params"] = json.loads(d["params"] or "{}")
        d["fav"] = bool(d["fav"])
        return d

    def add_image(self, **kw) -> dict:
        rec = {c: kw.get(c) for c in _COLS}
        rec["id"] = rec["id"] or new_id()
        rec["created"] = rec["created"] or time.time()
        rec["kind"] = rec["kind"] or "image"
        rec["tags"] = json.dumps(kw.get("tags") or [])
        rec["params"] = json.dumps(kw.get("params") or {})
        rec["fav"] = int(bool(kw.get("fav")))
        rec["rating"] = rec["rating"] or 0
        rec["gen_ms"] = rec["gen_ms"] or 0
        rec["note"] = rec["note"] or ""
        with self.lock:
            self.db.execute(
                f"insert into images({','.join(_COLS)}) values({','.join('?' * len(_COLS))})",
                [rec[c] for c in _COLS],
            )
            self.db.commit()
        return self.get_image(rec["id"])

    def get_image(self, iid: str):
        with self.lock:
            row = self.db.execute("select * from images where id=?", (iid,)).fetchone()
        return self._img(row) if row else None

    def list_images(self, q="", kinds=None, fav=False, project=None, tag=None,
                    sort="new", limit=120, offset=0, min_rating=0) -> dict:
        where, args = [], []
        if q:
            where.append("(prompt like ? or tags like ? or note like ?)")
            args += [f"%{q}%"] * 3
        if kinds:
            where.append(f"kind in ({','.join('?' * len(kinds))})")
            args += list(kinds)
        if fav:
            where.append("fav=1")
        if min_rating:
            where.append("rating>=?")
            args.append(min_rating)
        if project:
            where.append("project=?")
            args.append(project)
        if tag:
            where.append("tags like ?")
            args.append(f'%"{tag}"%')
        w = ("where " + " and ".join(where)) if where else ""
        order = {"new": "created desc", "old": "created asc",
                 "rating": "rating desc, created desc", "seed": "seed asc"}.get(sort, "created desc")
        with self.lock:
            total = self.db.execute(f"select count(*) from images {w}", args).fetchone()[0]
            rows = self.db.execute(
                f"select * from images {w} order by {order} limit ? offset ?", args + [limit, offset]
            ).fetchall()
        return {"total": total, "items": [self._img(r) for r in rows]}

    def update_image(self, iid: str, **kw):
        sets, args = [], []
        for k in ("fav", "rating", "note", "project"):
            if k in kw:
                sets.append(f"{k}=?")
                args.append(int(kw[k]) if k in ("fav", "rating") else kw[k])
        if "tags" in kw:
            sets.append("tags=?")
            args.append(json.dumps(kw["tags"]))
        if sets:
            with self.lock:
                self.db.execute(f"update images set {','.join(sets)} where id=?", args + [iid])
                self.db.commit()
        return self.get_image(iid)

    def delete_image(self, iid: str) -> bool:
        rec = self.get_image(iid)
        if not rec:
            return False
        for folder, name in ((IMG_DIR, rec["file"]), (THUMB_DIR, rec["thumb"])):
            p = folder / name if name else None
            if p and p.exists():
                try:
                    p.replace(TRASH_DIR / f"{iid}_{p.name}")
                except OSError:
                    pass
        with self.lock:
            self.db.execute("delete from images where id=?", (iid,))
            self.db.commit()
        return True

    def tag_counts(self) -> dict:
        counts: dict[str, int] = {}
        with self.lock:
            rows = self.db.execute("select tags from images where tags!='[]'").fetchall()
        for r in rows:
            for t in json.loads(r[0]):
                counts[t] = counts.get(t, 0) + 1
        return counts

    def stats(self) -> dict:
        with self.lock:
            r = self.db.execute(
                "select count(*), sum(fav), sum(kind='keyframe'), sum(kind='frame') from images").fetchone()
        return {"images": r[0] or 0, "favorites": r[1] or 0, "keyframes": r[2] or 0, "frames": r[3] or 0}

    # ------------------------------------------------------------ projects
    def save_project(self, pid, name, data) -> dict:
        now = time.time()
        with self.lock:
            if pid and self.db.execute("select 1 from projects where id=?", (pid,)).fetchone():
                self.db.execute("update projects set name=?, data=?, updated=? where id=?",
                                (name, json.dumps(data), now, pid))
            else:
                pid = pid or new_id()
                self.db.execute("insert into projects values(?,?,?,?,?)",
                                (pid, name, now, now, json.dumps(data)))
            self.db.commit()
        return self.get_project(pid)

    def get_project(self, pid):
        with self.lock:
            r = self.db.execute("select * from projects where id=?", (pid,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["data"] = json.loads(d["data"])
        return d

    def list_projects(self):
        with self.lock:
            rows = self.db.execute("select id,name,created,updated from projects order by updated desc").fetchall()
        return [dict(r) for r in rows]

    def delete_project(self, pid):
        with self.lock:
            self.db.execute("delete from projects where id=?", (pid,))
            self.db.commit()

    # ------------------------------------------------------------ characters
    def save_character(self, cid, name, data) -> dict:
        with self.lock:
            if self.db.execute("select 1 from characters where id=?", (cid,)).fetchone():
                self.db.execute("update characters set name=?, data=? where id=?", (name, json.dumps(data), cid))
            else:
                self.db.execute("insert into characters values(?,?,?,?)", (cid, name, time.time(), json.dumps(data)))
            self.db.commit()
        return self.get_character(cid)

    def get_character(self, cid):
        with self.lock:
            r = self.db.execute("select * from characters where id=?", (cid,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["data"] = json.loads(d["data"])
        return d

    def delete_character(self, cid):
        with self.lock:
            self.db.execute("delete from characters where id=?", (cid,))
            self.db.commit()

    def list_characters(self):
        with self.lock:
            rows = self.db.execute("select * from characters order by created desc").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["data"] = json.loads(d["data"])
            out.append(d)
        return out

    # ------------------------------------------------------------ presets
    def list_presets(self):
        with self.lock:
            rows = self.db.execute("select name,data from presets order by name").fetchall()
        return {r[0]: json.loads(r[1]) for r in rows}

    def save_preset(self, name, data):
        with self.lock:
            self.db.execute("insert or replace into presets values(?,?)", (name, json.dumps(data)))
            self.db.commit()

    def delete_preset(self, name):
        with self.lock:
            self.db.execute("delete from presets where name=?", (name,))
            self.db.commit()

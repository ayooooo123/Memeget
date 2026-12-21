"""Local store for collected records.

SQLite is the working store: one file, no server, and full-text search is built
in. It is the right size for tens of millions of rows on a laptop, and its FTS5
index answers a tag/text query in milliseconds, which is what an agent in a loop
needs.

Every insert is idempotent on the record id, so a crawl can be re-run over the
same pages and only the changed counts and the new tags land. A `sightings` table
keeps one row per (record, source, time) so popularity over time is recoverable
without a second database.

Bulk export writes JSONL, and Parquet when pyarrow is installed. Parquet is the
format a training job should read; it is columnar, compressed, and small enough
that a full corpus moves to S3 cheaply.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from collections.abc import Iterator

from .records import COMMENT_SCHEMA, MEME_SCHEMA, merge_meme, utc_now_iso

SCHEMA_VERSION = 1

_SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memes (
  id TEXT PRIMARY KEY,
  url TEXT,
  page_url TEXT,
  media_url TEXT,
  media_fingerprint TEXT,
  media_type TEXT,
  title TEXT,
  caption TEXT,
  caption_bottom TEXT,
  description TEXT,
  ocr TEXT,
  smiles INTEGER DEFAULT 0,
  comment_count INTEGER DEFAULT 0,
  created INTEGER DEFAULT 0,
  published INTEGER DEFAULT 0,
  creator_id TEXT,
  creator_nick TEXT,
  width INTEGER DEFAULT 0,
  height INTEGER DEFAULT 0,
  is_featured INTEGER DEFAULT 0,
  republished INTEGER DEFAULT 0,
  risk INTEGER DEFAULT 0,
  thumb TEXT,
  origin_json TEXT,
  collector TEXT,
  collected_at TEXT,
  first_seen TEXT,
  last_seen TEXT
);
CREATE INDEX IF NOT EXISTS memes_creator ON memes(creator_nick);
CREATE INDEX IF NOT EXISTS memes_fingerprint ON memes(media_fingerprint);
CREATE INDEX IF NOT EXISTS memes_created ON memes(created);
CREATE INDEX IF NOT EXISTS memes_smiles ON memes(smiles);
CREATE INDEX IF NOT EXISTS memes_type ON memes(media_type);

CREATE TABLE IF NOT EXISTS meme_tags (
  meme_id TEXT NOT NULL REFERENCES memes(id) ON DELETE CASCADE,
  tag TEXT NOT NULL,
  position INTEGER DEFAULT 0,
  PRIMARY KEY (meme_id, tag)
);
CREATE INDEX IF NOT EXISTS meme_tags_tag ON meme_tags(tag);

CREATE TABLE IF NOT EXISTS comments (
  id TEXT PRIMARY KEY,
  content_id TEXT NOT NULL,
  parent_id TEXT,
  text TEXT,
  nick TEXT,
  user_id TEXT,
  smiles INTEGER DEFAULT 0,
  created INTEGER DEFAULT 0,
  is_reply INTEGER DEFAULT 0,
  labels_json TEXT,
  collector TEXT,
  collected_at TEXT
);
CREATE INDEX IF NOT EXISTS comments_content ON comments(content_id);
CREATE INDEX IF NOT EXISTS comments_nick ON comments(nick);

-- A comment fetch that ended with no rows: "empty" (the route served a page
-- with no comments) or "missing" (the content is gone). Neither is retried by
-- `comments --skip-done`, and the resume count leaves them out.
CREATE TABLE IF NOT EXISTS comment_checks (
  content_id TEXT PRIMARY KEY,
  status TEXT NOT NULL,
  checked_at TEXT NOT NULL
);

-- A reply-thread backfill check per top-level comment: "fetched" (replies
-- stored), "empty" (the route served no replies), or "missing" (404).
CREATE TABLE IF NOT EXISTS reply_checks (
  comment_id TEXT PRIMARY KEY,
  status TEXT NOT NULL,
  checked_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sightings (
  meme_id TEXT NOT NULL,
  source TEXT NOT NULL,
  seen_at TEXT NOT NULL,
  smiles INTEGER DEFAULT 0,
  comment_count INTEGER DEFAULT 0,
  PRIMARY KEY (meme_id, source, seen_at)
);

CREATE TABLE IF NOT EXISTS tag_index (
  tag TEXT PRIMARY KEY,
  uses INTEGER DEFAULT 0,
  fetched_at TEXT
);

CREATE TABLE IF NOT EXISTS sources (
  path TEXT PRIMARY KEY,
  route TEXT,
  items INTEGER DEFAULT 0,
  next_cursor TEXT,
  fetched_at TEXT,
  etag TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS meme_fts USING fts5(
  id UNINDEXED, title, caption, description, ocr, tags,
  tokenize = 'unicode61 remove_diacritics 2'
);
CREATE VIRTUAL TABLE IF NOT EXISTS comment_fts USING fts5(
  id UNINDEXED, content_id UNINDEXED, text,
  tokenize = 'unicode61 remove_diacritics 2'
);
"""


# Columns added after the first release. `CREATE TABLE IF NOT EXISTS` leaves an
# older file alone, so each one is added in place when it is missing.
_ADDED_COLUMNS = (("memes", "description", "TEXT"), ("memes", "poster", "TEXT"))

# Derived tables and the source columns they must mirror. FTS5 cannot gain a
# column by ALTER, and `CREATE VIRTUAL TABLE IF NOT EXISTS` silently keeps the
# old shape, so one whose columns drift is dropped and refilled from `memes`.
_FTS_COLUMNS = ("id", "title", "caption", "description", "ocr")


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    for table, column, kind in _ADDED_COLUMNS:
        present = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        if column not in present:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")


def _rebuild_fts_if_stale(conn: sqlite3.Connection) -> bool:
    """Make `meme_fts` match the current source shape, and refill it.

    A database written before a source column existed has an index that cannot
    accept a row for the new shape, and every write then fails after the delete
    of the old row has already happened. Dropping and refilling is the only
    repair FTS5 allows, so it runs inside one transaction: either the index is
    complete and matches `memes`, or the previous index is left untouched.
    """
    present = tuple(row["name"] for row in conn.execute("PRAGMA table_info(meme_fts)"))
    if present == _FTS_COLUMNS + ("tags",):
        return False
    conn.execute("SAVEPOINT fts_rebuild")
    try:
        conn.execute("DROP TABLE IF EXISTS meme_fts")
        conn.execute(
            "CREATE VIRTUAL TABLE meme_fts USING fts5("
            "id UNINDEXED, title, caption, description, ocr, tags, "
            "tokenize = 'unicode61 remove_diacritics 2')"
        )
        conn.execute(
            "INSERT INTO meme_fts(id, title, caption, description, ocr, tags) "
            "SELECT m.id, m.title, m.caption, m.description, m.ocr, "
            "COALESCE((SELECT group_concat(t.tag, ' ') FROM meme_tags t WHERE t.meme_id = m.id), '') "
            "FROM memes m"
        )
    except BaseException:
        conn.execute("ROLLBACK TO fts_rebuild")
        conn.execute("RELEASE fts_rebuild")
        raise
    conn.execute("RELEASE fts_rebuild")
    return True


class Store:
    """One SQLite file plus the few helpers the collector and search need."""

    def __init__(self, path: str) -> None:
        self.path = path
        folder = os.path.dirname(os.path.abspath(path))
        if folder:
            os.makedirs(folder, exist_ok=True)
        self._local = threading.local()
        with self._conn() as conn:
            conn.executescript(_SCHEMA)
            _add_missing_columns(conn)
            _rebuild_fts_if_stale(conn)
            conn.execute(
                "INSERT INTO meta(key, value) VALUES('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(SCHEMA_VERSION),),
            )
            conn.commit()

    # -- connections ------------------------------------------------------

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA foreign_keys = ON")
            self._local.conn = conn
        return conn

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    # -- writes -----------------------------------------------------------

    def upsert_meme(self, record: dict, *, source: str = "", seen_at: str | None = None) -> str:
        """Insert or merge one meme record. Returns 'new', 'updated' or 'same'."""
        if not isinstance(record, dict) or not record.get("id"):
            raise ValueError("a meme record needs an id")
        stamp = seen_at or utc_now_iso()
        conn = self._conn()
        existing = conn.execute("SELECT * FROM memes WHERE id = ?", (record["id"],)).fetchone()
        if existing is not None:
            older = _row_to_record(existing)
            older["tags"] = _tags_for(conn, record["id"])
            merged = merge_meme(older, record)
            if merged == older:
                self._record_sighting(conn, record, source, stamp)
                conn.commit()
                return "same"
            self._write_meme(conn, merged, first_seen=existing["first_seen"] or stamp, last_seen=stamp)
            self._write_tags(conn, merged)
            self._write_fts(conn, merged)
            self._record_sighting(conn, merged, source, stamp)
            conn.commit()
            return "updated"
        self._write_meme(conn, record, first_seen=stamp, last_seen=stamp)
        self._write_tags(conn, record)
        self._write_fts(conn, record)
        self._record_sighting(conn, record, source, stamp)
        conn.commit()
        return "new"

    def _write_meme(self, conn: sqlite3.Connection, record: dict, *, first_seen: str, last_seen: str) -> None:
        creator = record.get("creator") or {}
        size = record.get("size") or {}
        conn.execute(
            """
            INSERT INTO memes(
              id, url, page_url, media_url, media_fingerprint, media_type, title, caption,
              caption_bottom, description, ocr, smiles, comment_count, created, published, creator_id,
              creator_nick, width, height, is_featured, republished, risk, thumb, poster,
              origin_json, collector, collected_at, first_seen, last_seen
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(id) DO UPDATE SET
              url=excluded.url, page_url=excluded.page_url, media_url=excluded.media_url,
              media_fingerprint=excluded.media_fingerprint, media_type=excluded.media_type,
              title=excluded.title, caption=excluded.caption, caption_bottom=excluded.caption_bottom,
              description=excluded.description, ocr=excluded.ocr,
              smiles=excluded.smiles, comment_count=excluded.comment_count, created=excluded.created, published=excluded.published, creator_id=excluded.creator_id,
              creator_nick=excluded.creator_nick, width=excluded.width, height=excluded.height,
              is_featured=excluded.is_featured, republished=excluded.republished, risk=excluded.risk,
              thumb=excluded.thumb, poster=excluded.poster,
              origin_json=excluded.origin_json, collector=excluded.collector,
              collected_at=excluded.collected_at, last_seen=excluded.last_seen
            """,
            (
                record["id"],
                record.get("url", ""),
                record.get("page_url", ""),
                record.get("media_url", ""),
                record.get("media_fingerprint", ""),
                record.get("media_type", ""),
                record.get("title", ""),
                record.get("caption", ""),
                record.get("caption_bottom", ""),
                record.get("description", ""),
                record.get("ocr", ""),
                int(record.get("smiles") or 0),
                int(record.get("comment_count") or 0),
                int(record.get("created") or 0),
                int(record.get("published") or 0),
                creator.get("id", ""),
                creator.get("nick", ""),
                int(size.get("w") or 0),
                int(size.get("h") or 0),
                1 if record.get("is_featured") else 0,
                int(record.get("republished") or 0),
                int(record.get("risk") or 0),
                record.get("thumb", ""),
                record.get("poster", ""),
                json.dumps(record.get("origin") or {}, separators=(",", ":")),
                record.get("collector", ""),
                record.get("collected_at", ""),
                first_seen,
                last_seen,
            ),
        )

    def _write_tags(self, conn: sqlite3.Connection, record: dict) -> None:
        conn.execute("DELETE FROM meme_tags WHERE meme_id = ?", (record["id"],))
        rows = [(record["id"], tag, i) for i, tag in enumerate(record.get("tags") or [])]
        if rows:
            conn.executemany("INSERT OR REPLACE INTO meme_tags(meme_id, tag, position) VALUES(?,?,?)", rows)

    def _write_fts(self, conn: sqlite3.Connection, record: dict) -> None:
        """Index one meme in a single statement.

        FTS5 has no UPSERT, and a delete followed by an insert leaves the row
        out of the index whenever the insert fails. One `INSERT OR REPLACE`
        keyed on the row's own rowid replaces the entry in place, so a failure
        changes nothing.
        """
        conn.execute(
            "INSERT OR REPLACE INTO meme_fts(rowid, id, title, caption, description, ocr, tags) "
            "VALUES(COALESCE((SELECT rowid FROM meme_fts WHERE id = ?), "
            "(SELECT COALESCE(MAX(rowid), 0) + 1 FROM meme_fts)), ?, ?, ?, ?, ?, ?)",
            (
                record["id"],
                record["id"],
                record.get("title", ""),
                record.get("caption", ""),
                record.get("description", ""),
                record.get("ocr", ""),
                " ".join(record.get("tags") or []),
            ),
        )

    def _record_sighting(self, conn: sqlite3.Connection, record: dict, source: str, stamp: str) -> None:
        if not source:
            return
        conn.execute(
            "INSERT OR REPLACE INTO sightings(meme_id, source, seen_at, smiles, comment_count) VALUES(?,?,?,?,?)",
            (record["id"], source, stamp, int(record.get("smiles") or 0), int(record.get("comment_count") or 0)),
        )

    def upsert_comments(self, comments: list[dict], *, labels_for=None) -> int:
        """Insert comment records. Returns how many were new."""
        if not comments:
            return 0
        conn = self._conn()
        new = 0
        for comment in comments:
            if not isinstance(comment, dict) or not comment.get("id"):
                continue
            labels = labels_for(comment) if labels_for else None
            seen = conn.execute("SELECT 1 FROM comments WHERE id = ?", (comment["id"],)).fetchone()
            if seen is None:
                new += 1
            conn.execute(
                """
                INSERT INTO comments(id, content_id, parent_id, text, nick, user_id, smiles, created,
                                     is_reply, labels_json, collector, collected_at)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
                  text=excluded.text,
                  smiles=excluded.smiles,
                  labels_json=excluded.labels_json,
                  parent_id=CASE WHEN excluded.parent_id != '' THEN excluded.parent_id ELSE comments.parent_id END,
                  is_reply=CASE WHEN excluded.is_reply = 1 OR excluded.parent_id != '' THEN 1 ELSE comments.is_reply END
                """,
                (
                    comment["id"],
                    comment.get("content_id", ""),
                    comment.get("parent_id", ""),
                    comment.get("text", ""),
                    comment.get("nick", ""),
                    comment.get("user_id", ""),
                    int(comment.get("smiles") or 0),
                    int(comment.get("created") or 0),
                    1 if comment.get("is_reply") else 0,
                    json.dumps(labels, separators=(",", ":")) if labels is not None else None,
                    comment.get("collector", ""),
                    comment.get("collected_at", ""),
                ),
            )
            conn.execute("DELETE FROM comment_fts WHERE id = ?", (comment["id"],))
            conn.execute(
                "INSERT INTO comment_fts(id, content_id, text) VALUES(?,?,?)",
                (comment["id"], comment.get("content_id", ""), comment.get("text", "")),
            )
        conn.commit()
        return new

    def mark_comment_check(self, content_id: str, status: str) -> None:
        """Record that a comment fetch for this meme ended with no rows.

        `status` is "empty" (the route served a page with no comments) or
        "missing" (the content is gone). A plain failure is not recorded: it
        may clear later.
        """
        if status not in {"empty", "missing"}:
            raise ValueError(f"unknown comment check {status!r}")
        conn = self._conn()
        conn.execute(
            "INSERT INTO comment_checks(content_id, status, checked_at) VALUES(?,?,?) "
            "ON CONFLICT(content_id) DO UPDATE SET status = excluded.status, checked_at = excluded.checked_at",
            (content_id, status, utc_now_iso()),
        )
        conn.commit()

    def comment_checked_ids(self) -> set[str]:
        """Ids whose comment fetch ended with no rows, so nothing is left to try."""
        rows = self._conn().execute("SELECT content_id FROM comment_checks").fetchall()
        return {row["content_id"] for row in rows}

    def iter_comment_checks(self) -> list[sqlite3.Row]:
        """Every meme whose comment fetch ended with no rows, by id."""
        return self._conn().execute(
            "SELECT content_id, status, checked_at FROM comment_checks ORDER BY content_id"
        ).fetchall()

    def mark_reply_check(self, comment_id: str, status: str) -> None:
        """Record the outcome of a reply-thread backfill check for one parent comment."""
        if status not in {"fetched", "empty", "missing"}:
            raise ValueError(f"unknown reply check {status!r}")
        conn = self._conn()
        conn.execute(
            "INSERT INTO reply_checks(comment_id, status, checked_at) VALUES(?,?,?) "
            "ON CONFLICT(comment_id) DO UPDATE SET status = excluded.status, checked_at = excluded.checked_at",
            (comment_id, status, utc_now_iso()),
        )
        conn.commit()

    def reply_checked_ids(self) -> set[str]:
        """Parent comment ids already checked by reply backfill."""
        rows = self._conn().execute("SELECT comment_id FROM reply_checks").fetchall()
        return {row["comment_id"] for row in rows}

    def iter_reply_checks(self) -> list[sqlite3.Row]:
        """Every parent comment recorded in `reply_checks`, by comment_id."""
        return self._conn().execute(
            "SELECT comment_id, status, checked_at FROM reply_checks ORDER BY comment_id"
        ).fetchall()

    def pending_reply_parents(
        self,
        *,
        content_ids: list[str] | None = None,
        limit: int = 0,
    ) -> list[sqlite3.Row]:
        """Distinct top-level comments (`is_reply = 0`) with no `reply_checks` row.

        When `content_ids` is supplied, stage ids in a temporary table so large
        id files never hit SQLite's bound-parameter limit while preserving the
        global `smiles DESC, id ASC` ordering and `LIMIT`.
        """
        conn = self._conn()
        if content_ids is not None:
            if not content_ids:
                return []
            conn.execute("CREATE TEMP TABLE IF NOT EXISTS _filter_content_ids (id TEXT PRIMARY KEY)")
            conn.execute("DELETE FROM _filter_content_ids")
            conn.executemany(
                "INSERT OR IGNORE INTO _filter_content_ids(id) VALUES(?)",
                ((cid,) for cid in content_ids),
            )
            query = (
                "SELECT DISTINCT c.id, c.content_id, c.smiles FROM comments c "
                "JOIN _filter_content_ids f ON f.id = c.content_id "
                "WHERE c.is_reply = 0 "
                "AND NOT EXISTS (SELECT 1 FROM reply_checks r WHERE r.comment_id = c.id) "
                "ORDER BY c.smiles DESC, c.id ASC"
            )
            params: list = []
            if int(limit) > 0:
                query += " LIMIT ?"
                params.append(int(limit))
            try:
                return conn.execute(query, params).fetchall()
            finally:
                conn.execute("DELETE FROM _filter_content_ids")
        query = (
            "SELECT DISTINCT id, content_id, smiles FROM comments c "
            "WHERE c.is_reply = 0 "
            "AND NOT EXISTS (SELECT 1 FROM reply_checks r WHERE r.comment_id = c.id) "
            "ORDER BY c.smiles DESC, c.id ASC"
        )
        params = []
        if int(limit) > 0:
            query += " LIMIT ?"
            params.append(int(limit))
        return conn.execute(query, params).fetchall()

    def record_source(self, path: str, route: str, items: int, next_cursor: str, etag: str = "") -> None:
        conn = self._conn()
        conn.execute(
            """
            INSERT INTO sources(path, route, items, next_cursor, fetched_at, etag)
            VALUES(?,?,?,?,?,?)
            ON CONFLICT(path) DO UPDATE SET
              route=excluded.route, items=excluded.items, next_cursor=excluded.next_cursor,
              fetched_at=excluded.fetched_at, etag=excluded.etag
            """,
            (path, route, items, next_cursor, utc_now_iso(), etag),
        )
        conn.commit()

    def fetched_paths(self) -> set[str]:
        """Every page already read, so a restarted crawl can skip it."""
        rows = self._conn().execute("SELECT path FROM sources").fetchall()
        return {row["path"] for row in rows}

    def cursor_for(self, path: str) -> str:
        row = self._conn().execute("SELECT next_cursor FROM sources WHERE path = ?", (path,)).fetchone()
        return (row["next_cursor"] or "") if row else ""

    # -- reads ------------------------------------------------------------

    def count(self, table: str) -> int:
        if table not in {"memes", "comments", "meme_tags", "sightings", "sources", "tag_index"}:
            raise ValueError(f"unknown table {table!r}")
        row = self._conn().execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
        return int(row["n"])

    def meta(self) -> dict:
        rows = self._conn().execute("SELECT key, value FROM meta").fetchall()
        return {row["key"]: row["value"] for row in rows}

    def meme(self, meme_id: str) -> dict | None:
        row = self._conn().execute("SELECT * FROM memes WHERE id = ?", (meme_id,)).fetchone()
        if row is None:
            return None
        record = _row_to_record(row)
        record["tags"] = _tags_for(self._conn(), meme_id)
        record["comments"] = self.comment_count_for(meme_id)
        return record

    def comment_count_for(self, meme_id: str) -> int:
        row = self._conn().execute("SELECT COUNT(*) AS n FROM comments WHERE content_id = ?", (meme_id,)).fetchone()
        return int(row["n"])

    def comments_for(self, meme_id: str) -> list[dict]:
        rows = self._conn().execute(
            "SELECT * FROM comments WHERE content_id = ? ORDER BY created ASC, id ASC", (meme_id,)
        ).fetchall()
        return [_row_to_comment(row) for row in rows]

    def tags(self, limit: int = 100, min_memes: int = 2) -> list[dict]:
        rows = self._conn().execute(
            """
            SELECT tag, COUNT(*) AS memes, SUM(m.smiles) AS smiles
            FROM meme_tags t JOIN memes m ON m.id = t.meme_id
            GROUP BY tag HAVING COUNT(*) >= ?
            ORDER BY memes DESC, smiles DESC, tag ASC
            LIMIT ?
            """,
            (max(1, int(min_memes)), max(1, int(limit))),
        ).fetchall()
        return [{"tag": r["tag"], "memes": int(r["memes"]), "smiles": int(r["smiles"] or 0)} for r in rows]

    def record_tag_index(self, entries: list[dict]) -> int:
        """Store /memepedia's tag list: a name and how many posts use it.

        This is the site's own vocabulary. It is kept apart from `meme_tags`
        because a tag here has no collected meme yet, and mixing the two would
        make "distinct memes" counts wrong.
        """
        if not entries:
            return 0
        conn = self._conn()
        stamp = utc_now_iso()
        rows = []
        for entry in entries:
            name = entry.get("name") if isinstance(entry, dict) else None
            if not isinstance(name, str) or not name:
                continue
            rows.append((name.strip().lower(), int(entry.get("uses") or 0), stamp))
        if rows:
            conn.executemany(
                "INSERT INTO tag_index(tag, uses, fetched_at) VALUES(?,?,?) "
                "ON CONFLICT(tag) DO UPDATE SET uses = excluded.uses, fetched_at = excluded.fetched_at",
                rows,
            )
            conn.commit()
        return len(rows)

    def tag_index(self, limit: int = 100) -> list[dict]:
        rows = self._conn().execute(
            "SELECT tag, uses FROM tag_index ORDER BY uses DESC, tag ASC LIMIT ?", (max(1, int(limit)),)
        ).fetchall()
        return [{"tag": r["tag"], "uses": int(r["uses"] or 0)} for r in rows]

    def creators(self, limit: int = 50) -> list[dict]:
        rows = self._conn().execute(
            """
            SELECT creator_nick AS nick, COUNT(*) AS memes, SUM(smiles) AS smiles
            FROM memes WHERE creator_nick <> ''
            GROUP BY creator_nick ORDER BY memes DESC, smiles DESC LIMIT ?
            """,
            (max(1, int(limit)),),
        ).fetchall()
        return [{"nick": r["nick"], "memes": int(r["memes"]), "smiles": int(r["smiles"] or 0)} for r in rows]

    def iter_records(self, *, kind: str = "memes", since: int = 0) -> Iterator[dict]:
        """Stream records for export without loading the whole corpus."""
        conn = self._conn()
        if kind == "memes":
            cursor = conn.execute("SELECT * FROM memes WHERE created >= ? ORDER BY created ASC", (since,))
            for row in cursor:
                yield _row_to_record(row)
        elif kind == "comments":
            cursor = conn.execute("SELECT * FROM comments ORDER BY content_id ASC, created ASC")
            for row in cursor:
                yield _row_to_comment(row)
        else:
            raise ValueError(f"unknown export kind {kind!r}")

    # -- maintenance ------------------------------------------------------

    def rebuild_fts(self) -> None:
        conn = self._conn()
        conn.execute("DELETE FROM meme_fts")
        for row in conn.execute("SELECT * FROM memes"):
            self._write_fts(conn, _row_to_record(row))
        conn.commit()

    def vacuum(self) -> None:
        self._conn().execute("VACUUM")


def _row_to_record(row: sqlite3.Row) -> dict:
    record = {
        "schema": MEME_SCHEMA,
        "id": row["id"],
        "url": row["url"] or "",
        "page_url": row["page_url"] or "",
        "media_url": row["media_url"] or "",
        "media_fingerprint": row["media_fingerprint"] or "",
        "media_type": row["media_type"] or "",
        "title": row["title"] or "",
        "caption": row["caption"] or "",
        "caption_bottom": row["caption_bottom"] or "",
        "description": row["description"] or "",
        "ocr": row["ocr"] or "",
        "smiles": int(row["smiles"] or 0),
        "comment_count": int(row["comment_count"] or 0),
        "created": int(row["created"] or 0),
        "published": int(row["published"] or 0),
        "creator": {"id": row["creator_id"] or "", "nick": row["creator_nick"] or "", "profile_url": ""},
        "size": {"w": int(row["width"] or 0), "h": int(row["height"] or 0)},
        "is_featured": bool(row["is_featured"]),
        "republished": int(row["republished"] or 0),
        "risk": int(row["risk"] or 0),
        "thumb": row["thumb"] or "",
        "poster": (row["poster"] if "poster" in row.keys() else "") or "",
        "tags": [],
        "collector": row["collector"] or "",
        "collected_at": row["collected_at"] or "",
        "first_seen": row["first_seen"] or "",
        "last_seen": row["last_seen"] or "",
    }
    try:
        record["origin"] = json.loads(row["origin_json"] or "{}")
    except ValueError:
        record["origin"] = {}
    return record


def _row_to_comment(row: sqlite3.Row) -> dict:
    labels = None
    if row["labels_json"]:
        try:
            labels = json.loads(row["labels_json"])
        except ValueError:
            labels = None
    return {
        "schema": COMMENT_SCHEMA,
        "id": row["id"],
        "content_id": row["content_id"],
        "parent_id": row["parent_id"] or "",
        "text": row["text"] or "",
        "nick": row["nick"] or "",
        "user_id": row["user_id"] or "",
        "smiles": int(row["smiles"] or 0),
        "created": int(row["created"] or 0),
        "is_reply": bool(row["is_reply"]),
        "reactions": labels or [],
        "collector": row["collector"] or "",
        "collected_at": row["collected_at"] or "",
    }


def _tags_for(conn: sqlite3.Connection, meme_id: str) -> list[str]:
    rows = conn.execute(
        "SELECT tag FROM meme_tags WHERE meme_id = ? ORDER BY position ASC", (meme_id,)
    ).fetchall()
    return [row["tag"] for row in rows]


def attach_tags(store: Store, records: list[dict]) -> list[dict]:
    """Fill `tags` on records returned by `iter_records` (one query per batch)."""
    if not records:
        return records
    ids = [r["id"] for r in records]
    conn = store._conn()
    placeholders = ",".join("?" for _ in ids)
    rows = conn.execute(
        f"SELECT meme_id, tag FROM meme_tags WHERE meme_id IN ({placeholders}) ORDER BY meme_id, position", ids
    ).fetchall()
    by_id: dict[str, list[str]] = {}
    for row in rows:
        by_id.setdefault(row["meme_id"], []).append(row["tag"])
    for record in records:
        record["tags"] = by_id.get(record["id"], [])
    return records

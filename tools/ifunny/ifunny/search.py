"""Query the local corpus. This is the surface other agents call.

Five kinds of question, all answered from SQLite with no network:

* `search`   - full-text over title, caption, OCR and tags, with filters.
* `tag`      - the tag vocabulary ranked by how many distinct memes carry it.
* `creator`  - who posts, and what they post.
* `similar`  - same template family (shared media hash) or shared tags.
* `comments` - a meme's stored comments, with their reaction labels.

Every result carries the query that produced it and the row count, so a caller
can tell "no match" from "no data" without guessing.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field

from .store import Store, _row_to_record

_SEARCH_COLUMNS = """
  m.id, m.url, m.page_url, m.media_url, m.media_fingerprint, m.media_type, m.title,
  m.caption, m.caption_bottom, m.description, m.ocr, m.smiles, m.comment_count, m.created, m.published,
  m.creator_id, m.creator_nick, m.width, m.height, m.is_featured, m.republished, m.risk,
  m.thumb, m.origin_json, m.collector, m.collected_at, m.first_seen, m.last_seen
"""


@dataclass
class Filters:
    """Everything a caller can narrow a query by. None means "do not filter"."""

    tags: list[str] = field(default_factory=list)
    creator: str = ""
    media_type: str = ""
    min_smiles: int = 0
    min_comments: int = 0
    created_after: int = 0
    created_before: int = 0
    featured_only: bool = False
    limit: int = 50
    offset: int = 0

    def where(self) -> tuple[str, list]:
        clauses: list[str] = []
        args: list = []
        if self.creator:
            clauses.append("m.creator_nick = ?")
            args.append(self.creator)
        if self.media_type:
            clauses.append("m.media_type = ?")
            args.append(self.media_type)
        if self.min_smiles:
            clauses.append("m.smiles >= ?")
            args.append(int(self.min_smiles))
        if self.min_comments:
            clauses.append("m.comment_count >= ?")
            args.append(int(self.min_comments))
        if self.created_after:
            clauses.append("m.created >= ?")
            args.append(int(self.created_after))
        if self.created_before:
            clauses.append("m.created <= ?")
            args.append(int(self.created_before))
        if self.featured_only:
            clauses.append("m.is_featured = 1")
        for tag in self.tags:
            clauses.append(
                "EXISTS (SELECT 1 FROM meme_tags t WHERE t.meme_id = m.id AND t.tag = ?)"
            )
            args.append(tag.strip().lower())
        return (" AND ".join(clauses) if clauses else "1=1"), args

    def as_dict(self) -> dict:
        return {
            "tags": list(self.tags),
            "creator": self.creator,
            "media_type": self.media_type,
            "min_smiles": self.min_smiles,
            "min_comments": self.min_comments,
            "created_after": self.created_after,
            "created_before": self.created_before,
            "featured_only": self.featured_only,
            "limit": self.limit,
            "offset": self.offset,
        }


def search(store: Store, text: str, filters: Filters | None = None) -> dict:
    """Full-text search. An empty query lists by smiles, newest tie-break."""
    filters = filters or Filters()
    where, args = filters.where()
    conn = store._conn()
    limit = max(1, min(int(filters.limit), 1000))
    offset = max(0, int(filters.offset))

    if text.strip():
        match = build_match(text)
        sql = (
            f"SELECT {_SEARCH_COLUMNS}, bm25(meme_fts) AS rank "
            "FROM meme_fts JOIN memes m ON m.id = meme_fts.id "
            f"WHERE meme_fts MATCH ? AND {where} "
            "ORDER BY rank ASC, m.smiles DESC, m.id ASC LIMIT ? OFFSET ?"
        )
        rows = conn.execute(sql, [match, *args, limit, offset]).fetchall()
        total = conn.execute(
            f"SELECT COUNT(*) AS n FROM meme_fts JOIN memes m ON m.id = meme_fts.id WHERE meme_fts MATCH ? AND {where}",
            [match, *args],
        ).fetchone()["n"]
    else:
        sql = (
            f"SELECT {_SEARCH_COLUMNS}, 0.0 AS rank FROM memes m WHERE {where} "
            "ORDER BY m.smiles DESC, m.created DESC, m.id ASC LIMIT ? OFFSET ?"
        )
        rows = conn.execute(sql, [*args, limit, offset]).fetchall()
        total = conn.execute(f"SELECT COUNT(*) AS n FROM memes m WHERE {where}", args).fetchone()["n"]

    records = [_row_with_tags(conn, row) for row in rows]
    return {
        "query": {"text": text, "filters": filters.as_dict()},
        "total": int(total),
        "returned": len(records),
        "results": records,
    }


def build_match(text: str) -> str:
    """Turn a user phrase into an FTS5 query of AND-ed prefixes.

    Quoting each token protects against FTS5 operators in user input (a bare
    `-` or `*` would otherwise be a syntax error) while still allowing a prefix
    match so "woja" finds "wojak".
    """
    tokens = [t for t in re.split(r"[^\w#'’-]+", text.lower()) if t]
    if not tokens:
        return '""'
    return " AND ".join('"' + t.replace('"', "") + '"*' for t in tokens)


def _row_with_tags(conn: sqlite3.Connection, row) -> dict:
    record = _row_to_record(row)
    tags = conn.execute(
        "SELECT tag FROM meme_tags WHERE meme_id = ? ORDER BY position ASC", (record["id"],)
    ).fetchall()
    record["tags"] = [t["tag"] for t in tags]
    if "rank" in row.keys():
        record["rank"] = round(float(row["rank"]), 6)
    return record


def tag_report(store: Store, limit: int = 100, min_memes: int = 2, index: bool = False) -> dict:
    """Two vocabularies, kept apart on purpose.

    `tags` are tags that real collected memes carry, counted in distinct memes.
    `index` is /memepedia's own list with the site's usage count, which includes
    tags no collected meme uses yet. A caller that wants to plan a crawl reads the
    index; a caller that wants a training target reads the tags.
    """
    payload = {"query": {"kind": "tag", "limit": limit, "min_memes": min_memes, "index": index}}
    if index:
        entries = store.tag_index(limit=limit)
        payload.update({"total": len(entries), "index": entries})
        return payload
    tags = store.tags(limit=limit, min_memes=min_memes)
    payload.update({"total": len(tags), "tags": tags})
    return payload


def creator_report(store: Store, nick: str, limit: int = 100) -> dict:
    filters = Filters(creator=nick, limit=limit)
    page = search(store, "", filters)
    stats = store._conn().execute(
        "SELECT COUNT(*) AS memes, SUM(smiles) AS smiles, SUM(comment_count) AS comments FROM memes WHERE creator_nick = ?",
        (nick,),
    ).fetchone()
    return {
        "query": {"kind": "creator", "nick": nick, "limit": limit},
        "creator": {
            "nick": nick,
            "memes": int(stats["memes"] or 0),
            "smiles": int(stats["smiles"] or 0),
            "comments": int(stats["comments"] or 0),
        },
        "total": page["total"],
        "results": page["results"],
    }


def similar(store: Store, meme_id: str, limit: int = 25) -> dict:
    """Same picture, then same creator, then shared tags.

    The first tier is certain: iFunny's CDN path carries the content hash, so a
    shared hash is the same file. The tag tier is a similarity, so it is
    reported with its Jaccard score rather than as an equivalence.
    """
    conn = store._conn()
    seed_row = conn.execute("SELECT * FROM memes WHERE id = ?", (meme_id,)).fetchone()
    if seed_row is None:
        return {"query": {"kind": "similar", "meme_id": meme_id}, "found": False, "groups": []}
    seed = _row_with_tags(conn, seed_row)

    groups: list[dict] = []
    if seed["media_fingerprint"]:
        rows = conn.execute(
            f"SELECT {_SEARCH_COLUMNS} FROM memes m WHERE m.media_fingerprint = ? AND m.id <> ? "
            "ORDER BY m.smiles DESC LIMIT ?",
            (seed["media_fingerprint"], meme_id, max(1, int(limit))),
        ).fetchall()
        groups.append(
            {
                "kind": "same_media",
                "certainty": "exact",
                "note": "same CDN content hash: the same picture or video",
                "results": [_row_with_tags(conn, row) for row in rows],
            }
        )

    seed_tags = set(seed["tags"])
    if seed_tags:
        rows = conn.execute(
            """
            SELECT m.*, COUNT(*) AS shared FROM meme_tags t JOIN memes m ON m.id = t.meme_id
            WHERE t.tag IN ({ph}) AND m.id <> ?
            GROUP BY m.id ORDER BY shared DESC, m.smiles DESC LIMIT ?
            """.format(ph = ",".join("?" for _ in seed_tags)),
            [*seed_tags, meme_id, max(1, int(limit))],
        ).fetchall()
        scored = []
        for row in rows:
            record = _row_with_tags(conn, row)
            other = set(record["tags"])
            union = seed_tags | other
            record["jaccard"] = round(len(seed_tags & other) / len(union), 4) if union else 0.0
            record["shared_tags"] = sorted(seed_tags & other)
            scored.append(record)
        groups.append(
            {
                "kind": "shared_tags",
                "certainty": "similarity",
                "note": "Jaccard over tag sets; a high score is a candidate family, not proof",
                "results": scored,
            }
        )

    if seed["creator"]["nick"]:
        rows = conn.execute(
            f"SELECT {_SEARCH_COLUMNS} FROM memes m WHERE m.creator_nick = ? AND m.id <> ? "
            "ORDER BY m.smiles DESC LIMIT ?",
            (seed["creator"]["nick"], meme_id, max(1, int(limit))),
        ).fetchall()
        groups.append(
            {
                "kind": "same_creator",
                "certainty": "context",
                "note": "same poster: style and in-joke candidates",
                "results": [_row_with_tags(conn, row) for row in rows],
            }
        )

    return {"query": {"kind": "similar", "meme_id": meme_id}, "found": True, "seed": seed, "groups": groups}


def comments(store: Store, meme_id: str) -> dict:
    stored = store.comments_for(meme_id)
    meme = store.meme(meme_id)
    return {
        "query": {"kind": "comments", "meme_id": meme_id},
        "found": meme is not None,
        "meme_comment_counter": int(meme["comment_count"]) if meme else 0,
        "stored": len(stored),
        "results": stored,
    }


def overview(store: Store) -> dict:
    """What the corpus holds right now. Cheap, for an agent's first call."""
    conn = store._conn()
    row = conn.execute(
        "SELECT COUNT(*) AS memes, SUM(smiles) AS smiles, MIN(created) AS oldest, MAX(created) AS newest FROM memes"
    ).fetchone()
    types = conn.execute("SELECT media_type, COUNT(*) AS n FROM memes GROUP BY media_type ORDER BY n DESC").fetchall()
    with_comments = conn.execute("SELECT COUNT(*) AS n FROM comments").fetchone()["n"]
    labelled = conn.execute(
        "SELECT COUNT(*) AS n FROM comments WHERE labels_json IS NOT NULL AND labels_json <> '[]'"
    ).fetchone()["n"]
    return {
        "memes": int(row["memes"] or 0),
        "smiles": int(row["smiles"] or 0),
        "oldest": int(row["oldest"] or 0),
        "newest": int(row["newest"] or 0),
        "media_types": {r["media_type"] or "unknown": int(r["n"]) for r in types},
        "unique_tags": int(conn.execute("SELECT COUNT(DISTINCT tag) AS n FROM meme_tags").fetchone()["n"]),
        "creators": int(
            conn.execute("SELECT COUNT(DISTINCT creator_nick) AS n FROM memes WHERE creator_nick <> ''").fetchone()["n"]
        ),
        "tag_index": int(conn.execute("SELECT COUNT(*) AS n FROM tag_index").fetchone()["n"]),
        "comments": int(with_comments),
        "comments_with_reactions": int(labelled),
        "meta": store.meta(),
    }

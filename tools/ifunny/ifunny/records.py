"""Turn raw page state into stable, versioned records.

Two record kinds, both JSON objects with a `schema` field so a downstream
consumer can tell a v1 record from a future one:

* `ifunny.meme/1`    - one meme, its text, its tags, its counts, its creator.
* `ifunny.comment/1` - one comment, its parent, its reaction labels.

Nothing here touches the network. Everything is a pure function of the input, so
the tests can pin the exact output shape.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone

MEME_SCHEMA = "ifunny.meme/1"
COMMENT_SCHEMA = "ifunny.comment/1"
COLLECTOR = "memeget-ifunny-collector/1.0"

# A tag is a recall word. These are the shapes that never help a search:
# pure numbers, one or two characters, and pure punctuation.
_MIN_TAG_LEN = 2


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_tag(raw) -> str:
    """Lower-case, trim, collapse inner whitespace, and strip a leading '#'."""
    if not isinstance(raw, str):
        return ""
    tag = raw.strip().lstrip("#").strip().lower()
    tag = re.sub(r"\s+", " ", tag)
    return tag


def usable_tags(raw_tags) -> list[str]:
    """Normalized tags, de-duplicated, order preserved, junk shapes dropped."""
    if not isinstance(raw_tags, list):
        return []
    seen: set[str] = set()
    out: list[str] = []
    for raw in raw_tags:
        tag = normalize_tag(raw)
        if len(tag) < _MIN_TAG_LEN:
            continue
        if tag.isdigit():
            continue
        if not any(ch.isalnum() for ch in tag):
            continue
        if tag in seen:
            continue
        seen.add(tag)
        out.append(tag)
    return out


def media_fingerprint(media_url: str) -> str:
    """The image/video hash iFunny puts in the CDN path, else a URL hash.

    iFunny serves media as `.../images/<hex>_1.jpg` where `<hex>` is the content
    hash. Two posts of the same picture share it, which makes this the cheapest
    exact-duplicate key and the anchor for a template family.
    """
    if not isinstance(media_url, str) or not media_url:
        return ""
    m = re.search(r"/(?:images|videos)/([0-9a-f]{16,128})_\d+\.", media_url)
    if m:
        return m.group(1)
    return hashlib.sha256(media_url.encode("utf-8")).hexdigest()[:32]


def _text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def _int(value) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return 0


def _creator(raw) -> dict:
    if not isinstance(raw, dict):
        return {"id": "", "nick": "", "profile_url": ""}
    return {
        "id": _text(raw.get("id")),
        "nick": _text(raw.get("nick")),
        "profile_url": _text(raw.get("profileUrl")),
    }


def _size(raw) -> dict:
    if not isinstance(raw, dict):
        return {"w": 0, "h": 0}
    return {"w": _int(raw.get("w")), "h": _int(raw.get("h"))}


def meme_record(item: dict, *, origin: dict | None = None, collected_at: str | None = None) -> dict | None:
    """Build a meme record from one feed item, or None when it has no id."""
    if not isinstance(item, dict):
        return None
    meme_id = _text(item.get("id"))
    if not meme_id:
        return None
    media_url = _text(item.get("url"))
    thumb = item.get("thumb") if isinstance(item.get("thumb"), dict) else {}
    # The site may add a media type. Keep the raw word instead of flattening it,
    # so a new type is visible in the corpus rather than silently "unknown".
    media_type = _text(item.get("type")).lower() or "unknown"
    record = {
        "schema": MEME_SCHEMA,
        "id": meme_id,
        "url": _text(item.get("canonical")) or _text(item.get("link")),
        "page_url": _text(item.get("link")),
        "media_url": media_url,
        "media_fingerprint": media_fingerprint(media_url),
        "media_type": media_type,
        "title": _text(item.get("title")) or _text(item.get("fixedTitle")),
        "caption": _text(item.get("captionText")),
        "caption_bottom": _text(item.get("captionBottomText")),
        # `description` is the field the site uses for a poster's own comment
        # below the image. Measured: it is the only free text a person writes;
        # `captionText` was empty on every item in a 27-item live sample.
        "description": _text(item.get("description")),
        "ocr": _text(item.get("ocr")),
        "tags": usable_tags(item.get("tags")),
        "smiles": _int(item.get("smiles")),
        "comment_count": _int(item.get("comments")),
        "created": _int(item.get("created")),
        "published": _int(item.get("published")),
        "creator": _creator(item.get("creator")),
        "size": _size(item.get("size")),
        "is_featured": bool(item.get("isFeatured")),
        "republished": _int(item.get("republished")),
        "risk": _int(item.get("risk")),
        "thumb": _text(thumb.get("m")),
        # The largest still the site offers for a video, 640 px wide. The `m`
        # thumb is only 160 px, too small to train on.
        "poster": _text(thumb.get("xl")) or _text(thumb.get("og")) or _text(thumb.get("l")),
        "origin": dict(origin or {}),
        "collector": COLLECTOR,
        "collected_at": collected_at or utc_now_iso(),
    }
    return record


def _num(item: dict, key: str):
    """A counter from the app's `num` object, or from a flat export entry."""
    num = item.get("num")
    if isinstance(num, dict):
        return num.get(key)
    return None


def comment_record(item: dict, *, content_id: str, parent_id: str = "", collected_at: str | None = None) -> dict | None:
    """Build a comment record from the app's API response or an export entry."""
    if not isinstance(item, dict):
        return None
    comment_id = _text(item.get("id"))
    if not comment_id:
        return None
    text = _text(item.get("text")) or _text(item.get("body"))
    resolved_parent = _text(item.get("parent_id")) or _text(item.get("parent_comm_id")) or parent_id
    return {
        "schema": COMMENT_SCHEMA,
        "id": comment_id,
        "content_id": _text(item.get("content_id")) or content_id,
        "parent_id": resolved_parent,
        "text": text,
        "nick": _text(item.get("nick")) or _text((item.get("user") or {}).get("nick") if isinstance(item.get("user"), dict) else ""),
        "user_id": _text(item.get("user_id")) or _text((item.get("user") or {}).get("id") if isinstance(item.get("user"), dict) else ""),
        "smiles": _int(item.get("smiles")) or _int(_num(item, "smiles")),
        "created": _int(item.get("date")) or _int(item.get("created")),
        "is_reply": bool(resolved_parent or item.get("is_reply")),
        "reply_count": _int(_num(item, "replies")),
        "collector": COLLECTOR,
        "collected_at": collected_at or utc_now_iso(),
    }


def merge_meme(older: dict, newer: dict) -> dict:
    """Keep the best of two sightings of the same meme.

    Counts move, so the newer reading wins. Text and tags are additive: a later
    sighting may carry tags the first page did not render.
    """
    out = dict(older)
    for key, value in newer.items():
        if value in (None, "", [], {}, 0) and out.get(key) not in (None, "", [], {}):
            continue
        out[key] = value
    merged_tags = usable_tags(list(older.get("tags") or []) + list(newer.get("tags") or []))
    out["tags"] = merged_tags
    out["smiles"] = max(_int(older.get("smiles")), _int(newer.get("smiles")))
    out["comment_count"] = max(_int(older.get("comment_count")), _int(newer.get("comment_count")))
    return out

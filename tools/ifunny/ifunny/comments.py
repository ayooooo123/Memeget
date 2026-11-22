"""Comments, from an authorized source only.

The anonymous website does not give them out. Measured on 2026-11-22: a post page
whose own counter says 3 comments (or 540 on a top video) renders
`comments.items: []` and `/v1/content/<id>` answers 404 without a token, while
`api.ifunny.mobi` answers 401 `invalid_client` to every request without an
`Authorization` header. So comments arrive by one of two routes, both explicit:

1. `--api-token` (or `IFUNNY_API_TOKEN`): an access token issued to this
   collector, sent as `Authorization: Bearer …` against the API host and one
   endpoint, `/v1/content/<id>/comments`. No token, no request.
2. `import`: a saved export - JSON or JSONL of comment objects - produced by the
   operator from an authorized session.

Both paths run every comment through the same reaction scorer and land in the
same table, so a downstream consumer cannot tell where a comment came from
except by its `collector` field.

The response shape is not proven from here (an anonymous caller always gets 401).
`squeeze_comments` therefore accepts the four plausible envelope shapes and
reports loudly when a body has none of them, instead of writing zero rows.
"""

from __future__ import annotations

import json
import os
import random
import urllib.error
import urllib.request
from collections.abc import Iterator

from . import reactions
from .client import TransportError
from .records import _int, comment_record
from .store import Store

DEFAULT_API_BASE = "https://api.ifunny.mobi"


class CommentsUnavailable(TransportError):
    """No authorized source was configured, or the source refused the token."""


def _labels_for(comment: dict) -> list[dict]:
    return reactions.score_text(comment.get("text", ""))


def squeeze_comments(body, *, content_id: str, parent_id: str = "") -> list[dict]:
    """Pull comment objects out of whichever envelope the API returned.

    Known shapes in the wild for iFunny clients: a bare list, `{data: [...]}`,
    `{comments: [...]}`, and `{data: {comments: [...]}}`. Anything else is an
    error, not an empty result.
    """
    candidates = []
    if isinstance(body, list):
        candidates = body
    elif isinstance(body, dict):
        for key in ("data", "comments", "items", "results"):
            value = body.get(key)
            if isinstance(value, list):
                candidates = value
                break
            if isinstance(value, dict):
                for inner in ("comments", "items", "results"):
                    if isinstance(value.get(inner), list):
                        candidates = value[inner]
                        break
                if candidates:
                    break
    if not candidates and isinstance(body, dict):
        raise CommentsUnavailable(
            f"comment body for {content_id} has no known envelope: keys {sorted(body)[:8]}"
        )
    out = []
    for entry in candidates:
        if not isinstance(entry, dict):
            continue
        record = comment_record(entry, content_id=content_id, parent_id=parent_id)
        if record is None:
            continue
        out.append(record)
    return out


def fetch_comments(
    meme_ids: list[str],
    *,
    token: str | None = None,
    api_base: str = DEFAULT_API_BASE,
    limit: int = 50,
    timeout: float = 25.0,
    top: int = 20,
    sample: int = 20,
    seed: int = 0,
    log=lambda _m: None,
) -> Iterator[tuple[str, list[dict], str]]:
    """Yield `(meme_id, comments, error)` for each id. Never raises per id.

    One request per meme. No pagination guessing: the first page is what the
    default call returns, and `limit` is passed as a query parameter.
    """
    token = token or os.environ.get("IFUNNY_API_TOKEN") or ""
    if not token:
        raise CommentsUnavailable(
            "no authorized comment source: pass --api-token or set IFUNNY_API_TOKEN, "
            "or use `ifunny import` with a saved export"
        )
    for meme_id in meme_ids:
        url = f"{api_base.rstrip('/')}/v1/content/{meme_id}/comments?limit={int(limit)}"
        request = urllib.request.Request(
            url,
            headers={
                "authorization": f"Bearer {token}",
                "accept": "application/json",
                "user-agent": "memeget-ifunny-collector/1.0",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="replace")[:200]
            yield meme_id, [], f"HTTP {err.code}: {detail}"
            continue
        except (urllib.error.URLError, OSError, ValueError) as err:
            yield meme_id, [], f"{type(err).__name__}: {err}"
            continue
        try:
            found = squeeze_comments(body, content_id=meme_id)
            yield meme_id, select_comments(found, top=top, sample=sample, seed=seed), ""
        except CommentsUnavailable as err:
            yield meme_id, [], str(err)


def store_comments(store: Store, meme_id: str, comments: list[dict]) -> int:
    """Persist comments for one meme and return how many were new."""
    return store.upsert_comments(comments, labels_for=_labels_for)


def select_comments(
    comments: list[dict],
    *,
    top: int = 20,
    sample: int = 20,
    seed: int = 0,
) -> list[dict]:
    """Keep the most-smiled comments plus a repeatable random sample of the rest.

    A meme can carry hundreds of comments, and a training set does not need all
    of them. The rule is fixed so a rebuild of the same export gives the same
    slice: the `top` comments by smile count, then `sample` of the remainder
    drawn from a seeded generator. A comment never appears twice.
    """

    if top <= 0 and sample <= 0:
        return list(comments)
    ranked = sorted(
        enumerate(comments),
        key=lambda pair: (-_int(pair[1].get("smiles")), pair[0]),
    )
    chosen = [item for _, item in ranked[: max(0, top)]]
    rest = [item for _, item in ranked[max(0, top) :]]
    if sample > 0 and rest:
        chosen.extend(random.Random(seed).sample(rest, min(sample, len(rest))))
    return chosen


def import_export(store: Store, path: str) -> dict:
    """Load comments from a saved JSON or JSONL export.

    Accepts a JSON array, a JSON object with a known envelope, or JSONL of
    comment objects. Groups by `content_id`, which the export must carry; an
    entry without one is counted as an error instead of being silently attached
    to the wrong meme.
    """
    if not os.path.isfile(path):
        raise CommentsUnavailable(f"export not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        head = fh.read(4096)
    records: list[dict] = []
    errors: list[str] = []
    if head.lstrip().startswith("["):
        with open(path, "r", encoding="utf-8") as fh:
            body = json.load(fh)
        for entry in body:
            record = comment_record(entry, content_id=str(entry.get("content_id", "")))
            if record is None or not record["content_id"]:
                errors.append(f"entry without id/content_id: {str(entry)[:80]}")
                continue
            records.append(record)
    elif head.lstrip().startswith("{"):
        with open(path, "r", encoding="utf-8") as fh:
            first = fh.read(1)
            fh.seek(0)
            try:
                body = json.load(fh)
            except json.JSONDecodeError:
                body = None
        if body is not None and "content_id" in body:
            # A single comment object, not an envelope.
            record = comment_record(body, content_id=str(body["content_id"]))
            if record is not None:
                records.append(record)
        elif body is not None:
            try:
                records.extend(squeeze_comments(body, content_id=str(body.get("content_id", ""))))
            except CommentsUnavailable:
                if first and body:
                    errors.append("object has no recognized comment envelope")
        else:
            # A JSONL file starting with '{'.
            with open(path, "r", encoding="utf-8") as fh:
                for line_no, line in enumerate(fh, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except ValueError as err:
                        errors.append(f"line {line_no}: {err}")
                        continue
                    record = comment_record(entry, content_id=str(entry.get("content_id", "")))
                    if record is None or not record["content_id"]:
                        errors.append(f"line {line_no}: no id/content_id")
                        continue
                    records.append(record)
    else:
        raise CommentsUnavailable(f"{path}: neither JSON nor JSONL")

    new = store.upsert_comments(records, labels_for=_labels_for)
    by_meme: dict[str, int] = {}
    for record in records:
        by_meme[record["content_id"]] = by_meme.get(record["content_id"], 0) + 1
    return {
        "path": path,
        "records": len(records),
        "new": int(new),
        "memes": len(by_meme),
        "errors": errors[:20],
    }


def reaction_summary(store: Store, meme_id: str) -> dict:
    """Per-meme reaction distribution over the comments that are stored."""
    stored = store.comments_for(meme_id)
    return reactions.aggregate(stored)

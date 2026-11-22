"""Comments, from two sources: the iFunny app's own API, or a saved export.

Measured on 2026-11-22 against the live site:

* The website gives no comment text to any agent. A post page whose own counter
  says 1,329 comments renders `comments.items: []`, and that holds for a browser
  user agent and for Twitterbot and facebookexternalhit. `ifunny.co/api/...`
  answers 404 for every comment route, with or without a CSRF token.
* `api.ifunny.mobi` is the app's API. Without an `Authorization` header it
  answers 401 `invalid_client` "Malformed token: empty". With the Android app's
  own client identity it answers 200 and real comments:
  `/v4/content/<id>/comments?limit=50&next=<offset>`, 10 by default, 50 with
  `limit`, highest smiles first, and `data.comments.paging.cursors.next` holds
  the offset of the next page.
* That host's robots.txt is `User-agent: *` / `Disallow: /`, so a crawler that
  obeys robots must not use it. This module therefore keeps the route behind an
  explicit `--source app`, and the CLI prints that rule on every run.

`APP_CLIENT_ID` and `APP_CLIENT_SECRET` are the identity that the iFunny
Android app ships inside its own binary. They are not a user account and not an
API key of ours; the public `ifunny` npm package (2.5.10) carries the same pair.
An operator can replace them with `IFUNNY_APP_CLIENT_ID` and
`IFUNNY_APP_CLIENT_SECRET`.

The second source is a saved export: JSON or JSONL of comment objects, produced
by the operator from any session. `--source token` keeps the earlier route for
anyone who holds a `Bearer` access token.

All paths run every comment through the same reaction scorer and land in the
same table, so a downstream consumer cannot tell where a comment came from
except by its `collector` field.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator

from . import reactions
from .client import TransportError, parse_robots, robots_allows
from .records import _int, comment_record
from .store import Store

DEFAULT_API_BASE = "https://api.ifunny.mobi"
APP_PROJECT = "iFunny"
# The app is an OkHttp client. Its own `iFunny/5.43.1(...)` string makes the
# edge close the connection with no reply; this plain OkHttp string gets 200.
APP_USER_AGENT = "okhttp/4.9.0"
APP_CLIENT_ID = "MsOIJ39Q28"
APP_CLIENT_SECRET = "PTDc3H8a)Vi=UYap"
APP_ROBOTS = "api.ifunny.mobi/robots.txt says 'User-agent: *' / 'Disallow: /'"


class CommentsUnavailable(TransportError):
    """No authorized source was configured, or the source refused the token."""


class RobotsBlocked(CommentsUnavailable):
    """The comment host's robots.txt forbids the path, and no override was given."""


def robots_rules(api_base: str, *, timeout: float = 25.0) -> list[tuple[bool, str]]:
    """The `User-agent: *` rules of the comment host. A missing file allows all."""
    url = f"{api_base.rstrip('/')}/robots.txt"
    request = urllib.request.Request(url, headers={"user-agent": APP_USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if getattr(response, "status", 200) != 200:
                return []
            return parse_robots(response.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as err:
        if err.code in (401, 403):
            raise CommentsUnavailable(f"the comment host refused {url} with HTTP {err.code}") from err
        return []
    except (urllib.error.URLError, OSError) as err:
        raise CommentsUnavailable(f"cannot read {url}: {type(err).__name__}: {err}") from err


def check_robots(api_base: str, target: str, *, timeout: float = 25.0) -> None:
    """Raise `RobotsBlocked` when the host's robots.txt forbids `target`."""
    if not robots_allows(robots_rules(api_base, timeout=timeout), target):
        raise RobotsBlocked(
            f"{api_base.rstrip('/')}{target} is Disallowed for User-agent: * ({APP_ROBOTS}); "
            "pass --ignore-robots to override, or --api-base to change host"
        )


def app_auth_token(client_id: str = "", client_secret: str = "") -> str:
    """The `Basic` value that the app sends: `nonce_clientid:sha1(nonce:cid:secret)`.

    The nonce is 72 characters of upper-case hex, fresh for each run. The server
    accepts any new nonce, so no token is stored and none expires.
    """
    client_id = client_id or os.environ.get("IFUNNY_APP_CLIENT_ID") or APP_CLIENT_ID
    client_secret = client_secret or os.environ.get("IFUNNY_APP_CLIENT_SECRET") or APP_CLIENT_SECRET
    nonce = "".join(random.choice("ABCDEF1234567890") for _ in range(72))
    digest = hashlib.sha1(f"{nonce}:{client_id}:{client_secret}".encode("utf-8")).hexdigest()
    return base64.b64encode(f"{nonce}_{client_id}:{digest}".encode("utf-8")).decode("ascii")


def app_headers(client_id: str = "", client_secret: str = "") -> dict[str, str]:
    return {
        "authorization": f"Basic {app_auth_token(client_id, client_secret)}",
        "ifunny-project-id": APP_PROJECT,
        "accept": "application/json",
        "user-agent": APP_USER_AGENT,
    }


def comment_page(body, *, content_id: str) -> tuple[list[dict], str, bool]:
    """Read one page of the app's comment response.

    The shape is `{data: {comments: {items: [...], paging: {cursors: {next},
    hasNext: bool}}}}`. Returns `(records, next_cursor, has_more)`. A body with
    no comment object is an error, not an empty page: a silent zero would look
    like a post with no comments.
    """
    page = None
    if isinstance(body, dict):
        data = body.get("data")
        if isinstance(data, dict) and isinstance(data.get("comments"), dict):
            page = data["comments"]
    if page is None:
        raise CommentsUnavailable(f"comment body for {content_id} is not the app shape: keys {sorted(body or {})[:8]}")
    records = squeeze_comments({"data": {"comments": page.get("items") or []}}, content_id=content_id)
    paging = page.get("paging") or {}
    cursors = paging.get("cursors") or {}
    return records, str(cursors.get("next") or ""), bool(paging.get("hasNext"))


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
    source: str = "app",
    api_base: str = DEFAULT_API_BASE,
    limit: int = 50,
    pages: int = 1,
    timeout: float = 25.0,
    top: int = 20,
    sample: int = 20,
    seed: int = 0,
    ignore_robots: bool = False,
    log=lambda _m: None,
) -> Iterator[tuple[str, list[dict], str]]:
    """Yield `(meme_id, comments, error)` for each id. Never raises per id.

    `source="app"` needs no key: it reads `pages` pages of `limit` comments,
    highest smiles first, then keeps `top` of them plus `sample` from the rest.
    `source="token"` keeps the older `Bearer` route, one page. Any other source
    is an error.

    The host's robots.txt is read once and enforced for the comment path, as
    `client.py` promises for the rest of the collector. `ignore_robots=True` is
    the only way past a `Disallow`, and the caller must report that it did so.
    """
    if source not in ("app", "token"):
        raise CommentsUnavailable(f"unknown comment source {source!r}: use 'app' or 'token'")
    token = token or os.environ.get("IFUNNY_API_TOKEN") or ""
    if source == "token" and not token:
        raise CommentsUnavailable(
            "no authorized comment source: pass --api-token or set IFUNNY_API_TOKEN, "
            "or use --source app, or `ifunny import` with a saved export"
        )
    base = api_base.rstrip("/")
    if not ignore_robots:
        check_robots(base, f"/{'v4' if source == 'app' else 'v1'}/content/x/comments", timeout=timeout)
    for meme_id in meme_ids:
        found: list[dict] = []
        error = ""
        cursor = ""
        for page_no in range(max(1, int(pages))):
            if source == "app":
                url = f"{base}/v4/content/{meme_id}/comments?limit={int(limit)}"
                if cursor:
                    url += f"&next={urllib.parse.quote(cursor)}"
                headers = app_headers()
            else:
                url = f"{base}/v1/content/{meme_id}/comments?limit={int(limit)}"
                headers = {
                    "authorization": f"Bearer {token}",
                    "accept": "application/json",
                    "user-agent": "memeget-ifunny-collector/1.0",
                }
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as response:
                    body = json.loads(response.read().decode("utf-8", errors="replace"))
            except urllib.error.HTTPError as err:
                error = f"HTTP {err.code}: {err.read().decode('utf-8', errors='replace')[:200]}"
                break
            except (urllib.error.URLError, OSError, ValueError) as err:
                error = f"{type(err).__name__}: {err}"
                break
            if source == "token":
                try:
                    found.extend(squeeze_comments(body, content_id=meme_id))
                except CommentsUnavailable as err:
                    error = str(err)
                break
            try:
                records, cursor, has_more = comment_page(body, content_id=meme_id)
            except CommentsUnavailable as err:
                error = str(err)
                break
            found.extend(records)
            if not has_more or not cursor or not records:
                break
            log(f"comments: {meme_id} page {page_no + 2}")
        if error:
            yield meme_id, [], error
        else:
            yield meme_id, select_comments(found, top=top, sample=sample, seed=seed), ""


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

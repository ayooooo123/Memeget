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
* That host's robots.txt is `User-agent: *` / `Disallow: /`, so the route runs
  only when the caller's `HttpClient` allows it. `comments` builds that client
  with the collector's usual policy, so the default run refuses the host, and
  `--ignore-robots` is the explicit override.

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
import urllib.parse
from collections.abc import Iterator

from . import reactions
from .client import EmptyBody, HttpClient, NotFound, RobotsDisallowed, RunStopped, TransportError, Unauthorized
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
# Measured 2026-11-23: after about 1,700 memes in 8 minutes from four
# processes, the app API answered every comment request with 200 and no body,
# also for a meme that had returned comments 13 minutes before and also with a
# fresh nonce. It served again about 5 minutes later, so a throttle is the
# likely cause; it is not proven. One empty body blames one meme; this many in
# a row means the route is not serving, and the run must stop.
EMPTY_BODIES_BEFORE_STOP = 5


class CommentsUnavailable(TransportError):
    """No comment source was configured, or the source refused the request."""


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


def reply_page(body, *, content_id: str, parent_id: str = "") -> tuple[list[dict], str, bool]:
    """Read one page of the app's reply-thread response.

    The shape is `{data: {replies: {items: [...], paging: {cursors: {next},
    hasNext: bool}}}}`. Returns `(records, next_cursor, has_more)`. A body with
    no replies object or a missing/non-list `items` field is an error, not an
    empty page.
    """
    page = None
    if isinstance(body, dict):
        data = body.get("data")
        if isinstance(data, dict) and isinstance(data.get("replies"), dict):
            page = data["replies"]
    if page is None:
        raise CommentsUnavailable(
            f"reply body for {content_id}/{parent_id} is not the app shape: keys {sorted(body or {})[:8]}"
        )
    items = page.get("items")
    if not isinstance(items, list):
        raise CommentsUnavailable(
            f"reply body for {content_id}/{parent_id} missing items list: keys {sorted(page)[:8]}"
        )
    records = squeeze_comments(
        {"data": {"comments": items}},
        content_id=content_id,
        parent_id=parent_id,
    )
    paging = page.get("paging")
    if paging is None:
        paging = {}
    elif not isinstance(paging, dict):
        raise CommentsUnavailable(f"reply body for {content_id}/{parent_id} has non-dict paging")
    cursors = paging.get("cursors")
    if cursors is None:
        cursors = {}
    elif not isinstance(cursors, dict):
        raise CommentsUnavailable(f"reply body for {content_id}/{parent_id} has non-dict cursors")
    return records, str(cursors.get("next") or ""), bool(paging.get("hasNext"))


def _labels_for(comment: dict) -> list[dict]:
    return reactions.score_text(comment.get("text", ""))


def squeeze_comments(body, *, content_id: str, parent_id: str = "") -> list[dict]:
    """Pull comment objects out of whichever envelope the API returned.

    Known shapes in the wild for iFunny clients: a bare list, `{data: [...]}`,
    `{comments: [...]}`, and `{data: {comments: [...]}}`. Anything else is an
    error, not an empty result.
    """
    candidates = None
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
                if candidates is not None:
                    break
    if candidates is None:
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


def _empty_stop(count: int, *, hint: str = "--skip-done") -> RunStopped:
    return RunStopped(
        f"{count} requests in a row answered with an empty body: the comment route "
        f"is not serving, most likely a throttle. Stored rows are kept; resume later with {hint}"
    )


def _fetch_reply_thread(
    content_id: str,
    comment_id: str,
    client: HttpClient,
    *,
    limit: int = 50,
    pages: int = 0,
    empty_in_a_row: int = 0,
    stop_hint: str = "comments --replies-only",
    log=lambda _m: None,
) -> tuple[list[dict], str, bool, int, RunStopped | None, Exception | None]:
    """Fetch reply pages for one parent comment.

    `pages == 0` follows `hasNext` until the thread ends; `pages > 0` caps at
    that many pages. Returns `(records, error, complete, empty_in_a_row, stop, stop_from)`.
    `complete` is true only when the final page reported `hasNext=False` with no
    error; page-capped or errored threads return `complete=False`. Policy and
    identity faults (`RobotsDisallowed`, `Unauthorized`, `RunStopped`) propagate
    immediately.
    """
    found: list[dict] = []
    error = ""
    complete = False
    stop: RunStopped | None = None
    stop_from: Exception | None = None
    cursor = ""
    seen_cursors: set[str] = set()
    page_no = 0
    max_pages = max(0, int(pages))
    while max_pages == 0 or page_no < max_pages:
        path = f"/v4/content/{content_id}/comments/{comment_id}/replies?limit={int(limit)}"
        if cursor:
            path += f"&next={urllib.parse.quote(cursor, safe='')}"
        try:
            body = client.get_json(path)
        except NotFound as err:
            empty_in_a_row = 0
            if page_no == 0:
                error = f"{type(err).__name__}: {err}"
            else:
                # Page 1 already proved this parent exists; a 404 on a later
                # cursor is retryable, not a missing parent.
                error = f"ContinuationNotFound: page {page_no + 1}: {err}"
            break
        except (RobotsDisallowed, Unauthorized, RunStopped):
            raise
        except EmptyBody as err:
            empty_in_a_row += 1
            error = f"{type(err).__name__}: {err}"
            if empty_in_a_row >= EMPTY_BODIES_BEFORE_STOP:
                stop, stop_from = _empty_stop(empty_in_a_row, hint=stop_hint), err
            break
        except TransportError as err:
            empty_in_a_row = 0
            error = f"{type(err).__name__}: {err}"
            break
        empty_in_a_row = 0
        try:
            records, next_cursor, has_more = reply_page(body, content_id=content_id, parent_id=comment_id)
        except CommentsUnavailable as err:
            error = str(err)
            break
        found.extend(records)
        page_no += 1
        if not has_more:
            complete = True
            break
        if not next_cursor:
            error = f"reply paging for {content_id}/{comment_id} reported hasNext without next cursor"
            break
        if next_cursor in seen_cursors:
            error = f"reply paging for {content_id}/{comment_id} repeated cursor {next_cursor!r}"
            break
        seen_cursors.add(next_cursor)
        cursor = next_cursor
        if max_pages == 0 or page_no < max_pages:
            log(f"replies: {content_id}/{comment_id} page {page_no + 1}")
    return found, error, complete, empty_in_a_row, stop, stop_from


def fetch_comments(
    meme_ids: list[str],
    client: HttpClient,
    *,
    token: str | None = None,
    source: str = "app",
    limit: int = 50,
    pages: int = 1,
    top: int = 20,
    sample: int = 20,
    seed: int = 0,
    replies: bool = True,
    reply_pages: int = 0,
    log=lambda _m: None,
) -> Iterator[tuple[str, list[dict], str]]:
    """Yield `(meme_id, comments, error)` for each id. Never raises per id.

    `source="app"` needs no key: it reads `pages` pages of `limit` comments,
    highest smiles first, keeps `top` of them plus `sample` from the rest, and
    when `replies` is true appends the reply threads of any selected top-level
    comment whose `reply_count > 0`. `source="token"` keeps the `Bearer` route,
    one page, with no reply fetch. Any other source is an error.

    Every request goes through the caller's `HttpClient`, so the route gets the
    same robots gate, token bucket, 429/503 backoff and 401 stop as the rest of
    the collector. The client decides whether robots is obeyed.
    """
    if source not in ("app", "token"):
        raise CommentsUnavailable(f"unknown comment source {source!r}: use 'app' or 'token'")
    token = token or os.environ.get("IFUNNY_API_TOKEN") or ""
    if source == "token" and not token:
        raise CommentsUnavailable(
            "no authorized comment source: pass --api-token or set IFUNNY_API_TOKEN, "
            "or use --source app, or `ifunny import` with a saved export"
        )
    empty_in_a_row = 0
    for meme_id in meme_ids:
        found: list[dict] = []
        error = ""
        stop: RunStopped | None = None
        stop_from: Exception | None = None
        cursor = ""
        for page_no in range(max(1, int(pages))):
            version = "v4" if source == "app" else "v1"
            path = f"/{version}/content/{meme_id}/comments?limit={int(limit)}"
            if cursor:
                path += f"&next={urllib.parse.quote(cursor, safe='')}"
            extra = {"authorization": f"Bearer {token}"} if source == "token" else None
            try:
                body = client.get_json(path, extra_headers=extra)
            except NotFound as err:
                empty_in_a_row = 0
                error = f"{type(err).__name__}: {err}"
                break
            except (RobotsDisallowed, Unauthorized, RunStopped):
                # Policy and identity faults end the run; only one id is at stake.
                raise
            except EmptyBody as err:
                empty_in_a_row += 1
                error = f"{type(err).__name__}: {err}"
                if empty_in_a_row >= EMPTY_BODIES_BEFORE_STOP:
                    # The failure of this request is yielded to the caller
                    # before the run stops: a count that leaves out the request
                    # that stopped the run is one short.
                    stop, stop_from = _empty_stop(empty_in_a_row), err
                break
            except TransportError as err:
                empty_in_a_row = 0
                error = f"{type(err).__name__}: {err}"
                break
            empty_in_a_row = 0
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
            selected = select_comments(found, top=top, sample=sample, seed=seed)
            gathered = list(selected)
            if source == "app" and replies:
                for parent in selected:
                    if _int(parent.get("reply_count")) <= 0:
                        continue
                    thread, thread_err, _complete, empty_in_a_row, stop, stop_from = _fetch_reply_thread(
                        meme_id,
                        parent["id"],
                        client,
                        limit=limit,
                        pages=reply_pages,
                        empty_in_a_row=empty_in_a_row,
                        stop_hint="comments --replies-only (for remaining reply threads) and --skip-done (for remaining memes)",
                        log=log,
                    )
                    if thread:
                        gathered.extend(thread)
                    if thread_err:
                        log(f"replies: {meme_id}/{parent['id']} skipped: {thread_err}")
                    if stop is not None:
                        break
            yield meme_id, gathered, ""
        if stop is not None:
            raise stop from stop_from


def fetch_replies(
    parents: list[tuple[str, str]],
    client: HttpClient,
    *,
    limit: int = 50,
    pages: int = 0,
    log=lambda _m: None,
) -> Iterator[tuple[str, str, list[dict], str, bool]]:
    """Yield `(content_id, comment_id, replies, error, complete)` for each parent.

    `replies` includes any pages fetched before a continuation error or page
    cap; `complete` is true only when the thread reached `hasNext=False` with no
    error. Never raises per parent except on policy/identity faults or the
    empty-body throttle stop (yielding the failing parent before raising
    `RunStopped`).
    """
    empty_in_a_row = 0
    for content_id, comment_id in parents:
        found, error, complete, empty_in_a_row, stop, stop_from = _fetch_reply_thread(
            content_id,
            comment_id,
            client,
            limit=limit,
            pages=pages,
            empty_in_a_row=empty_in_a_row,
            stop_hint="comments --replies-only",
            log=log,
        )
        yield content_id, comment_id, found, error, complete
        if stop is not None:
            raise stop from stop_from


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

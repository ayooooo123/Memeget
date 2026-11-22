"""Optional media download: the image or video behind a meme.

Off by default, because the text corpus is enough to mine vocabulary and is far
cheaper to move. Turn it on when a training job needs the pixels.

Cost control, in order of effect:

* `--media-types picture` skips video, which is most of the bytes.
* `--max-bytes` is a hard ceiling for the whole run, checked before each file.
* `--limit` caps how many memes are considered at all.
* Files are content addressed by the iFunny CDN hash, so a repeat run downloads
  nothing, and two posts of the same picture share one file.

* A ranged request is not used: images are small, and a full GET that lands under
  the ceiling is one round trip. When the ceiling is nearly reached the run stops
  instead of overshooting.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field

from .client import HttpClient, NotFound, TransportError, Unauthorized
from .export import split_of
from .store import Store, attach_tags

_MEDIA_HOST = "img.getfn.io"


class CeilingReached(Exception):
    """The byte budget ran out in the middle of a file."""


class _Budget:
    """A shared byte allowance that no worker may exceed, checked per chunk.

    Deducting after a whole file lands lets one large video overshoot the cap.
    Reserving per chunk under a lock makes the ceiling exact, whatever the worker
    count and whatever the server sends.
    """

    def __init__(self, total: int) -> None:
        self.remaining = max(0, int(total))
        self._lock = threading.Lock()

    def take(self, size: int) -> bool:
        with self._lock:
            if size > self.remaining:
                return False
            self.remaining -= size
            return True

    def release(self, size: int) -> None:
        """Give back what a file reserved but did not keep.

        Without this, a file that aborts halfway holds its allowance forever and
        the next file is refused space that is really free.
        """
        if size <= 0:
            return
        with self._lock:
            self.remaining += size


@dataclass
class MediaReport:
    considered: int = 0
    downloaded: int = 0
    skipped_existing: int = 0
    skipped_type: int = 0
    failed: int = 0
    bytes: int = 0
    # Rows whose file another row in the same run already covers: reposts of
    # one picture share its CDN hash, so they share one file and one request.
    shared: int = 0
    stopped_reason: str = ""
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "considered": self.considered,
            "downloaded": self.downloaded,
            "skipped_existing": self.skipped_existing,
            "skipped_type": self.skipped_type,
            "failed": self.failed,
            "bytes": self.bytes,
            "shared": self.shared,
            "megabytes": round(self.bytes / 1_000_000, 2),
            "stopped_reason": self.stopped_reason,
            "errors": self.errors[:20],
        }


def _extension(url: str, media_type: str) -> str:
    base = url.split("?", 1)[0]
    ext = os.path.splitext(base)[1].lstrip(".").lower()
    if ext in {"jpg", "jpeg", "png", "gif", "webp", "mp4", "webm"}:
        return "jpg" if ext == "jpeg" else ext
    return {"video": "mp4", "gif": "gif"}.get(media_type, "jpg")


def target_path(out_dir: str, fingerprint: str, url: str, media_type: str) -> str:
    key = fingerprint or os.path.basename(url)
    return os.path.join(out_dir, f"{key}.{_extension(url, media_type)}")


class CdnBlocked(Exception):
    """The CDN answered 401, 403 or 429. Further requests would repeat it."""


def _fetch_media(client: HttpClient, url: str, dest: str, budget: _Budget, timeout: float = 60.0) -> int:
    """Download one media file straight from the CDN, bypassing the HTML client.

    The CDN is a different host than the page origin, has no robots file worth
    respecting for a public image, and does not answer with HTML. A tiny
    urllib call keeps this independent from the page client's state scanner.

    Each chunk reserves bytes from the shared budget before it is written, so a
    file that would cross the ceiling leaves nothing behind and raises
    `CeilingReached`. A 401, 403 or 429 raises `CdnBlocked`, which ends the run:
    without it a blocked host still receives every remaining request.
    """
    import urllib.error
    import urllib.request

    # The page client's token bucket is thread-safe, so the CDN shares the same
    # global rate as the page fetches instead of running wide open.
    client.bucket.take()
    request = urllib.request.Request(url, headers={"user-agent": client.user_agent, "accept": "image/*,video/*,*/*"})
    # The temp name is unique per process and thread. With one fixed `.part`
    # name, a second run that writes into the same folder truncates this file
    # in the middle, and then one of the two renames fails.
    tmp = f"{dest}.{os.getpid()}.{threading.get_ident()}.part"
    written = 0
    reserved = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            # `read(n)` returns b"" when the server closes early; it does not
            # raise. Without this check a cut-off body passes for a whole file,
            # and every later run skips it: one image of 38,604 was kept at
            # 65,536 of 165,362 bytes.
            expected = response.headers.get("content-length", "")
            with open(tmp, "wb") as fh:
                while True:
                    chunk = response.read(1 << 16)
                    if not chunk:
                        break
                    if not budget.take(len(chunk)):
                        raise CeilingReached(f"{url}: next chunk of {len(chunk)} bytes exceeds the ceiling")
                    reserved += len(chunk)
                    fh.write(chunk)
                    written += len(chunk)
            if expected.isdigit() and written != int(expected):
                raise TransportError(f"{url}: {written} of {expected} bytes before the connection closed")
        os.replace(tmp, dest)
    except urllib.error.HTTPError as err:
        budget.release(reserved)
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        if err.code in (401, 403, 429):
            raise CdnBlocked(f"{url}: HTTP {err.code}") from err
        raise
    except BaseException:
        budget.release(reserved)
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise
    return written


def download_media(
    store: Store,
    client: HttpClient,
    out_dir: str,
    *,
    limit: int = 500,
    media_types: Iterable[str] = ("picture", "gif"),
    max_bytes: int = 2_000_000_000,
    workers: int = 4,
    log=lambda _m: None,
) -> MediaReport:
    """Download media for the highest-smile memes that are not on disk yet.

    The type `poster` means the largest still of a `video` row, `thumb.xl`. It
    is at most 640 px wide, and a smaller video gives a smaller still. It is the
    only image a video has. A poster is keyed by the CDN hash of its video, so
    it dedupes the same way a picture does.
    """
    report = MediaReport()
    os.makedirs(out_dir, exist_ok=True)
    wanted = tuple(mt.strip().lower() for mt in media_types if mt.strip())
    conn = store._conn()
    # `poster` selects video rows and uses their still. Any other name selects
    # rows of that media type and uses the file itself.
    sql_types = tuple("video" if mt == "poster" else mt for mt in wanted)
    placeholders = ",".join("?" for _ in sql_types) or "''"
    rows = conn.execute(
        f"SELECT id FROM memes WHERE media_url <> '' AND media_type IN ({placeholders}) "
        "ORDER BY smiles DESC LIMIT ?",
        (*sql_types, max(1, int(limit))),
    ).fetchall()

    records = attach_tags(store, [store.meme(row["id"]) for row in rows])
    thread_lock = threading.Lock()
    budget = _Budget(max_bytes)
    claimed: set[str] = set()

    def work(record: dict) -> None:
        with thread_lock:
            report.considered += 1
            if budget.remaining <= 0:
                report.stopped_reason = "byte ceiling reached"
                return
        kind = record.get("media_type", "")
        if kind == "video" and "poster" in wanted:
            # A video's file is an mp4, so only its still can be an image. The
            # `xl` URL is the largest the site serves, and its CDN hash is the
            # video's, which keeps the file names stable.
            url = record.get("poster", "")
            kind = "poster"
        else:
            url = record.get("media_url", "")
        if not url:
            return
        if wanted and kind not in wanted:
            with thread_lock:
                report.skipped_type += 1
            return
        dest = target_path(out_dir, record.get("media_fingerprint", ""), url, kind)
        with thread_lock:
            # The first row to reach a file owns it for the whole run. Without
            # the claim, two workers fetched one file at once and their renames
            # raced. The first full image pass failed on 28 rows and listed 20
            # of the errors: 19 were this race, and 1 was a connection reset.
            if dest in claimed:
                report.shared += 1
                return
            claimed.add(dest)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            record["media_path"] = dest
            with thread_lock:
                report.skipped_existing += 1
            return
        try:
            size = _fetch_media(client, url, dest, budget)
        except CdnBlocked as err:
            with thread_lock:
                blocked.append(err)
                report.stopped_reason = report.stopped_reason or "cdn blocked"
                if len(report.errors) < 20:
                    report.errors.append(f"{record['id']}: {err}")
            return
        except CeilingReached as err:
            with thread_lock:
                report.stopped_reason = report.stopped_reason or "byte ceiling reached"
                if len(report.errors) < 20:
                    report.errors.append(f"{record['id']}: {err}")
            return
        except (OSError, NotFound, TransportError, Unauthorized) as err:
            with thread_lock:
                report.failed += 1
                if len(report.errors) < 20:
                    report.errors.append(f"{record['id']}: {err}")
            return
        record["media_path"] = dest
        with thread_lock:
            report.downloaded += 1
            report.bytes += size

    # The rows arrive highest smiles first, and the workers take them in that
    # order, so a byte ceiling or a CDN stop keeps the best files. The old
    # `list.pop()` took the lowest-smile row first.
    pending = iter([r for r in records if r])
    errors: list[BaseException] = []
    blocked: list[CdnBlocked] = []

    def runner():
        while True:
            with thread_lock:
                record = None if blocked else next(pending, None)
            if record is None:
                return
            try:
                work(record)
            except BaseException as err:  # one worker must not kill the others
                errors.append(err)
                with thread_lock:
                    report.failed += 1


    threads = [threading.Thread(target=runner, daemon=True) for _ in range(max(1, int(workers)))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    if errors:
        report.errors.extend(f"worker: {e}" for e in errors[:5])
    log(
        f"media: {report.downloaded} new, {report.skipped_existing} present, "
        f"{round(report.bytes / 1_000_000, 2)} MB"
    )
    return report


def media_manifest(store: Store, out_dir: str, path: str) -> int:
    """Write `<path>` as JSONL of `{id, media_path, media_type, split, ...}` for files on disk."""
    import json

    lines = 0
    with open(path, "w", encoding="utf-8") as fh:
        for record in attach_tags(store, list(store.iter_records(kind="memes"))):
            if not record.get("media_fingerprint"):
                continue
            # A poster is a video's still, saved as an image under the video's
            # hash. The mp4 name would point at a file that does not exist.
            kind = record.get("media_type", "")
            url = record.get("media_url", "")
            if kind == "video" and record.get("poster"):
                kind, url = "poster", record["poster"]
            dest = target_path(out_dir, record["media_fingerprint"], url, kind)
            if not os.path.exists(dest):
                continue
            fh.write(
                json.dumps(
                    {
                        "id": record["id"],
                        # Relative to `out_dir`, so the manifest still points at
                        # the files after a move or an upload to another host.
                        "media_path": os.path.relpath(dest, out_dir),
                        # A poster is a still, so say so: `video` would imply
                        # an mp4 file, which this is not.
                        "media_type": kind,
                        # The split key of every export file, so reposts that
                        # share this file also share its split.
                        "split": split_of(record),
                        "tags": record["tags"],
                        "title": record["title"],
                        "ocr": record["ocr"],
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
            lines += 1
    return lines


def backfill_posters(store: Store, cache_dir: str, *, log=lambda _m: None) -> int:
    """Fill `poster` from pages already in the HTTP cache. Returns rows changed.

    A video's largest still is the `thumb.xl` of its feed item, and the crawl
    stored only the 160 px `thumb.m`. Every page is still on disk, so reading
    them again costs no requests. This runs before a poster download so the
    video stills do not need a second crawl.
    """

    from . import state as page_state

    folder = os.path.join(cache_dir, "pages")
    if not os.path.isdir(folder):
        return 0
    conn = store._conn()
    missing = {
        row["id"]
        for row in conn.execute("SELECT id FROM memes WHERE poster IS NULL OR poster = ''")
    }
    if not missing:
        return 0
    changed = 0
    for name in os.listdir(folder):
        if not name.endswith(".body"):
            continue
        try:
            with open(os.path.join(folder, name), "r", encoding="utf-8") as fh:
                state = page_state.extract_initial_state(fh.read())
        except (OSError, ValueError, page_state.StateNotFound):
            continue
        for item in page_state.feed_items(state):
            meme_id = item.get("id")
            if meme_id not in missing:
                continue
            thumb = item.get("thumb") if isinstance(item.get("thumb"), dict) else {}
            url = thumb.get("xl") or thumb.get("og") or thumb.get("l") or ""
            if not url:
                continue
            conn.execute("UPDATE memes SET poster = ? WHERE id = ?", (url, meme_id))
            missing.discard(meme_id)
            changed += 1
        if not missing:
            break
    conn.commit()
    log(f"posters: filled {changed}, {len(missing)} still missing")
    return changed

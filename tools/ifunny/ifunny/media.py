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


def _fetch_media(client: HttpClient, url: str, dest: str, budget: _Budget, timeout: float = 60.0) -> int:
    """Download one media file straight from the CDN, bypassing the HTML client.

    The CDN is a different host than the page origin, has no robots file worth
    respecting for a public image, and does not answer with HTML. A tiny
    urllib call keeps this independent from the page client's state scanner.

    Each chunk reserves bytes from the shared budget before it is written, so a
    file that would cross the ceiling leaves nothing behind and raises
    `CeilingReached`.
    """
    import urllib.request

    request = urllib.request.Request(url, headers={"user-agent": client.user_agent, "accept": "image/*,video/*,*/*"})
    tmp = dest + ".part"
    written = 0
    reserved = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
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
        os.replace(tmp, dest)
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
    """Download media for the highest-smile memes that are not on disk yet."""
    report = MediaReport()
    os.makedirs(out_dir, exist_ok=True)
    wanted = tuple(mt.strip().lower() for mt in media_types if mt.strip())
    conn = store._conn()
    placeholders = ",".join("?" for _ in wanted) or "''"
    rows = conn.execute(
        f"SELECT id FROM memes WHERE media_url <> '' AND media_type IN ({placeholders}) "
        "ORDER BY smiles DESC LIMIT ?",
        (*wanted, max(1, int(limit))),
    ).fetchall()

    records = attach_tags(store, [store.meme(row["id"]) for row in rows])
    thread_lock = threading.Lock()
    budget = _Budget(max_bytes)

    def work(record: dict) -> None:
        with thread_lock:
            report.considered += 1
            if budget.remaining <= 0:
                report.stopped_reason = "byte ceiling reached"
                return
        url = record.get("media_url", "")
        if not url:
            return
        if wanted and record.get("media_type", "") not in wanted:
            with thread_lock:
                report.skipped_type += 1
            return
        dest = target_path(out_dir, record.get("media_fingerprint", ""), url, record.get("media_type", ""))
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            record["media_path"] = dest
            with thread_lock:
                report.skipped_existing += 1
            return
        try:
            size = _fetch_media(client, url, dest, budget)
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

    pending = [r for r in records if r]
    errors: list[BaseException] = []

    def runner():
        while True:
            with thread_lock:
                if not pending:
                    return
                record = pending.pop()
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
    """Write `<path>` as JSONL of `{id, media_path, ...}` for files on disk."""
    import json

    lines = 0
    with open(path, "w", encoding="utf-8") as fh:
        for record in attach_tags(store, list(store.iter_records(kind="memes"))):
            if not record.get("media_fingerprint"):
                continue
            dest = target_path(out_dir, record["media_fingerprint"], record.get("media_url", ""), record.get("media_type", ""))
            if not os.path.exists(dest):
                continue
            fh.write(
                json.dumps(
                    {
                        "id": record["id"],
                        # Relative to `out_dir`, so the manifest still points at
                        # the files after a move or an upload to another host.
                        "media_path": os.path.relpath(dest, out_dir),
                        "media_type": record["media_type"],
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

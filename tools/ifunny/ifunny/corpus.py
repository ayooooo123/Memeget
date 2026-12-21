"""Pull a licensed meme-image corpus from Hugging Face into a training set.

The live site cannot supply 50,000 images: the whole anonymous iFunny surface
yields 537 distinct pictures. So a research set comes from a published corpus
that states its licence, and this module does the ordinary work around it.

What it does, per shard:

1. Download one Parquet shard to a temporary file, so a broken transfer never
   leaves a half-parquet behind.
2. Decode the embedded image bytes, hash them, and skip an image whose hash is
   already in the store. Hugging Face repos repeat the same picture across
   tasks, so a count of rows is not a count of images.
3. Write each new image as its own file, named by the hash, and record the
   label and text beside it.
4. Stop as soon as the requested number of distinct images exists.

Everything is resumable: the hash is the key, so re-running the same command
picks up where the last run stopped and never duplicates a file.

Licence discipline is explicit. The caller names the corpus and its licence, and
a manifest records them next to the data. A noncommercial corpus is stamped
`noncommercial: true`, so a later consumer cannot mistake it for a set that may
be used in a paid product.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

HUB = "https://huggingface.co"


@dataclass
class Corpus:
    """One Hugging Face dataset that has an image column and a stated licence."""

    name: str
    license: str
    noncommercial: bool
    image_column: str = "image"
    label_column: str = "label"
    text_column: str = "text"
    # Config directories whose own upstream terms forbid reuse in another
    # dataset, even though the umbrella repo labels them under its licence.
    exclude: tuple[str, ...] = ()


MEMELENS = Corpus(
    name="QCRI/MemeLens",
    license="cc-by-nc-4.0",
    noncommercial=True,
    image_column="image",
    label_column="label",
    text_column="text",
    # Facebook's Hateful Memes agreement (DrivenData, effective on first access)
    # permits use only to detect manipulated media, and §6 forbids incorporating
    # the set into any other dataset. MemeLens ships those images under its own
    # CC BY-NC 4.0 name, so the exclusion is stated here, not inherited.
    exclude=("Hateful_en_FHM",),
)


@dataclass
class PullReport:
    corpus: str
    license: str
    shards_done: int = 0
    rows_seen: int = 0
    images_new: int = 0
    images_duplicate: int = 0
    images_broken: int = 0
    bytes_written: int = 0
    stopped_reason: str = ""
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "corpus": self.corpus,
            "license": self.license,
            "shards_done": self.shards_done,
            "rows_seen": self.rows_seen,
            "images_new": self.images_new,
            "images_duplicate": self.images_duplicate,
            "images_broken": self.images_broken,
            "bytes_written": self.bytes_written,
            "megabytes_written": round(self.bytes_written / 1_000_000, 2),
            "stopped_reason": self.stopped_reason,
            "errors": self.errors[:20],
        }


def _hf_json(url: str, timeout: float = 60.0) -> dict | list:
    request = urllib.request.Request(url, headers={"user-agent": "memeget-ifunny-collector/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def excluded(path: str, corpus: Corpus) -> bool:
    """True when a shard sits in a config whose upstream terms forbid reuse."""
    head = path.split("/", 1)[0]
    return any(head == name or head.startswith(name + "_") for name in corpus.exclude)


def list_shards(corpus: Corpus, *, timeout: float = 60.0) -> list[dict]:
    """Every permitted Parquet file in the repo, smallest first.

    Smallest first matters: a caller who wants 50,000 images may only need the
    small task shards, and starting on a 400 MB one wastes the download when the
    goal is reached sooner. Shards in an excluded config are dropped here, so no
    downloader can reach them by accident.
    """
    tree = _hf_json(f"{HUB}/api/datasets/{corpus.name}/tree/main?recursive=true", timeout=timeout)
    shards = [
        {"path": entry["path"], "bytes": entry.get("size", 0)}
        for entry in tree
        if entry.get("type") == "file"
        and entry["path"].endswith(".parquet")
        and not excluded(entry["path"], corpus)
    ]
    return sorted(shards, key=lambda s: (s["bytes"], s["path"]))


def shard_url(corpus: Corpus, path: str) -> str:
    return f"{HUB}/datasets/{corpus.name}/resolve/main/{urllib.parse.quote(path)}"


def download_shard(corpus: Corpus, path: str, *, timeout: float = 300.0, attempts: int = 3) -> str:
    """Fetch one shard to a temporary file and return its path.

    The caller owns the file and must remove it. A partial download is deleted
    before the retry, so a truncated Parquet is never read.
    """
    url = shard_url(corpus, path)
    error: Exception | None = None
    for _ in range(max(1, attempts)):
        handle, tmp = tempfile.mkstemp(suffix=".parquet", prefix="ifunny-shard-")
        os.close(handle)
        try:
            request = urllib.request.Request(url, headers={"user-agent": "memeget-ifunny-collector/1.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response, open(tmp, "wb") as fh:
                shutil.copyfileobj(response, fh, length=1 << 20)
            return tmp
        except (urllib.error.URLError, OSError) as err:
            error = err
            if os.path.exists(tmp):
                os.remove(tmp)
    raise RuntimeError(f"shard download failed after {attempts} attempts: {path}: {error}")


def _image_bytes(cell) -> bytes:
    """The image payload of one row, in whichever shape the repo uses."""
    if isinstance(cell, dict):
        return cell.get("bytes") or b""
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    return b""


# Name each file by the format of its bytes, not by the source's own file name:
# MemeLens keeps PNG, GIF and WebP files beside its JPEGs, and a decoder that
# trusts a `.jpg` suffix fails on them. Unknown bytes get `.bin`, which claims
# no format.
_SIGNATURES = (
    (b"\xff\xd8\xff", ".jpg"),
    (b"\x89PNG\r\n\x1a\n", ".png"),
    (b"GIF87a", ".gif"),
    (b"GIF89a", ".gif"),
)


def image_suffix(payload: bytes) -> str:
    """The file suffix that matches the image format of `payload`."""
    for magic, suffix in _SIGNATURES:
        if payload.startswith(magic):
            return suffix
    if payload[:4] == b"RIFF" and payload[8:12] == b"WEBP":
        return ".webp"
    return ".bin"


def _text_of(cell) -> str:
    if cell is None:
        return ""
    if isinstance(cell, str):
        return cell
    return str(cell)


def pull(
    corpus: Corpus,
    out_dir: str,
    *,
    want: int = 50_000,
    max_bytes: int = 5_000_000_000,
    shard_limit: int = 0,
    log=lambda _m: None,
) -> PullReport:
    """Collect up to `want` distinct images into `out_dir`.

    `max_bytes` caps the bytes written to disk, not the bytes downloaded, so a
    run cannot fill the volume. `shard_limit` stops after N shards regardless,
    which is what an exploration run wants.

    Needs `pyarrow`. It is imported here so the rest of the tool stays usable
    without it.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise RuntimeError("pulling a Parquet corpus needs pyarrow: pip install pyarrow") from err

    report = PullReport(corpus=corpus.name, license=corpus.license)
    os.makedirs(out_dir, exist_ok=True)
    images_dir = os.path.join(out_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "manifest.jsonl")
    index_path = os.path.join(out_dir, "index.json")
    seen: set[str] = set()
    done_shards: set[str] = set()
    if os.path.isfile(index_path):
        try:
            with open(index_path, encoding="utf-8") as fh:
                saved = json.load(fh)
            seen = set(saved.get("hashes", []))
            # A shard already read in full is not downloaded a second time, so a
            # resumed run spends its bandwidth on new shards, not old ones.
            done_shards = set(saved.get("shards", []))
        except (json.JSONDecodeError, OSError):
            seen = set()

    shards = list_shards(corpus)
    if done_shards:
        shards = [s for s in shards if s["path"] not in done_shards]
    if shard_limit:
        shards = shards[: shard_limit]
    log(f"pull: {len(shards)} shards, {len(seen)} images already present, want {want}")

    with open(manifest_path, "a", encoding="utf-8") as manifest:
        for shard in shards:
            # The goal is the size of the store, not the size of this run, so a
            # resumed run stops at the same total as a single fresh run.
            if len(seen) >= want:
                report.stopped_reason = "image goal reached"
                break
            if report.bytes_written >= max_bytes:
                report.stopped_reason = "byte ceiling reached"
                break
            try:
                tmp = download_shard(corpus, shard["path"])
            except RuntimeError as err:
                report.errors.append(str(err))
                continue
            try:
                available = set(pq.read_schema(tmp).names)
                wanted = [c for c in (corpus.image_column, corpus.label_column, corpus.text_column, "id") if c in available]
                if corpus.image_column not in available:
                    raise ValueError(f"{shard['path']} has no {corpus.image_column!r} column")
                table = pq.read_table(tmp, columns=wanted)
            except Exception as err:  # a corrupt or differently shaped shard
                report.errors.append(f"{shard['path']}: {err}")
                os.remove(tmp)
                continue
            has_id = "id" in table.column_names
            read_all = True
            for row in range(table.num_rows):
                report.rows_seen += 1
                payload = _image_bytes(table.column(corpus.image_column)[row].as_py())
                if not payload:
                    report.images_broken += 1
                    continue
                digest = hashlib.sha256(payload).hexdigest()
                if digest in seen:
                    report.images_duplicate += 1
                    continue
                if report.bytes_written + len(payload) > max_bytes:
                    report.stopped_reason = "byte ceiling reached"
                    read_all = False
                    break
                suffix = image_suffix(payload)
                dest = os.path.join(images_dir, digest + suffix)
                if not os.path.exists(dest):
                    with open(dest, "wb") as fh:
                        fh.write(payload)
                seen.add(digest)
                report.images_new += 1
                report.bytes_written += len(payload)
                record = {
                    "image": f"images/{digest}{suffix}",
                    "sha256": digest,
                    "label": _text_of(table.column(corpus.label_column)[row].as_py()),
                    "text": _text_of(table.column(corpus.text_column)[row].as_py())[:2000],
                    "source": corpus.name,
                    "license": corpus.license,
                    "noncommercial": corpus.noncommercial,
                    "shard": shard["path"],
                    "url": shard_url(corpus, shard["path"]),
                }
                if has_id:
                    record["source_id"] = _text_of(table.column("id")[row].as_py())
                manifest.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                if len(seen) >= want:
                    # The goal stopped the shard early, so its remaining rows
                    # must be read on a later run with a larger goal.
                    report.stopped_reason = "image goal reached"
                    read_all = False
                    break
            manifest.flush()
            report.shards_done += 1
            os.remove(tmp)
            if read_all:
                done_shards.add(shard["path"])
            with open(index_path, "w", encoding="utf-8") as fh:
                json.dump({"hashes": sorted(seen), "shards": sorted(done_shards)}, fh)
            log(f"pull: {report.images_new} images after {report.shards_done} shards")

    store_bytes = sum(
        os.path.getsize(os.path.join(images_dir, name)) for name in os.listdir(images_dir)
    )
    with open(os.path.join(out_dir, "corpus.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "corpus": corpus.name,
                "license": corpus.license,
                "noncommercial": corpus.noncommercial,
                "exclude": list(corpus.exclude),
                "images": len(seen),
                "bytes": store_bytes,
                "last_run_images": report.images_new,
            },
            fh,
            indent=2,
        )
        fh.write("\n")
    with open(index_path, "w", encoding="utf-8") as fh:
        json.dump({"hashes": sorted(seen), "shards": sorted(done_shards)}, fh)
    return report

"""Export a collected corpus for training, evaluation, or object storage.

Three output shapes, each matched to a consumer:

* `jsonl`  - one record per line, UTF-8, no indentation. The universal format;
  any training script can stream it.
* `parquet` - columnar and compressed, roughly 5-10x smaller than JSONL. This is
  what a fine-tune should read. Needs `pyarrow`, which is optional.
* `splits` - deterministic train/validation/test assignment by a hash of the
  media hash, or of the meme id when a meme has no media. A rebuild never moves
  a meme between splits, and all posts of one picture land in one split, so no
  media file is in both the training set and an evaluation set.

`plan_s3` computes the object keys and the expected transfer size, so a caller
can check the bill before anything runs. `upload_s3` runs one `aws s3 cp` per
file. `upload_s3_parallel` sends a large set through a boto3 thread pool and
sets the Content-Type of each object from its file suffix.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from .store import Store, attach_tags

SPLITS = ("train", "validation", "test")
DEFAULT_SPLIT_WEIGHTS = {"train": 0.9, "validation": 0.05, "test": 0.05}


def split_for(key: str, weights: dict[str, float] | None = None) -> str:
    """Deterministic split from a key. For a meme record, call `split_of`.

    A hash, not a random draw, and not a modulo of the row number: adding new
    memes later must not reshuffle the old ones, and the evaluation slice must
    stay the same across rebuilds.
    """
    weights = weights or DEFAULT_SPLIT_WEIGHTS
    digest = hashlib.sha256(("split:" + key).encode("utf-8")).digest()
    point = int.from_bytes(digest[:8], "big") / float(1 << 64)
    ceiling = 0.0
    for name in SPLITS:
        ceiling += float(weights.get(name, 0.0))
        if point < ceiling:
            return name
    return SPLITS[-1]


def split_of(record: dict, weights: dict[str, float] | None = None) -> str:
    """The split of one meme record. Every writer must call this function.

    The key is the media hash, so all posts of one picture land in one split.
    With the meme id as the key, the 2026-11-22 crawl had 789 hashes that two
    or more posts share, and 151 of them had posts in two splits: the same
    image was in train and also in test. A record without media uses its id.
    """
    return split_for(record.get("media_fingerprint") or record["id"], weights)


def write_jsonl(store: Store, path: str, *, kind: str = "memes", since: int = 0, with_reactions: bool = True) -> int:
    """Stream records to JSONL. Returns the number of lines written."""
    from . import reactions

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as fh:
        if kind == "memes":
            for record in attach_tags(store, list(store.iter_records(kind="memes", since=since))):
                record["split"] = split_of(record)
                if with_reactions:
                    record["text_reactions"] = reactions.meme_text_reactions(record)
                fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                count += 1
        elif kind == "comments":
            # A comment inherits the split of the meme it belongs to. Without
            # that, a comment on a test image is usable in training, and the
            # evaluation then sees text the model already read. A comment has
            # no page of its own, so its source URL is its meme's page.
            memes = {record["id"]: (split_of(record), record.get("url") or "") for record in store.iter_records(kind="memes")}
            for record in store.iter_records(kind="comments"):
                record["split"], record["url"] = memes.get(record["content_id"], ("", ""))
                fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                count += 1
        elif kind == "tagging":
            count = _write_tagging_pairs(store, fh)
        elif kind == "comment-checks":
            # A meme with `comment_count > 0` but no rows needs an explanation:
            # this file names every id that was fetched and settled with none,
            # so a reader can tell a failed fetch from an empty page.
            urls = {record["id"]: record.get("url") or "" for record in store.iter_records(kind="memes")}
            for row in store.iter_comment_checks():
                fh.write(
                    json.dumps(
                        {
                            "content_id": row["content_id"],
                            "url": urls.get(row["content_id"], ""),
                            "status": row["status"],
                            "checked_at": row["checked_at"],
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                count += 1
        else:
            raise ValueError(f"unknown export kind {kind!r}")
    return count


def _write_tagging_pairs(store: Store, fh) -> int:
    """One example per meme: the text views a tagging model learns from.

    `targets` is the tag list. `views` is every free text field a person might
    type to recall the meme, which is the actual training signal for the
    "tag with any word the user might use" goal.
    """
    count = 0
    for record in attach_tags(store, list(store.iter_records(kind="memes"))):
        views = []
        for field in ("title", "caption", "caption_bottom", "ocr"):
            value = record.get(field) or ""
            if value.strip():
                views.append({"field": field, "text": value.strip()})
        if not record["tags"] and not views:
            continue
        fh.write(
            json.dumps(
                {
                    "id": record["id"],
                    "url": record.get("url") or "",
                    "split": split_of(record),
                    "views": views,
                    "targets": record["tags"],
                    "smiles": record["smiles"],
                    "created": record["created"],
                    "creator": record["creator"].get("nick", ""),
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
        )
        count += 1
    return count


def write_splits(store: Store, out_dir: str, *, weights: dict[str, float] | None = None) -> dict:
    """Write one JSONL per split plus a manifest. Returns the manifest."""
    os.makedirs(out_dir, exist_ok=True)
    handles = {name: open(os.path.join(out_dir, f"{name}.jsonl"), "w", encoding="utf-8") for name in SPLITS}
    from . import reactions

    counts = {name: 0 for name in SPLITS}
    try:
        for record in attach_tags(store, list(store.iter_records(kind="memes"))):
            name = split_of(record, weights)
            record["split"] = name
            record["text_reactions"] = reactions.meme_text_reactions(record)
            handles[name].write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            counts[name] += 1
    finally:
        for handle in handles.values():
            handle.close()
    manifest = {
        "records": sum(counts.values()),
        "splits": counts,
        "weights": dict(weights or DEFAULT_SPLIT_WEIGHTS),
        "rule": "sha256('split:' + (media_fingerprint or meme_id)), uniform over [0,1), cumulative weights",
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")
    return manifest


def _parquet_schema():
    import pyarrow as pa

    return pa.schema(
        [
            ("id", pa.string()),
            ("split", pa.string()),
            ("media_type", pa.string()),
            ("title", pa.string()),
            ("caption", pa.string()),
            ("ocr", pa.string()),
            ("tags", pa.list_(pa.string())),
            ("smiles", pa.int64()),
            ("comment_count", pa.int64()),
            ("created", pa.int64()),
            ("creator_nick", pa.string()),
            ("media_fingerprint", pa.string()),
            ("media_url", pa.string()),
            ("page_url", pa.string()),
            ("text_reactions", pa.string()),
        ]
    )


def write_parquet(store: Store, path: str, *, batch: int = 20_000) -> int:
    """Write memes to Parquet. Raises ImportError when pyarrow is absent."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from . import reactions

    schema = _parquet_schema()
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    written = 0
    writer = pq.ParquetWriter(path, schema, compression="zstd")
    try:
        rows: list[dict] = []

        def flush() -> None:
            nonlocal written
            if not rows:
                return
            writer.write_table(pa.Table.from_pylist(rows, schema=schema))
            written += len(rows)
            rows.clear()

        for record in attach_tags(store, list(store.iter_records(kind="memes"))):
            rows.append(
                {
                    "id": record["id"],
                    "split": split_of(record),
                    "media_type": record.get("media_type", ""),
                    "title": record.get("title", ""),
                    "caption": record.get("caption", ""),
                    "ocr": record.get("ocr", ""),
                    "tags": list(record.get("tags") or []),
                    "smiles": int(record.get("smiles") or 0),
                    "comment_count": int(record.get("comment_count") or 0),
                    "created": int(record.get("created") or 0),
                    "creator_nick": (record.get("creator") or {}).get("nick", ""),
                    "media_fingerprint": record.get("media_fingerprint", ""),
                    "media_url": record.get("media_url", ""),
                    "page_url": record.get("page_url", ""),
                    "text_reactions": json.dumps(reactions.meme_text_reactions(record), separators=(",", ":")),
                }
            )
            if len(rows) >= batch:
                flush()
        flush()
    finally:
        writer.close()
    return written


@dataclass
class S3Plan:
    local_files: list[str]
    bucket: str
    prefix: str
    total_bytes: int
    root: str = ""

    def objects(self) -> list[dict]:
        """Every file that will land in the bucket, with its key.

        One entry per planned local file. The key is the path relative to
        `root`, which keeps `splits/train.jsonl` under `splits/` in the bucket.
        Nothing outside this list is uploaded.
        """
        out = []
        root = self.root or (os.path.dirname(os.path.abspath(self.local_files[0])) if self.local_files else "")
        for path in self.local_files:
            rel = os.path.relpath(os.path.abspath(path), root) if root else os.path.basename(path)
            out.append(
                {
                    "local": path,
                    "key": f"{self.prefix.strip('/')}/{rel.replace(os.sep, '/')}",
                    "bytes": os.path.getsize(path),
                }
            )
        return out

    def as_dict(self) -> dict:
        return {
            "bucket": self.bucket,
            "prefix": self.prefix,
            "files": self.objects(),
            "total_bytes": self.total_bytes,
            "total_gigabytes": round(self.total_bytes / 1_000_000_000, 4),
        }

    def commands(self) -> list[list[str]]:
        """One `aws s3 cp` per planned file, naming both ends exactly.

        A single recursive copy of the parent directory uploads every sibling,
        listed or not, so a directory holding one export and one private file
        would ship the private one. Naming each source and its key makes the
        transfer match the plan.
        """
        return [
            ["aws", "s3", "cp", "--only-show-errors", obj["local"], f"s3://{self.bucket}/{obj['key']}"]
            for obj in self.objects()
        ]

    def command(self) -> list[str]:
        """The plan as one shell-readable line, for a caller who wants to look."""
        commands = self.commands()
        if not commands:
            return []
        return ["sh", "-c", " && ".join(" ".join(shlex.quote(part) for part in cmd) for cmd in commands)]


def plan_s3(local_files: list[str], bucket: str, prefix: str, root: str = "") -> S3Plan:
    """Expand files and directories into the exact object list.

    A directory expands recursively, and each file it holds gets its own copy
    command. An explicitly named file is the whole list, so its siblings are
    never touched.
    """
    files: list[str] = []
    for entry in local_files:
        if os.path.isdir(entry):
            for base, _dirs, names in os.walk(entry):
                files.extend(os.path.join(base, name) for name in sorted(names))
        elif os.path.isfile(entry):
            files.append(entry)
    files = sorted(dict.fromkeys(files))
    total = sum(os.path.getsize(p) for p in files)
    return S3Plan(local_files=files, bucket=bucket, prefix=prefix, total_bytes=total, root=root)


def upload_s3(plan: S3Plan, *, dry_run: bool = False) -> dict:
    """Copy each planned file. The caller needs the AWS CLI and credentials."""
    commands = plan.commands()
    if not commands:
        return {"uploaded": False, "reason": "no files"}
    if dry_run:
        return {
            "uploaded": False,
            "reason": "dry run",
            "commands": commands,
            "command": plan.command(),
            "plan": plan.as_dict(),
        }
    results = []
    for cmd in commands:
        done = subprocess.run(cmd, capture_output=True, text=True)
        results.append({"uploaded": done.returncode == 0, "command": cmd, "stderr": done.stderr[-1000:]})
    return {
        "uploaded": all(r["uploaded"] for r in results),
        "commands": commands,
        "results": results,
        "plan": plan.as_dict(),
    }


def _session(profile: str = "", region: str = ""):
    """A boto3 session that works for both static keys and an AWS CLI login.

    A profile may hold plain keys, which boto3 reads itself. A profile that came
    from `aws login` or `aws sso login` holds only a `login_session`, and boto3
    1.35 cannot read that. For those the CLI prints short-lived keys and the
    session refreshes them.

    The refresh windows are sized to those keys. botocore defaults to refreshing
    when 15 minutes remain and blocking every thread when 10 remain, but a CLI
    login holds about 10 to 20 minutes, so with the defaults every request wants
    a refresh and threads queue on one lock: measured 2.9 objects per second at
    48 workers against 34.8 at 96. With a 5-minute advisory window and a
    2-minute mandatory one, signing is lock-free until the keys are nearly dead.
    """
    import boto3
    from botocore.credentials import RefreshableCredentials
    from botocore.session import get_session

    if profile:
        plain = boto3.Session(profile_name=profile, region_name=region or None)
        try:
            plain.client("sts").get_caller_identity()
            return plain
        except Exception:
            pass

        def fresh() -> dict:
            return _cli_credentials(profile)

        first = fresh()
        if first:
            session = get_session()
            session._credentials = RefreshableCredentials.create_from_metadata(
                metadata=first,
                refresh_using=fresh,
                method="aws configure export-credentials",
                advisory_timeout=300,
                mandatory_timeout=120,
            )
            session.set_config_variable("region", region or "us-east-2")
            return boto3.Session(botocore_session=session)
    return boto3.Session(region_name=region or None)


def _cli_credentials(profile: str) -> dict | None:
    """Return the keys the AWS CLI holds for `profile`, in boto3 metadata form."""
    try:
        done = subprocess.run(
            ["aws", "configure", "export-credentials", "--profile", profile, "--format", "env"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    found: dict[str, str] = {}
    for line in done.stdout.splitlines():
        line = line.strip()
        if not line.startswith("export "):
            continue
        name, _, value = line[len("export ") :].partition("=")
        if name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN") and value:
            found[name] = value
    if not found.get("AWS_ACCESS_KEY_ID"):
        return None
    meta = {
        "access_key": found["AWS_ACCESS_KEY_ID"],
        "secret_key": found.get("AWS_SECRET_ACCESS_KEY", ""),
        "token": found.get("AWS_SESSION_TOKEN", ""),
    }
    expiry = _env_expiry(done.stdout)
    if expiry:
        meta["expiry_time"] = expiry
    return meta


def _env_expiry(text: str) -> str:
    for line in text.splitlines():
        if "AWS_CREDENTIAL_EXPIRATION=" in line:
            return line.rsplit("=", 1)[-1].strip()
    return ""


# The types of the files that this tool writes. The table is fixed because
# `mimetypes` reads the host's own tables, so its guess can differ between
# machines.
CONTENT_TYPES = {
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".json": "application/json",
    ".jsonl": "application/x-ndjson",
    ".parquet": "application/vnd.apache.parquet",
    ".md": "text/markdown; charset=utf-8",
}


def content_type(path: str) -> str:
    """The Content-Type of an uploaded file, from its suffix."""
    return CONTENT_TYPES.get(os.path.splitext(path)[1].lower(), "application/octet-stream")


def upload_s3_parallel(
    plan: S3Plan,
    *,
    workers: int = 48,
    thread_chunk: int = 2,
    profile: str = "",
    region: str = "",
    dry_run: bool = False,
    log=lambda _m: None,
) -> dict:
    """Upload every planned object with a bounded pool, keyed exactly as planned.

    `upload_s3` runs one `aws s3 cp` process per file, which is the right shape
    for a handful of exports but starts 50,000 processes for an image corpus.
    This path uses boto3 directly and keeps the same contract: the plan names
    every key, and nothing outside it is written.
    """
    objects = plan.objects()
    if not objects:
        return {"uploaded": False, "reason": "no files"}
    if dry_run:
        return {
            "uploaded": False,
            "reason": "dry run",
            "count": len(objects),
            "total_bytes": plan.total_bytes,
            "plan": plan.as_dict(),
        }
    try:
        from boto3.s3.transfer import TransferConfig
        from botocore.config import Config
    except ImportError as err:  # pragma: no cover - depends on the environment
        raise RuntimeError("parallel upload needs boto3: pip install boto3") from err

    transfer = TransferConfig(max_concurrency=thread_chunk)
    client = _session(profile, region).client(
        "s3",
        config=Config(
            max_pool_connections=workers * 2,
            retries={"max_attempts": 5, "mode": "adaptive"},
        ),
    )

    def put(obj: dict) -> None:
        client.upload_file(
            obj["local"],
            plan.bucket,
            obj["key"],
            ExtraArgs={"ContentType": content_type(obj["key"])},
            Config=transfer,
        )

    done = 0
    failed: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(put, obj): obj for obj in objects}
        for future in as_completed(futures):
            obj = futures[future]
            try:
                future.result()
                done += 1
                if done % 5000 == 0:
                    log(f"upload: {done}/{len(objects)}")
            except Exception as err:  # one bad object must not stop the run
                failed.append({"key": obj["key"], "error": str(err)[:500]})
    return {
        "uploaded": not failed,
        "count": len(objects),
        "uploaded_count": done,
        "total_bytes": plan.total_bytes,
        "failures": failed[:50],
        "failure_count": len(failed),
    }

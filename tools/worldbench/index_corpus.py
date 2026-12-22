#!/usr/bin/env python3
"""Build exact-SHA and perceptual-hash leakage indexes from a training corpus manifest.

Input manifest rows have `id` and `path` (image file path). Outputs tab-separated lines:
  <sha256>\\t<id>
  <16-hex-64bit-phash>\\t<id>
The builder fails on missing image paths unless --skip-missing is explicitly passed.
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common  # type: ignore
    import leak_gate  # type: ignore
else:
    from . import common, leak_gate


def process_row(row: dict) -> tuple[str, str, str | None, str]:
    item_id = str(row["id"])
    path = Path(row["path"])
    digest = common.sha256_file(path)
    try:
        ph = leak_gate.phash_image(path)
    except Exception as exc:  # unreadable corpus file: exact SHA still protects it
        from PIL import Image
        if not isinstance(exc, (Image.UnidentifiedImageError, OSError, ValueError)):
            raise
        return item_id, digest, None, f"{type(exc).__name__}: {exc}"
    return item_id, digest, f"{ph:016x}", ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-manifest", required=True, type=Path)
    ap.add_argument("--out-sha", required=True, type=Path)
    ap.add_argument("--out-phash", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-missing", action="store_true")
    args = ap.parse_args(argv)
    rows = common.load_jsonl(args.train_manifest)
    if not rows:
        print("empty training manifest", file=sys.stderr)
        return 2
    if args.skip_missing:
        rows = [r for r in rows if Path(r.get("path", "")).is_file()]
    else:
        missing = [r.get("id") for r in rows if not Path(r.get("path", "")).is_file()]
        if missing:
            print(f"missing {len(missing)} training image paths, first={missing[0]!r}", file=sys.stderr)
            return 2
    t0 = time.time()
    sha_lines: list[str] = []
    phash_lines: list[str] = []
    seen_sha = set()
    seen_id = set()
    unreadable = []
    with futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        submitted = {pool.submit(process_row, r): r for r in rows}
        done = 0
        for fut in futures.as_completed(submitted):
            item_id, digest, ph, err = fut.result()
            if item_id in seen_id:
                continue
            seen_id.add(item_id)
            # Keep the first label per exact SHA; duplicates are still represented in the pHash list.
            if digest not in seen_sha:
                seen_sha.add(digest)
                sha_lines.append(f"{digest}\t{item_id}")
            if ph is not None:
                phash_lines.append(f"{ph}\t{item_id}")
            else:
                unreadable.append({"id": item_id, "error": err})
            done += 1
            if done % 5000 == 0:
                print(f"indexed {done}/{len(rows)} in {time.time() - t0:.0f}s unreadable={len(unreadable)}", flush=True)
    args.out_sha.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    args.out_phash.write_text("\n".join(phash_lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "rows": len(rows),
        "sha_entries": len(sha_lines),
        "phash_entries": len(phash_lines),
        "unreadable_count": len(unreadable),
        "unreadable_sample": unreadable[:10],
        "seconds": round(time.time() - t0, 1),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

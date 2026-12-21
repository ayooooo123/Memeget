#!/usr/bin/env python3
"""Build context-to-meme selection fixtures (L3) from a manifest.

Stdlib only. All paths are supplied via CLI arguments; no corpus paths or
source names are embedded. Query situations come verbatim from manifest
comment text and are never fabricated.
"""

import argparse
import hashlib
import json
import math
import random
import re
import sys
from contextlib import ExitStack
from pathlib import Path

HALF_TO_SPLIT = {"dev": "val", "test": "test"}
SPLIT_TO_HALF = {"val": "dev", "test": "test"}
SEED = 0

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
MD_LINK_RE = re.compile(r"\[[^\]]*\]\([^)]*\)")
DOMAIN_RE = re.compile(
    r"\b(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/\S*)?", re.IGNORECASE
)


def parse_number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            num = float(text)
        except ValueError:
            return None
        if math.isnan(num):
            return None
        return num
    return None


def normalize_text(text):
    return re.sub(r"\s+", " ", text.strip()).casefold()


def is_link_only(text):
    remainder = MD_LINK_RE.sub(" ", text)
    remainder = URL_RE.sub(" ", remainder)
    remainder = DOMAIN_RE.sub(" ", remainder)
    had_link = remainder != text
    return had_link and not any(ch.isalnum() for ch in remainder)


def pick_top_comment(comments, title, min_len):
    """Return the highest-smiles usable comment text, or None."""
    title_norm = normalize_text(title) if isinstance(title, str) and title.strip() else ""
    best_text = None
    best_score = None
    for item in comments:
        if isinstance(item, dict):
            raw_text = item.get("text")
            raw_smiles = item.get("smiles")
        elif isinstance(item, str):
            raw_text = item
            raw_smiles = None
        else:
            continue
        if not isinstance(raw_text, str):
            continue
        text = raw_text.strip()
        if len(text) < min_len:
            continue
        if is_link_only(text):
            continue
        if title_norm and normalize_text(text) == title_norm:
            continue
        score = parse_number(raw_smiles)
        numeric = 0.0 if score is None else score
        if best_text is None or numeric > best_score:
            best_text = text
            best_score = numeric
    return best_text


def evenly_sample(items, k, seed):
    """Deterministically take k evenly spaced items from a sorted list."""
    n = len(items)
    if k <= 0:
        return []
    if k >= n:
        return list(items)
    step = n / float(k)
    rng = random.Random(seed)
    offset = rng.random() * step if step >= 1.0 else 0.0
    chosen = []
    last_idx = -1
    for i in range(k):
        idx = int(offset + i * step)
        if idx >= n:
            idx = n - 1
        if idx <= last_idx:
            idx = last_idx + 1
        if idx >= n:
            break
        chosen.append(items[idx])
        last_idx = idx
    return chosen


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(manifest_path, out_dir, half_arg, max_queries, min_len):
    if max_queries <= 0:
        raise ValueError("--max-queries must be positive")
    if min_len < 0:
        raise ValueError("--min-len must be non-negative")

    manifest = Path(manifest_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if half_arg == "both":
        halves = ["dev", "test"]
    else:
        halves = [half_arg]
    wanted = set(halves)

    candidates = {half: [] for half in halves}
    library_counts = {half: 0 for half in halves}

    with ExitStack() as stack:
        lib_handles = {}
        for half in halves:
            lib_handles[half] = stack.enter_context(
                (out / f"library_{half}.jsonl").open("w", encoding="utf-8")
            )

        try:
            manifest_f = manifest.open("r", encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"cannot open manifest {manifest}: {exc}") from exc

        with manifest_f:
            for lineno, line in enumerate(manifest_f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{manifest.name}:{lineno}: invalid JSON: {exc}"
                    ) from exc
                if not isinstance(row, dict):
                    raise ValueError(f"{manifest.name}:{lineno}: expected a JSON object")

                half = SPLIT_TO_HALF.get(row.get("split"))
                if half is None or half not in wanted:
                    continue

                mid = row.get("id")
                if not isinstance(mid, str) or not mid:
                    raise ValueError(
                        f"{manifest.name}:{lineno}: missing or invalid id"
                    )

                smiles = row.get("smiles")
                tags = row.get("tags")
                if tags is None:
                    tags = []
                comments = row.get("comments")
                has_comments = isinstance(comments, list) and len(comments) > 0

                lib_row = {
                    "id": mid,
                    "smiles": smiles,
                    "tags": tags,
                    "has_comments": has_comments,
                }
                lib_handles[half].write(
                    json.dumps(lib_row, ensure_ascii=False) + "\n"
                )
                library_counts[half] += 1

                if has_comments:
                    title = row.get("title")
                    if not isinstance(title, str):
                        title = ""
                    situation = pick_top_comment(comments, title, min_len)
                    if situation is not None:
                        candidates[half].append(
                            {
                                "qid": "ctx:" + mid,
                                "split": half,
                                "situation": situation,
                                "gold": [{"id": mid, "rel": 2}],
                                "_id": mid,
                                "_smiles": smiles,
                            }
                        )

    halves_meta = {}
    query_hashes = {}
    any_warning = False

    for half in halves:
        items = candidates[half]
        candidate_count = len(items)
        smiles_available = any(
            parse_number(item["_smiles"]) is not None for item in items
        )

        if smiles_available:
            def sort_key(item):
                num = parse_number(item["_smiles"])
                if num is None:
                    return (1, 0.0, item["_id"])
                return (0, -num, item["_id"])

            items.sort(key=sort_key)
        else:
            items.sort(key=lambda item: item["_id"])

        if len(items) > max_queries:
            items = evenly_sample(items, max_queries, SEED)

        query_rows = [
            {
                "qid": item["qid"],
                "split": item["split"],
                "situation": item["situation"],
                "gold": item["gold"],
            }
            for item in items
        ]

        queries_path = out / f"context_queries_{half}.jsonl"
        with queries_path.open("w", encoding="utf-8") as f:
            for row in query_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        digest = sha256_file(queries_path)
        query_hashes[queries_path.name] = digest
        warnings = []
        if len(query_rows) < 20:
            any_warning = True
            warning = (
                f"warning: {half} half has only {len(query_rows)} usable queries "
                "(< 20)"
            )
            warnings.append(warning)
            print(warning, file=sys.stderr)

        halves_meta[half] = {
            "manifest_split": HALF_TO_SPLIT[half],
            "library_count": library_counts[half],
            "query_candidates": candidate_count,
            "query_count": len(query_rows),
            "queries_sha256": digest,
            "library_file": f"library_{half}.jsonl",
            "queries_file": queries_path.name,
            "warnings": warnings,
        }

    meta = {
        "seed": SEED,
        "manifest_source": manifest.name,
        "max_queries": max_queries,
        "min_len": min_len,
        "halves": halves_meta,
        "query_file_sha256": query_hashes,
    }
    meta_path = out / "FIXTURE_META.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return any_warning


def build_parser():
    parser = argparse.ArgumentParser(
        prog="build_context_fixture.py",
        description="Build deterministic L3 context-to-meme fixtures from a manifest.",
    )
    parser.add_argument("--manifest", required=True, help="manifest JSONL path")
    parser.add_argument("--out-dir", required=True, help="fixture output directory")
    parser.add_argument(
        "--half",
        choices=["dev", "test", "both"],
        default="both",
        help="which half to build (default: both)",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=500,
        help="maximum queries per half (default: 500)",
    )
    parser.add_argument(
        "--min-len",
        type=int,
        default=15,
        help="minimum situation text length (default: 15)",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        build(
            args.manifest,
            args.out_dir,
            args.half,
            args.max_queries,
            args.min_len,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

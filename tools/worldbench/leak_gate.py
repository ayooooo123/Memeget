#!/usr/bin/env python3
"""Fail-closed WorldBench leakage gate.

Checks a frozen candidate manifest against training/corpus indexes:
  * exact SHA-256 duplicate (fail on any match)
  * perceptual hash near duplicate (dHash/pHash hamming <= 8, fail)
  * MobileCLIP/SSCD embedding cosine near duplicate (fail at >= 0.90)
  * gold entity names/aliases in training tags/comments (fail on any exact phrase)
  * benchmark source post ids colliding with training ids (fail)
Optional catalog prototype source indexes are checked with the same rules.

All indexes must be non-empty. A missing or unreadable index fails closed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common  # type: ignore
else:
    from . import common

PHASH_MAX_HAMMING = 8
EMBEDDING_COSINE_MAX = 0.90

_DCT_MATRIX = None


def _dct_matrix(n: int = 32):
    global _DCT_MATRIX
    if _DCT_MATRIX is None:
        import numpy as np

        k = np.arange(n, dtype=np.float32)[:, None]
        i = np.arange(n, dtype=np.float32)[None, :]
        mat = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(1.0 / (2.0 * n))
        mat[0, :] *= np.sqrt(2.0)
        _DCT_MATRIX = mat
    return _DCT_MATRIX


def phash_image(path: Path) -> int:
    """64-bit perceptual hash (DCT of 32x32 grayscale, 8x8 low frequencies excluding DC)."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        arr = np.asarray(image, dtype=np.float32)
    mat = _dct_matrix(32)
    low = mat @ arr @ mat.T
    block = low[:8, :8].copy()
    # Exclude the DC coefficient from the median threshold.
    vals = block.flatten()[1:]
    median = float(np.median(vals))
    bits = 0
    for idx, value in enumerate(block.flatten()):
        if idx == 0:
            continue
        if value > median:
            bits |= 1 << (idx - 1)
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def load_sha_index(path: Path) -> dict[str, str]:
    index: dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 1)
            digest = parts[0].strip().lower()
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"{path}:{line_no}: invalid sha256")
            index.setdefault(digest, parts[1].strip() if len(parts) > 1 else "")
    if not index:
        raise ValueError(f"{path}: empty SHA index")
    return index


def load_phash_index(path: Path) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 1)
            raw = parts[0].strip().lower()
            if len(raw) != 16 or any(c not in "0123456789abcdef" for c in raw):
                raise ValueError(f"{path}:{line_no}: invalid 64-bit pHash hex")
            out.append((int(raw, 16), parts[1].strip() if len(parts) > 1 else ""))
    if not out:
        raise ValueError(f"{path}: empty pHash index")
    return out


def load_embeddings(path: Path) -> tuple[list[str], "object"]:
    import numpy as np

    data = np.load(path, allow_pickle=True)
    if "ids" not in data:
        raise ValueError(f"{path}: missing ids array")
    ids = [str(x) for x in data["ids"].tolist()]
    vec_key = None
    for key in ("image", "vectors", "X", "embeddings"):
        if key in data:
            vec_key = key
            break
    if vec_key is None:
        raise ValueError(f"{path}: missing vector array (image/vectors/X/embeddings)")
    vecs = np.asarray(data[vec_key], dtype=np.float32)
    if vecs.ndim != 2 or len(vecs) != len(ids):
        raise ValueError(f"{path}: vector shape {vecs.shape} does not match {len(ids)} ids")
    if not np.isfinite(vecs).all():
        raise ValueError(f"{path}: non-finite vectors")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError(f"{path}: zero vector")
    vecs = vecs / norms
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate ids")
    return ids, vecs


class TextCorpus:
    def __init__(self, tags: set[str], blob: str, ids: set[str]):
        self.tags = tags
        self.blob = " " + blob + " "
        self.ids = ids

    def phrase_hit(self, phrase: str) -> bool:
        n = common.normalize_name(phrase)
        if not n:
            return False
        if n in self.tags:
            return True
        return f" {n} " in self.blob


def load_text_corpus(path: Path) -> TextCorpus:
    tags: set[str] = set()
    chunks: list[str] = []
    ids: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if isinstance(row.get("id"), str):
                ids.add(row["id"].strip().lower())
            for key in ("raw_tags", "tags"):
                for value in row.get(key) or []:
                    n = common.normalize_name(value)
                    if n:
                        tags.add(n)
            for key in ("comments",):
                for value in row.get(key) or []:
                    if isinstance(value, dict):
                        value = value.get("text") or value.get("body") or ""
                    n = common.normalize_name(value)
                    if n:
                        chunks.append(n)
            for key in ("title", "caption", "ocr", "text"):
                value = row.get(key)
                if isinstance(value, str):
                    n = common.normalize_name(value)
                    if n:
                        chunks.append(n)
    if not tags and not chunks:
        raise ValueError(f"{path}: training text corpus is empty")
    return TextCorpus(tags, " ".join(chunks), ids)


def check_embeddings(manifest_ids: list[str], bench_path: Path, train_path: Path, threshold: float = EMBEDDING_COSINE_MAX) -> dict:
    import numpy as np

    b_ids, b_vecs = load_embeddings(bench_path)
    t_ids, t_vecs = load_embeddings(train_path)
    if b_vecs.shape[1] != t_vecs.shape[1]:
        raise ValueError(f"embedding dimension mismatch: bench {b_vecs.shape[1]} vs train {t_vecs.shape[1]}")
    b_index = {item_id: i for i, item_id in enumerate(b_ids)}
    missing = [item_id for item_id in manifest_ids if item_id not in b_index]
    if missing:
        raise ValueError(f"benchmark embeddings missing {len(missing)} manifest ids")
    order = [b_index[item_id] for item_id in manifest_ids]
    scores = b_vecs[order] @ t_vecs.T
    max_per_item = scores.max(axis=1)
    arg = scores.argmax(axis=1)
    violations = []
    for i, item_id in enumerate(manifest_ids):
        if float(max_per_item[i]) >= threshold:
            violations.append({
                "id": item_id,
                "cosine": round(float(max_per_item[i]), 6),
                "train_id": t_ids[int(arg[i])],
            })
    return {
        "checked": len(manifest_ids),
        "max_cosine": round(float(max_per_item.max()), 6) if len(max_per_item) else 0.0,
        "threshold": threshold,
        "violations": violations,
    }


def check_manifest(
    rows: list[dict],
    images_root: Path,
    train_shas: dict[str, str],
    train_phashes: list[tuple[int, str]],
    train_text: TextCorpus,
    train_embeddings: tuple[list[str], object],
    bench_embeddings: tuple[list[str], object] | None = None,
    catalog_shas: dict[str, str] | None = None,
    catalog_phashes: list[tuple[int, str]] | None = None,
    catalog_embeddings: tuple[list[str], object] | None = None,
) -> dict:
    """Run every leakage check; returns a machine-readable report with passed bool."""
    if not train_shas:
        raise ValueError("empty training SHA index")
    if not train_phashes:
        raise ValueError("training pHash index is empty")
    if not train_embeddings[0]:
        raise ValueError("training embedding index is empty")
    failures: list[str] = []
    exact_matches = []
    phash_matches = []
    text_matches = []
    source_matches = []
    actual_shas = {}
    for row in rows:
        item_id = row["id"]
        image_path = Path(images_root) / row["image"]
        if not image_path.is_file():
            raise ValueError(f"missing image for {item_id}: {row['image']}")
        actual = common.sha256_file(image_path)
        declared = row.get("image_sha256")
        if declared and actual != declared:
            failures.append(f"manifest image_sha256 mismatch for {item_id}")
        actual_shas[item_id] = actual
        if actual in train_shas:
            exact_matches.append({"id": item_id, "train_source": train_shas[actual]})
            failures.append(f"exact training image duplicate: {item_id}")
        if catalog_shas and actual in catalog_shas:
            exact_matches.append({"id": item_id, "catalog_source": catalog_shas[actual]})
            failures.append(f"exact catalog prototype duplicate: {item_id}")
        bits = phash_image(image_path)
        nearest = min((hamming(bits, ph), ph, label) for ph, label in train_phashes)
        if nearest[0] <= PHASH_MAX_HAMMING:
            phash_matches.append({"id": item_id, "hamming": nearest[0], "train_source": nearest[2]})
            failures.append(f"perceptual hash near duplicate: {item_id} hamming={nearest[0]}")
        if catalog_phashes:
            nearest_c = min((hamming(bits, ph), ph, label) for ph, label in catalog_phashes)
            if nearest_c[0] <= PHASH_MAX_HAMMING:
                phash_matches.append({"id": item_id, "hamming": nearest_c[0], "catalog_source": nearest_c[2]})
                failures.append(f"catalog perceptual hash near duplicate: {item_id} hamming={nearest_c[0]}")
        source = row.get("source") or {}
        post_id = str(source.get("post_id") or "").strip().lower()
        if post_id and post_id in train_text.ids:
            source_matches.append({"id": item_id, "post_id": post_id})
            failures.append(f"source post id collides with training corpus: {item_id}")
        if row.get("known"):
            gold = row.get("gold") or {}
            names = [gold.get("entity_name")] + list(gold.get("aliases") or [])
            for name in names:
                if train_text.phrase_hit(name):
                    text_matches.append({"id": item_id, "entity_phrase": name})
                    failures.append(f"gold entity phrase appears in training text: {item_id}")
            for key in ("entity_id",):
                value = str(gold.get(key) or "").strip().lower()
                if value and value in train_text.ids:
                    source_matches.append({"id": item_id, "entity_id": value})
                    failures.append(f"gold entity id collides with training ids: {item_id}")

    # Embedding near-duplicate checks.
    def embedding_check(bench_ids, bench_vecs, train_ids, train_vecs, threshold, label):
        import numpy as np

        if bench_vecs.shape[1] != train_vecs.shape[1]:
            raise ValueError(f"{label} embedding dimension mismatch")
        b_index = {item_id: i for i, item_id in enumerate(bench_ids)}
        missing = [str(r["id"]) for r in rows if str(r["id"]) not in b_index]
        if missing:
            raise ValueError(f"{label} benchmark embeddings missing {len(missing)} manifest ids")
        order = [b_index[str(r["id"])] for r in rows]
        scores = bench_vecs[order] @ train_vecs.T
        max_per_item = scores.max(axis=1)
        arg = scores.argmax(axis=1)
        violations = []
        for i, row in enumerate(rows):
            if float(max_per_item[i]) >= threshold:
                violations.append({
                    "id": row["id"],
                    "cosine": round(float(max_per_item[i]), 6),
                    "train_id": train_ids[int(arg[i])],
                })
        return violations, float(max_per_item.max()) if len(max_per_item) else 0.0

    if bench_embeddings is None:
        raise ValueError("benchmark embeddings are required for the leak gate")
    train_ids, train_vecs = train_embeddings
    bench_ids, bench_vecs = bench_embeddings
    emb_violations, max_cos = embedding_check(
        bench_ids, bench_vecs, train_ids, train_vecs, EMBEDDING_COSINE_MAX, "training"
    )
    for v in emb_violations:
        failures.append(f"embedding near duplicate: {v['id']} cosine={v['cosine']}")
    catalog_emb_violations = []
    if catalog_embeddings is not None:
        c_ids, c_vecs = catalog_embeddings
        catalog_emb_violations, _ = embedding_check(
            bench_ids, bench_vecs, c_ids, c_vecs, EMBEDDING_COSINE_MAX, "catalog"
        )
        for v in catalog_emb_violations:
            failures.append(f"catalog embedding near duplicate: {v['id']} cosine={v['cosine']}")

    return {
        "passed": len(failures) == 0,
        "checks": {
            "exact_sha256": {"checked": len(rows), "violations": exact_matches},
            "perceptual_hash": {
                "checked": len(rows), "threshold_hamming": PHASH_MAX_HAMMING, "violations": phash_matches,
            },
            "embedding_cosine": {
                "checked": len(rows), "threshold_cosine": EMBEDDING_COSINE_MAX,
                "max_cosine": round(max_cos, 6), "violations": emb_violations,
                "catalog_violations": catalog_emb_violations,
            },
            "gold_text": {"violations": text_matches},
            "source_ids": {"violations": source_matches},
            "catalog_sources_checked": bool(
                catalog_shas or catalog_phashes or catalog_embeddings is not None
            ),
        },
        "counts": {
            "items": len(rows),
            "train_sha_entries": len(train_shas),
            "train_phash_entries": len(train_phashes),
            "train_embedding_rows": len(train_ids),
        },
        "failures": failures,
        "actual_image_sha256": actual_shas,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--images-root", required=True, type=Path)
    ap.add_argument("--train-manifest", required=True, type=Path)
    ap.add_argument("--train-shas", required=True, type=Path)
    ap.add_argument("--train-phash", required=True, type=Path)
    ap.add_argument("--train-embeddings", required=True, type=Path)
    ap.add_argument("--bench-embeddings", required=True, type=Path)
    ap.add_argument("--catalog-shas", type=Path, default=None)
    ap.add_argument("--catalog-phash", type=Path, default=None)
    ap.add_argument("--catalog-embeddings", type=Path, default=None)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    try:
        rows = common.load_jsonl(args.manifest)
        train_shas = load_sha_index(args.train_shas)
        train_phashes = load_phash_index(args.train_phash)
        train_text = load_text_corpus(args.train_manifest)
        train_embeddings = load_embeddings(args.train_embeddings)
        bench_embeddings = load_embeddings(args.bench_embeddings)
        report = check_manifest(
            rows, args.images_root, train_shas, train_phashes, train_text, train_embeddings,
            bench_embeddings=bench_embeddings,
            catalog_shas=load_sha_index(args.catalog_shas) if args.catalog_shas else None,
            catalog_phashes=load_phash_index(args.catalog_phash) if args.catalog_phash else None,
            catalog_embeddings=load_embeddings(args.catalog_embeddings) if args.catalog_embeddings else None,
        )
    except (ValueError, OSError, KeyError) as exc:
        report = {"passed": False, "error": str(exc)}
        args.out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"LEAK_GATE_FAILED error={exc}", file=sys.stderr)
        return 2
    # The raw image hashes are useful to the caller but not part of the compact report.
    report.pop("actual_image_sha256", None)
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    status = "PASSED" if report.get("passed") else "FAILED"
    print(f"LEAK_GATE_{status} failures={len(report.get('failures', []))}")
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())

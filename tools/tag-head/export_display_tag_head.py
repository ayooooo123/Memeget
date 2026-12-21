"""Export a Memeget linear display tag head (head.pt + head.json + vocab.json) to a compact MGTH v1 binary asset.

Binary layout (big-endian):
  - magic: int32 = 0x4D475448 ('MGTH')
  - version: int32 = 1
  - num_labels: int32
  - dim: int32 (512)
  - num_categories: int32 (1..256)
  - categories: num_categories x (uint16 utf8_len + utf8 bytes), sorted lexicographically
  - labels: num_labels x (uint16 utf8_len + utf8 bytes + uint8 category_idx)
  - scales: num_labels x float32 (per-row symmetric INT8 scale = max(|W_row|) / 127.0)
  - biases: num_labels x float32
  - weights: (num_labels * dim) x int8, row-major, round(W_row / scale) clipped to [-127, 127]
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

MAGIC = 0x4D475448  # 'MGTH'
VERSION = 1
EXPECTED_DIM = 512


def load_linear_head(head_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    meta = json.loads((head_dir / "head.json").read_text(encoding="utf-8"))
    if meta.get("arch") != "linear":
        raise ValueError(f"Expected linear arch, got {meta.get('arch')!r}")
    dim = int(meta["dim"])
    if dim != EXPECTED_DIM:
        raise ValueError(f"Expected dim={EXPECTED_DIM}, got {dim}")
    labels = [str(x) for x in meta["labels"]]
    if not labels:
        raise ValueError("head.json contains no labels")

    state = torch.load(head_dir / "head.pt", map_location="cpu", weights_only=True)
    weight = state["weight"].detach().cpu().numpy().astype(np.float32, copy=False)
    bias = state["bias"].detach().cpu().numpy().astype(np.float32, copy=False)
    if weight.shape != (len(labels), dim):
        raise ValueError(f"Weight shape {weight.shape} != ({len(labels)}, {dim})")
    if bias.shape != (len(labels),):
        raise ValueError(f"Bias shape {bias.shape} != ({len(labels)},)")
    return weight, bias, labels, meta


def load_category_map(vocab_path: Path | None) -> dict[str, str]:
    if vocab_path is None or not vocab_path.is_file():
        return {}
    doc = json.loads(vocab_path.read_text(encoding="utf-8"))
    return {str(entry["label"]): str(entry.get("category") or "topic") for entry in doc.get("labels", [])}


def quantize_per_row_int8(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    max_abs = np.max(np.abs(weight), axis=1)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(weight / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def write_mgth_v1(
    out_path: Path,
    labels: list[str],
    categories: list[str],
    scales: np.ndarray,
    biases: np.ndarray,
    weights_i8: np.ndarray,
) -> int:
    num_labels, dim = weights_i8.shape
    if len(labels) != num_labels or len(categories) != num_labels:
        raise ValueError("labels, categories, and weights row counts must match")
    if scales.shape != (num_labels,) or biases.shape != (num_labels,):
        raise ValueError("scales and biases must match num_labels")

    palette = sorted(set(categories))
    if not (1 <= len(palette) <= 256):
        raise ValueError(f"Category palette size must be in 1..256, got {len(palette)}")
    cat_to_idx = {cat: idx for idx, cat in enumerate(palette)}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack(">iiiii", MAGIC, VERSION, num_labels, dim, len(palette)))
        for cat in palette:
            raw = cat.encode("utf-8")
            if len(raw) > 65535:
                raise ValueError(f"Category string too long: {cat!r}")
            f.write(struct.pack(">H", len(raw)))
            f.write(raw)
        for label, cat in zip(labels, categories):
            raw = label.encode("utf-8")
            if len(raw) > 65535:
                raise ValueError(f"Label string too long: {label!r}")
            f.write(struct.pack(">H", len(raw)))
            f.write(raw)
            f.write(struct.pack(">B", cat_to_idx[cat]))
        f.write(np.ascontiguousarray(scales, dtype=">f4").tobytes())
        f.write(np.ascontiguousarray(biases, dtype=">f4").tobytes())
        f.write(np.ascontiguousarray(weights_i8, dtype=np.int8).tobytes())

    return out_path.stat().st_size


def read_mgth_v1(bin_path: Path) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray]:
    data = bin_path.read_bytes()
    pos = 0
    magic, version, num_labels, dim, num_categories = struct.unpack_from(">iiiii", data, pos)
    pos += 20
    if magic != MAGIC:
        raise ValueError(f"Invalid MGTH magic: 0x{magic:08x}")
    if version != VERSION:
        raise ValueError(f"Unsupported MGTH version: {version}")

    palette: list[str] = []
    for _ in range(num_categories):
        (length,) = struct.unpack_from(">H", data, pos)
        pos += 2
        palette.append(data[pos : pos + length].decode("utf-8"))
        pos += length

    labels: list[str] = []
    categories: list[str] = []
    for _ in range(num_labels):
        (length,) = struct.unpack_from(">H", data, pos)
        pos += 2
        labels.append(data[pos : pos + length].decode("utf-8"))
        pos += length
        (cat_idx,) = struct.unpack_from(">B", data, pos)
        pos += 1
        categories.append(palette[cat_idx])

    scales = np.frombuffer(data, dtype=">f4", count=num_labels, offset=pos).astype(np.float32)
    pos += num_labels * 4
    biases = np.frombuffer(data, dtype=">f4", count=num_labels, offset=pos).astype(np.float32)
    pos += num_labels * 4
    weights_i8 = np.frombuffer(data, dtype=np.int8, count=num_labels * dim, offset=pos).reshape(num_labels, dim)
    pos += num_labels * dim
    if pos != len(data):
        raise ValueError(f"Trailing bytes in {bin_path}: consumed {pos} of {len(data)}")
    return labels, categories, scales, biases, weights_i8


def verify_parity(
    bin_path: Path,
    weight_fp32: np.ndarray,
    bias_fp32: np.ndarray,
    labels: list[str],
    data_dir: Path,
    split: str,
    top_k: int,
) -> dict[str, float | int]:
    r_labels, _, r_scales, r_biases, r_weights = read_mgth_v1(bin_path)
    if r_labels != labels:
        raise ValueError("Round-trip label mismatch")

    manifest = [
        json.loads(line)
        for line in (data_dir / "manifest.jsonl").open(encoding="utf-8")
        if line.strip()
    ]
    rows = [r for r in manifest if r.get("split") == split]
    with np.load(data_dir / "features.npz", allow_pickle=True) as z:
        feat_ids = z["ids"]
        feat_x = z["X"]
        id_to_row = {str(item_id): idx for idx, item_id in enumerate(feat_ids)}
        x = np.asarray([feat_x[id_to_row[r["id"]]] for r in rows], dtype=np.float32)

    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(norms, 1e-12)

    logits_fp32 = x @ weight_fp32.T + bias_fp32[None, :]
    probs_fp32 = 1.0 / (1.0 + np.exp(-np.clip(logits_fp32, -40.0, 40.0)))
    top_fp32 = np.argsort(-probs_fp32, axis=1, kind="stable")[:, :top_k]

    logits_q = (x @ r_weights.astype(np.float32).T) * r_scales[None, :] + r_biases[None, :]
    probs_q = 1.0 / (1.0 + np.exp(-np.clip(logits_q, -40.0, 40.0)))
    top_q = np.argsort(-probs_q, axis=1, kind="stable")[:, :top_k]

    def recall(top_idx: np.ndarray) -> float:
        hits = 0
        total = 0
        for row, pred in zip(rows, top_idx):
            gt = set(row.get("tags", []))
            if not gt:
                continue
            hits += len(gt & {labels[j] for j in pred})
            total += len(gt)
        return hits / total if total else 0.0

    return {
        "items": len(rows),
        "top1_exact": float(np.mean(top_fp32[:, 0] == top_q[:, 0])),
        "topk_exact_order": float(np.mean(np.all(top_fp32 == top_q, axis=1))),
        "topk_exact_set": float(np.mean([set(a) == set(b) for a, b in zip(top_fp32, top_q)])),
        "topk_mean_overlap": float(np.mean([len(set(a) & set(b)) / top_k for a, b in zip(top_fp32, top_q)])),
        "max_prob_abs_err": float(np.max(np.abs(probs_fp32 - probs_q))),
        "mean_prob_abs_err": float(np.mean(np.abs(probs_fp32 - probs_q))),
        "recall_fp32": recall(top_fp32),
        "recall_quant": recall(top_q),
    }


def emit_golden(
    golden_path: Path,
    labels: list[str],
    categories: list[str],
    scales: np.ndarray,
    biases: np.ndarray,
    weights_i8: np.ndarray,
    top_k: int,
) -> None:
    rng = np.random.default_rng(20261221)
    dim = weights_i8.shape[1]
    probes = [
        rng.standard_normal(dim).astype(np.float32),
        rng.standard_normal(dim).astype(np.float32) * 3.5,
        np.cos(np.arange(dim, dtype=np.float32) * 0.17).astype(np.float32),
    ]
    cases = []
    for vec in probes:
        unit = vec / max(float(np.linalg.norm(vec)), 1e-12)
        logits = (weights_i8.astype(np.float32) @ unit) * scales + biases
        order = np.argsort(-logits, kind="stable")[:top_k]
        expected = [
            {
                "label": labels[int(idx)],
                "category": categories[int(idx)],
                "score": float(1.0 / (1.0 + np.exp(-np.clip(logits[int(idx)], -40.0, 40.0)))),
            }
            for idx in order
        ]
        cases.append({"vector": [float(v) for v in vec], "top": expected})
    golden_path.parent.mkdir(parents=True, exist_ok=True)
    golden_path.write_text(json.dumps({"k": top_k, "cases": cases}, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a Memeget linear display tag head to MGTH v1 binary format.")
    parser.add_argument("--head-dir", type=Path, required=True, help="Directory holding head.pt and head.json")
    parser.add_argument("--vocab", type=Path, default=None, help="Optional vocab.json providing label categories")
    parser.add_argument("--out", type=Path, required=True, help="Output path for display_tag_head.bin")
    parser.add_argument("--verify-data", type=Path, default=None, help="Optional data dir with features.npz + manifest.jsonl")
    parser.add_argument("--emit-golden", type=Path, default=None, help="Optional JSON golden path for cross-runtime parity tests")
    parser.add_argument("--split", default="val", help="Manifest split to verify against (default: val)")
    parser.add_argument("--k", type=int, default=5, help="Top-k tags to compare during parity verification (default: 5)")
    args = parser.parse_args()

    weight, bias, labels, _ = load_linear_head(args.head_dir)
    cat_map = load_category_map(args.vocab)
    categories = [cat_map.get(lbl, "topic") for lbl in labels]

    weights_i8, scales = quantize_per_row_int8(weight)
    size_bytes = write_mgth_v1(args.out, labels, categories, scales, bias, weights_i8)

    # Round-trip structural validation
    r_labels, r_cats, r_scales, r_biases, r_weights = read_mgth_v1(args.out)
    assert r_labels == labels
    assert r_cats == categories
    assert np.array_equal(r_scales, scales)
    assert np.array_equal(r_biases, bias)
    assert np.array_equal(r_weights, weights_i8)

    print(
        f"Exported {args.out} ({size_bytes:,} bytes / {size_bytes / (1024 * 1024):.2f} MiB): "
        f"{len(labels)} labels x {weight.shape[1]} dim, {len(set(categories))} categories"
    )

    if args.verify_data is not None:
        metrics = verify_parity(args.out, weight, bias, labels, args.verify_data, args.split, args.k)
        print(json.dumps(metrics, indent=2))
    if args.emit_golden is not None:
        emit_golden(args.emit_golden, r_labels, r_cats, r_scales, r_biases, r_weights, args.k)
        print(f"Wrote golden parity fixture to {args.emit_golden}")


if __name__ == "__main__":
    main()

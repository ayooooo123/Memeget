#!/usr/bin/env python3
"""Build the downloadable scaled Atlas v2 pack within the frozen byte budget.

Container: one deterministic ZIP file with canonical manifest, gzip-9 Atlas v2 cards,
1-bit visual signatures for every entity, int8 prototypes for the head 20k entities and
4-bit prototypes for the next 30k entities (plan section 1.4). Total <= 35,000,000 bytes
and cards gzip <= 8,000,000 bytes. No raw images, research corpora or TMDB data are read.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from atlas_v2 import (
    assert_shippable_pack,
    canonical_json,
    cards_v2,
    load_realm_rules,
    resolve_surface_conflicts,
    validate_pack,
)
from wikidata import Entry, load_entries

PACK_FORMAT = "memeget-atlas-pack-v2"
PACK_VERSION = 2
DIM = 512
DEFAULT_HEAD = 20_000
DEFAULT_MID = 30_000
MAX_PACK_BYTES = 35_000_000
MAX_TEXT_GZ_BYTES = 8_000_000
KIND_ORDER = ("person", "character", "work", "event", "phrase", "format", "brand", "other")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize(vecs: np.ndarray) -> np.ndarray:
    x = np.asarray(vecs, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != DIM:
        raise ValueError(f"prototype vectors must be (N, {DIM}), got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("prototype vectors contain non-finite values")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("prototype vector has zero norm")
    return (x / norms).astype(np.float32, copy=False)


def quantize_int8(vecs: np.ndarray) -> tuple[bytes, bytes]:
    v = _normalize(vecs)
    scales = np.max(np.abs(v), axis=1).astype(np.float32)
    scales[scales == 0] = 1.0
    codes = np.clip(np.rint(v / scales[:, None] * 127.0), -127, 127).astype(np.int8)
    return codes.tobytes(), scales.astype("<f2").tobytes()


def dequantize_int8(codes: bytes, scales: bytes, rows: int) -> np.ndarray:
    q = np.frombuffer(codes, dtype=np.int8).reshape(rows, DIM).astype(np.float32)
    s = np.frombuffer(scales, dtype="<f2").astype(np.float32)
    return _normalize(q * s[:, None] / 127.0)


def quantize_int4(vecs: np.ndarray) -> tuple[bytes, bytes]:
    v = _normalize(vecs)
    scales = np.max(np.abs(v), axis=1).astype(np.float32)
    scales[scales == 0] = 1.0
    q = np.clip(np.rint(v / scales[:, None] * 7.0), -7, 7).astype(np.int8)
    nibbles = (q & 0x0F).astype(np.uint8)
    packed = nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)
    return packed.tobytes(), scales.astype("<f2").tobytes()


def dequantize_int4(codes: bytes, scales: bytes, rows: int) -> np.ndarray:
    packed = np.frombuffer(codes, dtype=np.uint8).reshape(rows, DIM // 2)
    lo = packed & 0x0F
    hi = packed >> 4
    nib = np.empty((rows, DIM), dtype=np.uint8)
    nib[:, 0::2] = lo
    nib[:, 1::2] = hi
    q = nib.astype(np.int8)
    q[q >= 8] -= 16
    s = np.frombuffer(scales, dtype="<f2").astype(np.float32)
    return _normalize(q.astype(np.float32) * s[:, None] / 7.0)


def pack_signs(vecs: np.ndarray) -> bytes:
    v = _normalize(vecs)
    bits = (v >= 0).astype(np.uint8)
    return np.packbits(bits, axis=1, bitorder="little").tobytes()


def unpack_signs(raw: bytes, rows: int) -> np.ndarray:
    packed = np.frombuffer(raw, dtype=np.uint8).reshape(rows, DIM // 8)
    bits = np.unpackbits(packed, axis=1, bitorder="little")
    return bits.astype(np.float32) * 2.0 - 1.0


def _zip_bytes(manifest: dict, sections: dict[str, bytes]) -> bytes:
    names = ["manifest.json"] + sorted(sections)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for name in names:
            data = json.dumps(manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8") if name == "manifest.json" else sections[name]
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o644 << 16
            info.create_system = 3
            z.writestr(info, data)
    return buf.getvalue()


def build_pack(
    entries: list[Entry],
    vectors_by_qid: dict[str, np.ndarray],
    *,
    rules: dict | None = None,
    prompt_meta: dict | None = None,
    head_max: int = DEFAULT_HEAD,
    mid_max: int = DEFAULT_MID,
    max_pack_bytes: int = MAX_PACK_BYTES,
    max_text_gz_bytes: int = MAX_TEXT_GZ_BYTES,
) -> bytes:
    kept, dropped = resolve_surface_conflicts(list(entries))
    cards_pack = cards_v2(kept, rules or load_realm_rules())
    assert_shippable_pack(cards_pack)
    kind_rank = {k: i for i, k in enumerate(KIND_ORDER)}
    cards_pack["entities"].sort(
        key=lambda c: (kind_rank.get(str(c.get("kind", "")), 99), str(c.get("name", "")).casefold(), str(c.get("id", "")))
    )
    if validate_pack(cards_pack):
        raise ValueError("cards pack validation failed")
    ordered_qids = []
    for card in cards_pack["entities"]:
        cid = str(card["id"])
        ordered_qids.append(cid.split(":", 1)[1] if cid.startswith("wikidata:") else cid)
    missing = [q for q in ordered_qids if q not in vectors_by_qid]
    if missing:
        raise ValueError(f"missing prototype vectors for {len(missing)} entities, first={missing[0]}")
    vecs = _normalize(np.stack([vectors_by_qid[q] for q in ordered_qids]))
    n = len(ordered_qids)
    head_n = min(head_max, n)
    mid_n = min(mid_max, max(0, n - head_n))
    tail_n = n - head_n - mid_n

    cards_json = canonical_json(cards_pack).encode("utf-8")
    cards_gz = gzip.compress(cards_json, compresslevel=9, mtime=0)
    if len(cards_gz) > max_text_gz_bytes:
        raise ValueError(f"cards gzip {len(cards_gz)} exceeds text budget {max_text_gz_bytes}")

    signs = pack_signs(vecs)
    int8_codes, int8_scales = quantize_int8(vecs[:head_n]) if head_n else (b"", b"")
    mid_vecs = vecs[head_n : head_n + mid_n]
    int4_codes, int4_scales = quantize_int4(mid_vecs) if mid_n else (b"", b"")

    attribution = {
        "sources": [
            {
                "source": "wikidata",
                "license": "CC0",
                "url": "https://www.wikidata.org/",
                "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
            }
        ],
        "prototype_space": "MobileCLIP-S2 text space (open_clip reference encoder)",
        "raw_images_included": False,
        "research_corpora_included": False,
        "tmdb_included": False,
        "prompt_meta": {k: v for k, v in (prompt_meta or {}).items() if k in ("encoder", "prompt_style", "entries")},
    }
    attribution_bytes = json.dumps(attribution, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    sections = {
        "cards.json.gz": cards_gz,
        "signs.bin": signs,
        "int8.bin": int8_codes,
        "int8-scales.bin": int8_scales,
        "int4.bin": int4_codes,
        "int4-scales.bin": int4_scales,
        "attribution.json": attribution_bytes,
    }
    manifest = {
        "format": PACK_FORMAT,
        "version": PACK_VERSION,
        "dim": DIM,
        "entity_count": n,
        "kept_from_entries": len(kept),
        "dropped_surface_conflicts": len(dropped),
        "layers": {"head_int8": head_n, "mid_int4": mid_n, "tail_binary": tail_n},
        "cards": {
            "file": "cards.json.gz",
            "json_bytes": len(cards_json),
            "compressed_bytes": len(cards_gz),
            "sha256": _sha256(cards_json),
            "compressed_sha256": _sha256(cards_gz),
        },
        "binary": {"file": "signs.bin", "bits": DIM, "row_bytes": DIM // 8, "bytes": len(signs), "sha256": _sha256(signs)},
        "int8": {
            "file": "int8.bin",
            "scales_file": "int8-scales.bin",
            "rows": head_n,
            "bytes": len(int8_codes),
            "scales_bytes": len(int8_scales),
            "sha256": _sha256(int8_codes),
            "scales_sha256": _sha256(int8_scales),
        },
        "int4": {
            "file": "int4.bin",
            "scales_file": "int4-scales.bin",
            "rows": mid_n,
            "bytes": len(int4_codes),
            "scales_bytes": len(int4_scales),
            "sha256": _sha256(int4_codes),
            "scales_sha256": _sha256(int4_scales),
        },
        "attribution": {"file": "attribution.json", "sha256": _sha256(attribution_bytes)},
        "license": {"source": "wikidata", "license": "CC0", "fail_closed": True},
        "budget": {"max_pack_bytes": max_pack_bytes, "max_text_gz_bytes": max_text_gz_bytes},
    }
    data = _zip_bytes(manifest, sections)
    if len(data) > max_pack_bytes:
        raise ValueError(f"pack {len(data)} bytes exceeds budget {max_pack_bytes}")
    return data


def read_pack(data: bytes) -> dict:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        manifest = json.loads(z.read("manifest.json"))
        if manifest.get("format") != PACK_FORMAT or manifest.get("version") != PACK_VERSION:
            raise ValueError("bad pack format/version")
        sections = {name: z.read(name) for name in z.namelist() if name != "manifest.json"}
    checks = {
        "cards.json.gz": manifest["cards"]["compressed_sha256"],
        "signs.bin": manifest["binary"]["sha256"],
        "int8.bin": manifest["int8"]["sha256"],
        "int8-scales.bin": manifest["int8"]["scales_sha256"],
        "int4.bin": manifest["int4"]["sha256"],
        "int4-scales.bin": manifest["int4"]["scales_sha256"],
        "attribution.json": manifest["attribution"]["sha256"],
    }
    for name, expected in checks.items():
        if _sha256(sections[name]) != expected:
            raise ValueError(f"pack section checksum mismatch: {name}")
    cards_bytes = gzip.decompress(sections["cards.json.gz"])
    if _sha256(cards_bytes) != manifest["cards"]["sha256"]:
        raise ValueError("cards json checksum mismatch")
    cards = json.loads(cards_bytes)
    if validate_pack(cards):
        raise ValueError("pack cards invalid")
    return {"manifest": manifest, "cards": cards, "sections": sections}


def load_pack(data: bytes) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    """Return (manifest, cards_pack, full_vectors_for_head_mid, signs) for scoring."""
    root = read_pack(data)
    manifest, cards, sections = root["manifest"], root["cards"], root["sections"]
    n = manifest["entity_count"]
    head_n = manifest["layers"]["head_int8"]
    mid_n = manifest["layers"]["mid_int4"]
    head = dequantize_int8(sections["int8.bin"], sections["int8-scales.bin"], head_n) if head_n else np.zeros((0, DIM), dtype=np.float32)
    mid = dequantize_int4(sections["int4.bin"], sections["int4-scales.bin"], mid_n) if mid_n else np.zeros((0, DIM), dtype=np.float32)
    signs = unpack_signs(sections["signs.bin"], n)
    return manifest, cards, np.vstack([head, mid]), signs


def score_pack(pack: tuple[dict, dict, np.ndarray, np.ndarray], queries: np.ndarray) -> np.ndarray:
    """Cosine-like scores for query vectors against all entities in pack order."""
    manifest, cards, quantized, signs = pack
    q = _normalize(queries)
    n = manifest["entity_count"]
    head_n = manifest["layers"]["head_int8"]
    mid_n = manifest["layers"]["mid_int4"]
    qmid = q @ quantized.T if len(quantized) else np.zeros((len(q), 0), dtype=np.float32)
    out = np.empty((len(q), n), dtype=np.float32)
    out[:, : head_n + mid_n] = qmid
    tail_start = head_n + mid_n
    if tail_start < n:
        qsign = np.where(q >= 0, np.float32(1.0), np.float32(-1.0))
        sign_corr = (qsign @ signs[tail_start:].T) / float(DIM)
        out[:, tail_start:] = np.sin(0.5 * np.pi * sign_corr)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--entries", type=Path, required=True)
    ap.add_argument("--vectors", type=Path, required=True)
    ap.add_argument("--rules", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    entries = load_entries(args.entries)
    z = np.load(args.vectors, allow_pickle=True)
    ids = [str(x) for x in z["ids"]]
    vecs = np.asarray(z["vecs"], dtype=np.float32)
    if len(ids) != len(vecs):
        raise SystemExit("vector ids/vecs length mismatch")
    vectors_by_qid = {qid: vecs[i] for i, qid in enumerate(ids)}
    prompt_meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    rules = load_realm_rules(args.rules) if args.rules else None
    data = build_pack(entries, vectors_by_qid, rules=rules, prompt_meta=prompt_meta)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    manifest = read_pack(data)["manifest"]
    print(
        json.dumps(
            {
                "bytes": len(data),
                "sha256": _sha256(data),
                "entities": manifest["entity_count"],
                "layers": manifest["layers"],
                "cards_gzip_bytes": manifest["cards"]["compressed_bytes"],
                "cards_json_bytes": manifest["cards"]["json_bytes"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

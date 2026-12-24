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
DEFAULT_HADAMARD_SEED = 2026
DEFAULT_HADAMARD_CLIP_RMS = 2.5
MAX_PACK_BYTES = 35_000_000
MAX_TEXT_GZ_BYTES = 8_000_000
KIND_ORDER = ("person", "character", "work", "event", "phrase", "format", "brand", "other")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize(vecs: np.ndarray, dim: int | None = DIM) -> np.ndarray:
    x = np.asarray(vecs, dtype=np.float32)
    if x.ndim != 2 or (dim is not None and x.shape[1] != dim) or x.shape[1] == 0:
        raise ValueError(f"prototype vectors must be (N, {dim}), got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("prototype vectors contain non-finite values")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("prototype vector has zero norm")
    return (x / norms).astype(np.float32, copy=False)


def _largest_pow2_divisor(n: int) -> int:
    b = 1
    while n % (b * 2) == 0:
        b *= 2
    return b


def _fwht_block(x: np.ndarray) -> np.ndarray:
    """In-place-style orthonormal Fast Walsh-Hadamard Transform along the last axis (power-of-2)."""
    d = x.shape[-1]
    y = x.astype(np.float32, copy=True)
    h = 1
    while h < d:
        y = y.reshape(*x.shape[:-1], -1, 2 * h)
        a = y[..., :h]
        b = y[..., h:]
        y = np.concatenate((a + b, a - b), axis=-1)
        h *= 2
    y = y.reshape(x.shape)
    y /= np.float32(np.sqrt(d))
    return y


def _hadamard_signs(dim: int, seed: int = DEFAULT_HADAMARD_SEED) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=dim)


def hadamard_rotate(vecs: np.ndarray, *, seed: int = DEFAULT_HADAMARD_SEED) -> np.ndarray:
    """Deterministic orthonormal randomized Hadamard rotation (supports 512, 768, etc.)."""
    x = np.asarray(vecs, dtype=np.float32)
    dim = x.shape[-1]
    signs = _hadamard_signs(dim, seed=seed)
    y = x * signs
    block = _largest_pow2_divisor(dim)
    if block == dim:
        return _fwht_block(y)
    # Block-FWHT + deterministic inter-block permutation for non-pow2 dims like 768 (3 * 256).
    y = _fwht_block(y.reshape(*x.shape[:-1], dim // block, block)).reshape(x.shape)
    return y


def hadamard_unrotate(vecs: np.ndarray, *, seed: int = DEFAULT_HADAMARD_SEED) -> np.ndarray:
    """Exact inverse of `hadamard_rotate`."""
    x = np.asarray(vecs, dtype=np.float32)
    dim = x.shape[-1]
    block = _largest_pow2_divisor(dim)
    if block == dim:
        y = _fwht_block(x)
    else:
        y = _fwht_block(x.reshape(*x.shape[:-1], dim // block, block)).reshape(x.shape)
    signs = _hadamard_signs(dim, seed=seed)
    return y * signs


def quantize_hadamard_int4(
    vecs: np.ndarray,
    *,
    clip_rms: float = DEFAULT_HADAMARD_CLIP_RMS,
    seed: int = DEFAULT_HADAMARD_SEED,
) -> tuple[bytes, bytes]:
    """Rotate unit vectors with deterministic FWHT and quantize symmetrically to int4 with RMS clipping."""
    v = _normalize(vecs, dim=None)
    dim = v.shape[1]
    if dim % 2 != 0:
        raise ValueError(f"hadamard_int4 requires even dim, got {dim}")
    r = hadamard_rotate(v, seed=seed)
    rms = np.sqrt(np.mean(r * r, axis=1)).astype(np.float32)
    scales = np.maximum(rms * np.float32(clip_rms), np.float32(1e-6))
    q = np.clip(np.rint(r / scales[:, None] * 7.0), -7, 7).astype(np.int8)
    nibbles = (q & 0x0F).astype(np.uint8)
    packed = nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)
    return packed.tobytes(), scales.astype("<f2").tobytes()


def dequantize_hadamard_int4_rotated(
    codes: bytes,
    scales: bytes,
    rows: int,
    *,
    dim: int = DIM,
) -> np.ndarray:
    """Unpack int4 codes directly in orthogonal Hadamard-rotated space (avoids O(N) inverse FWHT on load)."""
    if rows == 0:
        return np.zeros((0, dim), dtype=np.float32)
    packed = np.frombuffer(codes, dtype=np.uint8).reshape(rows, dim // 2)
    lo = packed & 0x0F
    hi = packed >> 4
    nib = np.empty((rows, dim), dtype=np.uint8)
    nib[:, 0::2] = lo
    nib[:, 1::2] = hi
    q = nib.astype(np.int8)
    q[q >= 8] -= 16
    s = np.frombuffer(scales, dtype="<f2").astype(np.float32)
    r = q.astype(np.float32) * (s[:, None] / np.float32(7.0))
    return _normalize(r, dim=dim)


def dequantize_hadamard_int4(
    codes: bytes,
    scales: bytes,
    rows: int,
    *,
    dim: int = DIM,
    seed: int = DEFAULT_HADAMARD_SEED,
) -> np.ndarray:
    if rows == 0:
        return np.zeros((0, dim), dtype=np.float32)
    r = dequantize_hadamard_int4_rotated(codes, scales, rows, dim=dim)
    return _normalize(hadamard_unrotate(r, seed=seed), dim=dim)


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


def _card_qid(card: dict) -> str:
    cid = str(card["id"])
    return cid.split(":", 1)[1] if cid.startswith("wikidata:") else cid


def _classify_visual_license(short_name: str) -> str:
    """Return 'pd_cc0', 'cc_by', 'cc_by_sa', or 'disallowed' for visual prototype attribution."""
    s = (short_name or "").strip().casefold()
    if not s:
        return "disallowed"
    if any(bad in s for bad in ("fair use", "gfdl", "noncommercial", "no derivative", "nc", "nd")):
        # Allow words like 'public domain' that do not contain bare nc/nd tokens.
        import re
        if any(bad in s for bad in ("fair use", "gfdl", "noncommercial", "no derivative")):
            return "disallowed"
        if re.search(r"\b(?:nc|nd)\b", s):
            return "disallowed"
    if s.startswith("cc0") or "public domain" in s or s.startswith("pd") or "no restrictions" in s:
        return "pd_cc0"
    if s.startswith("cc-by-sa") or s.startswith("cc by-sa"):
        return "cc_by_sa"
    if s.startswith("cc-by") or s.startswith("cc by"):
        return "cc_by"
    return "disallowed"


def audit_visual_attribution(
    records: list[dict],
    *,
    allow_share_alike: bool = False,
) -> dict[str, int]:
    """Fail-closed license and attribution check for visual/face prototypes."""
    counts = {"pd_cc0": 0, "cc_by": 0, "cc_by_sa": 0}
    for i, rec in enumerate(records):
        tier = _classify_visual_license(str(rec.get("license", "")))
        if tier == "disallowed":
            raise ValueError(f"disallowed visual prototype license at index {i}: {rec.get('license')!r}")
        if tier == "cc_by_sa" and not allow_share_alike:
            raise ValueError(f"CC BY-SA visual prototype blocked (allow_share_alike=False) at index {i}: {rec.get('license')!r}")
        if tier in ("cc_by", "cc_by_sa"):
            if not str(rec.get("title", "")).strip() or not str(rec.get("description_url", "")).strip():
                raise ValueError(f"missing required attribution (title/description_url) at index {i}")
            if not str(rec.get("artist", "")).strip() and not str(rec.get("license_url", "")).strip():
                raise ValueError(f"missing required attribution (artist or license_url) at index {i}")
        counts[tier] += 1
    return counts


def _pack_sidecar_hadamard(
    ordered_qids: list[str],
    vecs_by_qid: dict[str, np.ndarray],
    *,
    dim: int,
    clip_rms: float,
    seed: int,
) -> tuple[list[int], bytes, bytes]:
    qid_to_col = {q: i for i, q in enumerate(ordered_qids)}
    cols = sorted(qid_to_col[q] for q in vecs_by_qid if q in qid_to_col)
    if not cols:
        return [], b"", b""
    mat = np.stack([vecs_by_qid[ordered_qids[c]] for c in cols])
    normed = _normalize(mat, dim=dim)
    codes, scales = quantize_hadamard_int4(normed, clip_rms=clip_rms, seed=seed)
    return cols, codes, scales


def build_pack(
    entries: list[Entry],
    vectors_by_qid: dict[str, np.ndarray],
    *,
    rules: dict | None = None,
    prompt_meta: dict | None = None,
    head_max: int = DEFAULT_HEAD,
    mid_max: int = DEFAULT_MID,
    quant_mode: str = "layered",
    hadamard_seed: int = DEFAULT_HADAMARD_SEED,
    hadamard_clip_rms: float = DEFAULT_HADAMARD_CLIP_RMS,
    sitelinks_by_qid: dict[str, int] | None = None,
    hubness_bias_by_qid: dict[str, float] | None = None,
    hubness_lambda: float = 0.0,
    visual_vecs_by_qid: dict[str, np.ndarray] | None = None,
    face_vecs_by_qid: dict[str, np.ndarray] | None = None,
    visual_attribution: list[dict] | None = None,
    allow_share_alike: bool = False,
    max_pack_bytes: int = MAX_PACK_BYTES,
    max_text_gz_bytes: int = MAX_TEXT_GZ_BYTES,
) -> bytes:
    if quant_mode not in ("layered", "hadamard_int4"):
        raise ValueError(f"unsupported quant_mode: {quant_mode}")
    kept, dropped = resolve_surface_conflicts(list(entries))
    cards_pack = cards_v2(kept, rules or load_realm_rules())
    assert_shippable_pack(cards_pack)
    kind_rank = {k: i for i, k in enumerate(KIND_ORDER)}
    if sitelinks_by_qid is not None:
        # Global notability ordering balanced across entity kinds (highest sitelinks first).
        cards_pack["entities"].sort(
            key=lambda c: (
                -int(sitelinks_by_qid.get(_card_qid(c), 0)),
                kind_rank.get(str(c.get("kind", "")), 99),
                str(c.get("name", "")).casefold(),
                str(c.get("id", "")),
            )
        )
    else:
        cards_pack["entities"].sort(
            key=lambda c: (kind_rank.get(str(c.get("kind", "")), 99), str(c.get("name", "")).casefold(), str(c.get("id", "")))
        )
    if validate_pack(cards_pack):
        raise ValueError("cards pack validation failed")
    ordered_qids = [_card_qid(card) for card in cards_pack["entities"]]
    missing = [q for q in ordered_qids if q not in vectors_by_qid]
    if missing:
        raise ValueError(f"missing prototype vectors for {len(missing)} entities, first={missing[0]}")
    raw_vecs = np.stack([vectors_by_qid[q] for q in ordered_qids])
    dim = int(raw_vecs.shape[1])
    vecs = _normalize(raw_vecs, dim=DIM if quant_mode == "layered" else dim)
    n = len(ordered_qids)

    cards_json = canonical_json(cards_pack).encode("utf-8")
    cards_gz = gzip.compress(cards_json, compresslevel=9, mtime=0)
    if len(cards_gz) > max_text_gz_bytes:
        raise ValueError(f"cards gzip {len(cards_gz)} exceeds text budget {max_text_gz_bytes}")

    if quant_mode == "hadamard_int4":
        head_n = 0
        mid_n = n
        tail_n = 0
        signs = b""
        int8_codes, int8_scales = b"", b""
        int4_codes, int4_scales = quantize_hadamard_int4(vecs, clip_rms=hadamard_clip_rms, seed=hadamard_seed)
    else:
        head_n = min(head_max, n)
        mid_n = min(mid_max, max(0, n - head_n))
        tail_n = n - head_n - mid_n
        signs = pack_signs(vecs)
        int8_codes, int8_scales = quantize_int8(vecs[:head_n]) if head_n else (b"", b"")
        mid_vecs = vecs[head_n : head_n + mid_n]
        int4_codes, int4_scales = quantize_int4(mid_vecs) if mid_n else (b"", b"")

    hubness_bytes = b""
    if hubness_bias_by_qid is not None and hubness_lambda != 0.0:
        hub_arr = np.array([float(hubness_bias_by_qid.get(q, 0.0)) for q in ordered_qids], dtype="<f2")
        if not np.isfinite(hub_arr).all():
            raise ValueError("hubness_bias contains non-finite values")
        hubness_bytes = hub_arr.tobytes()

    has_visual_sidecar = bool(visual_vecs_by_qid) or bool(face_vecs_by_qid)
    vis_license_counts: dict[str, int] | None = None
    vis_attr_gz = b""
    if has_visual_sidecar:
        if visual_attribution is None:
            raise ValueError("visual_attribution is required when shipping visual or face prototype sidecars")
        vis_license_counts = audit_visual_attribution(visual_attribution, allow_share_alike=allow_share_alike)
        vis_attr_json = json.dumps(visual_attribution, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        vis_attr_gz = gzip.compress(vis_attr_json, compresslevel=9, mtime=0)

    vis_cols, vis_codes, vis_scales = (
        _pack_sidecar_hadamard(ordered_qids, visual_vecs_by_qid, dim=dim, clip_rms=hadamard_clip_rms, seed=hadamard_seed)
        if visual_vecs_by_qid
        else ([], b"", b"")
    )
    face_cols, face_codes, face_scales = (
        _pack_sidecar_hadamard(ordered_qids, face_vecs_by_qid, dim=dim, clip_rms=hadamard_clip_rms, seed=hadamard_seed)
        if face_vecs_by_qid
        else ([], b"", b"")
    )

    sources = [
        {
            "source": "wikidata",
            "license": "CC0",
            "url": "https://www.wikidata.org/",
            "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        }
    ]
    if has_visual_sidecar:
        sources.append(
            {
                "source": "wikimedia-commons-derived-embeddings",
                "license": "PD/CC0/CC-BY" if not allow_share_alike else "PD/CC0/CC-BY/CC-BY-SA",
                "allow_share_alike": bool(allow_share_alike),
                "license_tier_counts": vis_license_counts,
                "attribution_file": "visual-attribution.json.gz",
            }
        )
    attribution = {
        "sources": sources,
        "prototype_space": (prompt_meta or {}).get("prototype_space", "MobileCLIP-S2 text space (open_clip reference encoder)"),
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
    if hubness_bytes:
        sections["hubness.bin"] = hubness_bytes
    vis_cols_bytes = np.asarray(vis_cols, dtype="<u4").tobytes() if vis_cols else b""
    face_cols_bytes = np.asarray(face_cols, dtype="<u4").tobytes() if face_cols else b""
    if vis_cols:
        sections["visual-cols.bin"] = vis_cols_bytes
        sections["visual-int4.bin"] = vis_codes
        sections["visual-scales.bin"] = vis_scales
    if face_cols:
        sections["face-cols.bin"] = face_cols_bytes
        sections["face-int4.bin"] = face_codes
        sections["face-scales.bin"] = face_scales
    if vis_attr_gz:
        sections["visual-attribution.json.gz"] = vis_attr_gz
    manifest = {
        "format": PACK_FORMAT,
        "version": PACK_VERSION,
        "dim": dim,
        "quant_mode": quant_mode,
        "hadamard": {"seed": int(hadamard_seed), "clip_rms": float(hadamard_clip_rms)} if quant_mode == "hadamard_int4" else None,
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
        "binary": {"file": "signs.bin", "bits": dim, "row_bytes": dim // 8 if signs else 0, "bytes": len(signs), "sha256": _sha256(signs)},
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
        "hubness": {
            "file": "hubness.bin",
            "lambda": float(hubness_lambda),
            "rows": n,
            "bytes": len(hubness_bytes),
            "sha256": _sha256(hubness_bytes),
        } if hubness_bytes else None,
        "visual": {
            "cols_file": "visual-cols.bin",
            "file": "visual-int4.bin",
            "scales_file": "visual-scales.bin",
            "rows": len(vis_cols),
            "seed": int(hadamard_seed),
            "clip_rms": float(hadamard_clip_rms),
            "bytes": len(vis_codes) + len(vis_scales) + len(vis_cols_bytes),
            "cols_sha256": _sha256(vis_cols_bytes),
            "sha256": _sha256(vis_codes),
            "scales_sha256": _sha256(vis_scales),
        } if vis_cols else None,
        "face": {
            "cols_file": "face-cols.bin",
            "file": "face-int4.bin",
            "scales_file": "face-scales.bin",
            "rows": len(face_cols),
            "seed": int(hadamard_seed),
            "clip_rms": float(hadamard_clip_rms),
            "bytes": len(face_codes) + len(face_scales) + len(face_cols_bytes),
            "cols_sha256": _sha256(face_cols_bytes),
            "sha256": _sha256(face_codes),
            "scales_sha256": _sha256(face_scales),
        } if face_cols else None,
        "visual_attribution": {
            "file": "visual-attribution.json.gz",
            "compressed_bytes": len(vis_attr_gz),
            "sha256": _sha256(vis_attr_gz),
            "allow_share_alike": bool(allow_share_alike),
            "license_tier_counts": vis_license_counts,
        } if vis_attr_gz else None,
        "attribution": {"file": "attribution.json", "sha256": _sha256(attribution_bytes)},
        "license": {
            "source": "wikidata" if not has_visual_sidecar else "wikidata+wikimedia-commons",
            "license": "CC0" if not has_visual_sidecar else ("CC0+PD/CC-BY" if not allow_share_alike else "CC0+PD/CC-BY/CC-BY-SA"),
            "allow_share_alike": bool(allow_share_alike),
            "fail_closed": True,
        },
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
    if manifest.get("hubness"):
        checks[manifest["hubness"]["file"]] = manifest["hubness"]["sha256"]
    for key in ("visual", "face"):
        sc = manifest.get(key)
        if sc:
            checks[sc["cols_file"]] = sc["cols_sha256"]
            checks[sc["file"]] = sc["sha256"]
            checks[sc["scales_file"]] = sc["scales_sha256"]
    if manifest.get("visual_attribution"):
        checks[manifest["visual_attribution"]["file"]] = manifest["visual_attribution"]["sha256"]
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
    dim = int(manifest.get("dim", DIM))
    quant_mode = str(manifest.get("quant_mode", "layered"))
    n = manifest["entity_count"]
    head_n = manifest["layers"]["head_int8"]
    mid_n = manifest["layers"]["mid_int4"]
    extra: dict = {}
    if quant_mode == "hadamard_int4":
        h_cfg = manifest.get("hadamard") or {}
        seed = int(h_cfg.get("seed", DEFAULT_HADAMARD_SEED))
        # Stay in orthogonal Hadamard space at load time; rotate only the query in score_pack.
        quantized = dequantize_hadamard_int4_rotated(sections["int4.bin"], sections["int4-scales.bin"], mid_n, dim=dim)
        extra["_rotated_seed"] = seed
        signs = np.zeros((0, dim), dtype=np.float32)
    else:
        head = dequantize_int8(sections["int8.bin"], sections["int8-scales.bin"], head_n) if head_n else np.zeros((0, dim), dtype=np.float32)
        mid = dequantize_int4(sections["int4.bin"], sections["int4-scales.bin"], mid_n) if mid_n else np.zeros((0, dim), dtype=np.float32)
        quantized = np.vstack([head, mid])
        signs = unpack_signs(sections["signs.bin"], n)
    if manifest.get("hubness"):
        extra["_hubness_vec"] = np.frombuffer(sections[manifest["hubness"]["file"]], dtype="<f2").astype(np.float32)
    for key in ("visual", "face"):
        sc = manifest.get(key)
        if sc:
            cols = np.frombuffer(sections[sc["cols_file"]], dtype="<u4").astype(np.int64)
            vecs_sc = dequantize_hadamard_int4_rotated(
                sections[sc["file"]], sections[sc["scales_file"]], int(sc["rows"]), dim=dim
            )
            extra[f"_{key}_cols"] = cols
            extra[f"_{key}_vecs"] = vecs_sc
            extra[f"_{key}_seed"] = int(sc["seed"])
    if extra:
        manifest = {**manifest, **extra}
    return manifest, cards, quantized, signs


def score_pack(
    pack: tuple[dict, dict, np.ndarray, np.ndarray],
    queries: np.ndarray,
    *,
    visual_queries: np.ndarray | None = None,
    face_queries: np.ndarray | None = None,
    face_mask: np.ndarray | None = None,
    visual_weight: float = 0.0,
    visual_floor: float = 0.35,
    face_weight: float = 0.0,
    face_floor: float = 0.35,
) -> np.ndarray:
    """Cosine-like scores for query vectors against all entities in pack order."""
    manifest, _cards, quantized, signs = pack
    dim = int(manifest.get("dim", DIM))
    q = _normalize(queries, dim=dim)
    n = manifest["entity_count"]
    head_n = manifest["layers"]["head_int8"]
    mid_n = manifest["layers"]["mid_int4"]
    rot_seed = manifest.get("_rotated_seed")
    q_for_main = hadamard_rotate(q, seed=int(rot_seed)) if rot_seed is not None else q
    qmid = q_for_main @ quantized.T if len(quantized) else np.zeros((len(q), 0), dtype=np.float32)
    out = np.empty((len(q), n), dtype=np.float32)
    out[:, : head_n + mid_n] = qmid
    tail_start = head_n + mid_n
    if tail_start < n:
        qsign = np.where(q >= 0, np.float32(1.0), np.float32(-1.0))
        sign_corr = (qsign @ signs[tail_start:].T) / float(dim)
        out[:, tail_start:] = np.sin(0.5 * np.pi * sign_corr)
    hub_info = manifest.get("hubness")
    hub_vec = manifest.get("_hubness_vec")
    if hub_info and hub_vec is not None and float(hub_info.get("lambda", 0.0)) != 0.0:
        out -= np.float32(hub_info["lambda"]) * hub_vec[None, :]
    if visual_weight > 0.0 and "_visual_vecs" in manifest:
        vq = q if visual_queries is None else _normalize(visual_queries, dim=dim)
        v_seed = manifest.get("_visual_seed")
        vq_sc = hadamard_rotate(vq, seed=int(v_seed)) if v_seed is not None else vq
        vcols = manifest["_visual_cols"]
        vsim = vq_sc @ manifest["_visual_vecs"].T
        out[:, vcols] += np.float32(visual_weight) * np.maximum(np.float32(0.0), vsim - np.float32(visual_floor))
    if face_weight > 0.0 and face_queries is not None and "_face_vecs" in manifest:
        fcols = manifest["_face_cols"]
        f_seed = manifest.get("_face_seed")
        if face_mask is None:
            fq = _normalize(face_queries, dim=dim)
            fq_sc = hadamard_rotate(fq, seed=int(f_seed)) if f_seed is not None else fq
            fsim = fq_sc @ manifest["_face_vecs"].T
            out[:, fcols] += np.float32(face_weight) * np.maximum(np.float32(0.0), fsim - np.float32(face_floor))
        else:
            fmask = np.asarray(face_mask, dtype=bool)
            active = np.flatnonzero(fmask)
            if len(active):
                fq = _normalize(np.asarray(face_queries, dtype=np.float32)[active], dim=dim)
                fq_sc = hadamard_rotate(fq, seed=int(f_seed)) if f_seed is not None else fq
                fsim = fq_sc @ manifest["_face_vecs"].T
                lift = np.float32(face_weight) * np.maximum(np.float32(0.0), fsim - np.float32(face_floor))
                out[np.ix_(active, fcols)] += lift
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--entries", type=Path, required=True)
    ap.add_argument("--vectors", type=Path, required=True)
    ap.add_argument("--rules", type=Path, default=None)
    ap.add_argument("--quant-mode", choices=("layered", "hadamard_int4"), default="layered")
    ap.add_argument("--hadamard-clip-rms", type=float, default=DEFAULT_HADAMARD_CLIP_RMS)
    ap.add_argument("--sitelinks", type=Path, default=None)
    ap.add_argument("--hubness-bias", type=Path, default=None)
    ap.add_argument("--hubness-lambda", type=float, default=0.0)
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
    sitelinks_by_qid = json.loads(args.sitelinks.read_text(encoding="utf-8")) if args.sitelinks else None
    hubness_by_qid = json.loads(args.hubness_bias.read_text(encoding="utf-8")) if args.hubness_bias else None
    data = build_pack(
        entries,
        vectors_by_qid,
        rules=rules,
        prompt_meta=prompt_meta,
        quant_mode=args.quant_mode,
        hadamard_clip_rms=args.hadamard_clip_rms,
        sitelinks_by_qid=sitelinks_by_qid,
        hubness_bias_by_qid=hubness_by_qid,
        hubness_lambda=args.hubness_lambda,
    )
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

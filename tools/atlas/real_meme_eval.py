#!/usr/bin/env python3
"""Frozen RealMemeBench v1 manifest validator, OCR recall evaluator, and end-to-end scorer.

Decouples OCR error measurement from entity retrieval/gate scoring and provides
pure-NumPy 95% Wilson CIs, paired bootstrap 95% delta CIs, and a deranged
shuffled-label negative control.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from mentioned_depicted import normalize_surface

__all__ = [
    "REQUIRED_MANIFEST_FIELDS",
    "VALID_LABEL_BASES",
    "Z_95",
    "compare_arms_with_bootstrap",
    "evaluate_ocr_recall",
    "evaluate_real_meme_predictions",
    "manifest_sha256",
    "normalize_ocr_text",
    "paired_bootstrap_delta_ci95",
    "paired_bootstrap_ratio_delta_ci95",
    "validate_real_meme_manifest",
    "verify_frozen_manifest",
    "wilson_ci95",
]

Z_95 = 1.959963984540054

VALID_LABEL_BASES = frozenset(
    {
        "visible_title_or_logo",
        "visible_chyron_plus_context",
        "citable_kym_or_template",
        "visible_franchise_and_text",
        "unknown_non_entity",
    }
)

REQUIRED_MANIFEST_FIELDS = (
    "id",
    "image_path",
    "sha256",
    "source",
    "source_url",
    "known",
    "category",
    "entity_id",
    "entity_name",
    "entity_kind",
    "label_basis",
    "visible_names",
    "visible_watermarks",
    "mentioned_only_names",
    "is_caption_mismatch",
)

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_WIKIDATA_ENTITY_ID_RE = re.compile(r"^wikidata:Q[1-9][0-9]*$")
_QID_RE = re.compile(r"^(?:wikidata:)?(Q[1-9][0-9]*)$", re.IGNORECASE)


def _canonical_qid(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    match = _QID_RE.match(value.strip())
    if not match:
        return None
    return match.group(1).upper()


def validate_real_meme_manifest(rows: Sequence[dict[str, Any]]) -> list[str]:
    """Validate RealMemeBench v1 manifest rows and return all schema/integrity errors."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_shas: set[str] = set()

    for idx, row in enumerate(rows):
        prefix = f"row[{idx}]"
        if not isinstance(row, dict):
            errors.append(f"{prefix}: expected dict, got {type(row).__name__}")
            continue

        for field in REQUIRED_MANIFEST_FIELDS:
            if field not in row:
                errors.append(f"{prefix}: missing required field '{field}'")

        row_id = row.get("id")
        if not isinstance(row_id, str) or not row_id.strip():
            errors.append(f"{prefix}: 'id' must be a non-empty string")
        else:
            if row_id in seen_ids:
                errors.append(f"{prefix}: duplicate id '{row_id}'")
            seen_ids.add(row_id)

        for str_field in ("image_path", "source", "source_url", "category"):
            val = row.get(str_field)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{prefix}: '{str_field}' must be a non-empty string")

        sha = row.get("sha256")
        if not isinstance(sha, str) or not _SHA256_RE.match(sha.strip()):
            errors.append(f"{prefix}: 'sha256' must be a 64-char hex string")
        else:
            norm_sha = sha.strip().lower()
            if norm_sha in seen_shas:
                errors.append(f"{prefix}: duplicate sha256 '{norm_sha}'")
            seen_shas.add(norm_sha)

        label_basis = row.get("label_basis")
        if label_basis == "face_only":
            errors.append(f"{prefix}: 'label_basis' must not be 'face_only' (biometric-free gate)")
        elif not isinstance(label_basis, str) or label_basis not in VALID_LABEL_BASES:
            errors.append(
                f"{prefix}: invalid label_basis {label_basis!r}; expected one of {sorted(VALID_LABEL_BASES)}"
            )

        known = row.get("known")
        if not isinstance(known, bool):
            errors.append(f"{prefix}: 'known' must be a bool")
        elif known:
            ent_id = row.get("entity_id")
            ent_name = row.get("entity_name")
            if not isinstance(ent_id, str) or not _WIKIDATA_ENTITY_ID_RE.match(ent_id.strip()):
                errors.append(f"{prefix}: known=True requires 'entity_id' matching 'wikidata:Q<digits>'")
            if not isinstance(ent_name, str) or not ent_name.strip():
                errors.append(f"{prefix}: known=True requires non-empty 'entity_name'")
        else:
            if row.get("entity_id") is not None:
                errors.append(f"{prefix}: known=False requires 'entity_id' to be None")

        if not isinstance(row.get("is_caption_mismatch"), bool):
            errors.append(f"{prefix}: 'is_caption_mismatch' must be a bool")

        for list_field in ("visible_names", "visible_watermarks", "mentioned_only_names"):
            val = row.get(list_field)
            if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                errors.append(f"{prefix}: '{list_field}' must be a list[str]")

        if "entity_aliases" in row and row["entity_aliases"] is not None:
            aliases = row["entity_aliases"]
            if not isinstance(aliases, list) or not all(isinstance(x, str) for x in aliases):
                errors.append(f"{prefix}: 'entity_aliases' must be a list[str] when provided")

    return errors


def manifest_sha256(path: Path) -> str:
    """Compute exact SHA-256 hex digest of a manifest file."""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_frozen_manifest(path: Path, expected_sha256: str) -> list[dict[str, Any]]:
    """Fail-closed SHA-256 and schema verification for a frozen RealMemeBench JSONL manifest."""
    file_path = Path(path)
    if not isinstance(expected_sha256, str) or not _SHA256_RE.match(expected_sha256.strip()):
        raise ValueError(f"expected_sha256 must be a 64-char hex string, got {expected_sha256!r}")

    actual = manifest_sha256(file_path)
    expected = expected_sha256.strip().lower()
    if actual != expected:
        raise ValueError(
            f"Frozen manifest SHA-256 mismatch for {file_path}: expected {expected}, got {actual}"
        )

    rows: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict):
                raise ValueError(f"Manifest line {line_no} must be a JSON object")
            rows.append(item)

    errors = validate_real_meme_manifest(rows)
    if errors:
        raise ValueError(f"Manifest validation failed ({len(errors)} errors): {'; '.join(errors[:5])}")
    return rows


def wilson_ci95(hits: int, total: int) -> dict[str, float]:
    """Compute 95% Wilson score confidence interval (pure math, zero SciPy)."""
    if total <= 0:
        return {"point": 0.0, "lo": 0.0, "hi": 0.0, "hits": int(hits), "total": int(total)}
    p = hits / total
    z2 = Z_95 * Z_95
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (Z_95 / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return {
        "point": float(p),
        "lo": float(max(0.0, center - half)),
        "hi": float(min(1.0, center + half)),
        "hits": int(hits),
        "total": int(total),
    }


def paired_bootstrap_delta_ci95(
    metric_a: Sequence[float],
    metric_b: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for mean(metric_b - metric_a) over the exact same items."""
    if len(metric_a) != len(metric_b):
        raise ValueError(f"Length mismatch: {len(metric_a)} vs {len(metric_b)}")
    n = len(metric_a)
    if n == 0:
        return {"mean_a": 0.0, "mean_b": 0.0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0}

    a = np.asarray(metric_a, dtype=np.float64)
    b = np.asarray(metric_b, dtype=np.float64)
    diff = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_deltas = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_deltas, [2.5, 97.5])
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "delta": float(diff.mean()),
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "n": int(n),
    }


def paired_bootstrap_ratio_delta_ci95(
    num_a: Sequence[float],
    den_a: Sequence[float],
    num_b: Sequence[float],
    den_b: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for ratio_b - ratio_a via joint item-index resampling."""
    n = len(num_a)
    if not (len(den_a) == n and len(num_b) == n and len(den_b) == n):
        raise ValueError("All four sequences must have the same length")
    if n == 0:
        return {"ratio_a": 0.0, "ratio_b": 0.0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0}

    na = np.asarray(num_a, dtype=np.float64)
    da = np.asarray(den_a, dtype=np.float64)
    nb = np.asarray(num_b, dtype=np.float64)
    db = np.asarray(den_b, dtype=np.float64)

    ratio_a = float(na.sum() / da.sum()) if da.sum() > 0 else 0.0
    ratio_b = float(nb.sum() / db.sum()) if db.sum() > 0 else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    sa_num = na[idx].sum(axis=1)
    sa_den = da[idx].sum(axis=1)
    sb_num = nb[idx].sum(axis=1)
    sb_den = db[idx].sum(axis=1)

    ra = np.where(sa_den > 0, sa_num / np.where(sa_den > 0, sa_den, 1.0), 0.0)
    rb = np.where(sb_den > 0, sb_num / np.where(sb_den > 0, sb_den, 1.0), 0.0)
    boot_deltas = rb - ra
    ci_lo, ci_hi = np.percentile(boot_deltas, [2.5, 97.5])
    return {
        "ratio_a": ratio_a,
        "ratio_b": ratio_b,
        "delta": float(ratio_b - ratio_a),
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "n": int(n),
    }


def normalize_ocr_text(text: str) -> str:
    """Normalize OCR or visible target text using shared surface normalization."""
    return normalize_surface(text)


def _levenshtein_le1(a: str, b: str) -> bool:
    """Return True iff Levenshtein edit distance between a and b is <= 1."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = 0
        for ca, cb in zip(a, b):
            if ca != cb:
                diffs += 1
                if diffs > 1:
                    return False
        return True
    short, long_ = (a, b) if la < lb else (b, a)
    i = j = 0
    skipped = False
    while i < len(short) and j < len(long_):
        if short[i] == long_[j]:
            i += 1
            j += 1
        elif skipped:
            return False
        else:
            skipped = True
            j += 1
    return True


def _match_visible_target(target: str, ocr_text: str) -> tuple[bool, bool]:
    """Return (exact_hit, fuzzy_edit1_hit) for a visible target string in OCR text."""
    norm_target = normalize_ocr_text(target)
    norm_ocr = normalize_ocr_text(ocr_text)
    if not norm_target or not norm_ocr:
        return (False, False)

    target_tokens = norm_target.split()
    ocr_tokens = norm_ocr.split()
    k = len(target_tokens)
    if len(ocr_tokens) < k:
        return (False, False)

    for i in range(len(ocr_tokens) - k + 1):
        if ocr_tokens[i : i + k] == target_tokens:
            return (True, True)

    if len(norm_target) >= 4:
        for i in range(len(ocr_tokens) - k + 1):
            window = " ".join(ocr_tokens[i : i + k])
            if _levenshtein_le1(norm_target, window):
                return (False, True)

    return (False, False)


def evaluate_ocr_recall(
    rows: Sequence[dict[str, Any]],
    ocr_outputs: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate OCR exact and fuzzy-edit1 recall independently of entity matching."""
    if len(rows) != len(ocr_outputs):
        raise ValueError(f"Length mismatch: {len(rows)} rows vs {len(ocr_outputs)} ocr_outputs")

    name_item_total = name_item_exact = name_item_fuzzy = 0
    name_mention_total = name_mention_exact = name_mention_fuzzy = 0

    wm_all_item_total = wm_all_item_exact = wm_all_item_fuzzy = 0
    wm_all_mention_total = wm_all_mention_exact = wm_all_mention_fuzzy = 0

    wm_zone_item_total = wm_zone_item_exact = wm_zone_item_fuzzy = 0
    wm_zone_mention_total = wm_zone_mention_exact = wm_zone_mention_fuzzy = 0

    empty_ocr_count = 0
    ocr_diagnostics: list[dict[str, Any]] = []

    for row, ocr in zip(rows, ocr_outputs):
        ocr_text = str(ocr.get("ocr_text") or "")
        caption_text = str(ocr.get("caption_text") or "")
        watermark_text = str(ocr.get("watermark_text") or "")
        all_text = str(
            ocr.get("all_text")
            if ocr.get("all_text") is not None
            else " ".join(part for part in (ocr_text, caption_text, watermark_text) if part)
        )
        wm_zone_text = " ".join(part for part in (watermark_text, ocr_text) if part)

        boxes = ocr.get("all_boxes") if "all_boxes" in ocr else ocr.get("boxes")
        if boxes is not None:
            is_empty = len(boxes) == 0
        else:
            is_empty = not bool(normalize_ocr_text(all_text))
        if is_empty:
            empty_ocr_count += 1

        visible_names = [str(x) for x in (row.get("visible_names") or ()) if str(x).strip()]
        visible_watermarks = [str(x) for x in (row.get("visible_watermarks") or ()) if str(x).strip()]

        any_name_exact = False
        any_name_fuzzy = False
        if visible_names:
            name_item_total += 1
            for target in visible_names:
                name_mention_total += 1
                ex, fz = _match_visible_target(target, all_text)
                if ex:
                    name_mention_exact += 1
                    any_name_exact = True
                if fz:
                    name_mention_fuzzy += 1
                    any_name_fuzzy = True
            if any_name_exact:
                name_item_exact += 1
            if any_name_fuzzy:
                name_item_fuzzy += 1

        any_wm_exact = False
        any_wm_fuzzy = False
        any_wm_zone_exact = False
        any_wm_zone_fuzzy = False
        if visible_watermarks:
            wm_all_item_total += 1
            wm_zone_item_total += 1
            for target in visible_watermarks:
                wm_all_mention_total += 1
                ex_all, fz_all = _match_visible_target(target, all_text)
                if ex_all:
                    wm_all_mention_exact += 1
                    any_wm_exact = True
                if fz_all:
                    wm_all_mention_fuzzy += 1
                    any_wm_fuzzy = True

                wm_zone_mention_total += 1
                ex_z, fz_z = _match_visible_target(target, wm_zone_text)
                if ex_z:
                    wm_zone_mention_exact += 1
                    any_wm_zone_exact = True
                if fz_z:
                    wm_zone_mention_fuzzy += 1
                    any_wm_zone_fuzzy = True

            if any_wm_exact:
                wm_all_item_exact += 1
            if any_wm_fuzzy:
                wm_all_item_fuzzy += 1
            if any_wm_zone_exact:
                wm_zone_item_exact += 1
            if any_wm_zone_fuzzy:
                wm_zone_item_fuzzy += 1

        ocr_diagnostics.append(
            {
                "id": row.get("id"),
                "has_visible_cue": bool(visible_names or visible_watermarks),
                "any_visible_name_hit": any_name_exact,
                "any_visible_watermark_hit": any_wm_exact,
                "any_visible_name_fuzzy_hit": any_name_fuzzy,
                "any_visible_watermark_fuzzy_hit": any_wm_fuzzy,
                "empty_ocr": is_empty,
            }
        )

    return {
        "n_items": len(rows),
        "name_recall": {
            "item_exact": wilson_ci95(name_item_exact, name_item_total),
            "item_fuzzy_edit1": wilson_ci95(name_item_fuzzy, name_item_total),
            "mention_exact": wilson_ci95(name_mention_exact, name_mention_total),
            "mention_fuzzy_edit1": wilson_ci95(name_mention_fuzzy, name_mention_total),
        },
        "watermark_recall": {
            "all_text_item_exact": wilson_ci95(wm_all_item_exact, wm_all_item_total),
            "all_text_item_fuzzy_edit1": wilson_ci95(wm_all_item_fuzzy, wm_all_item_total),
            "all_text_mention_exact": wilson_ci95(wm_all_mention_exact, wm_all_mention_total),
            "all_text_mention_fuzzy_edit1": wilson_ci95(wm_all_mention_fuzzy, wm_all_mention_total),
            "watermark_and_ocr_item_exact": wilson_ci95(wm_zone_item_exact, wm_zone_item_total),
            "watermark_and_ocr_item_fuzzy_edit1": wilson_ci95(wm_zone_item_fuzzy, wm_zone_item_total),
            "watermark_and_ocr_mention_exact": wilson_ci95(wm_zone_mention_exact, wm_zone_mention_total),
            "watermark_and_ocr_mention_fuzzy_edit1": wilson_ci95(
                wm_zone_mention_fuzzy, wm_zone_mention_total
            ),
        },
        "empty_ocr_rate": wilson_ci95(empty_ocr_count, len(rows)),
        "ocr_diagnostics": ocr_diagnostics,
    }


def _entity_matches(row: dict[str, Any], cand_id: str | None, cand_name: str | None) -> bool:
    gold_qid = _canonical_qid(row.get("entity_id"))
    cand_qid = _canonical_qid(cand_id)
    if gold_qid and cand_qid and gold_qid == cand_qid:
        return True

    if isinstance(cand_name, str) and cand_name.strip():
        norm_cand = normalize_surface(cand_name)
        if not norm_cand:
            return False
        gold_surfaces = [row.get("entity_name") or ""] + list(row.get("entity_aliases") or ())
        for raw in gold_surfaces:
            if normalize_surface(str(raw)) == norm_cand:
                return True
    return False


def _derange_known_rows(rows: Sequence[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Permute known-row labels deterministically so no known item keeps its own entity_id."""
    out = [copy.deepcopy(r) for r in rows]
    known_indices = [i for i, r in enumerate(out) if r.get("known") is True]
    k = len(known_indices)
    if k < 2:
        raise ValueError(f"shuffled_control requires at least 2 known rows, got {k}")

    orig_labels = [
        (
            out[i].get("entity_id"),
            out[i].get("entity_name"),
            copy.deepcopy(out[i].get("entity_aliases")),
            out[i].get("entity_kind"),
        )
        for i in known_indices
    ]
    orig_qids = [_canonical_qid(lbl[0]) for lbl in orig_labels]
    max_group = max(orig_qids.count(q) for q in set(orig_qids))
    if max_group > k // 2:
        raise ValueError(
            "shuffled_control cannot derange known rows: a single entity_id appears in more than half of known rows"
        )

    rng = np.random.default_rng(seed)
    perm: list[int] | None = None
    for _ in range(1000):
        cand = rng.permutation(k).tolist()
        if all(orig_qids[cand[pos]] != orig_qids[pos] for pos in range(k)):
            perm = cand
            break

    if perm is None:
        # Guaranteed derangement when max_group <= k // 2: sort by QID and shift by max_group.
        order = sorted(range(k), key=lambda pos: orig_qids[pos] or "")
        perm = [0] * k
        for pos, src in enumerate(order):
            perm[src] = order[(pos + max_group) % k]

    for pos, row_idx in enumerate(known_indices):
        ent_id, ent_name, ent_aliases, ent_kind = orig_labels[perm[pos]]
        out[row_idx]["entity_id"] = ent_id
        out[row_idx]["entity_name"] = ent_name
        if ent_aliases is not None:
            out[row_idx]["entity_aliases"] = ent_aliases
        out[row_idx]["entity_kind"] = ent_kind

    return out


def evaluate_real_meme_predictions(
    rows: Sequence[dict[str, Any]],
    preds: Sequence[dict[str, Any]],
    *,
    ocr_outputs: Sequence[dict[str, Any]] | None = None,
    catalog_qids: set[str] | None = None,
    shuffled_control: bool = False,
    shuffle_seed: int = 42,
) -> dict[str, Any]:
    """Score RealMemeBench v1 predictions with 95% Wilson CIs and decoupled error attribution."""
    if len(rows) != len(preds):
        raise ValueError(f"Length mismatch: {len(rows)} rows vs {len(preds)} preds")
    if ocr_outputs is not None and len(ocr_outputs) != len(rows):
        raise ValueError(f"Length mismatch: {len(rows)} rows vs {len(ocr_outputs)} ocr_outputs")

    eval_rows = _derange_known_rows(rows, shuffle_seed) if shuffled_control else list(rows)
    ocr_eval = evaluate_ocr_recall(eval_rows, ocr_outputs) if ocr_outputs is not None else None
    ocr_diags = ocr_eval["ocr_diagnostics"] if ocr_eval is not None else None

    norm_catalog = (
        {q for raw in catalog_qids if (q := _canonical_qid(raw)) is not None}
        if catalog_qids is not None
        else None
    )

    known_n = unknown_n = 0
    in_catalog_hits = 0
    top1_hits = top5_hits = top50_hits = 0
    accepted_known = correct_and_accepted = 0
    unknown_accepted = 0

    cm_total = cm_hijacked = cm_recalled = cm_pass = 0

    error_breakdown = {
        "correct_and_accepted": 0,
        "ocr_missed_visible_cue": 0,
        "ocr_hit_but_retrieval_missed": 0,
        "ocr_hit_top1_right_but_gate_abstained": 0,
        "wrong_accepted": 0,
        "not_in_catalog": 0,
    }

    cat_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "total": 0,
            "known_n": 0,
            "unknown_n": 0,
            "top1_hits": 0,
            "correct_and_accepted": 0,
            "unknown_accepted": 0,
        }
    )

    top1_vec: list[float] = []
    correct_accepted_vec: list[float] = []
    accepted_vec: list[float] = []
    unknown_fa_vec: list[float] = []
    known_mask: list[bool] = []
    unknown_mask: list[bool] = []

    for idx, (row, pred) in enumerate(zip(eval_rows, preds)):
        is_known = bool(row.get("known"))
        category = str(row.get("category") or "unknown")
        cat = cat_stats[category]
        cat["total"] += 1

        accepted = bool(pred.get("accepted", False))
        top1_id = pred.get("top1_id")
        top1_name = pred.get("top1_name")
        top50_ids = list(pred.get("top50_ids") or ())
        top50_names = list(pred.get("top50_names") or ())

        known_mask.append(is_known)
        unknown_mask.append(not is_known)
        accepted_vec.append(1.0 if accepted else 0.0)

        if is_known:
            known_n += 1
            cat["known_n"] += 1
            unknown_fa_vec.append(0.0)

            gold_qid = _canonical_qid(row.get("entity_id"))
            in_cat = True if norm_catalog is None else (gold_qid in norm_catalog)
            if in_cat:
                in_catalog_hits += 1

            is_top1 = _entity_matches(row, top1_id, top1_name)
            max_len = max(len(top50_ids), len(top50_names))
            is_top5 = is_top1 or any(
                _entity_matches(
                    row,
                    top50_ids[j] if j < len(top50_ids) else None,
                    top50_names[j] if j < len(top50_names) else None,
                )
                for j in range(min(5, max_len))
            )
            is_top50 = is_top5 or any(
                _entity_matches(
                    row,
                    top50_ids[j] if j < len(top50_ids) else None,
                    top50_names[j] if j < len(top50_names) else None,
                )
                for j in range(5, min(50, max_len))
            )

            is_ca = accepted and is_top1
            if is_top1:
                top1_hits += 1
                cat["top1_hits"] += 1
            if is_top5:
                top5_hits += 1
            if is_top50:
                top50_hits += 1
            if accepted:
                accepted_known += 1
            if is_ca:
                correct_and_accepted += 1
                cat["correct_and_accepted"] += 1

            top1_vec.append(1.0 if is_top1 else 0.0)
            correct_accepted_vec.append(1.0 if is_ca else 0.0)

            if accepted and not is_top1:
                error_breakdown["wrong_accepted"] += 1

            if norm_catalog is not None and not in_cat:
                error_breakdown["not_in_catalog"] += 1
            elif is_ca:
                error_breakdown["correct_and_accepted"] += 1
            elif ocr_diags is not None and ocr_diags[idx]["has_visible_cue"]:
                ocr_hit = (
                    ocr_diags[idx]["any_visible_name_hit"]
                    or ocr_diags[idx]["any_visible_watermark_hit"]
                )
                if not ocr_hit:
                    error_breakdown["ocr_missed_visible_cue"] += 1
                elif not is_top1:
                    error_breakdown["ocr_hit_but_retrieval_missed"] += 1
                else:
                    error_breakdown["ocr_hit_top1_right_but_gate_abstained"] += 1
        else:
            unknown_n += 1
            cat["unknown_n"] += 1
            top1_vec.append(0.0)
            correct_accepted_vec.append(0.0)
            if accepted:
                unknown_accepted += 1
                cat["unknown_accepted"] += 1
                unknown_fa_vec.append(1.0)
            else:
                unknown_fa_vec.append(0.0)

        if row.get("is_caption_mismatch") is True:
            cm_total += 1
            mentioned_only = {
                normalize_surface(x)
                for x in (row.get("mentioned_only_names") or ())
                if normalize_surface(x)
            }
            pred_mentioned = {
                normalize_surface(x)
                for x in (pred.get("mentioned_names") or ())
                if normalize_surface(x)
            }
            pred_depicted = {
                normalize_surface(x)
                for x in (pred.get("depicted_names") or ())
                if normalize_surface(x)
            }
            pred_top1_norm = normalize_surface(str(top1_name or ""))

            hijacked = bool(mentioned_only & pred_depicted) or (
                accepted and bool(pred_top1_norm) and pred_top1_norm in mentioned_only
            )
            recalled = bool(mentioned_only) and bool(mentioned_only & pred_mentioned)
            if hijacked:
                cm_hijacked += 1
            if recalled:
                cm_recalled += 1
            if (not hijacked) and (recalled if mentioned_only else True):
                cm_pass += 1

    by_category = {
        cat_name: {
            "total": st["total"],
            "known_n": st["known_n"],
            "unknown_n": st["unknown_n"],
            "top1": wilson_ci95(st["top1_hits"], st["known_n"]),
            "correct_and_accepted": wilson_ci95(st["correct_and_accepted"], st["known_n"]),
            "unknown_far": wilson_ci95(st["unknown_accepted"], st["unknown_n"]),
        }
        for cat_name, st in sorted(cat_stats.items())
    }

    total_accepted = accepted_known + unknown_accepted
    result: dict[str, Any] = {
        "n_total": len(eval_rows),
        "known_n": known_n,
        "unknown_n": unknown_n,
        "shuffled_control": shuffled_control,
        "catalog_coverage": (
            wilson_ci95(in_catalog_hits, known_n) if norm_catalog is not None else None
        ),
        "top1": wilson_ci95(top1_hits, known_n),
        "top5": wilson_ci95(top5_hits, known_n),
        "top50": wilson_ci95(top50_hits, known_n),
        "accepted_known": wilson_ci95(accepted_known, known_n),
        "correct_and_accepted": wilson_ci95(correct_and_accepted, known_n),
        "known_precision": wilson_ci95(correct_and_accepted, accepted_known),
        "overall_precision": wilson_ci95(correct_and_accepted, total_accepted),
        "unknown_far": wilson_ci95(unknown_accepted, unknown_n),
        "caption_mismatch": {
            "total": cm_total,
            "depicted_hijacked": wilson_ci95(cm_hijacked, cm_total),
            "mentioned_recalled": wilson_ci95(cm_recalled, cm_total),
            "separation_pass_rate": wilson_ci95(cm_pass, cm_total),
        },
        "error_breakdown": error_breakdown,
        "by_category": by_category,
        "per_item_vectors": {
            "top1_vec": top1_vec,
            "correct_accepted_vec": correct_accepted_vec,
            "accepted_vec": accepted_vec,
            "unknown_fa_vec": unknown_fa_vec,
            "known_mask": known_mask,
            "unknown_mask": unknown_mask,
        },
    }
    if ocr_eval is not None:
        result["ocr_eval"] = ocr_eval
    return result


def compare_arms_with_bootstrap(
    rows: Sequence[dict[str, Any]],
    arm_a_eval: dict[str, Any],
    arm_b_eval: dict[str, Any],
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute paired bootstrap 95% CIs for arm_b minus arm_a over identical items."""
    va = arm_a_eval["per_item_vectors"]
    vb = arm_b_eval["per_item_vectors"]
    n = len(rows)
    if len(va["top1_vec"]) != n or len(vb["top1_vec"]) != n:
        raise ValueError("per_item_vectors length must match rows length")

    known_idx = [i for i, r in enumerate(rows) if bool(r.get("known"))]
    unknown_idx = [i for i, r in enumerate(rows) if not bool(r.get("known"))]

    return {
        "n_total": n,
        "known_n": len(known_idx),
        "unknown_n": len(unknown_idx),
        "top1": paired_bootstrap_delta_ci95(
            [va["top1_vec"][i] for i in known_idx],
            [vb["top1_vec"][i] for i in known_idx],
            n_boot=n_boot,
            seed=seed,
        ),
        "correct_and_accepted": paired_bootstrap_delta_ci95(
            [va["correct_accepted_vec"][i] for i in known_idx],
            [vb["correct_accepted_vec"][i] for i in known_idx],
            n_boot=n_boot,
            seed=seed,
        ),
        "known_precision": paired_bootstrap_ratio_delta_ci95(
            [va["correct_accepted_vec"][i] for i in known_idx],
            [va["accepted_vec"][i] for i in known_idx],
            [vb["correct_accepted_vec"][i] for i in known_idx],
            [vb["accepted_vec"][i] for i in known_idx],
            n_boot=n_boot,
            seed=seed,
        ),
        "overall_precision": paired_bootstrap_ratio_delta_ci95(
            va["correct_accepted_vec"],
            va["accepted_vec"],
            vb["correct_accepted_vec"],
            vb["accepted_vec"],
            n_boot=n_boot,
            seed=seed,
        ),
        "unknown_far": paired_bootstrap_delta_ci95(
            [va["unknown_fa_vec"][i] for i in unknown_idx],
            [vb["unknown_fa_vec"][i] for i in unknown_idx],
            n_boot=n_boot,
            seed=seed,
        ),
    }

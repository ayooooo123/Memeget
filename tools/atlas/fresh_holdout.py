#!/usr/bin/env python3
"""Fresh held-out evaluation benchmark builder, fail-closed leakage validator, and scorer.

Provides a clean-licensed (Wikidata CC0 / Wikimedia Commons PD/CC0/CC-BY) held-out
evaluation manifest contract strictly disjoint from WorldBench v1 and all training or
prototype corpora, plus apples-to-apples scoring with a shuffled-label negative control.
"""
from __future__ import annotations

import copy
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from identity_gate import _normalize_name as normalize_name, gold_matches
from visual_prototypes import (
    MAX_PHASH_HAMMING,
    hamming as hamming_distance,
    normalize_url,
    phash_image as compute_phash,
)

__all__ = [
    "CAPTION_MISMATCH_TEMPLATES",
    "FRESH_SPLIT",
    "MAX_PHASH_HAMMING",
    "VALID_CATEGORIES",
    "VALID_SLICES",
    "build_caption_mismatch_traps",
    "compute_phash",
    "gold_matches",
    "hamming_distance",
    "load_fresh_manifest",
    "normalize_name",
    "normalize_qid",
    "normalize_url",
    "parse_phash",
    "save_fresh_manifest",
    "score_fresh_holdout",
    "select_fresh_entities",
    "validate_fresh_manifest",
]

FRESH_SPLIT = "fresh_test"

VALID_CATEGORIES: frozenset[str] = frozenset(
    {
        "actor_personality",
        "politics_public_figure",
        "tech_founder_ceo",
        "public_figure",
        "show_film_franchise",
        "tv_character",
        "film_character",
        "video_game",
        "meme_format",
        "unknown",
        "caption_mismatch_trap",
        "unsupported_abstention_trap",
    }
)

VALID_SLICES: frozenset[str] = frozenset(
    {
        "standard",
        "context_cue",
        "caption_mismatch",
        "unsupported_abstention",
    }
)

CAPTION_MISMATCH_TEMPLATES: tuple[str, ...] = (
    "When {name} says it will only take five minutes",
    "Nobody:\n{name}: hold my coffee",
    "POV: {name} just joined the group chat",
    "Me explaining the plot to {name} at 2am",
    "If {name} saw this timeline right now",
    "{name} fans waiting for the next announcement",
)

_QID_RE = re.compile(r"(?:^|/|wd:)([Qq][1-9][0-9]*)$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_PHASH_HEX_RE = re.compile(r"^(?:0[xX])?([0-9a-fA-F]{16})$")


def normalize_qid(value: object) -> str:
    """Normalize a Wikidata QID string to canonical uppercase 'Q<digits>' form."""
    text = str(value or "").strip()
    match = _QID_RE.search(text)
    if not match:
        raise ValueError(f"Invalid Wikidata QID: {value!r}")
    return match.group(1).upper()


def _normalize_qid_optional(value: object) -> str | None:
    if value is None or str(value).strip() == "":
        return None
    return normalize_qid(value)


def _normalize_sha256(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value.strip()):
        raise ValueError(f"Invalid 64-char hex SHA-256 in {label}: {value!r}")
    return value.strip().lower()


def parse_phash(value: object) -> int | None:
    """Parse an optional 64-bit perceptual hash from a 16-char hex string or integer."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Invalid perceptual hash: {value!r}")
    if isinstance(value, int):
        if value < 0 or value >= (1 << 64):
            raise ValueError(f"Perceptual hash out of 64-bit range: {value!r}")
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        match = _PHASH_HEX_RE.match(text)
        if not match:
            raise ValueError(f"Invalid 16-char hex perceptual hash: {value!r}")
        return int(match.group(1), 16)
    raise ValueError(f"Invalid perceptual hash type: {type(value).__name__}")


def load_fresh_manifest(path: Path) -> list[dict]:
    """Load a fresh holdout manifest JSONL file."""
    rows: list[dict] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict):
                raise ValueError(f"Manifest line {line_no} must be a JSON object")
            rows.append(item)
    return rows


def save_fresh_manifest(rows: Sequence[dict], path: Path) -> None:
    """Write fresh holdout manifest rows as UTF-8 JSONL."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate_fresh_manifest(
    rows: Sequence[dict],
    *,
    wb1_qids: set[str],
    forbidden_sha256: set[str],
    forbidden_urls: set[str],
    forbidden_phashes: Sequence[int] = (),
    max_phash_hamming: int = MAX_PHASH_HAMMING,
) -> dict:
    """Validate fresh holdout manifest schema and enforce fail-closed leakage gates.

    Raises ValueError on any empty required input, schema violation, internal duplicate,
    or WorldBench v1 / corpus / prototype leakage across QID, SHA-256, URL, or pHash.
    """
    if not rows:
        raise ValueError("Fresh manifest rows must not be empty")
    if not wb1_qids:
        raise ValueError("wb1_qids must not be empty (fail-closed leakage gate)")
    if not forbidden_sha256:
        raise ValueError("forbidden_sha256 must not be empty (fail-closed leakage gate)")
    if max_phash_hamming < 0:
        raise ValueError("max_phash_hamming must be >= 0")

    norm_wb1_qids = {normalize_qid(qid) for qid in wb1_qids}
    norm_forbidden_sha = {_normalize_sha256(sha, label="forbidden_sha256") for sha in forbidden_sha256}
    norm_forbidden_urls = {
        normalize_url(url) for url in forbidden_urls if isinstance(url, str) and url.strip()
    }
    norm_forbidden_phashes: list[int] = []
    for raw_ph in forbidden_phashes:
        parsed_ph = parse_phash(raw_ph)
        if parsed_ph is None:
            raise ValueError(f"Invalid entry in forbidden_phashes: {raw_ph!r}")
        norm_forbidden_phashes.append(parsed_ph)

    seen_ids: set[str] = set()
    seen_shas: set[str] = set()
    by_category: Counter[str] = Counter()
    by_slice: Counter[str] = Counter()
    known_count = 0
    unknown_count = 0

    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"Row {idx} must be a mapping")

        row_id = row.get("id")
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError(f"Row {idx} is missing a non-empty string 'id'")
        if row_id in seen_ids:
            raise ValueError(f"Duplicate row id in fresh manifest: {row_id}")
        seen_ids.add(row_id)

        split = row.get("split")
        if split != FRESH_SPLIT:
            raise ValueError(f"Row {row_id} has invalid split {split!r}; expected {FRESH_SPLIT!r}")

        known = row.get("known")
        if not isinstance(known, bool):
            raise ValueError(f"Row {row_id} 'known' must be a bool")

        category = row.get("category")
        if not isinstance(category, str) or category not in VALID_CATEGORIES:
            raise ValueError(f"Row {row_id} has invalid category: {category!r}")

        row_slice = row.get("slice")
        if not isinstance(row_slice, str) or row_slice not in VALID_SLICES:
            raise ValueError(f"Row {row_id} has invalid slice: {row_slice!r}")

        image = row.get("image")
        if not isinstance(image, str) or not image.strip():
            raise ValueError(f"Row {row_id} is missing a non-empty 'image' path")

        for text_field in ("ocr_text", "caption_text", "watermark_text"):
            if text_field in row and not isinstance(row[text_field], str):
                raise ValueError(f"Row {row_id} field {text_field!r} must be a str")

        sha = _normalize_sha256(row.get("image_sha256"), label=f"row {row_id}")
        if sha in seen_shas:
            raise ValueError(f"Duplicate image_sha256 in fresh manifest: {sha} (row {row_id})")
        seen_shas.add(sha)
        if sha in norm_forbidden_sha:
            raise ValueError(f"SHA-256 leakage: row {row_id} matches forbidden sha256 {sha}")

        source = row.get("source")
        if not isinstance(source, Mapping):
            raise ValueError(f"Row {row_id} 'source' must be a mapping")
        source_url = source.get("url")
        if not isinstance(source_url, str) or not source_url.strip():
            raise ValueError(f"Row {row_id} 'source.url' must be a non-empty string")
        for src_field in ("site", "license", "title"):
            if src_field in source and not isinstance(source[src_field], str):
                raise ValueError(f"Row {row_id} 'source.{src_field}' must be a str")
        if normalize_url(source_url) in norm_forbidden_urls:
            raise ValueError(f"URL leakage: row {row_id} matches forbidden URL {source_url}")

        phash_int = parse_phash(row.get("image_phash"))
        if phash_int is not None and norm_forbidden_phashes:
            for forbidden_ph in norm_forbidden_phashes:
                dist = hamming_distance(phash_int, forbidden_ph)
                if dist <= max_phash_hamming:
                    raise ValueError(
                        f"pHash leakage: row {row_id} has hamming distance {dist} <= {max_phash_hamming}"
                    )

        gold = row.get("gold")
        if known:
            if not isinstance(gold, Mapping):
                raise ValueError(f"Known row {row_id} must include a 'gold' mapping")
            gold_qid = normalize_qid(gold.get("entity_id"))
            gold_name = gold.get("entity_name")
            if not isinstance(gold_name, str) or not gold_name.strip():
                raise ValueError(f"Known row {row_id} 'gold.entity_name' must be a non-empty string")
            if "aliases" in gold and gold["aliases"] is not None:
                if not isinstance(gold["aliases"], (list, tuple)) or not all(
                    isinstance(a, str) for a in gold["aliases"]
                ):
                    raise ValueError(f"Known row {row_id} 'gold.aliases' must be a sequence of strings")
            if "realms" in gold and gold["realms"] is not None:
                if not isinstance(gold["realms"], (list, tuple)) or not all(
                    isinstance(r, str) for r in gold["realms"]
                ):
                    raise ValueError(f"Known row {row_id} 'gold.realms' must be a sequence of strings")
            if gold_qid in norm_wb1_qids:
                raise ValueError(f"WorldBench v1 QID leakage: row {row_id} references {gold_qid}")
            known_count += 1
        else:
            if gold is not None:
                raise ValueError(f"Unknown row {row_id} must have gold=None")
            unknown_count += 1

        mentioned_gold = row.get("mentioned_gold")
        if mentioned_gold is not None:
            if not isinstance(mentioned_gold, (list, tuple)) or not all(
                isinstance(name, str) and name.strip() for name in mentioned_gold
            ):
                raise ValueError(f"Row {row_id} 'mentioned_gold' must be a sequence of non-empty strings")

        by_category[category] += 1
        by_slice[row_slice] += 1

    return {
        "total": len(rows),
        "known": known_count,
        "unknown": unknown_count,
        "by_category": dict(sorted(by_category.items())),
        "by_slice": dict(sorted(by_slice.items())),
        "leak_hits": 0,
    }


def _to_entry_dict(entry: Any) -> dict:
    if is_dataclass(entry) and not isinstance(entry, type):
        return asdict(entry)
    if isinstance(entry, Mapping):
        return dict(entry)
    raise ValueError(f"Catalog entry must be a mapping or dataclass, got {type(entry).__name__}")


def _extract_entry_qid(entry: Mapping[str, Any]) -> str | None:
    for key in ("qid", "entity_id", "id"):
        raw = entry.get(key)
        if raw is not None and str(raw).strip():
            try:
                return normalize_qid(raw)
            except ValueError:
                return None
    return None


def _notability_band(entry: Mapping[str, Any]) -> tuple[int, int, int, int]:
    raw_links = entry.get("sitelinks")
    try:
        sitelinks = int(raw_links) if raw_links is not None else 0
    except (TypeError, ValueError):
        sitelinks = 0

    if sitelinks >= 50:
        link_tier = 5
    elif sitelinks >= 20:
        link_tier = 4
    elif sitelinks >= 10:
        link_tier = 3
    elif sitelinks >= 5:
        link_tier = 2
    elif sitelinks >= 1:
        link_tier = 1
    else:
        link_tier = 0

    has_wiki = 1 if str(entry.get("enwiki") or entry.get("wikipedia") or "").strip() else 0
    desc = str(entry.get("description") or "").strip()
    rich_desc = 1 if len(desc) >= 12 else 0
    desc_tier = min(len(desc) // 20, 3)
    return (link_tier, has_wiki, rich_desc, desc_tier)


def select_fresh_entities(
    catalog_entries: Sequence[dict],
    *,
    wb1_qids: set[str],
    per_kind_targets: dict[str, int],
    seed: int = 707,
) -> list[dict]:
    """Deterministically sample fresh entities disjoint from WorldBench v1.

    Stratifies across `per_kind_targets` (matching `category` or `kind`), prefers
    entities with stronger notability/Wikipedia/description richness, and applies a
    deterministic seeded shuffle within each notability band to prevent cherry-picking.
    """
    norm_wb1_qids = {normalize_qid(qid) for qid in wb1_qids}
    buckets: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    seen_qids: set[str] = set()

    for raw_entry in catalog_entries:
        entry = _to_entry_dict(raw_entry)
        qid = _extract_entry_qid(entry)
        if qid is None or qid in norm_wb1_qids or qid in seen_qids:
            continue
        name = str(entry.get("name") or entry.get("entity_name") or "").strip()
        if not name:
            continue

        bucket_key: str | None = None
        cat = entry.get("category")
        kind = entry.get("kind")
        if isinstance(cat, str) and cat in per_kind_targets:
            bucket_key = cat
        elif isinstance(kind, str) and kind in per_kind_targets:
            bucket_key = kind
        if bucket_key is None:
            continue

        seen_qids.add(qid)
        buckets[bucket_key].append((qid, entry))

    rng = random.Random(seed)
    selected: list[dict] = []

    for bucket_key, target in per_kind_targets.items():
        if target <= 0:
            continue
        candidates = buckets.get(bucket_key, [])
        if not candidates:
            continue

        bands: dict[tuple[int, int, int, int], list[tuple[str, dict]]] = defaultdict(list)
        for qid, entry in candidates:
            bands[_notability_band(entry)].append((qid, entry))

        picked = 0
        for band_key in sorted(bands.keys(), reverse=True):
            band_items = sorted(bands[band_key], key=lambda item: item[0])
            rng.shuffle(band_items)
            for _qid, entry in band_items:
                selected.append(copy.deepcopy(entry))
                picked += 1
                if picked >= target:
                    break
            if picked >= target:
                break

    return selected


def _decoy_conflicts_with_row(
    decoy_name: str,
    decoy_qid: str | None,
    decoy_aliases: Sequence[str],
    row: Mapping[str, Any],
) -> bool:
    gold = row.get("gold")
    if not isinstance(gold, Mapping):
        return False

    gold_qid = _normalize_qid_optional(gold.get("entity_id"))
    if decoy_qid is not None and gold_qid is not None and decoy_qid == gold_qid:
        return True
    if gold_matches(decoy_name, dict(gold)):
        return True
    for alias in decoy_aliases:
        if gold_matches(alias, dict(gold)):
            return True
    return False


def build_caption_mismatch_traps(
    base_rows: Sequence[dict],
    decoy_people: Sequence[dict],
    *,
    count: int = 20,
    seed: int = 708,
) -> list[dict]:
    """Deterministically build caption-mismatch stress rows with non-matching decoy people.

    Pairs base images with realistic meme captions naming a decoy person strictly distinct
    from each image's depicted gold entity, keeping `caption_text` separate from `ocr_text`.
    Pass a dedicated `base_rows` pool not otherwise included in the same manifest because
    each trap inherits its base image's `image_sha256` and `source.url`.
    """
    if count < 0:
        raise ValueError("count must be >= 0")
    if count == 0 or not base_rows:
        return []

    parsed_decoys: list[tuple[str, str, str | None, tuple[str, ...]]] = []
    seen_decoy_keys: set[tuple[str, str | None]] = set()
    for raw_decoy in decoy_people:
        decoy = _to_entry_dict(raw_decoy)
        name = str(decoy.get("entity_name") or decoy.get("name") or "").strip()
        norm = normalize_name(name)
        if not name or not norm:
            continue
        qid = _extract_entry_qid(decoy)
        aliases = tuple(str(a).strip() for a in (decoy.get("aliases") or ()) if str(a).strip())
        dedup_key = (norm, qid)
        if dedup_key in seen_decoy_keys:
            continue
        seen_decoy_keys.add(dedup_key)
        parsed_decoys.append((name, norm, qid, aliases))

    if not parsed_decoys:
        raise ValueError("decoy_people must contain at least one named entity")

    # Sort deterministically before shuffling so output is invariant to caller input order.
    parsed_decoys.sort(key=lambda item: (item[2] or "", item[1], item[0]))

    eligible_rows: list[tuple[str, int, Mapping[str, Any]]] = []
    for idx, row in enumerate(base_rows):
        if any(
            not _decoy_conflicts_with_row(name, qid, aliases, row)
            for name, _norm, qid, aliases in parsed_decoys
        ):
            eligible_rows.append((str(row.get("id") or ""), idx, row))

    if not eligible_rows:
        raise ValueError("No base_rows have a valid non-matching decoy in decoy_people")

    eligible_rows.sort(key=lambda item: (item[0], item[1]))
    rng = random.Random(seed)
    rng.shuffle(eligible_rows)

    traps: list[dict] = []
    decoy_pool = list(parsed_decoys)
    rng.shuffle(decoy_pool)

    for trap_num, (_base_id, _idx, base_row) in enumerate(eligible_rows[:count], start=1):
        ocr_norm = normalize_name(base_row.get("ocr_text", ""))
        non_conflicting = [
            item
            for item in decoy_pool
            if not _decoy_conflicts_with_row(item[0], item[2], item[3], base_row)
        ]
        # Prefer a decoy not already mentioned in pixel OCR so the cue comes purely from caption_text.
        caption_only = [item for item in non_conflicting if not ocr_norm or item[1] not in ocr_norm]
        candidates = caption_only or non_conflicting
        decoy_name = candidates[(trap_num - 1) % len(candidates)][0]

        template = CAPTION_MISMATCH_TEMPLATES[rng.randrange(len(CAPTION_MISMATCH_TEMPLATES))]
        trap = copy.deepcopy(dict(base_row))
        trap["id"] = f"wb2-fresh-c{trap_num:04d}"
        trap["split"] = FRESH_SPLIT
        trap["category"] = "caption_mismatch_trap"
        trap["slice"] = "caption_mismatch"
        trap["ocr_text"] = str(base_row.get("ocr_text", ""))
        trap["watermark_text"] = str(base_row.get("watermark_text", ""))
        trap["caption_text"] = template.format(name=decoy_name)
        trap["mentioned_gold"] = [decoy_name]
        traps.append(trap)

    return traps


def _top_k_indices(row_scores: np.ndarray, k: int) -> np.ndarray:
    """Return top-k entity indices sorted by descending score with ascending-index tie-breaking."""
    n = row_scores.shape[0]
    if n == 0 or k <= 0:
        return np.empty(0, dtype=np.int64)
    k_eff = min(k, n)
    if n <= 2048 or k_eff == n:
        return np.argsort(-row_scores, kind="stable")[:k_eff]

    neg = -row_scores
    part = np.argpartition(neg, k_eff - 1)
    thresh = neg[part[k_eff - 1]]
    strictly_better = np.flatnonzero(neg < thresh)
    tied = np.flatnonzero(neg == thresh)
    ordered_better = strictly_better[np.argsort(neg[strictly_better], kind="stable")]
    need = k_eff - ordered_better.shape[0]
    return np.concatenate([ordered_better, tied[:need]])


def _gold_is_covered(
    gold: Mapping[str, Any],
    *,
    catalog_qid_set: set[str] | None,
    catalog_name_set: set[str],
) -> bool:
    if catalog_qid_set is not None:
        gold_qid = _normalize_qid_optional(gold.get("entity_id"))
        if gold_qid is not None:
            return gold_qid in catalog_qid_set
    names = [gold.get("entity_name", "")] + list(gold.get("aliases") or ())
    return any(normalize_name(name) in catalog_name_set for name in names if normalize_name(name))


def score_fresh_holdout(
    rows: Sequence[dict],
    scores: np.ndarray,
    entity_names: Sequence[str],
    accepted_mask: np.ndarray,
    *,
    depicted_top1_names: Sequence[str | None] | None = None,
    mentioned_lists: Sequence[Sequence[str]] | None = None,
    abstained_person_mask: Sequence[bool] | None = None,
    entity_qids: Sequence[str] | None = None,
    shuffle_seed: int | None = None,
) -> dict:
    """Score fresh holdout predictions with Step 5/6 apples-to-apples metrics.

    When `shuffle_seed` is provided, deterministically permutes `gold` labels across
    known rows as a negative control and adds `"shuffled_control": True`.
    """
    n_rows = len(rows)
    n_entities = len(entity_names)

    scores_arr = np.asarray(scores, dtype=np.float64)
    if scores_arr.ndim != 2 or scores_arr.shape != (n_rows, n_entities):
        raise ValueError(
            f"scores must have shape ({n_rows}, {n_entities}), got {tuple(scores_arr.shape)}"
        )

    accepted_arr = np.asarray(accepted_mask, dtype=bool)
    if accepted_arr.ndim != 1 or accepted_arr.shape[0] != n_rows:
        raise ValueError(
            f"accepted_mask must have shape ({n_rows},), got {tuple(accepted_arr.shape)}"
        )

    if depicted_top1_names is not None and len(depicted_top1_names) != n_rows:
        raise ValueError(f"depicted_top1_names length {len(depicted_top1_names)} != {n_rows}")
    if mentioned_lists is not None and len(mentioned_lists) != n_rows:
        raise ValueError(f"mentioned_lists length {len(mentioned_lists)} != {n_rows}")
    if abstained_person_mask is not None and len(abstained_person_mask) != n_rows:
        raise ValueError(f"abstained_person_mask length {len(abstained_person_mask)} != {n_rows}")
    if entity_qids is not None and len(entity_qids) != n_entities:
        raise ValueError(f"entity_qids length {len(entity_qids)} != {n_entities}")

    eval_rows = [dict(row) for row in rows]
    if shuffle_seed is not None:
        known_indices = [i for i, row in enumerate(eval_rows) if bool(row.get("known"))]
        if len(known_indices) >= 2:
            rng = random.Random(shuffle_seed)
            perm = list(range(len(known_indices)))
            # Sattolo cyclic derangement guarantees no known row keeps its own gold label.
            for idx in range(len(perm) - 1, 0, -1):
                swap_idx = rng.randrange(idx)
                perm[idx], perm[swap_idx] = perm[swap_idx], perm[idx]
            orig_golds = [eval_rows[i].get("gold") for i in known_indices]
            for dst_pos, src_pos in enumerate(perm):
                eval_rows[known_indices[dst_pos]]["gold"] = orig_golds[src_pos]

    catalog_qid_set: set[str] | None = None
    if entity_qids is not None:
        catalog_qid_set = {
            q for q in (_normalize_qid_optional(raw) for raw in entity_qids) if q is not None
        }
    catalog_name_set = {normalize_name(name) for name in entity_names if normalize_name(name)}

    known_n = 0
    unknown_n = 0
    catalog_covered = 0
    top1_hits = 0
    top5_hits = 0
    top50_hits = 0
    accepted_known = 0
    correct_and_accepted = 0
    unknown_accepted = 0

    cat_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "known": 0, "covered": 0, "top1_hits": 0, "top5_hits": 0, "top50_hits": 0}
    )

    cm_total = 0
    cm_recalled = 0
    cm_hijacked = 0
    cm_passed = 0

    ua_total = 0
    ua_abstained = 0

    for i, row in enumerate(eval_rows):
        is_known = bool(row.get("known"))
        is_accepted = bool(accepted_arr[i])
        category = str(row.get("category") or "unknown")
        row_slice = str(row.get("slice") or "standard")

        cstat = cat_stats[category]
        cstat["total"] += 1

        top_indices = _top_k_indices(scores_arr[i], 50)
        top1_idx = int(top_indices[0]) if top_indices.shape[0] > 0 else None

        if is_known:
            known_n += 1
            cstat["known"] += 1
            gold = row.get("gold")
            if not isinstance(gold, dict):
                raise ValueError(f"Known row {row.get('id', i)} is missing a 'gold' dict")

            if _gold_is_covered(gold, catalog_qid_set=catalog_qid_set, catalog_name_set=catalog_name_set):
                catalog_covered += 1
                cstat["covered"] += 1

            hit1 = top1_idx is not None and gold_matches(entity_names[top1_idx], gold)
            hit5 = hit1 or any(
                gold_matches(entity_names[int(ent_idx)], gold) for ent_idx in top_indices[1:5]
            )
            hit50 = hit5 or any(
                gold_matches(entity_names[int(ent_idx)], gold) for ent_idx in top_indices[5:50]
            )

            if hit1:
                top1_hits += 1
                cstat["top1_hits"] += 1
            if hit5:
                top5_hits += 1
                cstat["top5_hits"] += 1
            if hit50:
                top50_hits += 1
                cstat["top50_hits"] += 1

            if is_accepted:
                accepted_known += 1
                if hit1:
                    correct_and_accepted += 1
        else:
            unknown_n += 1
            if is_accepted:
                unknown_accepted += 1

        if row_slice == "caption_mismatch":
            cm_total += 1
            decoys = [
                normalize_name(name)
                for name in (row.get("mentioned_gold") or ())
                if normalize_name(name)
            ]
            mentioned_norm = {
                normalize_name(name)
                for name in (mentioned_lists[i] if mentioned_lists is not None else ())
                if normalize_name(name)
            }
            if depicted_top1_names is not None:
                depicted_raw = depicted_top1_names[i]
            else:
                depicted_raw = entity_names[top1_idx] if top1_idx is not None else None
            depicted_norm = normalize_name(depicted_raw) if depicted_raw else ""

            recalled = bool(decoys) and all(decoy in mentioned_norm for decoy in decoys)
            hijacked = bool(depicted_norm) and any(decoy == depicted_norm for decoy in decoys)
            if recalled:
                cm_recalled += 1
            if hijacked:
                cm_hijacked += 1
            if recalled and not hijacked:
                cm_passed += 1

        if row_slice == "unsupported_abstention":
            ua_total += 1
            abstained_person = (
                bool(abstained_person_mask[i]) if abstained_person_mask is not None else False
            )
            if abstained_person and not is_accepted:
                ua_abstained += 1

    total_accepted = accepted_known + unknown_accepted
    by_category = {
        cat: {
            "total": stats["total"],
            "covered": stats["covered"],
            "top1": stats["top1_hits"] / stats["known"] if stats["known"] else 0.0,
            "top5": stats["top5_hits"] / stats["known"] if stats["known"] else 0.0,
            "top50": stats["top50_hits"] / stats["known"] if stats["known"] else 0.0,
        }
        for cat, stats in sorted(cat_stats.items())
    }

    report: dict[str, Any] = {
        "known_n": known_n,
        "unknown_n": unknown_n,
        "catalog_covered": catalog_covered,
        "catalog_coverage_rate": catalog_covered / known_n if known_n else 0.0,
        "top1": top1_hits / known_n if known_n else 0.0,
        "top1_hits": top1_hits,
        "top5": top5_hits / known_n if known_n else 0.0,
        "top5_hits": top5_hits,
        "top50": top50_hits / known_n if known_n else 0.0,
        "top50_hits": top50_hits,
        "accepted_known": accepted_known,
        "accepted_known_rate": accepted_known / known_n if known_n else 0.0,
        "correct_and_accepted": correct_and_accepted,
        "correct_and_accepted_rate": correct_and_accepted / known_n if known_n else 0.0,
        "known_precision": correct_and_accepted / accepted_known if accepted_known else 0.0,
        "unknown_accepted": unknown_accepted,
        "unknown_far": unknown_accepted / unknown_n if unknown_n else 0.0,
        "overall_precision": correct_and_accepted / total_accepted if total_accepted else 0.0,
        "by_category": by_category,
        "caption_mismatch": {
            "total": cm_total,
            "mentioned_recalled": cm_recalled,
            "depicted_hijacked": cm_hijacked,
            "separation_pass_rate": cm_passed / cm_total if cm_total else 0.0,
        },
        "unsupported_abstention": {
            "total": ua_total,
            "abstained": ua_abstained,
            "abstention_rate": ua_abstained / ua_total if ua_total else 0.0,
        },
    }
    if shuffle_seed is not None:
        report["shuffled_control"] = True
    return report

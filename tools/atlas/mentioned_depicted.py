#!/usr/bin/env python3
"""Separate OCR/caption-mentioned entities from visually depicted entities.

Meme captions frequently name a person or character who is NOT pictured in the image
(e.g., an Impact caption naming "Serena Williams" over a podcast still of a different
person). Vision encoders can also read large caption text directly from pixels.

This module enforces two invariants:
1. Entities matched in OCR/caption text are always reported under `mentioned_entities`.
2. OCR text never boosts `person` or `character` into `depicted_entities`. When a
   caption-masked image score is supplied, candidates whose visual match collapses once
   caption regions are masked are suppressed from `depicted_entities`.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Sequence

import numpy as np

_NON_ALNUM = re.compile(r"[^a-z0-9]+")

# Short or overly common English words that collide with work/brand titles in OCR captions.
_GENERIC_OCR_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "for", "with", "from", "this", "that", "here", "there",
        "animals", "attraction", "awkward", "character", "diner", "earth", "truth", "radio",
        "italy", "america", "world", "people", "person", "movie", "music", "video", "photo",
        "house", "home", "time", "life", "love", "work", "game", "play", "show", "news",
        "real", "good", "best", "free", "more", "most", "very", "just", "only", "back",
        "man", "men", "woman", "women", "girl", "boy", "king", "queen", "hero", "star",
        "chuck", "frances", "anthony", "chocolate", "engineer", "podcast", "team", "casts",
    }
)

_OCR_ELIGIBLE_DEPICTED_KINDS = frozenset({"work", "format", "brand"})


def normalize_surface(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    cleaned = _NON_ALNUM.sub(" ", ascii_text.lower()).strip()
    return " ".join(cleaned.split())


def build_alias_index(
    entities: Sequence[dict],
    *,
    min_chars: int = 5,
    min_single_word_chars: int = 6,
) -> dict[str, list[int]]:
    """Map normalized entity names/aliases to entity indices, dropping generic single words."""
    index: dict[str, list[int]] = {}
    for pos, ent in enumerate(entities):
        raw_surfaces = [str(ent.get("name", ""))] + [str(a) for a in (ent.get("aliases") or ())]
        seen_for_ent: set[str] = set()
        for raw in raw_surfaces:
            surf = normalize_surface(raw)
            if not surf or surf in seen_for_ent:
                continue
            words = surf.split()
            if len(surf) < min_chars:
                continue
            if len(words) == 1 and (len(surf) < min_single_word_chars or surf in _GENERIC_OCR_STOPWORDS):
                continue
            if surf in _GENERIC_OCR_STOPWORDS:
                continue
            seen_for_ent.add(surf)
            index.setdefault(surf, []).append(pos)
    return index


def extract_mentioned_entities(
    ocr_text: str,
    entities: Sequence[dict],
    alias_index: dict[str, list[int]] | None = None,
    *,
    max_ngram: int = 5,
) -> list[dict]:
    """Return distinct entities explicitly named in OCR/caption text (whole-word matches)."""
    norm_ocr = normalize_surface(ocr_text)
    if not norm_ocr:
        return []
    idx = alias_index if alias_index is not None else build_alias_index(entities)
    tokens = norm_ocr.split()
    n_tok = len(tokens)
    matched_pos: dict[int, str] = {}
    for span_len in range(min(max_ngram, n_tok), 0, -1):
        for start in range(0, n_tok - span_len + 1):
            phrase = " ".join(tokens[start : start + span_len])
            positions = idx.get(phrase)
            if not positions:
                continue
            for pos in positions:
                if pos not in matched_pos:
                    matched_pos[pos] = phrase
    out = []
    for pos, phrase in sorted(matched_pos.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        ent = entities[pos]
        out.append(
            {
                "index": pos,
                "id": ent.get("id", ""),
                "name": ent.get("name", ""),
                "kind": ent.get("kind", "other"),
                "matched_text": phrase,
                "source": "ocr",
            }
        )
    return out


def mask_caption_bands(
    rgb: np.ndarray,
    ocr_boxes: Iterable[tuple[int, int, int, int]] | None = None,
    *,
    top_frac: float = 0.20,
    bottom_frac: float = 0.18,
    pad_px: int = 6,
) -> np.ndarray:
    """Mask OCR text boxes (or top/bottom meme caption strips) with interior median color."""
    arr = np.asarray(rgb, dtype=np.uint8).copy()
    if arr.ndim != 3 or arr.shape[0] < 8 or arr.shape[1] < 8:
        return arr
    h, w = arr.shape[:2]
    y0, y1 = int(h * 0.25), max(int(h * 0.25) + 1, int(h * 0.75))
    fill = np.median(arr[y0:y1], axis=(0, 1)).astype(np.uint8)
    boxes = list(ocr_boxes) if ocr_boxes is not None else []
    if boxes:
        for bx0, by0, bx1, by1 in boxes:
            x0 = max(0, int(bx0) - pad_px)
            x1 = min(w, int(bx1) + pad_px)
            yy0 = max(0, int(by0) - pad_px)
            yy1 = min(h, int(by1) + pad_px)
            if x1 > x0 and yy1 > yy0:
                arr[yy0:yy1, x0:x1] = fill
        return arr
    top_h = int(round(h * max(0.0, min(0.45, top_frac))))
    bot_h = int(round(h * max(0.0, min(0.45, bottom_frac))))
    if top_h > 0:
        arr[:top_h, :] = fill
    if bot_h > 0:
        arr[h - bot_h :, :] = fill
    return arr


def split_mentioned_depicted(
    full_scores: np.ndarray,
    entities: Sequence[dict],
    ocr_text: str = "",
    *,
    masked_scores: np.ndarray | None = None,
    alias_index: dict[str, list[int]] | None = None,
    top_k: int = 5,
    ocr_work_boost: float = 0.04,
    contrast_drop_min: float = 0.08,
    masked_floor: float = 0.12,
    depicted_min_score: float = -1e9,
) -> dict:
    """Split entity predictions into `depicted_entities` vs `mentioned_entities`.

    - `mentioned_entities`: whole-word OCR/caption matches.
    - `depicted_entities`: visual-first ranking. Never applies OCR boosts to `person` or
      `character`. When `masked_scores` is provided and OCR text is present, uses the
      caption-masked visual score to reject entities that only matched because the encoder
      read caption pixels (drop >= `contrast_drop_min` and `masked_score < masked_floor`).
    """
    full = np.asarray(full_scores, dtype=np.float32).reshape(-1)
    if len(full) != len(entities):
        raise ValueError(f"scores length {len(full)} != entities length {len(entities)}")
    masked = None if masked_scores is None else np.asarray(masked_scores, dtype=np.float32).reshape(-1)
    if masked is not None and len(masked) != len(entities):
        raise ValueError(f"masked_scores length {len(masked)} != entities length {len(entities)}")

    mentioned = extract_mentioned_entities(ocr_text, entities, alias_index=alias_index)
    mentioned_indices = {m["index"] for m in mentioned}
    has_ocr = bool(normalize_surface(ocr_text))

    # For images with caption text and a caption-masked view, visual scoring starts from
    # the caption-masked view so Impact captions cannot hijack person/character scores.
    base = masked.copy() if (masked is not None and has_ocr) else full.copy()
    suppressed: set[int] = set()

    for idx in mentioned_indices:
        kind = str(entities[idx].get("kind", "other"))
        if kind in _OCR_ELIGIBLE_DEPICTED_KINDS:
            # Titles/logos on covers & posters may reinforce visual support for works/formats/brands.
            base[idx] = max(float(full[idx]), float(base[idx])) + float(ocr_work_boost)
        else:
            # Person or character named in caption text: NEVER add OCR boost; suppress from
            # depicted if visual evidence without the caption is weak or collapses under masking.
            if masked is not None:
                drop = float(full[idx]) - float(masked[idx])
                if float(masked[idx]) < masked_floor or drop >= contrast_drop_min:
                    suppressed.add(idx)

    if masked is not None and has_ocr:
        # Also catch partial-word caption reads (e.g. "Williams" or "Engineer" read from pixels).
        drops = full - masked
        for idx in np.flatnonzero((drops >= contrast_drop_min) & (masked < masked_floor)):
            kind = str(entities[int(idx)].get("kind", "other"))
            if kind not in _OCR_ELIGIBLE_DEPICTED_KINDS:
                suppressed.add(int(idx))

    if suppressed:
        for idx in suppressed:
            base[idx] = -1e9

    k = min(max(1, int(top_k)), len(entities))
    top_idx = np.argpartition(-base, k - 1)[:k]
    top_idx = top_idx[np.argsort(-base[top_idx])]

    depicted = []
    for idx in top_idx:
        i = int(idx)
        sc = float(base[i])
        if sc <= -1e8 or sc < depicted_min_score:
            continue
        ent = entities[i]
        depicted.append(
            {
                "index": i,
                "id": ent.get("id", ""),
                "name": ent.get("name", ""),
                "kind": ent.get("kind", "other"),
                "score": sc,
                "full_score": float(full[i]),
                "masked_score": None if masked is None else float(masked[i]),
            }
        )

    return {
        "depicted_entities": depicted,
        "mentioned_entities": mentioned,
        "suppressed_from_depicted": sorted(suppressed),
    }

#!/usr/bin/env python3
"""Clean, entity-agnostic OCR + visual score fusion and calibration for Atlas.

Replaces complex context heuristics with:
1. Meme-host / stock-photo boilerplate stripping before OCR matching.
2. Generic common-English stopword guard (single words + "the <stopword>" titles).
3. Glued multi-word canonical name recovery for PP-OCRv3 collapsed tokens (len >= 10).
4. Clean brand-only watermark matching (known broadcast/platform tokens or corner brand bugs).
5. Additive visual+OCR fusion: `fused_score = visual_score + alpha * ocr_strength` (default OFF).
6. Fail-closed 8-feature L2 logistic `OcrFusionCalibrator` (`threshold = +inf` if precision unmet).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, ClassVar, Mapping, Sequence

import numpy as np

from identity_gate import _fit_logistic_l2, stratified_kfold_indices
from mentioned_depicted import _GENERIC_OCR_STOPWORDS, build_alias_index, normalize_surface

DEFAULT_OCR_FUSION_ENABLED: bool = False
DEFAULT_OCR_FUSION_ALPHA: float = 0.04

# Clean, generic broadcast/platform watermark bug tokens.
DEFAULT_WATERMARK_ALIASES: dict[str, tuple[str, ...]] = {
    "hbo": ("hbo", "home box office"),
    "cnn": ("cnn", "cable news network"),
    "bbc": ("bbc", "bbc news", "bbc one", "bbc world"),
    "nbc": ("nbc", "nbc news"),
    "cbs": ("cbs", "cbs news"),
    "abc": ("abc", "abc news"),
    "fox": ("fox",),
    "espn": ("espn",),
    "mtv": ("mtv",),
    "amc": ("amc",),
    "tnt": ("tnt",),
    "tbs": ("tbs",),
    "snl": ("snl", "saturday night live"),
    "wwe": ("wwe",),
    "ufc": ("ufc",),
    "nba": ("nba",),
    "nfl": ("nfl",),
    "nasa": ("nasa",),
    "ted": ("ted", "ted talks"),
    "netflix": ("netflix",),
    "hulu": ("hulu",),
    "espn+": ("espn+", "espn plus"),
    "msnbc": ("msnbc",),
    "cnbc": ("cnbc",),
    "pbs": ("pbs", "pbs newshour"),
    "fx": ("fx", "fx networks"),
    "adult swim": ("adult swim",),
    "comedy central": ("comedy central",),
    "fox news": ("fox news", "fox news channel"),
    "sky news": ("sky news",),
}

# Short tokens that can occur as ordinary words in prose; in free OCR text (outside explicit
# corner watermark_text), require a standalone line, broadcast-bug modifier line, or standout
# uppercase acronym inside mixed-case text.
_STRICT_OCR_WATERMARK_TOKENS: frozenset[str] = frozenset(
    {"fox", "ted", "fx", "abc", "cbs", "nbc", "pbs", "amc", "tnt", "tbs", "mtv", "snl"}
)
_WATERMARK_LINE_MODIFIERS: frozenset[str] = frozenset(
    {
        "live",
        "hd",
        "uhd",
        "4k",
        "tv",
        "news",
        "sports",
        "now",
        "plus",
        "exclusive",
        "breaking",
        "replay",
        "originals",
        "channel",
        "network",
    }
)

# Generic meme-host / stock-photo boilerplate watermarks (never target pop-culture entities).
MEME_HOST_BOILERPLATE_RE = re.compile(
    r"(?:"
    r"\bifunny(?:\s*\.\s*c[oe0]?)?\b"
    r"|\bfunny\s*\.\s*c[oe0]\b"
    r"|\bimgflip(?:\s*\.\s*com)?\b"
    r"|\bmade\s+with\s+mematic\b|\bmematic\b"
    r"|\b9gag(?:\s*\.\s*com)?\b"
    r"|\bshutterstock\b|\bgetty\s*images?\b|\bistock(?:photo)?\b|\balamy\b|\bdreamstime\b"
    r"|\bcheezburger\b|\bknow\s*your\s*meme\b|\bquickmeme\b|\bmakeameme\b"
    r")",
    re.I,
)

# Common everyday English single words that collide with movie/show/book/character titles.
EXTRA_COMMON_ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "after", "again", "alone", "always", "american", "another", "around", "before",
        "being", "better", "between", "black", "blood", "boy", "brother", "car", "change",
        "child", "children", "close", "coming", "control", "country", "crash", "crazy",
        "dark", "death", "different", "doing", "dream", "driver", "earth", "enough",
        "every", "everything", "family", "father", "fight", "final", "first", "forest",
        "forever", "found", "friend", "friends", "fucking", "funny", "future", "getting",
        "ghost", "going", "great", "green", "happy", "heart", "hello", "history", "house",
        "human", "inside", "killer", "kingdom", "knowing", "laugh", "legend", "letter",
        "life", "light", "lightning", "little", "living", "looking", "magic", "making",
        "man", "master", "matter", "maybe", "memory", "might", "million", "minute",
        "modern", "moment", "money", "monster", "morning", "mother", "movie", "music",
        "myself", "natural", "never", "night", "normal", "nothing", "number", "office",
        "order", "other", "outside", "party", "people", "perfect", "person", "picture",
        "place", "planet", "player", "please", "point", "police", "power", "pretty",
        "prince", "princess", "problem", "public", "queen", "question", "quick", "quiet",
        "ready", "really", "reason", "remember", "return", "right", "river", "running",
        "school", "second", "secret", "shadow", "short", "should", "silence", "silver",
        "simple", "single", "sister", "sleep", "small", "smile", "someone", "something",
        "sometimes", "sorry", "sound", "space", "special", "spirit", "spring", "stand",
        "start", "state", "still", "stone", "stories", "story", "strange", "street",
        "strong", "summer", "super", "sweet", "system", "table", "taking", "talking",
        "thank", "thanks", "their", "there", "these", "thing", "things", "think",
        "thinking", "third", "those", "though", "thought", "three", "through", "today",
        "together", "tomorrow", "tonight", "touch", "train", "trouble", "trust", "truth",
        "trying", "under", "until", "using", "video", "voice", "waiting", "walking",
        "wanted", "watching", "water", "welcome", "where", "which", "while", "white",
        "whole", "winter", "without", "woman", "women", "wonder", "working", "world",
        "wrong", "young", "yourself", "it", "you", "me", "us", "we", "he", "she", "they",
        "him", "her", "them", "all", "one", "two", "now", "new", "old", "big", "bad",
        "good", "best", "real", "true", "fake", "free", "fast", "hard", "high", "last",
        "long", "lost", "love", "hate", "home", "here", "back", "down", "over", "into",
        "from", "with", "this", "that", "what", "when", "who", "why", "how", "yes", "no",
        "not", "just", "only", "very", "much", "more", "most", "some", "many", "such",
        "even", "also",
    }
)

COMMON_ENGLISH_STOPWORDS: frozenset[str] = _GENERIC_OCR_STOPWORDS | EXTRA_COMMON_ENGLISH_STOPWORDS

_WM_NON_ALNUM_PLUS = re.compile(r"[^a-z0-9+]+")


def strip_meme_host_boilerplate(text: str) -> str:
    """Remove generic meme-host and stock-photo boilerplate watermarks from OCR text."""
    return MEME_HOST_BOILERPLATE_RE.sub(" ", str(text or ""))


def _normalize_watermark_token(text: str) -> str:
    cleaned = _WM_NON_ALNUM_PLUS.sub(" ", str(text or "").lower()).strip()
    return " ".join(cleaned.split())


def _entity_surfaces(entity: Mapping[str, Any]) -> list[str]:
    surfaces: list[str] = []
    seen: set[str] = set()
    raw_names = [entity.get("name", "")] + list(entity.get("aliases") or [])
    for raw in raw_names:
        norm = normalize_surface(str(raw or ""))
        if norm and norm not in seen:
            seen.add(norm)
            surfaces.append(norm)
    return surfaces


def _line_has_strict_watermark(raw_line: str, token: str) -> bool:
    """Check whether a short watermark token appears as a genuine bug/acronym on a raw line."""
    norm_line = _normalize_watermark_token(raw_line)
    if not norm_line:
        return False
    words = norm_line.split()
    if token not in words:
        return False
    if len(words) == 1:
        return True
    if len(words) <= 3 and all(w == token or w in _WATERMARK_LINE_MODIFIERS for w in words):
        return True
    # Standout uppercase acronym inside mixed-case text (never all-caps Impact prose).
    has_lower = any(ch.islower() for ch in raw_line)
    if has_lower:
        pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(token.upper())}(?![A-Za-z0-9])")
        if pat.search(raw_line):
            return True
    return False


@dataclass(frozen=True)
class OcrEntityMatch:
    """Single clean OCR-to-catalog entity match."""

    index: int
    entity_id: str
    name: str
    kind: str
    matched_text: str
    match_type: str
    ocr_score: float
    strength: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "id": self.entity_id,
            "name": self.name,
            "kind": self.kind,
            "matched_text": self.matched_text,
            "match_type": self.match_type,
            "ocr_score": float(self.ocr_score),
            "strength": float(self.strength),
        }


class CleanOcrMatcher:
    """Entity-agnostic OCR-to-catalog matcher with boilerplate, stopword, glued, and watermark hygiene."""

    def __init__(
        self,
        entities: Sequence[Mapping[str, Any]],
        sitelinks: Mapping[str, int] | None = None,
    ) -> None:
        self.entities: list[dict[str, Any]] = [dict(e) for e in entities]
        self.sitelinks: dict[str, int] = dict(sitelinks or {})
        self.stopwords: frozenset[str] = COMMON_ENGLISH_STOPWORDS

        self.canonical_name_norm: list[str] = [
            normalize_surface(str(ent.get("name", ""))) for ent in self.entities
        ]

        # 1. Clean alias index (delegates to build_alias_index for >= 5 char floor, then filters
        #    common English stopwords and "the <stopword>" 2-word titles) + single-word canonical >= 5.
        raw_alias_index = build_alias_index(self.entities)
        self.clean_alias_index: dict[str, list[int]] = {}
        for surf, idxs in raw_alias_index.items():
            toks = surf.split()
            if len(toks) == 1 and surf in self.stopwords:
                continue
            if len(toks) == 2 and toks[0] == "the" and toks[1] in self.stopwords:
                continue
            self.clean_alias_index[surf] = idxs

        self.clean_single5: dict[str, list[int]] = {}
        for pos in range(len(self.entities)):
            canon = self.canonical_name_norm[pos]
            canon_toks = canon.split()
            if len(canon_toks) == 1 and len(canon) >= 5 and canon not in self.stopwords:
                self.clean_single5.setdefault(canon, []).append(pos)

        # 2. Glued multi-word canonical names (len(nospace) >= 10, non-numeric), bucketed by 3-char prefix.
        self.glued_canonical: dict[str, list[int]] = {}
        for pos, norm_name in enumerate(self.canonical_name_norm):
            toks = norm_name.split()
            if len(toks) >= 2:
                ns = "".join(toks)
                if len(ns) >= 10 and not ns.isdigit():
                    self.glued_canonical.setdefault(ns, []).append(pos)

        self._glued_by_tri: dict[str, list[tuple[str, list[int]]]] = {}
        for ns, idxs in self.glued_canonical.items():
            self._glued_by_tri.setdefault(ns[:3], []).append((ns, idxs))

        # 3. Clean watermark surface map: ONLY kind == "brand" (non-stopword, len >= 3 or known token).
        self._known_wm_tokens: set[str] = set()
        self._wm_alias_to_canon: dict[str, str] = {}
        for canon, aliases in DEFAULT_WATERMARK_ALIASES.items():
            c_norm = _normalize_watermark_token(canon)
            if c_norm:
                self._known_wm_tokens.add(c_norm)
                self._wm_alias_to_canon[c_norm] = c_norm
            for alias in aliases:
                a_norm = _normalize_watermark_token(alias)
                if a_norm:
                    self._known_wm_tokens.add(a_norm)
                    self._wm_alias_to_canon[a_norm] = c_norm

        self._clean_brand_wm_map: dict[str, list[int]] = {}
        for pos, ent in enumerate(self.entities):
            if str(ent.get("kind", "other")) != "brand":
                continue
            seen_wm: set[str] = set()
            raw_names = [ent.get("name", "")] + list(ent.get("aliases") or [])
            for raw in raw_names:
                tok = _normalize_watermark_token(str(raw or ""))
                if not tok or tok in self.stopwords or tok in seen_wm:
                    continue
                if len(tok) < 3 and tok not in self._known_wm_tokens:
                    continue
                seen_wm.add(tok)
                self._clean_brand_wm_map.setdefault(tok, []).append(pos)
                # Also index under canonical watermark alias if this surface is a known alias.
                mapped = self._wm_alias_to_canon.get(tok)
                if mapped and mapped != tok and mapped not in seen_wm:
                    seen_wm.add(mapped)
                    self._clean_brand_wm_map.setdefault(mapped, []).append(pos)

    def _sitelink_rank(self, pos: int) -> int:
        qid = str(self.entities[pos].get("id", "")).split(":")[-1]
        return int(self.sitelinks.get(qid, 0))

    def _scan_text_surfaces(
        self,
        text: str,
        *,
        max_ngram: int = 5,
    ) -> dict[int, tuple[str, str, float, float]]:
        cleaned = strip_meme_host_boilerplate(text)
        norm = normalize_surface(cleaned)
        if not norm:
            return {}
        tokens = norm.split()
        n_tok = len(tokens)
        best: dict[int, tuple[str, str, float, float]] = {}

        def _consider(pos: int, phrase: str, *, glued: bool = False) -> None:
            n_words = len(phrase.split())
            is_full = phrase == self.canonical_name_norm[pos] or glued
            if glued:
                mtype, o_sc, f_st = "multiword", 0.95, 0.90
            elif n_words >= 2 and is_full:
                mtype, o_sc, f_st = "multiword", 1.0, 1.0
            elif n_words >= 2:
                mtype, o_sc, f_st = "multiword", 0.92, 0.90
            elif is_full and len(phrase) >= 5:
                mtype, o_sc, f_st = "full_name_single", 0.85, 0.90
            else:
                mtype, o_sc, f_st = "single_alias", 0.60, 0.50
            prev = best.get(pos)
            if prev is None or (o_sc, f_st, len(phrase)) > (prev[2], prev[3], len(prev[0])):
                best[pos] = (phrase, mtype, o_sc, f_st)

        for span_len in range(min(max_ngram, n_tok), 0, -1):
            for start in range(0, n_tok - span_len + 1):
                phrase = " ".join(tokens[start : start + span_len])
                positions = self.clean_alias_index.get(phrase)
                if positions:
                    for pos in positions:
                        _consider(pos, phrase)
                if span_len == 1:
                    pos5 = self.clean_single5.get(phrase)
                    if pos5:
                        for pos in pos5:
                            _consider(pos, phrase)

        compact = "".join(tokens)
        if len(compact) >= 10:
            checked_tris = {compact[i : i + 3] for i in range(0, len(compact) - 9)}
            for tri in checked_tris:
                bucket = self._glued_by_tri.get(tri)
                if not bucket:
                    continue
                for ns, idxs in bucket:
                    if ns in compact:
                        for pos in idxs:
                            _consider(pos, self.canonical_name_norm[pos], glued=True)
        return best

    def _match_clean_watermarks(self, all_text: str, watermark_text: str) -> dict[int, str]:
        cleaned_all = strip_meme_host_boilerplate(all_text)
        cleaned_wm = strip_meme_host_boilerplate(watermark_text)
        hits: dict[int, str] = {}

        # 1. Known broadcast/platform watermark tokens in all_text (brand entities only, longest first).
        if cleaned_all.strip():
            raw_lines = [ln.strip() for ln in cleaned_all.splitlines() if ln.strip()]
            remaining_norm = f" {_normalize_watermark_token(cleaned_all)} "
            for alias, canon in sorted(
                self._wm_alias_to_canon.items(),
                key=lambda kv: (-len(kv[0]), kv[0]),
            ):
                brand_positions = self._clean_brand_wm_map.get(canon) or self._clean_brand_wm_map.get(alias)
                if not brand_positions:
                    continue
                needle = f" {alias} "
                if needle not in remaining_norm:
                    continue
                if alias in _STRICT_OCR_WATERMARK_TOKENS:
                    if not any(_line_has_strict_watermark(ln, alias) for ln in raw_lines):
                        continue
                for pos in brand_positions:
                    hits.setdefault(pos, alias)
                remaining_norm = remaining_norm.replace(needle, " ")

        # 2. Explicit corner watermark_text matched ONLY against clean brand entities (len >= 3 or known token).
        if cleaned_wm.strip():
            for ln in cleaned_wm.splitlines():
                tok = _normalize_watermark_token(ln)
                if not tok or tok in self.stopwords:
                    continue
                mapped = self._wm_alias_to_canon.get(tok, tok)
                for pos in self._clean_brand_wm_map.get(tok, ()) or self._clean_brand_wm_map.get(mapped, ()):
                    hits.setdefault(pos, tok)
        return hits

    def match(
        self,
        ocr_text: str = "",
        caption_text: str = "",
        watermark_text: str = "",
        all_text: str | None = None,
    ) -> list[OcrEntityMatch]:
        """Return deduplicated, strength-ranked clean OCR entity matches."""
        inframe_txt = str(ocr_text or "")
        caption_txt = str(caption_text or "")
        wm_txt = str(watermark_text or "")
        combined_txt = (
            str(all_text)
            if all_text is not None
            else "\n".join(x for x in (inframe_txt, caption_txt, wm_txt) if x)
        )

        m_inframe = self._scan_text_surfaces(inframe_txt)
        m_caption = self._scan_text_surfaces(caption_txt)
        m_all = self._scan_text_surfaces(combined_txt)
        m_wm = self._match_clean_watermarks(combined_txt, wm_txt)

        all_indices = set(m_inframe) | set(m_caption) | set(m_all) | set(m_wm)
        matches: list[OcrEntityMatch] = []
        for pos in all_indices:
            cands: list[tuple[str, str, float, float]] = []
            if pos in m_inframe:
                cands.append(m_inframe[pos])
            if pos in m_caption:
                cands.append(m_caption[pos])
            if pos in m_all:
                cands.append(m_all[pos])
            if pos in m_wm:
                cands.append((m_wm[pos], "watermark", 0.80, 0.80))
            best_phrase, best_type, best_ocr_sc, best_strength = max(
                cands, key=lambda x: (x[2], x[3], len(x[0]))
            )
            ent = self.entities[pos]
            matches.append(
                OcrEntityMatch(
                    index=pos,
                    entity_id=str(ent.get("id", "")),
                    name=str(ent.get("name", "")),
                    kind=str(ent.get("kind", "other")),
                    matched_text=best_phrase,
                    match_type=best_type,
                    ocr_score=float(best_ocr_sc),
                    strength=float(best_strength),
                )
            )

        matches.sort(
            key=lambda m: (
                -m.strength,
                -m.ocr_score,
                -self._sitelink_rank(m.index),
                -len(m.matched_text),
                m.index,
            )
        )
        return matches


def fuse_visual_and_ocr(
    visual_scores: Sequence[float] | np.ndarray,
    entities: Sequence[Mapping[str, Any]],
    *,
    enabled: bool = DEFAULT_OCR_FUSION_ENABLED,
    alpha: float = DEFAULT_OCR_FUSION_ALPHA,
    ocr_text: str = "",
    caption_text: str = "",
    watermark_text: str = "",
    matcher: CleanOcrMatcher | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """Fuse visual prototype scores with clean OCR entity matches via additive boost.

    When `enabled=False`, preserves the exact untouched `visual_scores` ranking with empty
    `mentioned_entities`, `ocr_matches`, and `watermarks`.
    """
    vis = np.asarray(visual_scores, dtype=np.float32).reshape(-1)
    n_entities = len(entities)
    if vis.shape[0] != n_entities:
        raise ValueError(f"visual_scores length ({vis.shape[0]}) != entities length ({n_entities})")

    k = max(0, min(int(top_k), n_entities))

    if not enabled:
        adjusted = vis.copy()
        order = np.argsort(-adjusted, kind="stable")[:k]
        depicted = [
            {
                "index": int(idx),
                "id": str(entities[int(idx)].get("id", "")),
                "name": str(entities[int(idx)].get("name", "")),
                "kind": str(entities[int(idx)].get("kind", "other")),
                "score": float(adjusted[int(idx)]),
                "visual_score": float(vis[int(idx)]),
                "ocr_strength": 0.0,
            }
            for idx in order
        ]
        return {
            "depicted_entities": depicted,
            "mentioned_entities": [],
            "ocr_matches": [],
            "watermarks": [],
            "adjusted_scores": adjusted,
            "enabled": False,
            "alpha": float(alpha),
        }

    active_matcher = matcher if matcher is not None else CleanOcrMatcher(entities)
    ocr_matches = active_matcher.match(
        ocr_text=ocr_text,
        caption_text=caption_text,
        watermark_text=watermark_text,
    )

    adjusted = vis.copy()
    strength_by_idx: dict[int, float] = {}
    for m in ocr_matches:
        strength_by_idx[m.index] = m.strength
        adjusted[m.index] = np.float32(float(adjusted[m.index]) + float(alpha) * m.strength)

    order = np.argsort(-adjusted, kind="stable")[:k]
    depicted = [
        {
            "index": int(idx),
            "id": str(entities[int(idx)].get("id", "")),
            "name": str(entities[int(idx)].get("name", "")),
            "kind": str(entities[int(idx)].get("kind", "other")),
            "score": float(adjusted[int(idx)]),
            "visual_score": float(vis[int(idx)]),
            "ocr_strength": float(strength_by_idx.get(int(idx), 0.0)),
        }
        for idx in order
    ]
    mentioned = [m.to_dict() for m in ocr_matches]
    watermarks = [m.to_dict() for m in ocr_matches if m.match_type == "watermark"]

    return {
        "depicted_entities": depicted,
        "mentioned_entities": mentioned,
        "ocr_matches": mentioned,
        "watermarks": watermarks,
        "adjusted_scores": adjusted,
        "enabled": True,
        "alpha": float(alpha),
    }


def _score_summary_stats(scores: np.ndarray) -> tuple[float, float, float, float, int]:
    """Return (top1, margin, z, gap15, top1_idx) for a 1D score vector."""
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = arr.shape[0]
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, -1
    order = np.argsort(-arr, kind="stable")
    top1_idx = int(order[0])
    top1 = float(arr[top1_idx])
    top2 = float(arr[int(order[1])]) if n >= 2 else top1
    top5 = float(arr[int(order[min(4, n - 1)])])
    margin = top1 - top2
    gap15 = top1 - top5
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    z = (top1 - mean) / std if std > 1e-6 else 0.0
    return top1, margin, z, gap15, top1_idx


@dataclass(frozen=True)
class OcrFusionCalibrator:
    """Fail-closed 8-feature L2 logistic calibrator for OCR+visual fusion scores."""

    FEATURE_NAMES: ClassVar[tuple[str, ...]] = (
        "top1",
        "margin",
        "z",
        "gap15",
        "vis_top1",
        "vis_margin",
        "ocr_top1_strength",
        "log1p_ocr_matches",
    )

    weights: tuple[float, ...]
    bias: float
    mean: tuple[float, ...]
    std: tuple[float, ...]
    threshold: float = float("inf")

    @staticmethod
    def extract_features(
        fused_scores: Sequence[float] | np.ndarray,
        visual_scores: Sequence[float] | np.ndarray,
        ocr_matches: Sequence[OcrEntityMatch | Mapping[str, Any]],
    ) -> np.ndarray:
        """Extract the 8-element feature vector for a single item."""
        top1, margin, z, gap15, top1_idx = _score_summary_stats(np.asarray(fused_scores))
        vis_top1, vis_margin, _, _, _ = _score_summary_stats(np.asarray(visual_scores))

        ocr_top1_strength = 0.0
        for m in ocr_matches:
            if isinstance(m, OcrEntityMatch):
                m_idx, m_str = m.index, float(m.strength)
            else:
                m_idx, m_str = int(m.get("index", -1)), float(m.get("strength", 0.0))
            if m_idx == top1_idx and m_str > ocr_top1_strength:
                ocr_top1_strength = m_str

        log1p_ocr_matches = math.log1p(float(len(ocr_matches)))
        return np.array(
            [
                top1,
                margin,
                z,
                gap15,
                vis_top1,
                vis_margin,
                ocr_top1_strength,
                log1p_ocr_matches,
            ],
            dtype=np.float64,
        )

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        *,
        target_precision: float = 0.90,
        max_unknown_far: float = 0.10,
        known_mask: np.ndarray | None = None,
        l2: float = 2.0,
    ) -> OcrFusionCalibrator:
        """Fit L2 logistic calibrator and select a fail-closed probability threshold."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        if X_arr.ndim != 2 or X_arr.shape[1] != len(cls.FEATURE_NAMES):
            raise ValueError(f"Expected X shape (N, {len(cls.FEATURE_NAMES)}), got {X_arr.shape}")
        if len(y_arr) != X_arr.shape[0]:
            raise ValueError(f"X rows ({X_arr.shape[0]}) != y length ({len(y_arr)})")

        d = len(cls.FEATURE_NAMES)
        if X_arr.shape[0] == 0 or int(np.sum(y_arr > 0.5)) == 0 or int(np.sum(y_arr <= 0.5)) == 0:
            return cls(
                weights=tuple([0.0] * d),
                bias=0.0,
                mean=tuple([0.0] * d),
                std=tuple([1.0] * d),
                threshold=float("inf"),
            )

        km = (
            np.asarray(known_mask, dtype=bool).reshape(-1)
            if known_mask is not None
            else np.ones(len(y_arr), dtype=bool)
        )
        n_unknown = int(np.sum(~km))

        # Select threshold on stratified K-fold out-of-fold probabilities to avoid in-sample overfitting.
        n_folds = min(5, int(np.sum(y_arr > 0.5)), int(np.sum(y_arr <= 0.5)))
        if n_folds >= 2:
            oof_probs = np.full(len(y_arr), np.nan, dtype=np.float64)
            for tr, va in stratified_kfold_indices(y_arr > 0.5, n_folds=n_folds, seed=0):
                if int(np.sum(y_arr[tr] > 0.5)) == 0 or int(np.sum(y_arr[tr] <= 0.5)) == 0:
                    continue
                wf, bf, muf, sdf = _fit_logistic_l2(X_arr[tr], y_arr[tr], l2=l2)
                va_logits = np.clip(((X_arr[va] - muf) / sdf) @ wf + bf, -30.0, 30.0)
                oof_probs[va] = 1.0 / (1.0 + np.exp(-va_logits))
            eval_probs = np.where(np.isnan(oof_probs), 0.0, oof_probs)
        else:
            eval_probs = np.zeros(len(y_arr), dtype=np.float64)

        w, b, mu, sd = _fit_logistic_l2(X_arr, y_arr, l2=l2)

        chosen_threshold = float("inf")
        best_accepted = -1
        for thr in np.unique(eval_probs):
            acc = eval_probs >= thr
            acc_known = acc & km
            n_acc_known = int(np.sum(acc_known))
            if n_acc_known == 0:
                continue
            precision = float(np.sum(y_arr[acc_known] > 0.5)) / float(n_acc_known)
            if precision < target_precision:
                continue
            if n_unknown > 0:
                far = float(np.sum(acc & (~km))) / float(n_unknown)
                if far > max_unknown_far:
                    continue
            if n_acc_known > best_accepted or (n_acc_known == best_accepted and float(thr) < chosen_threshold):
                best_accepted = n_acc_known
                chosen_threshold = float(thr)

        return cls(
            weights=tuple(float(v) for v in w),
            bias=float(b),
            mean=tuple(float(v) for v in mu),
            std=tuple(float(v) for v in sd),
            threshold=chosen_threshold,
        )

    def predict_proba(self, X: Sequence[float] | np.ndarray) -> np.ndarray:
        """Compute calibrated acceptance probabilities via clipped sigmoid."""
        X_arr = np.asarray(X, dtype=np.float64)
        single = X_arr.ndim == 1
        if single:
            X_arr = X_arr.reshape(1, -1)
        w = np.asarray(self.weights, dtype=np.float64)
        mu = np.asarray(self.mean, dtype=np.float64)
        sd = np.where(np.asarray(self.std, dtype=np.float64) < 1e-6, 1.0, np.asarray(self.std, dtype=np.float64))
        logits = np.clip(((X_arr - mu) / sd) @ w + float(self.bias), -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        return probs[0:1] if single else probs

    def is_accepted(self, X: Sequence[float] | np.ndarray) -> np.ndarray:
        """Return boolean acceptance mask (always False when fail-closed at +inf)."""
        probs = self.predict_proba(X)
        if not math.isfinite(self.threshold):
            return np.zeros(probs.shape, dtype=bool)
        return probs >= float(self.threshold)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.FEATURE_NAMES),
            "weights": list(self.weights),
            "bias": float(self.bias),
            "mean": list(self.mean),
            "std": list(self.std),
            "threshold": float(self.threshold) if math.isfinite(self.threshold) else None,
            "fail_closed": not math.isfinite(self.threshold),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OcrFusionCalibrator:
        raw_thr = data.get("threshold")
        thr = float(raw_thr) if raw_thr is not None else float("inf")
        return cls(
            weights=tuple(float(v) for v in data["weights"]),
            bias=float(data["bias"]),
            mean=tuple(float(v) for v in data["mean"]),
            std=tuple(float(v) for v in data["std"]),
            threshold=thr,
        )

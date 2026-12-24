#!/usr/bin/env python3
"""Context-based entity and person identification without face identity models.

Identifies depicted entities and corroborates depicted people strictly from non-biometric
visual and textual context cues:
- visual scores (and optional caption-masked visual scores)
- broadcast/platform watermarks and OCR titles
- explicit image-pixel chyron / nameplate / credit patterns (never from meme captions)
- clean-licensed Wikidata/curated context graph links (templates, works, brands, people)

Enforces four strict invariants:
1. Mentioned vs Depicted separation: caption-only person/character mentions stay in
   `mentioned_entities`, never receive a context boost, and are suppressed from
   `depicted_entities`.
2. Zero face identity model: no face embedding or biometric similarity exists anywhere
   in this module.
3. Context-corroborated person identification: a `person` receives a positive context
   boost only via an auditable evidence chain (`template_graph`, `work_unique_host`,
   `chyron_corroborated`, or `ocr_person_plus_graph`).
4. Fail-closed abstention on unsupported guesses (ambiguous multi-person works,
   watermarks without person cues, caption-only mentions, or absent context cues).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import re
from typing import Mapping, Sequence

import numpy as np

from mentioned_depicted import (
    build_alias_index,
    extract_mentioned_entities,
    normalize_surface,
    split_mentioned_depicted,
)

# Frozen Step 6 stays the default baseline unless Step 7 context identification is explicitly opted in.
DEFAULT_CONTEXT_IDENTIFICATION_ENABLED: bool = False

# Clean, generic broadcast/platform watermark bug tokens (short tokens that generic
# `build_alias_index` intentionally filters out for free-text OCR).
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

# Short tokens that can occur as lowercase English words or initials in ordinary captions;
# when scanning free `ocr_text` (not explicit `watermark_text`), require a standalone line,
# a broadcast-bug modifier line (e.g. "FOX LIVE", "FOX HD"), or a stand-out acronym inside
# mixed-case text — never all-caps Impact prose like "WHAT DOES THE FOX SAY".
_STRICT_OCR_WATERMARK_TOKENS = frozenset(
    {"fox", "ted", "fx", "abc", "cbs", "nbc", "pbs", "amc", "tnt", "tbs", "mtv", "snl"}
)
_WATERMARK_LINE_MODIFIERS = frozenset(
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

_WATERMARK_ELIGIBLE_KINDS = frozenset({"brand", "work"})
_TITLE_ELIGIBLE_KINDS = frozenset({"work", "brand", "format"})
_QID_RE = re.compile(r"^[qQ](\d+)$")
_HONORIFIC_PREFIX_RE = re.compile(r"^(?:dr|prof|professor|sen|senator|gov|governor|rep|mr|mrs|ms)\.?\s+", re.I)

_CHYRON_ROLE_CUES = frozenset(
    {
        "ceo",
        "founder",
        "host",
        "senator",
        "president",
        "governor",
        "actor",
        "director",
        "doctor",
        "dr",
        "prof",
        "podcast",
        "interview",
        "live",
        "exclusive",
        "breaking",
    }
)

_EXPLICIT_CHYRON_PATTERNS = frozenset(
    {
        "pipe_role",
        "dash_role",
        "guest_label",
        "host_label",
        "standalone_role_cue",
    }
)

_PIPE_LINE_RE = re.compile(r"^\s*([^|]{2,80}?)\s*\|\s*([^|]{2,120}?)\s*$")
_DASH_LINE_RE = re.compile(r"^\s*([^\-\u2013\u2014]{2,80}?)\s+[\-\u2013\u2014]\s+(.{2,120}?)\s*$")
_GUEST_LABEL_RE = re.compile(r"(?:^|[|\-\u2013\u2014,;])\s*guest\s*:\s*([^|\-\u2013\u2014,;\n]{2,80})", re.I)
_HOST_LABEL_RE = re.compile(r"(?:^|[|\-\u2013\u2014,;])\s*host\s*:\s*([^|\-\u2013\u2014,;\n]{2,80})", re.I)
_FEATURING_RE = re.compile(r"(?:^|\b)(?:featuring|feat\.?|ft\.?)\s+([^|\-\u2013\u2014,;\n]{2,80})", re.I)
_STARRING_RE = re.compile(r"(?:^|\b)starring\s+([^|\-\u2013\u2014,;\n]{2,80})", re.I)
_WITH_LINE_RE = re.compile(
    r"(?:^\s*|(?:interview|live|podcast|show|episode|special|tonight|talk)\s+)with\s+([^|\-\u2013\u2014,;\n]{2,80})",
    re.I,
)
_BY_LINE_RE = re.compile(
    r"(?:^\s*|(?:created|hosted|directed|written|produced|presented|interview|podcast|film|show)\s+)by\s+([^|\-\u2013\u2014,;\n]{2,80})",
    re.I,
)


def _normalize_qid(raw: object) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    if text.lower().startswith("wikidata:"):
        text = text.split(":", 1)[1].strip()
    m = _QID_RE.match(text)
    if m:
        return f"Q{m.group(1)}"
    return text.lower()


def _normalize_watermark_token(text: str) -> str:
    """Normalize a watermark string while preserving trailing '+' (e.g. 'ESPN+')."""
    raw = str(text or "").strip().lower()
    if not raw:
        return ""
    has_plus = "+" in raw
    norm = normalize_surface(raw)
    if not norm:
        return ""
    if has_plus and re.search(r"[a-z0-9]\s*\+", raw):
        # Preserve canonical plus-brand form like "espn+".
        return re.sub(r"\s+", " ", f"{norm}+")
    return norm


def _entity_surfaces(ent: Mapping[str, object]) -> set[str]:
    surfaces: set[str] = set()
    raw_items = [str(ent.get("name", ""))] + [str(a) for a in (ent.get("aliases") or ())]
    for raw in raw_items:
        wm = _normalize_watermark_token(raw)
        if wm:
            surfaces.add(wm)
        if "+" not in raw:
            norm = normalize_surface(raw)
            if norm:
                surfaces.add(norm)
    return surfaces


@lru_cache(maxsize=512)
def _token_pattern(token: str) -> re.Pattern[str]:
    escaped = re.escape(token).replace(r"\ ", r"\s+")
    # Reject trailing '+' on plain tokens too so "espn" never matches inside "ESPN+".
    return re.compile(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9+])", re.I)


_SORTED_WATERMARK_SPECS: tuple[tuple[str, tuple[str, ...], frozenset[str]], ...] = tuple(
    (
        canonical,
        tuple(sorted((canonical, *aliases), key=len, reverse=True)),
        frozenset(
            s
            for f in (canonical, *aliases)
            for s in (_normalize_watermark_token(f), normalize_surface(f) if "+" not in f else "")
            if s
        ),
    )
    for canonical, aliases in sorted(DEFAULT_WATERMARK_ALIASES.items(), key=lambda kv: -len(kv[0]))
)

# Bounded 2-slot cache keyed by object identity + length so repeated queries on a large
# catalog run in O(query_tokens) instead of scanning every entity on every call.
_WATERMARK_INDEX_CACHE: list[tuple[Sequence[dict], int, dict[str, list[int]]]] = []
_PERSON_MAP_CACHE: list[tuple[Sequence[dict], int, dict[str, list[int]] | None, int, dict[str, list[int]]]] = []
_KIND_INDEX_CACHE: list[tuple[Sequence[dict], int, dict[str, np.ndarray]]] = []


def _get_kind_indices(entities: Sequence[dict]) -> dict[str, np.ndarray]:
    n_ent = len(entities)
    for ref_ent, ref_n, kind_map in _KIND_INDEX_CACHE:
        if ref_ent is entities and ref_n == n_ent:
            return kind_map
    buckets: dict[str, list[int]] = {}
    for pos, ent in enumerate(entities):
        buckets.setdefault(str(ent.get("kind", "other")), []).append(pos)
    kind_map = {k: np.asarray(v, dtype=np.int32) for k, v in buckets.items()}
    _KIND_INDEX_CACHE.append((entities, n_ent, kind_map))
    if len(_KIND_INDEX_CACHE) > 2:
        _KIND_INDEX_CACHE.pop(0)
    return kind_map


def _topk_indices_exact(scores: np.ndarray, k: int) -> list[int]:
    """Return exact top-k indices sorted by `(-score, index)` in O(N) via argpartition."""
    n = len(scores)
    if n == 0 or k <= 0:
        return []
    k = min(k, n)
    if n <= k + 32:
        return sorted(range(n), key=lambda i: (-float(scores[i]), i))[:k]
    part = np.argpartition(-scores, k - 1)
    kth = float(scores[part[k - 1]])
    cands = np.flatnonzero(scores >= kth)
    if len(cands) > k + 256:
        # Degenerate many-way tie at kth: take strictly greater + smallest-index ties
        gt = np.flatnonzero(scores > kth)
        eq = np.flatnonzero(scores == kth)
        need = max(0, k - len(gt))
        cands = np.concatenate([gt, eq[:need]])
    return sorted((int(i) for i in cands), key=lambda i: (-float(scores[i]), i))[:k]


def _get_watermark_surface_map(entities: Sequence[dict]) -> dict[str, list[int]]:
    n_ent = len(entities)
    for ref_ent, ref_n, wm_map in _WATERMARK_INDEX_CACHE:
        if ref_ent is entities and ref_n == n_ent:
            return wm_map
    wm_map: dict[str, list[int]] = {}
    for pos, ent in enumerate(entities):
        if str(ent.get("kind", "other")) not in _WATERMARK_ELIGIBLE_KINDS:
            continue
        for surf in _entity_surfaces(ent):
            bucket = wm_map.setdefault(surf, [])
            bucket.append(pos)
    _WATERMARK_INDEX_CACHE.append((entities, n_ent, wm_map))
    if len(_WATERMARK_INDEX_CACHE) > 2:
        _WATERMARK_INDEX_CACHE.pop(0)
    return wm_map


def _matches_watermark_in_ocr(token: str, ocr_text: str) -> bool:
    pat = _token_pattern(token)
    strict = token in _STRICT_OCR_WATERMARK_TOKENS
    for raw_line in str(ocr_text).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        for match in pat.finditer(line):
            matched_raw = match.group(0)
            if not strict:
                return True
            line_norm = _normalize_watermark_token(line)
            if line_norm == token:
                return True
            if not matched_raw.isupper():
                continue
            rest = (line[: match.start()] + " " + line[match.end() :]).strip()
            if not rest:
                return True
            # Reject all-caps Impact prose ("WHAT DOES THE FOX SAY", "TED WAS RIGHT"),
            # while allowing broadcast bug lines ("FOX LIVE", "FOX HD") and stand-out
            # ALL-CAPS bugs inside mixed-case text ("Live on FOX tonight").
            rest_tokens = normalize_surface(rest).split()
            if len(rest_tokens) <= 2 and all(
                tok in _WATERMARK_LINE_MODIFIERS or tok.isdigit() for tok in rest_tokens
            ):
                return True
            if any(ch.islower() for ch in rest):
                return True
    return False


def _match_watermark_entities(
    entities: Sequence[dict],
    candidate_surfaces: set[str] | frozenset[str],
) -> list[int]:
    """Return eligible brand/work entity indices whose name or aliases match `candidate_surfaces`."""
    wm_map = _get_watermark_surface_map(entities)
    seen: set[int] = set()
    hits: list[int] = []
    for surf in candidate_surfaces:
        for pos in wm_map.get(surf, ()):
            if pos not in seen:
                seen.add(pos)
                hits.append(pos)
    hits.sort()
    return hits


def extract_watermarks(
    ocr_text: str,
    watermark_text: str,
    entities: Sequence[dict],
    alias_index: dict[str, list[int]] | None = None,
) -> list[dict]:
    """Extract broadcast/platform watermark hits from explicit `watermark_text` and `ocr_text`.

    - Explicit `watermark_text` matches any `brand` or `work` entity (highest confidence,
      `source="watermark"`), including short bug tokens filtered out of general alias indices.
    - `ocr_text` matches ONLY clean tokens in `DEFAULT_WATERMARK_ALIASES` for `brand` or
      `work` entities (`source="ocr_watermark"`), never noisy common words.
    """
    matched: dict[int, dict] = {}

    def _record(pos: int, matched_text: str, source: str) -> None:
        existing = matched.get(pos)
        if existing is not None:
            if existing["source"] == "watermark" and source != "watermark":
                return
            if existing["source"] == source and len(existing["matched_text"]) >= len(matched_text):
                return
        ent = entities[pos]
        matched[pos] = {
            "index": pos,
            "id": ent.get("id", ""),
            "name": ent.get("name", ""),
            "kind": ent.get("kind", "other"),
            "matched_text": matched_text,
            "source": source,
        }

    # 1. Explicit watermark_text (highest confidence).
    wm_raw = str(watermark_text or "").strip()
    if wm_raw:
        wm_lines = [line.strip() for line in wm_raw.splitlines() if line.strip()]
        wm_surfaces: set[str] = set()
        for piece in [wm_raw, *wm_lines]:
            tok = _normalize_watermark_token(piece)
            if tok:
                wm_surfaces.add(tok)
            if "+" not in piece:
                norm = normalize_surface(piece)
                if norm:
                    wm_surfaces.add(norm)

        # Direct entity surface matches against watermark_text lines/phrases in O(tokens).
        wm_map = _get_watermark_surface_map(entities)
        cand_wm_phrases: set[str] = set(wm_surfaces)
        for piece in [wm_raw, *wm_lines]:
            raw_toks = re.findall(r"[A-Za-z0-9]+(?:\+)?", piece.lower())
            n_t = len(raw_toks)
            for span_len in range(min(5, n_t), 0, -1):
                for start in range(0, n_t - span_len + 1):
                    phrase = " ".join(raw_toks[start : start + span_len])
                    if len(phrase) >= 2:
                        cand_wm_phrases.add(phrase)
                    if "+" in phrase:
                        plain = phrase.replace("+", "")
                        if len(plain) >= 2:
                            cand_wm_phrases.add(plain)
        for surf in sorted(cand_wm_phrases, key=len, reverse=True):
            positions = wm_map.get(surf)
            if not positions:
                continue
            if surf in wm_surfaces or _token_pattern(surf).search(wm_raw):
                for pos in positions:
                    _record(pos, surf, "watermark")

        # Also check canonical watermark aliases inside explicit watermark_text.
        for _canonical, sorted_forms, cand_surfs in _SORTED_WATERMARK_SPECS:
            for form in sorted_forms:
                if _token_pattern(form).search(wm_raw):
                    for pos in _match_watermark_entities(entities, cand_surfs):
                        _record(pos, form, "watermark")
                    break

        # Reuse alias_index for longer brand/work names present in watermark_text.
        if alias_index is not None:
            for m in extract_mentioned_entities(wm_raw, entities, alias_index=alias_index):
                if m["kind"] in _WATERMARK_ELIGIBLE_KINDS:
                    _record(m["index"], m["matched_text"], "watermark")

    # 2. OCR watermark scan (strictly constrained to DEFAULT_WATERMARK_ALIASES).
    ocr_raw = str(ocr_text or "").strip()
    if ocr_raw:
        # Match longer tokens first (e.g. "fox news" before "fox", "espn+" before "espn").
        matched_spans: set[str] = set()
        for _canonical, sorted_forms, cand_surfs in _SORTED_WATERMARK_SPECS:
            hit_form: str | None = None
            for form in sorted_forms:
                if _matches_watermark_in_ocr(form, ocr_raw):
                    hit_form = form
                    break
            if hit_form is None:
                continue
            # Avoid matching a shorter token (e.g. "fox") when a more specific multi-word
            # brand ("fox news") already matched and is present in the catalog.
            positions = _match_watermark_entities(entities, cand_surfs)
            if not positions:
                continue
            if any(
                hit_form != longer and hit_form in longer.split()
                for longer in matched_spans
            ):
                # Only skip if every matched entity is different from an already matched
                # longer watermark token and no standalone occurrence exists.
                lines_clean = [_normalize_watermark_token(ln) for ln in ocr_raw.splitlines() if ln.strip()]
                if hit_form not in lines_clean:
                    continue
            matched_spans.add(hit_form)
            for pos in positions:
                _record(pos, hit_form, "ocr_watermark")

    return sorted(
        matched.values(),
        key=lambda item: (0 if item["source"] == "watermark" else 1, -len(item["matched_text"]), item["index"]),
    )


def _build_person_surface_map(
    entities: Sequence[dict],
    alias_index: dict[str, list[int]] | None = None,
) -> dict[str, list[int]]:
    """Map normalized person names/aliases (including >= 2-word names) to catalog indices."""
    n_ent = len(entities)
    n_alias = len(alias_index) if alias_index is not None else -1
    for ref_ent, ref_ne, ref_alias, ref_na, cached in _PERSON_MAP_CACHE:
        if ref_ent is entities and ref_ne == n_ent and ref_alias is alias_index and ref_na == n_alias:
            return cached
    person_map: dict[str, list[int]] = {}
    if alias_index is not None:
        for surf, positions in alias_index.items():
            p_pos = [p for p in positions if str(entities[p].get("kind", "other")) == "person"]
            if p_pos:
                person_map[surf] = list(p_pos)
    for pos, ent in enumerate(entities):
        if str(ent.get("kind", "other")) != "person":
            continue
        raw_surfaces = [str(ent.get("name", ""))] + [str(a) for a in (ent.get("aliases") or ())]
        for raw in raw_surfaces:
            surf = normalize_surface(raw)
            if not surf:
                continue
            words = surf.split()
            if len(words) < 2 and len(surf) < 6:
                continue
            if len(surf) < 5:
                continue
            bucket = person_map.setdefault(surf, [])
            if pos not in bucket:
                bucket.append(pos)
    _PERSON_MAP_CACHE.append((entities, n_ent, alias_index, n_alias, person_map))
    if len(_PERSON_MAP_CACHE) > 2:
        _PERSON_MAP_CACHE.pop(0)
    return person_map


def _match_person_exact(
    candidate: str,
    person_map: Mapping[str, list[int]],
) -> tuple[list[int], str]:
    """Match an entire candidate name slot (optionally stripping an honorific prefix)."""
    cleaned = _HONORIFIC_PREFIX_RE.sub("", candidate.strip())
    for raw in (cleaned, candidate.strip()):
        norm = normalize_surface(raw)
        if not norm:
            continue
        positions = person_map.get(norm)
        if positions:
            return list(positions), norm
    return [], ""


def _match_person_in_slot(
    candidate: str,
    person_map: Mapping[str, list[int]],
    *,
    allow_substring: bool = False,
) -> list[tuple[int, str]]:
    """Match person entities inside a chyron/credit name slot."""
    exact_pos, exact_norm = _match_person_exact(candidate, person_map)
    if exact_pos:
        return [(p, exact_norm) for p in exact_pos]
    if not allow_substring:
        return []
    cleaned = _HONORIFIC_PREFIX_RE.sub("", candidate.strip())
    norm = normalize_surface(cleaned)
    if not norm:
        return []
    tokens = norm.split()
    n_tok = len(tokens)
    found: dict[int, str] = {}
    for span_len in range(min(5, n_tok), 0, -1):
        for start in range(0, n_tok - span_len + 1):
            phrase = " ".join(tokens[start : start + span_len])
            positions = person_map.get(phrase)
            if not positions:
                continue
            for pos in positions:
                if pos not in found:
                    found[pos] = phrase
    return sorted(found.items(), key=lambda kv: (-len(kv[1]), kv[0]))


def _has_role_cue(text: str) -> bool:
    tokens = normalize_surface(text).split()
    return any(tok in _CHYRON_ROLE_CUES for tok in tokens)


def extract_chyron_people(
    ocr_text: str,
    entities: Sequence[dict],
    alias_index: dict[str, list[int]] | None = None,
) -> list[dict]:
    """Identify explicit lower-third / nameplate / interview / credit person patterns in `ocr_text`.

    MUST only be called with image-pixel `ocr_text`, never with meme `caption_text`.
    """
    raw_ocr = str(ocr_text or "")
    if not raw_ocr.strip():
        return []

    person_map = _build_person_surface_map(entities, alias_index=alias_index)
    if not person_map:
        return []

    lines = [ln.strip() for ln in raw_ocr.splitlines() if ln.strip()]
    matched: dict[int, dict] = {}

    def _record(pos: int, matched_text: str, pattern: str) -> None:
        if pos in matched:
            return
        ent = entities[pos]
        matched[pos] = {
            "index": pos,
            "id": ent.get("id", ""),
            "name": ent.get("name", ""),
            "kind": ent.get("kind", "person"),
            "matched_text": matched_text,
            "pattern": pattern,
            "source": "ocr_chyron",
        }

    # Pass 1: Explicit structured nameplate / interview / credit patterns on each line.
    for line in lines:
        m_pipe = _PIPE_LINE_RE.match(line)
        if m_pipe:
            left, right = m_pipe.group(1), m_pipe.group(2)
            positions, phrase = _match_person_exact(left, person_map)
            if positions and normalize_surface(right):
                for pos in positions:
                    _record(pos, phrase, "pipe_role")
                continue

        m_dash = _DASH_LINE_RE.match(line)
        if m_dash:
            left, right = m_dash.group(1), m_dash.group(2)
            positions, phrase = _match_person_exact(left, person_map)
            right_norm = normalize_surface(right)
            if positions and right_norm and (len(right_norm.split()) <= 8 or _has_role_cue(right)):
                for pos in positions:
                    _record(pos, phrase, "dash_role")
                continue

        for regex, pat_name, allow_sub in (
            (_GUEST_LABEL_RE, "guest_label", True),
            (_HOST_LABEL_RE, "host_label", True),
            (_FEATURING_RE, "featuring_credit", True),
            (_STARRING_RE, "starring_credit", True),
            (_WITH_LINE_RE, "with_credit", True),
            (_BY_LINE_RE, "by_credit", True),
        ):
            for m in regex.finditer(line):
                slot = m.group(1)
                for pos, phrase in _match_person_in_slot(slot, person_map, allow_substring=allow_sub):
                    _record(pos, phrase, pat_name)

    # Pass 2: Standalone multi-word full-name line (>= 2 words, >= 8 chars) accompanied
    # by a role/title cue elsewhere in `ocr_text`.
    for idx, line in enumerate(lines):
        positions, phrase = _match_person_exact(line, person_map)
        if not positions:
            continue
        if len(phrase.split()) < 2 or len(phrase) < 8:
            continue
        other_text = "\n".join(other for j, other in enumerate(lines) if j != idx)
        if _has_role_cue(other_text):
            for pos in positions:
                _record(pos, phrase, "standalone_role_cue")

    return sorted(matched.values(), key=lambda item: (-len(item["matched_text"]), item["index"]))


@dataclass(frozen=True)
class ContextGraph:
    """Catalog-indexed context graph linking works, brands, templates, and people."""

    work_to_people: dict[int, tuple[int, ...]] = field(default_factory=dict)
    work_to_brands: dict[int, tuple[int, ...]] = field(default_factory=dict)
    brand_to_people: dict[int, tuple[int, ...]] = field(default_factory=dict)
    template_to_people: dict[int, tuple[int, ...]] = field(default_factory=dict)
    template_to_works: dict[int, tuple[int, ...]] = field(default_factory=dict)
    person_to_works: dict[int, tuple[int, ...]] = field(default_factory=dict)
    person_to_brands: dict[int, tuple[int, ...]] = field(default_factory=dict)
    ambiguous_works: frozenset[int] = field(default_factory=frozenset)
    ambiguous_templates: frozenset[int] = field(default_factory=frozenset)

    @classmethod
    def empty(cls) -> "ContextGraph":
        return cls()

    @classmethod
    def from_dict(cls, data: Mapping[str, object] | None, entities: Sequence[dict]) -> "ContextGraph":
        """Build a `ContextGraph` from a QID-keyed dictionary and entity catalog.

        Accepts both bare QIDs (`"Q123"`) and prefixed IDs (`"wikidata:Q123"`).
        Populates `person_to_works` from `work_to_people` and symmetrizes
        `brand_to_people` <-> `person_to_brands`, while never reverse-promoting
        `person_to_works` into `work_to_people` (so incomplete reverse indexes
        cannot fabricate a `work_unique_host`) and preserving raw multi-person
        ambiguity when a work/template lists more than one person QID.
        """
        if not data:
            return cls.empty()

        # Unwrap nested container if caller passed a wrapper dict.
        graph_data: Mapping[str, object] = data
        expected_keys = {
            "work_to_people",
            "work_to_brands",
            "brand_to_people",
            "template_to_people",
            "template_to_works",
            "person_to_works",
            "person_to_brands",
        }
        if not (set(data.keys()) & expected_keys):
            for wrapper in ("context_graph", "graph"):
                sub = data.get(wrapper)
                if isinstance(sub, Mapping):
                    graph_data = sub
                    break

        id_to_index: dict[str, int] = {}
        for pos, ent in enumerate(entities):
            for raw_id in (ent.get("id"), ent.get("qid")):
                norm = _normalize_qid(raw_id)
                if norm and norm not in id_to_index:
                    id_to_index[norm] = pos

        def _parse_edge_map(key: str) -> tuple[dict[int, set[int]], set[int]]:
            raw_map = graph_data.get(key)
            out: dict[int, set[int]] = {}
            multi_raw: set[int] = set()
            if not isinstance(raw_map, Mapping):
                return out, multi_raw
            for src_raw, dst_raw in raw_map.items():
                src_idx = id_to_index.get(_normalize_qid(src_raw))
                if src_idx is None:
                    continue
                if isinstance(dst_raw, (str, bytes)):
                    dst_items = [dst_raw]
                elif isinstance(dst_raw, Sequence):
                    dst_items = list(dst_raw)
                elif isinstance(dst_raw, set):
                    dst_items = list(dst_raw)
                else:
                    continue
                distinct_raw = {_normalize_qid(item) for item in dst_items if _normalize_qid(item)}
                if len(distinct_raw) > 1:
                    multi_raw.add(src_idx)
                for qid in distinct_raw:
                    dst_idx = id_to_index.get(qid)
                    if dst_idx is not None:
                        out.setdefault(src_idx, set()).add(dst_idx)
            return out, multi_raw

        w2p, amb_works = _parse_edge_map("work_to_people")
        w2b, _ = _parse_edge_map("work_to_brands")
        b2p, _ = _parse_edge_map("brand_to_people")
        t2p, amb_templates = _parse_edge_map("template_to_people")
        t2w, _ = _parse_edge_map("template_to_works")
        p2w, _ = _parse_edge_map("person_to_works")
        p2b, _ = _parse_edge_map("person_to_brands")

        # Populate reverse lookup `person_to_works` from `work_to_people` for Chains C/D,
        # but NEVER promote `person_to_works` into `work_to_people` (an incomplete reverse
        # index with one catalogued cast member must not invent a `work_unique_host`).
        reverse_w2p: dict[int, set[int]] = {}
        for p_idx, works in p2w.items():
            for w_idx in works:
                reverse_w2p.setdefault(w_idx, set()).add(p_idx)
        for w_idx, people in w2p.items():
            for p_idx in people:
                p2w.setdefault(p_idx, set()).add(w_idx)
            # If additional people in `person_to_works` also link to this work, mark it ambiguous.
            if len(people | reverse_w2p.get(w_idx, set())) > 1:
                amb_works.add(w_idx)

        for b_idx, people in b2p.items():
            for p_idx in people:
                p2b.setdefault(p_idx, set()).add(b_idx)
        for p_idx, brands in p2b.items():
            for b_idx in brands:
                b2p.setdefault(b_idx, set()).add(p_idx)

        for w_idx, people in w2p.items():
            if len(people) > 1:
                amb_works.add(w_idx)
        for t_idx, people in t2p.items():
            if len(people) > 1:
                amb_templates.add(t_idx)

        def _freeze(mapping: dict[int, set[int]]) -> dict[int, tuple[int, ...]]:
            return {k: tuple(sorted(v)) for k, v in mapping.items() if v}

        return cls(
            work_to_people=_freeze(w2p),
            work_to_brands=_freeze(w2b),
            brand_to_people=_freeze(b2p),
            template_to_people=_freeze(t2p),
            template_to_works=_freeze(t2w),
            person_to_works=_freeze(p2w),
            person_to_brands=_freeze(p2b),
            ambiguous_works=frozenset(amb_works),
            ambiguous_templates=frozenset(amb_templates),
        )


def _top_kind_candidate(
    scores: np.ndarray,
    entities: Sequence[dict],
    kind: str,
    suppressed: set[int],
) -> tuple[int | None, float, float]:
    """Return `(best_idx, best_score, margin_vs_second_of_same_kind)`."""
    kind_arr = _get_kind_indices(entities).get(kind)
    if kind_arr is None or len(kind_arr) == 0:
        return None, float("-inf"), 0.0
    if suppressed:
        mask = np.isin(kind_arr, list(suppressed), invert=True)
        kind_arr = kind_arr[mask]
        if len(kind_arr) == 0:
            return None, float("-inf"), 0.0
    sub_scores = scores[kind_arr]
    top_rel = _topk_indices_exact(sub_scores, 2)
    best_idx = int(kind_arr[top_rel[0]])
    best_score = float(sub_scores[top_rel[0]])
    if len(top_rel) == 1:
        # No competing entity of the same kind exists; score threshold alone governs acceptance.
        return best_idx, best_score, float("inf")
    second_score = float(sub_scores[top_rel[1]])
    return best_idx, best_score, best_score - second_score


def _visual_collapsed(
    idx: int,
    full_scores: np.ndarray,
    masked_scores: np.ndarray | None,
    contrast_drop_min: float,
    masked_floor: float,
) -> bool:
    if masked_scores is None:
        return False
    drop = float(full_scores[idx]) - float(masked_scores[idx])
    return drop >= contrast_drop_min and float(masked_scores[idx]) < masked_floor


def identify_with_context(
    visual_scores: np.ndarray,
    entities: Sequence[dict],
    *,
    enabled: bool = DEFAULT_CONTEXT_IDENTIFICATION_ENABLED,
    masked_visual_scores: np.ndarray | None = None,
    ocr_text: str = "",
    caption_text: str = "",
    watermark_text: str = "",
    context_graph: ContextGraph | None = None,
    alias_index: dict[str, list[int]] | None = None,
    top_k: int = 5,
    ocr_work_boost: float = 0.04,
    template_min_score: float = 0.30,
    template_min_margin: float = 0.03,
    work_min_score: float = 0.28,
    work_min_margin: float = 0.02,
    chyron_boost: float = 0.14,
    corroborated_context_boost: float = 0.12,
    unique_host_boost: float = 0.10,
    contrast_drop_min: float = 0.08,
    masked_floor: float = 0.12,
) -> dict:
    """Identify depicted entities and context-corroborated people without face models."""
    full = np.asarray(visual_scores, dtype=np.float32).reshape(-1)
    if len(full) != len(entities):
        raise ValueError(f"visual_scores length {len(full)} != entities length {len(entities)}")
    masked = (
        None
        if masked_visual_scores is None
        else np.asarray(masked_visual_scores, dtype=np.float32).reshape(-1)
    )
    if masked is not None and len(masked) != len(entities):
        raise ValueError(
            f"masked_visual_scores length {len(masked)} != entities length {len(entities)}"
        )

    if len(entities) == 0:
        return {
            "depicted_entities": [],
            "mentioned_entities": [],
            "context_people": [],
            "context_cues": {"watermarks": [], "ocr_titles": [], "chyron_people": []},
            "inferred_realms": [],
            "abstained_person": bool(enabled),
            "abstain_reason": "no_context_cues" if enabled else "disabled_default_off",
            "suppressed_from_depicted": [],
            "adjusted_scores": full.copy(),
        }

    if not enabled:
        k = min(max(1, int(top_k)), len(entities))
        ranked_top = _topk_indices_exact(full, k)
        depicted_entities = []
        for i in ranked_top:
            ent = entities[i]
            sc = float(full[i])
            depicted_entities.append(
                {
                    "index": i,
                    "id": ent.get("id", ""),
                    "name": ent.get("name", ""),
                    "kind": ent.get("kind", "other"),
                    "score": sc,
                    "full_score": sc,
                    "masked_score": None if masked is None else float(masked[i]),
                }
            )
        return {
            "depicted_entities": depicted_entities,
            "mentioned_entities": [],
            "context_people": [],
            "context_cues": {"watermarks": [], "ocr_titles": [], "chyron_people": []},
            "inferred_realms": [],
            "abstained_person": False,
            "abstain_reason": "disabled_default_off",
            "suppressed_from_depicted": [],
            "adjusted_scores": full.copy(),
        }

    graph = context_graph if context_graph is not None else ContextGraph.empty()
    idx_map = alias_index if alias_index is not None else build_alias_index(entities)

    # --- Invariant 1: Mentioned vs Depicted separation (caption + OCR) ---
    caption_mentions_raw = extract_mentioned_entities(caption_text, entities, alias_index=idx_map)
    caption_mentions = [{**m, "source": "caption"} for m in caption_mentions_raw]
    ocr_mentions = extract_mentioned_entities(ocr_text, entities, alias_index=idx_map)

    mentioned_by_idx: dict[int, dict] = {}
    for m in caption_mentions:
        mentioned_by_idx[m["index"]] = m
    for m in ocr_mentions:
        if m["index"] not in mentioned_by_idx:
            mentioned_by_idx[m["index"]] = m
    mentioned_entities = sorted(
        mentioned_by_idx.values(),
        key=lambda item: (-len(item["matched_text"]), item["index"]),
    )

    caption_mentioned_indices = {m["index"] for m in caption_mentions}
    ocr_mentioned_indices = {m["index"] for m in ocr_mentions}
    caption_only_person_or_char = {
        i
        for i in (caption_mentioned_indices - ocr_mentioned_indices)
        if str(entities[i].get("kind", "other")) in ("person", "character")
    }

    # Reuse `split_mentioned_depicted` for OCR text suppression + work/format/brand OCR boosts,
    # and run it on `caption_text` too when present so caption-induced visual drops are caught.
    ocr_split = split_mentioned_depicted(
        full,
        entities,
        ocr_text=ocr_text,
        masked_scores=masked,
        alias_index=idx_map,
        top_k=1,
        ocr_work_boost=ocr_work_boost,
        contrast_drop_min=contrast_drop_min,
        masked_floor=masked_floor,
    )
    suppressed: set[int] = set(ocr_split["suppressed_from_depicted"])

    if normalize_surface(caption_text):
        cap_split = split_mentioned_depicted(
            full,
            entities,
            ocr_text=caption_text,
            masked_scores=masked,
            alias_index=idx_map,
            top_k=1,
            ocr_work_boost=0.0,
            contrast_drop_min=contrast_drop_min,
            masked_floor=masked_floor,
        )
        suppressed.update(cap_split["suppressed_from_depicted"])

    # Any person/character mentioned ONLY in caption_text MUST stay out of depicted_entities.
    suppressed.update(caption_only_person_or_char)

    # --- Context cue extraction (pixel OCR + watermark_text ONLY, never caption_text) ---
    watermarks = extract_watermarks(ocr_text, watermark_text, entities, alias_index=idx_map)
    chyron_people = extract_chyron_people(ocr_text, entities, alias_index=idx_map)
    ocr_titles = [m for m in ocr_mentions if m["kind"] in _TITLE_ELIGIBLE_KINDS]

    # Build clean non-person visual+OCR baseline scores.
    has_text = bool(normalize_surface(ocr_text) or normalize_surface(caption_text))
    base_scores = masked.copy() if (masked is not None and has_text) else full.copy()

    # Apply OCR boost for work/format/brand titles matched in OCR (not caption_text).
    ocr_title_indices = {m["index"] for m in ocr_titles}
    for pos in ocr_title_indices:
        base_scores[pos] = max(float(full[pos]), float(base_scores[pos])) + float(ocr_work_boost)

    # Apply watermark boost for matched brand/work watermarks.
    watermark_indices = {w["index"] for w in watermarks}
    for w in watermarks:
        pos = w["index"]
        if pos not in ocr_title_indices:
            wm_boost = float(ocr_work_boost) * (1.5 if w["source"] == "watermark" else 1.0)
            base_scores[pos] = max(float(full[pos]), float(base_scores[pos])) + wm_boost

    # Determine visual top-10 (excluding suppressed indices) for corroboration checks.
    # Require a minimum visual support floor so background noise in small catalogs cannot
    # spuriously corroborate an entity solely because len(entities) <= 10.
    visual_corroboration_floor = min(0.15, float(work_min_score) * 0.6)
    if suppressed:
        vis_tmp = base_scores.copy()
        for s_idx in suppressed:
            vis_tmp[s_idx] = np.float32(-np.inf)
        visual_ranked = _topk_indices_exact(vis_tmp, 10)
        visual_top10 = {
            i
            for i in visual_ranked
            if i not in suppressed and float(base_scores[i]) >= visual_corroboration_floor
        }
    else:
        visual_ranked = _topk_indices_exact(base_scores, 10)
        visual_top10 = {
            i
            for i in visual_ranked
            if float(base_scores[i]) >= visual_corroboration_floor
        }

    supported_works: set[int] = {
        i for i in visual_top10 if str(entities[i].get("kind", "other")) == "work"
    }
    supported_works.update(i for i in ocr_title_indices if str(entities[i].get("kind", "other")) == "work")
    supported_works.update(i for i in watermark_indices if str(entities[i].get("kind", "other")) == "work")

    supported_brands: set[int] = {
        i for i in visual_top10 if str(entities[i].get("kind", "other")) == "brand"
    }
    supported_brands.update(i for i in ocr_title_indices if str(entities[i].get("kind", "other")) == "brand")
    supported_brands.update(i for i in watermark_indices if str(entities[i].get("kind", "other")) == "brand")

    chyron_by_idx: dict[int, dict] = {c["index"]: c for c in chyron_people}
    ocr_person_indices: set[int] = {
        m["index"]
        for m in ocr_mentions
        if m["kind"] == "person" and m["index"] not in caption_only_person_or_char
    }
    ocr_person_indices.update(
        c["index"] for c in chyron_people if c["index"] not in caption_only_person_or_char
    )

    # Track corroborated person boosts & evidence chains.
    person_boosts: dict[int, float] = {}
    person_chains: dict[int, list[str]] = {}

    def _add_person_evidence(p_idx: int, boost: float, chain_label: str) -> None:
        if p_idx in caption_only_person_or_char:
            return
        if str(entities[p_idx].get("kind", "other")) != "person":
            return
        person_boosts[p_idx] = max(person_boosts.get(p_idx, 0.0), float(boost))
        chains = person_chains.setdefault(p_idx, [])
        if chain_label not in chains:
            chains.append(chain_label)
        # A corroborated pixel-OCR/graph person is legitimately depicted even if caption-band
        # masking overlapped a lower-third nameplate.
        suppressed.discard(p_idx)

    # --- Chain A (template_graph) ---
    strong_template_idx: int | None = None
    tpl_idx, tpl_score, tpl_margin = _top_kind_candidate(base_scores, entities, "format", suppressed)
    if (
        tpl_idx is not None
        and tpl_score >= template_min_score
        and tpl_margin >= template_min_margin
    ):
        strong_template_idx = tpl_idx
        linked_people = graph.template_to_people.get(tpl_idx, ())
        if len(linked_people) == 1 and tpl_idx not in graph.ambiguous_templates:
            _add_person_evidence(linked_people[0], corroborated_context_boost, "template_graph")
        elif len(linked_people) >= 1:
            for p_idx in linked_people:
                if p_idx in chyron_by_idx:
                    _add_person_evidence(p_idx, corroborated_context_boost, "template_graph")
        # Also propagate template -> work into supported_works for downstream corroboration.
        for w_idx in graph.template_to_works.get(tpl_idx, ()):
            supported_works.add(w_idx)

    # --- Chain B (work_unique_host) + ambiguous multi-person work tracking ---
    strong_works: list[int] = []
    best_work_idx, best_work_score, best_work_margin = _top_kind_candidate(
        base_scores, entities, "work", suppressed
    )
    if (
        best_work_idx is not None
        and best_work_score >= work_min_score
        and best_work_margin >= work_min_margin
    ):
        strong_works.append(best_work_idx)

    # OCR title + watermark or visual top-10 support also constitutes a strong work match.
    for w_idx in sorted(ocr_title_indices):
        if str(entities[w_idx].get("kind", "other")) != "work":
            continue
        linked_brands = set(graph.work_to_brands.get(w_idx, ()))
        has_wm_support = (w_idx in watermark_indices) or bool(linked_brands & watermark_indices)
        has_vis_support = w_idx in visual_top10 and float(full[w_idx]) > 0.0
        if (has_wm_support or has_vis_support) and w_idx not in strong_works:
            strong_works.append(w_idx)

    ambiguous_work_detected = False
    for w_idx in strong_works:
        linked_people = graph.work_to_people.get(w_idx, ())
        if len(linked_people) == 1 and w_idx not in graph.ambiguous_works:
            _add_person_evidence(linked_people[0], unique_host_boost, "work_unique_host")
        elif len(linked_people) > 1 or w_idx in graph.ambiguous_works:
            ambiguous_work_detected = True

    # --- Chain C (chyron_corroborated) ---
    for c in chyron_people:
        p_idx = c["index"]
        if p_idx in caption_only_person_or_char:
            continue
        linked_works = set(graph.person_to_works.get(p_idx, ()))
        linked_brands = set(graph.person_to_brands.get(p_idx, ()))
        # Also infer person -> brand via person -> work -> brand.
        for w_idx in linked_works:
            linked_brands.update(graph.work_to_brands.get(w_idx, ()))

        graph_corroborated = bool(linked_works & supported_works) or bool(
            linked_brands & supported_brands
        )
        explicit_uncollapsed = (
            c["pattern"] in _EXPLICIT_CHYRON_PATTERNS
            and not _visual_collapsed(p_idx, full, masked, contrast_drop_min, masked_floor)
        )
        if graph_corroborated or explicit_uncollapsed:
            _add_person_evidence(p_idx, chyron_boost, "chyron_corroborated")

    # --- Chain D (ocr_person_plus_graph) ---
    for p_idx in sorted(ocr_person_indices):
        if p_idx in caption_only_person_or_char:
            continue
        linked_works = set(graph.person_to_works.get(p_idx, ()))
        linked_brands = set(graph.person_to_brands.get(p_idx, ()))
        for w_idx in linked_works:
            linked_brands.update(graph.work_to_brands.get(w_idx, ()))

        if (linked_works & supported_works) or (linked_brands & supported_brands):
            _add_person_evidence(p_idx, corroborated_context_boost, "ocr_person_plus_graph")

    # --- Build adjusted_scores (float32, 0 delta for unsupported people) ---
    adjusted_scores = base_scores.astype(np.float32, copy=True)
    for p_idx, boost in person_boosts.items():
        adjusted_scores[p_idx] = np.float32(
            max(float(full[p_idx]), float(adjusted_scores[p_idx])) + float(boost)
        )

    # Ranking scores exclude suppressed indices while keeping `adjusted_scores` finite.
    ranking_scores = adjusted_scores.copy()
    for idx in suppressed:
        ranking_scores[idx] = np.float32(-1e9)

    k = min(max(1, int(top_k)), len(entities))
    ranked_top = _topk_indices_exact(ranking_scores, k)

    depicted_entities = []
    for i in ranked_top:
        sc = float(ranking_scores[i])
        if sc <= -1e8:
            continue
        ent = entities[i]
        depicted_entities.append(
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

    context_people = [
        {
            "index": p_idx,
            "id": entities[p_idx].get("id", ""),
            "name": entities[p_idx].get("name", ""),
            "boost": float(person_boosts[p_idx]),
            "evidence_chain": list(person_chains[p_idx]),
        }
        for p_idx in sorted(person_boosts, key=lambda idx: (-float(adjusted_scores[idx]), idx))
    ]

    # --- Invariant 4: Abstention reporting ---
    if context_people:
        abstained_person = False
        abstain_reason: str | None = None
    else:
        abstained_person = True
        if ambiguous_work_detected:
            abstain_reason = "ambiguous_multi_person_work"
        elif caption_only_person_or_char:
            abstain_reason = "caption_mention_only"
        elif watermarks:
            abstain_reason = "watermark_without_person_cue"
        else:
            abstain_reason = "no_context_cues"

    # --- Inferred realms: union of realms from strongly depicted works/brands/templates, watermarks, context_people ---
    realm_source_indices: set[int] = set()
    best_brand_idx, best_brand_score, best_brand_margin = _top_kind_candidate(
        base_scores, entities, "brand", suppressed
    )
    if (
        best_brand_idx is not None
        and best_brand_score >= work_min_score
        and best_brand_margin >= work_min_margin
    ):
        realm_source_indices.add(best_brand_idx)
    if strong_template_idx is not None:
        realm_source_indices.add(strong_template_idx)
    for pos in ocr_title_indices:
        realm_source_indices.add(pos)
    for w in watermarks:
        realm_source_indices.add(w["index"])
    for cp in context_people:
        realm_source_indices.add(cp["index"])
    for w_idx in strong_works:
        realm_source_indices.add(w_idx)

    inferred_realms = sorted(
        {
            str(realm).strip()
            for idx in realm_source_indices
            for realm in (entities[idx].get("realms") or ())
            if str(realm).strip()
        }
    )

    return {
        "depicted_entities": depicted_entities,
        "mentioned_entities": mentioned_entities,
        "context_people": context_people,
        "context_cues": {
            "watermarks": watermarks,
            "ocr_titles": ocr_titles,
            "chyron_people": chyron_people,
        },
        "inferred_realms": inferred_realms,
        "abstained_person": abstained_person,
        "abstain_reason": abstain_reason,
        "suppressed_from_depicted": sorted(suppressed),
        "adjusted_scores": adjusted_scores,
    }

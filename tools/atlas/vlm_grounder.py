#!/usr/bin/env python3
"""Entity-agnostic on-device VLM entity parser, Atlas v2 graph grounder, and fail-closed calibrator.

Bridges compact Apache-2.0 on-device VLMs (running in llama.cpp / libmtmd) with the
offline Atlas v2 entity & realm catalog:
1. Parses structured 5-line VLM outputs (`DEPICTED`, `FRANCHISE`, `KIND`, `MENTIONED`, `CONFIDENCE`)
   plus optional VisionText fields (`SOURCE_TITLE`, `SUBJECTS`) without hardcoding entity names.
2. Resolves VLM proposals deterministically against Atlas v2 entity names, aliases, and compact
   punctuation-stripped surfaces, disambiguating collisions with kind compatibility, franchise
   alignment, optional Stage-1/Stage-2 visual scores, Clean OCR agreement, and sitelinks prior.
3. Expands accepted grounded entities into Atlas v2 parent realms and typed relations.
4. Calibrates open-set acceptance with a fail-closed L2 logistic `VlmAtlasCalibrator`
   (`threshold = +inf` whenever target precision is unattainable). Default-OFF.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, ClassVar, Mapping, Sequence

import numpy as np

from identity_gate import _fit_logistic_l2, stratified_kfold_indices
from mentioned_depicted import normalize_surface
from ocr_fusion import COMMON_ENGLISH_STOPWORDS

DEFAULT_VLM_GROUNDING_ENABLED: bool = False

_FIELD_RE = re.compile(
    r"^\s*(DEPICTED|DEPICT|FRANCHISE|KIND|MENTIONED|MENTION|CONFIDENCE|SOURCE_TITLE|SUBJECTS)\s*[:\-]\s*(.*)$",
    re.IGNORECASE,
)
_INLINE_FIELD_RE = re.compile(
    r"(?<=\S)\s+(?=(?:DEPICTED|DEPICT|FRANCHISE|KIND|MENTIONED|MENTION|CONFIDENCE|SOURCE_TITLE|SUBJECTS)\s*:)",
    re.IGNORECASE,
)
_NONE_RE = re.compile(
    r"^(?:none|n/a|na|unknown|nothing|null|generic|unrecognizable|unidentified|no\s+entity|no\s+specific\s+entity)\.?$",
    re.IGNORECASE,
)
_INDEFINITE_PREFIX_RE = re.compile(
    r"^(?:a|an|some|two|three|four|five|several|many|multiple|various|different|photo\s+of|picture\s+of|image\s+of|drawing\s+of|illustration\s+of|screenshot\s+of)\s+",
    re.IGNORECASE,
)
_COMPACT_RE = re.compile(r"[^a-z0-9]+")

# Non-entity KIND values a VLM emits for everyday scenes/animals/objects (reject when unfranchised).
_NON_ENTITY_VLM_KINDS: frozenset[str] = frozenset(
    {
        "animal", "pet", "food", "drink", "object", "plant", "nature", "place", "scene",
        "building", "sport", "activity", "concept", "clothing", "weapon", "tool",
        "celestial_object", "vehicle", "emotion", "genre", "art", "meme_text",
    }
)

_GENERIC_ADJ_PREFIXES: frozenset[str] = frozenset(
    {
        "black", "white", "red", "blue", "green", "yellow", "orange", "purple", "pink",
        "brown", "gray", "grey", "golden", "silver", "little", "big", "small", "large",
        "tiny", "huge", "cute", "funny", "angry", "happy", "sad", "smiling", "crying",
        "sleeping", "old", "young", "baby", "fat", "thin", "tall", "short", "wild",
        "stray", "fluffy", "spotted", "striped", "cartoon", "cartoonish", "generic",
        "random", "unknown", "unidentified", "ordinary",
    }
)

# Generic non-entity descriptors a VLM may emit when describing everyday objects/photos.
_GENERIC_DESCRIPTOR_NOUNS: frozenset[str] = frozenset(
    {
        "alien", "alligator", "angel", "animal", "anime", "anime character", "ant", "apple",
        "artist", "astronaut", "athlete", "baby", "badger", "ball", "banana", "bat", "beach",
        "bear", "beaver", "bed", "bee", "beer", "beetle", "bicycle", "bike", "bird", "bison",
        "boat", "book", "boot", "boxer", "boy", "bread", "bridge", "buffalo", "bug", "building",
        "burger", "bus", "butterfly", "cake", "camel", "camera", "candy", "car", "card",
        "cartoon", "cartoon character", "cat", "celebrity", "chair", "character", "cheese",
        "cheetah", "chef", "chicken", "child", "chimpanzee", "chocolate", "city", "clock",
        "cloud", "clown", "cobra", "coffee", "coin", "comic", "computer", "cookie", "cop",
        "couch", "couple", "cow", "cowboy", "coyote", "crab", "crocodile", "crow", "crowd",
        "dancer", "deer", "demon", "desert", "desk", "devil", "dinosaur", "doctor", "dog",
        "doll", "dolphin", "donkey", "donut", "door", "dragon", "drawing", "dress", "drink",
        "drum", "duck", "eagle", "egg", "elephant", "elf", "face", "family", "farmer",
        "ferret", "fire", "firefighter", "fish", "flower", "fly", "food", "forest", "fox",
        "frog", "fruit", "game", "gecko", "ghost", "giant", "giraffe", "girl", "glasses",
        "goat", "goblin", "goldfish", "goose", "gorilla", "grape", "grass", "group", "guitar",
        "gun", "guy", "hammer", "hamster", "hat", "hawk", "hedgehog", "helicopter", "hen",
        "highway", "hippo", "horse", "house", "human", "hyena", "ice", "ice cream", "iguana",
        "illustration", "image", "insect", "island", "jaguar", "jellyfish", "judge", "juice",
        "kangaroo", "kid", "king", "kitten", "knife", "knight", "koala", "lake", "lamp",
        "landscape", "laptop", "lawyer", "leaf", "lemon", "leopard", "lion", "lizard", "llama",
        "lobster", "logo", "man", "meat", "meme", "meme format", "meme template", "mermaid",
        "milk", "mirror", "money", "monk", "monkey", "monster", "moon", "moose", "moth",
        "motorcycle", "mountain", "mouse", "movie", "musician", "nature", "ninja", "noodle",
        "nurse", "object", "ocean", "octopus", "opossum", "orange", "orca", "otter", "owl",
        "painting", "panda", "panther", "pants", "paper", "parrot", "pasta", "pen", "penguin",
        "people", "person", "pet", "phone", "photo", "photograph", "piano", "picture", "pie",
        "pig", "pigeon", "pilot", "pirate", "pizza", "plane", "plant", "police", "politician",
        "poster", "priest", "prince", "princess", "puppy", "queen", "rabbit", "raccoon", "rain",
        "rat", "raven", "referee", "rhino", "ring", "river", "road", "robot", "rock", "rocket",
        "rooster", "rose", "salad", "salmon", "samurai", "sand", "sandwich", "scene",
        "scientist", "scorpion", "screenshot", "seal", "shark", "sheep", "shield", "ship",
        "shirt", "shoe", "show", "shrimp", "sign", "singer", "skeleton", "skull", "skunk",
        "sky", "sloth", "snail", "snake", "snow", "soda", "sofa", "soldier", "soup",
        "spaceship", "spider", "squirrel", "stairs", "star", "statue", "steak", "stock photo",
        "stone", "strawberry", "street", "student", "submarine", "sun", "sushi", "swan",
        "sword", "table", "taco", "tank", "taxi", "tea", "teacher", "template", "text", "tiger",
        "toad", "toddler", "tortoise", "town", "toy", "tractor", "train", "tree", "troll",
        "truck", "turkey", "turtle", "tv", "tweet", "unicorn", "vampire", "van", "vehicle",
        "video game", "viking", "village", "waiter", "walrus", "wasp", "watch", "water",
        "watermelon", "werewolf", "whale", "window", "wine", "witch", "wizard", "wolf", "woman",
        "worker", "worm", "wrestler", "zebra", "zombie",
    }
)

# Maps VLM KIND tokens onto Atlas v2 canonical entity kinds (person, work, character, brand, format).
_VLM_KIND_COMPAT: dict[str, frozenset[str]] = {
    "person": frozenset({"person"}),
    "character": frozenset({"character", "format", "work"}),
    "show_film": frozenset({"work"}),
    "tv_show": frozenset({"work"}),
    "movie": frozenset({"work"}),
    "film": frozenset({"work"}),
    "anime": frozenset({"work", "character"}),
    "video_game": frozenset({"work"}),
    "game": frozenset({"work"}),
    "meme_format": frozenset({"format", "character", "work"}),
    "format": frozenset({"format", "character"}),
    "brand_org": frozenset({"brand", "work"}),
    "brand": frozenset({"brand", "work"}),
    "organization": frozenset({"brand"}),
}

_CONFIDENCE_TO_FLOAT: dict[str, float] = {
    "high": 1.0,
    "medium": 0.5,
    "med": 0.5,
    "low": 0.15,
    "none": 0.0,
}


def _compact_surface(text: str) -> str:
    return _COMPACT_RE.sub("", str(text or "").lower())


def _clean_vlm_value(raw: str) -> str:
    s = str(raw or "").strip().strip("\"'`*[]()").strip()
    s = re.sub(r"\s+", " ", s)
    if not s or _NONE_RE.match(s):
        return ""
    return s


def is_generic_descriptor(text: str) -> bool:
    """Return True if a VLM surface is clearly a generic common-noun description, not a named entity."""
    raw = str(text or "").strip()
    norm = normalize_surface(raw)
    if not norm:
        return True
    if norm in _GENERIC_DESCRIPTOR_NOUNS:
        return True
    toks = norm.split()
    if len(toks) > 8:
        return True
    if _INDEFINITE_PREFIX_RE.match(norm):
        rest = _INDEFINITE_PREFIX_RE.sub("", norm).strip()
        if rest in _GENERIC_DESCRIPTOR_NOUNS or len(rest.split()) <= 2 or len(toks) >= 4:
            return True
    if raw and raw[0].islower() and len(toks) in (2, 3):
        if toks[0] in _GENERIC_ADJ_PREFIXES and toks[-1] in _GENERIC_DESCRIPTOR_NOUNS:
            return True
    return False


@dataclass(frozen=True)
class VlmProposal:
    """Structured entity proposal parsed from one VLM response."""

    depicted: str
    franchise: str
    kind: str
    mentioned: str
    confidence: str
    depicted_mean_lp: float | None = None
    depicted_min_lp: float | None = None
    franchise_mean_lp: float | None = None
    seq_mean_lp: float | None = None

    @property
    def confidence_num(self) -> float:
        return _CONFIDENCE_TO_FLOAT.get(self.confidence.lower(), 0.0)

    @property
    def is_abstained(self) -> bool:
        return not self.depicted and not self.franchise


def parse_vlm_entity_response(
    raw: str,
    *,
    logprobs: Mapping[str, Any] | None = None,
) -> VlmProposal:
    """Parse structured 5-line VLM output (and optional VisionText fallback fields)."""
    fields: dict[str, str] = {}
    if raw:
        normalized = _INLINE_FIELD_RE.sub("\n", str(raw))
        for line in normalized.splitlines():
            line = line.strip()
            if not line or line.startswith("```"):
                continue
            m = _FIELD_RE.match(line)
            if not m:
                continue
            key = m.group(1).lower()
            if key == "depict":
                key = "depicted"
            elif key == "mention":
                key = "mentioned"
            val = m.group(2).strip()
            if key not in fields or not fields[key]:
                fields[key] = val

    depicted = _clean_vlm_value(fields.get("depicted", ""))
    franchise = _clean_vlm_value(fields.get("franchise", ""))
    mentioned = _clean_vlm_value(fields.get("mentioned", ""))
    if not depicted and fields.get("source_title"):
        depicted = _clean_vlm_value(fields.get("source_title", ""))
    if not depicted and fields.get("subjects"):
        first_subj = fields["subjects"].split(",")[0]
        depicted = _clean_vlm_value(first_subj)

    kind_raw = _clean_vlm_value(fields.get("kind", "")).lower().replace(" ", "_")
    kind = kind_raw if kind_raw else "none"
    if not franchise and kind in _NON_ENTITY_VLM_KINDS:
        depicted = ""
        kind = "none"
    if depicted and is_generic_descriptor(depicted):
        depicted = ""
    if franchise and is_generic_descriptor(franchise):
        franchise = ""

    conf_raw = _clean_vlm_value(fields.get("confidence", "")).lower()
    if conf_raw in _CONFIDENCE_TO_FLOAT:
        confidence = conf_raw
    elif conf_raw:
        first_tok = conf_raw.split()[0]
        confidence = first_tok if first_tok in _CONFIDENCE_TO_FLOAT else "none"
    else:
        confidence = "none"

    lp = logprobs or {}

    def _opt_float(k: str) -> float | None:
        v = lp.get(k)
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            return float(v)
        return None

    return VlmProposal(
        depicted=depicted,
        franchise=franchise,
        kind=kind,
        mentioned=mentioned,
        confidence=confidence,
        depicted_mean_lp=_opt_float("depicted_mean_lp"),
        depicted_min_lp=_opt_float("depicted_min_lp"),
        franchise_mean_lp=_opt_float("franchise_mean_lp"),
        seq_mean_lp=_opt_float("seq_mean_lp"),
    )


@dataclass(frozen=True)
class VlmVerifyChoice:
    """Single-token Stage-2 joint verification result over K Atlas candidates plus 0=NONE."""

    chosen: int
    digit_probs: Mapping[int, float]
    p_none: float

    def prob_for_slot(self, slot: int) -> float:
        if slot < 1:
            return 0.0
        return float(self.digit_probs.get(slot, self.digit_probs.get(str(slot), 0.0)))


@dataclass(frozen=True)
class GroundedCandidate:
    """One Atlas v2 entity candidate resolved from a VLM proposal."""

    index: int
    entity_id: str
    name: str
    kind: str
    source: str  # "depicted" | "franchise" | "mentioned"
    match_tier: float  # 1.0 exact name, 0.85 alias, 0.80 compact, 0.60 token-subset
    kind_match: float  # 1.0 compatible, 0.5 unknown, 0.0 mismatch
    franchise_agree: float  # 1.0 if franchise links/matches, else 0.0
    is_common_word: float  # 1.0 if single common English stopword
    sitelinks: int
    rank_score: float


def _canonical_qid(raw: Any) -> str:
    s = str(raw or "").strip()
    if s.startswith("wikidata:"):
        return s.split(":", 1)[1]
    return s


class AtlasVlmGrounder:
    """Deterministic Atlas v2 catalog grounder for compact on-device VLM outputs."""

    def __init__(
        self,
        entities: Sequence[Mapping[str, Any]],
        *,
        sitelinks: Mapping[str, int] | None = None,
    ) -> None:
        self.entities: list[Mapping[str, Any]] = list(entities)
        self.n_entities: int = len(self.entities)
        self._sitelinks: list[int] = []
        self._kinds: list[str] = []
        self._names_norm: list[str] = []
        self._exact_name: dict[str, list[int]] = {}
        self._alias_map: dict[str, list[int]] = {}
        self._compact_name: dict[str, list[int]] = {}
        self._token_index: dict[str, list[int]] = {}
        self._name_tokens: list[frozenset[str]] = []
        self._rel_targets_norm: list[frozenset[str]] = []
        self._summary_lower: list[str] = []

        sl_map = sitelinks or {}
        for idx, ent in enumerate(self.entities):
            qid = _canonical_qid(ent.get("id"))
            sl = int(sl_map.get(qid, ent.get("sitelinks", 0)) or 0)
            self._sitelinks.append(sl)
            self._kinds.append(str(ent.get("kind") or "").lower())

            name_raw = str(ent.get("name") or "")
            name_norm = normalize_surface(name_raw)
            self._names_norm.append(name_norm)
            if name_norm:
                self._exact_name.setdefault(name_norm, []).append(idx)
                comp = _compact_surface(name_norm)
                if len(comp) >= 4:
                    self._compact_name.setdefault(comp, []).append(idx)
                toks = frozenset(t for t in name_norm.split() if len(t) >= 3)
                self._name_tokens.append(toks)
                if len(toks) <= 5:
                    for t in toks:
                        if t not in COMMON_ENGLISH_STOPWORDS and len(t) >= 4:
                            self._token_index.setdefault(t, []).append(idx)
            else:
                self._name_tokens.append(frozenset())

            seen_alias: set[str] = {name_norm} if name_norm else set()
            for raw_alias in ent.get("aliases") or ():
                an = normalize_surface(str(raw_alias))
                if not an or an in seen_alias or len(an) < 2:
                    continue
                seen_alias.add(an)
                self._alias_map.setdefault(an, []).append(idx)

            rel_targets: set[str] = set()
            for rel in ent.get("relations") or ():
                tn = normalize_surface(str(rel.get("targetName") or ""))
                if tn:
                    rel_targets.add(tn)
            for bo in ent.get("basedOn") or ():
                bn = normalize_surface(str(bo))
                if bn:
                    rel_targets.add(bn)
            self._rel_targets_norm.append(frozenset(rel_targets))
            self._summary_lower.append(str(ent.get("summary") or "").lower())

        # Sort posting lists by sitelinks descending for deterministic canonical tie-breaking
        for table in (self._exact_name, self._alias_map, self._compact_name):
            for key, idxs in table.items():
                if len(idxs) > 1:
                    idxs.sort(key=lambda i: (-self._sitelinks[i], i))

        # Prune ultra-frequent tokens from fuzzy token index to keep lookup O(1)
        self._token_index = {
            tok: sorted(idxs, key=lambda i: (-self._sitelinks[i], i))[:32]
            for tok, idxs in self._token_index.items()
            if len(idxs) <= 250
        }

    def _kind_compat(self, vlm_kind: str, atlas_kind: str) -> float:
        vk = str(vlm_kind or "").lower()
        if not vk or vk == "none" or vk not in _VLM_KIND_COMPAT:
            return 0.5
        return 1.0 if atlas_kind in _VLM_KIND_COMPAT[vk] else 0.0

    def _lookup_surface(self, surface: str) -> list[tuple[int, float]]:
        """Return list of (entity_idx, match_tier) candidates for one normalized surface."""
        norm = normalize_surface(surface)
        if not norm or is_generic_descriptor(norm):
            return []

        found: dict[int, float] = {}
        # 1. Exact canonical name
        for idx in self._exact_name.get(norm, ())[:12]:
            found[idx] = max(found.get(idx, 0.0), 1.0)
        # 2. Exact alias
        for idx in self._alias_map.get(norm, ())[:12]:
            found[idx] = max(found.get(idx, 0.0), 0.85)
        # 3. Compact alphanumeric canonical (e.g., "Spiderman" -> "Spider-Man")
        comp = _compact_surface(norm)
        if len(comp) >= 4:
            for idx in self._compact_name.get(comp, ())[:8]:
                found[idx] = max(found.get(idx, 0.0), 0.80)

        # 4. Conservative token-subset match only when no exact/alias hit exists
        if not found:
            q_toks = [t for t in norm.split() if len(t) >= 4 and t not in COMMON_ENGLISH_STOPWORDS]
            if q_toks:
                q_set = set(norm.split())
                # Intersect via rarest indexed token
                postings = [self._token_index[t] for t in q_toks if t in self._token_index]
                if postings:
                    postings.sort(key=len)
                    cand_idxs = postings[0]
                    for idx in cand_idxs:
                        c_toks = set(self._names_norm[idx].split())
                        if not c_toks:
                            continue
                        inter = len(q_set & c_toks)
                        if inter == 0:
                            continue
                        # Require full query containment (e.g., "spongebob" in "spongebob squarepants")
                        # OR high token Jaccard >= 0.66
                        jacc = inter / float(len(q_set | c_toks))
                        if (q_set <= c_toks and inter >= 1 and len(c_toks) <= len(q_set) + 2) or jacc >= 0.66:
                            found[idx] = max(found.get(idx, 0.0), 0.60)
                            if len(found) >= 8:
                                break
        return sorted(found.items(), key=lambda kv: (-kv[1], -self._sitelinks[kv[0]], kv[0]))

    def resolve(
        self,
        proposal: VlmProposal,
        *,
        visual_scores: np.ndarray | None = None,
        ocr_strengths: Mapping[int, float] | None = None,
        enabled: bool = DEFAULT_VLM_GROUNDING_ENABLED,
        max_candidates: int = 10,
    ) -> dict[str, Any]:
        """Resolve a VlmProposal to ranked Atlas v2 entity candidates.

        Default-OFF: when `enabled=False`, returns an empty abstained result so the
        Step 6 / Step 9 visual baseline is completely untouched.
        """
        if not enabled:
            return {
                "enabled": False,
                "proposal": proposal,
                "candidates": [],
                "depicted_candidates": [],
                "franchise_candidates": [],
                "mentioned_candidates": [],
                "top_candidate": None,
            }

        vis = (
            np.asarray(visual_scores, dtype=np.float32)
            if visual_scores is not None and len(visual_scores) == self.n_entities
            else None
        )
        vis_mean = float(np.mean(vis)) if vis is not None and vis.size > 0 else 0.0
        vis_std = float(np.std(vis)) if vis is not None and vis.size > 0 else 1.0
        if vis_std < 1e-6:
            vis_std = 1.0
        ocr_map = ocr_strengths or {}

        fran_norm = normalize_surface(proposal.franchise) if proposal.franchise else ""
        dep_norm = normalize_surface(proposal.depicted) if proposal.depicted else ""

        def _score_list(surface: str, source: str, vlm_kind: str) -> list[GroundedCandidate]:
            raw_hits = self._lookup_surface(surface)
            if not raw_hits:
                return []
            snorm = normalize_surface(surface)
            s_words = snorm.split()
            is_common = 1.0 if (len(s_words) == 1 and s_words[0] in COMMON_ENGLISH_STOPWORDS) else 0.0
            scored: list[GroundedCandidate] = []
            for idx, tier in raw_hits:
                ent = self.entities[idx]
                akind = self._kinds[idx]
                kcompat = self._kind_compat(vlm_kind, akind)
                sl = self._sitelinks[idx]
                # Franchise alignment: candidate matches franchise name, references it, or mentions it in summary
                f_agree = 0.0
                if fran_norm:
                    if self._names_norm[idx] == fran_norm or fran_norm in self._rel_targets_norm[idx]:
                        f_agree = 1.0
                    elif len(fran_norm) >= 4 and fran_norm in self._summary_lower[idx]:
                        f_agree = 0.75
                elif source == "franchise" and dep_norm and dep_norm != fran_norm:
                    if len(dep_norm) >= 4 and dep_norm in self._summary_lower[idx]:
                        f_agree = 0.5

                vz = float((vis[idx] - vis_mean) / vis_std) if vis is not None else 0.0
                vz_clipped = max(-2.0, min(5.0, vz))
                ocr_s = float(ocr_map.get(idx, 0.0))

                # Deterministic ranking score for disambiguating same-surface collisions
                rank_score = (
                    2.0 * tier
                    + 0.45 * kcompat
                    + 0.55 * f_agree
                    + 0.25 * vz_clipped
                    + 0.50 * ocr_s
                    + 0.14 * math.log1p(max(0, sl))
                    - (0.25 if source == "franchise" else 0.0)
                )
                scored.append(
                    GroundedCandidate(
                        index=idx,
                        entity_id=str(ent.get("id") or ""),
                        name=str(ent.get("name") or ""),
                        kind=akind,
                        source=source,
                        match_tier=tier,
                        kind_match=kcompat,
                        franchise_agree=f_agree,
                        is_common_word=is_common,
                        sitelinks=sl,
                        rank_score=round(rank_score, 6),
                    )
                )
            scored.sort(key=lambda c: (-c.rank_score, -c.sitelinks, c.index))
            return scored

        dep_cands = _score_list(proposal.depicted, "depicted", proposal.kind) if proposal.depicted else []
        fran_cands = (
            _score_list(proposal.franchise, "franchise", "show_film")
            if proposal.franchise and fran_norm != dep_norm
            else []
        )
        ment_cands = _score_list(proposal.mentioned, "mentioned", "none") if proposal.mentioned else []

        # Order: top depicted first, top franchise second (so franchise is never buried by
        # secondary homonyms of depicted), then remaining depicted and franchise candidates.
        ordered_raw: list[GroundedCandidate] = []
        if dep_cands:
            ordered_raw.append(dep_cands[0])
        if fran_cands:
            ordered_raw.append(fran_cands[0])
        ordered_raw.extend(dep_cands[1:])
        ordered_raw.extend(fran_cands[1:])

        merged: list[GroundedCandidate] = []
        seen_idx: set[int] = set()
        for cand in ordered_raw:
            if cand.index not in seen_idx:
                seen_idx.add(cand.index)
                merged.append(cand)
                if len(merged) >= max_candidates:
                    break

        return {
            "enabled": True,
            "proposal": proposal,
            "candidates": merged,
            "depicted_candidates": dep_cands[:max_candidates],
            "franchise_candidates": fran_cands[:max_candidates],
            "mentioned_candidates": ment_cands[:5],
            "top_candidate": merged[0] if merged else None,
        }


@dataclass(frozen=True)
class VlmAtlasCalibrator:
    """Fail-closed L2 logistic calibrator for VLM + Atlas cross-modal verification."""

    FEATURE_NAMES: ClassVar[tuple[str, ...]] = (
        "has_grounded_cand",
        "vlm_conf",
        "depicted_prob",
        "depicted_min_prob",
        "match_tier",
        "kind_match",
        "no_franchise_conflict",
        "franchise_agree",
        "is_depicted_source",
        "multiword_or_franchised",
        "not_common_word",
        "vis_z",
        "vis_rank_score",
        "vis_is_top1",
        "vis_margin",
        "ocr_agree",
        "log1p_sitelinks",
    )
    VERIFY_FEATURE_NAMES: ClassVar[tuple[str, ...]] = FEATURE_NAMES + (
        "pass2_p_top1",
        "pass2_not_none",
        "pass2_chose_top1",
        "pass2_log_ratio_vs_none",
    )

    weights: tuple[float, ...]
    bias: float
    mean: tuple[float, ...]
    std: tuple[float, ...]
    threshold: float = float("inf")
    fail_closed: bool = True
    target_precision: float = 0.90
    l2: float = 2.0
    require_depicted_source: bool = False

    @staticmethod
    def extract_features(
        proposal: VlmProposal,
        candidate: GroundedCandidate | None,
        *,
        visual_scores: np.ndarray | None = None,
        ocr_strengths: Mapping[int, float] | None = None,
    ) -> np.ndarray:
        """Extract the fixed 17-feature cross-modal verification vector for one item."""
        if candidate is None:
            return np.zeros(len(VlmAtlasCalibrator.FEATURE_NAMES), dtype=np.float64)

        dep_lp = proposal.depicted_mean_lp if candidate.source == "depicted" else (
            proposal.franchise_mean_lp if proposal.franchise_mean_lp is not None else proposal.depicted_mean_lp
        )
        min_lp = proposal.depicted_min_lp if candidate.source == "depicted" else dep_lp
        dep_prob = math.exp(max(-10.0, min(0.0, dep_lp))) if dep_lp is not None else 0.5
        min_prob = math.exp(max(-10.0, min(0.0, min_lp))) if min_lp is not None else dep_prob

        dep_norm = normalize_surface(proposal.depicted)
        fran_norm = normalize_surface(proposal.franchise)
        has_fran_conflict = bool(dep_norm and fran_norm and dep_norm != fran_norm)
        no_fran_conflict = 0.0 if has_fran_conflict else 1.0
        multiword_or_franchised = 1.0 if (len(dep_norm.split()) >= 2 or bool(fran_norm)) else 0.0

        vis_z = 0.0
        vis_rank_score = 0.0
        vis_is_top1 = 0.0
        vis_margin = 0.0
        if visual_scores is not None and len(visual_scores) > candidate.index:
            vs = np.asarray(visual_scores, dtype=np.float64)
            n_vis = len(vs)
            mu = float(np.mean(vs))
            sd = float(np.std(vs))
            if sd < 1e-6:
                sd = 1.0
            c_score = float(vs[candidate.index])
            vis_z = max(-3.0, min(6.0, (c_score - mu) / sd))
            better = int(np.sum(vs > c_score))
            vis_rank_score = max(0.0, 1.0 - math.log1p(better) / max(math.log1p(n_vis), 1e-6))
            vis_is_top1 = 1.0 if better == 0 else (0.5 if better < 5 else 0.0)
            if n_vis >= 2:
                # Best competing entity score (excluding candidate.index)
                top2_idx = np.argpartition(vs, -2)[-2:]
                best_other = float(vs[top2_idx[0]] if top2_idx[1] == candidate.index else vs[top2_idx[1]])
                if best_other < float(vs[top2_idx[1]]) and top2_idx[1] != candidate.index:
                    best_other = float(vs[top2_idx[1]])
                vis_margin = max(-0.2, min(0.2, c_score - best_other)) * 5.0

        ocr_agree = float((ocr_strengths or {}).get(candidate.index, 0.0))

        return np.array(
            [
                1.0,
                proposal.confidence_num,
                dep_prob,
                min_prob,
                candidate.match_tier,
                candidate.kind_match,
                no_fran_conflict,
                candidate.franchise_agree,
                1.0 if candidate.source == "depicted" else 0.0,
                multiword_or_franchised,
                1.0 - candidate.is_common_word,
                vis_z,
                vis_rank_score,
                vis_is_top1,
                vis_margin,
                ocr_agree,
                math.log1p(max(0, candidate.sitelinks)) / 6.0,
            ],
            dtype=np.float64,
        )

    @classmethod
    def extract_verify_gate_features(
        cls,
        proposal: VlmProposal,
        candidate: GroundedCandidate | None,
        *,
        visual_scores: np.ndarray | None = None,
        ocr_strengths: Mapping[int, float] | None = None,
        verify_slot: int = 0,
        verify_choice: VlmVerifyChoice | None = None,
    ) -> np.ndarray:
        """Extract 21-feature Pass-1 + selective 1-token Pass-2 verification vector."""
        base = cls.extract_features(
            proposal, candidate, visual_scores=visual_scores, ocr_strengths=ocr_strengths
        )
        if candidate is None or verify_choice is None:
            return np.concatenate([base, np.zeros(4, dtype=np.float64)])
        p_none = max(0.0, min(1.0, float(verify_choice.p_none)))
        p_top1 = max(0.0, min(1.0, verify_choice.prob_for_slot(verify_slot)))
        chose_top1 = 1.0 if (verify_slot >= 1 and verify_choice.chosen == verify_slot) else 0.0
        log_ratio = max(-6.0, min(6.0, math.log(max(p_top1, 1e-6) / max(p_none, 1e-6)))) / 6.0
        extra = np.array([p_top1, 1.0 - p_none, chose_top1, log_ratio], dtype=np.float64)
        return np.concatenate([base, extra])

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        *,
        target_precision: float = 0.90,
        l2: float = 2.0,
        min_accepted: int = 3,
    ) -> "VlmAtlasCalibrator":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X must be 2D and match y length")
        n_feat = X_arr.shape[1]
        if X_arr.shape[0] < 2 or int(np.sum(y_arr > 0.5)) == 0 or int(np.sum(y_arr <= 0.5)) == 0:
            return cls(
                weights=(0.0,) * n_feat,
                bias=0.0,
                mean=(0.0,) * n_feat,
                std=(1.0,) * n_feat,
                threshold=float("inf"),
                fail_closed=True,
                target_precision=target_precision,
                l2=l2,
            )

        w, b, mu, sd = _fit_logistic_l2(X_arr, y_arr, l2=l2)
        logits = np.clip(((X_arr - mu) / sd) @ w + b, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))

        # Select lowest threshold achieving >= target_precision with >= min_accepted predictions
        order = np.argsort(-probs, kind="mergesort")
        best_thr = float("inf")
        tp = 0
        for rank, idx in enumerate(order, 1):
            if y_arr[idx] > 0.5:
                tp += 1
            prec = tp / float(rank)
            if rank >= min_accepted and prec >= target_precision:
                # Only update threshold at distinct score boundaries
                if rank == len(order) or probs[order[rank]] < probs[idx] - 1e-12:
                    best_thr = float(probs[idx])

        fail_closed = not math.isfinite(best_thr)
        return cls(
            weights=tuple(float(v) for v in w),
            bias=float(b),
            mean=tuple(float(v) for v in mu),
            std=tuple(float(v) for v in sd),
            threshold=best_thr,
            fail_closed=fail_closed,
            target_precision=float(target_precision),
            l2=float(l2),
        )

    @classmethod
    def fit_oof_and_full(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        *,
        strata: Sequence[int] | None = None,
        n_folds: int = 5,
        seed: int = 0,
        target_precision: float = 0.90,
        l2: float = 2.0,
        min_accepted: int = 3,
        require_depicted_source: bool = False,
    ) -> tuple["VlmAtlasCalibrator", np.ndarray, float]:
        """Compute leak-free stratified K-fold OOF probabilities, select OOF threshold, and fit full model."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        n = X_arr.shape[0]
        eligible = X_arr[:, 0] > 0.5
        if require_depicted_source:
            eligible = eligible & (X_arr[:, 8] > 0.5)
        strat_arr = np.asarray(strata if strata is not None else (y_arr > 0.5).astype(int), dtype=np.int64)
        folds = stratified_kfold_indices(strat_arr, n_folds=n_folds, seed=seed)
        oof_probs = np.zeros(n, dtype=np.float64)
        for tr_idx, val_idx in folds:
            tr_elig = tr_idx[eligible[tr_idx]]
            if len(tr_elig) < 2 or int(np.sum(y_arr[tr_elig] > 0.5)) == 0 or int(np.sum(y_arr[tr_elig] <= 0.5)) == 0:
                continue
            sub = cls.fit(X_arr[tr_elig], y_arr[tr_elig], target_precision=target_precision, l2=l2, min_accepted=min_accepted)
            val_elig = val_idx[eligible[val_idx]]
            if len(val_elig) > 0:
                oof_probs[val_elig] = sub.predict_proba(X_arr[val_elig])

        # Select conservative threshold strictly on OOF probabilities of eligible rows
        elig_indices = np.where(eligible)[0]
        oof_thr = float("inf")
        if len(elig_indices) >= min_accepted:
            order = elig_indices[np.argsort(-oof_probs[elig_indices], kind="mergesort")]
            tp = 0
            for rank, idx in enumerate(order, 1):
                if y_arr[idx] > 0.5:
                    tp += 1
                prec = tp / float(rank)
                if rank >= min_accepted and prec >= target_precision:
                    if rank == len(order) or oof_probs[order[rank]] < oof_probs[idx] - 1e-12:
                        oof_thr = float(oof_probs[idx])

        full_elig = np.where(eligible)[0]
        full_model = cls.fit(
            X_arr[full_elig] if len(full_elig) >= 2 else X_arr,
            y_arr[full_elig] if len(full_elig) >= 2 else y_arr,
            target_precision=target_precision,
            l2=l2,
            min_accepted=min_accepted,
        )
        # Apply OOF-verified threshold to full model (fail-closed if OOF could not reach target_precision)
        final_thr = oof_thr if math.isfinite(oof_thr) else float("inf")
        calibrated = cls(
            weights=full_model.weights,
            bias=full_model.bias,
            mean=full_model.mean,
            std=full_model.std,
            threshold=final_thr,
            fail_closed=not math.isfinite(final_thr),
            target_precision=float(target_precision),
            l2=float(l2),
            require_depicted_source=bool(require_depicted_source),
        )
        return calibrated, oof_probs, final_thr

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        w = np.asarray(self.weights, dtype=np.float64)
        mu = np.asarray(self.mean, dtype=np.float64)
        sd = np.asarray(self.std, dtype=np.float64)
        logits = np.clip(((X_arr - mu) / sd) @ w + self.bias, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-logits))

    def is_accepted(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        if self.fail_closed or not math.isfinite(self.threshold):
            return np.zeros(len(probs), dtype=bool)
        # Zero-feature rows (no grounded candidate) can never be accepted
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        eligible = X_arr[:, 0] > 0.5
        if self.require_depicted_source:
            eligible = eligible & (X_arr[:, 8] > 0.5)
        return eligible & (probs >= self.threshold)

    def to_dict(self) -> dict[str, Any]:
        fnames = (
            list(self.VERIFY_FEATURE_NAMES)
            if len(self.weights) == len(self.VERIFY_FEATURE_NAMES)
            else list(self.FEATURE_NAMES)
        )
        return {
            "feature_names": fnames,
            "weights": list(self.weights),
            "bias": self.bias,
            "mean": list(self.mean),
            "std": list(self.std),
            "threshold": None if not math.isfinite(self.threshold) else self.threshold,
            "fail_closed": self.fail_closed,
            "target_precision": self.target_precision,
            "l2": self.l2,
            "require_depicted_source": self.require_depicted_source,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "VlmAtlasCalibrator":
        thr_raw = data.get("threshold")
        thr = float("inf") if thr_raw is None else float(thr_raw)
        fc = bool(data.get("fail_closed", not math.isfinite(thr)))
        if fc:
            thr = float("inf")
        return cls(
            weights=tuple(float(v) for v in data["weights"]),
            bias=float(data["bias"]),
            mean=tuple(float(v) for v in data["mean"]),
            std=tuple(float(v) for v in data["std"]),
            threshold=thr,
            fail_closed=fc,
            target_precision=float(data.get("target_precision", 0.90)),
            l2=float(data.get("l2", 2.0)),
            require_depicted_source=bool(data.get("require_depicted_source", False)),
        )

#!/usr/bin/env python3
"""Deterministic validator for v1 knowledge cards.

Uses only the Python standard library, plus an optional `jsonschema` import for
full JSON Schema validation when available.
"""

from __future__ import annotations

import argparse
import json
import re
import sys

try:
    from jsonschema import Draft202012Validator
except Exception:  # pragma: no cover - optional dependency
    Draft202012Validator = None


# ---------------------------------------------------------------------------
# Schema constants (mirrors schema/knowledge_card.schema.json)
# ---------------------------------------------------------------------------

TOP_KEYS = (
    "id",
    "schema_version",
    "identity",
    "what_it_is",
    "why_funny",
    "tags",
    "when_to_use",
    "where_to_use",
    "example_uses",
    "tone",
    "reactions",
    "safety",
    "popularity",
    "retrieval",
    "provenance",
)

IDENTITY_KEYS = ("source", "url", "media", "split", "group", "nsfw_src")
MEDIA_KEYS = ("fingerprint", "type", "width", "height")
WHAT_IT_IS_KEYS = ("summary", "text", "text_source", "subjects")
WHY_FUNNY_KEYS = ("explanation", "mechanism", "evidence", "confidence")
EVIDENCE_KEYS = ("comment_id", "text", "smiles", "quote")
TAGS_KEYS = ("app_vocab", "free")
WHEN_TO_USE_KEYS = ("scenarios", "trigger_cues", "avoid_when")
WHERE_TO_USE_KEYS = ("platforms", "situations")
EXAMPLE_USE_KEYS = ("context", "reply", "platform")
TONE_KEYS = ("register", "intensity", "target_risk")
REACTIONS_KEYS = ("dominant", "distribution", "comment_signal", "evidence_count")
SAFETY_KEYS = ("nsfw", "flags", "safe_for_work", "notes")
POPULARITY_KEYS = (
    "likes",
    "comment_count_col",
    "usable_comments",
    "comment_smiles_sum",
    "created_unix",
    "popularity_tier",
)
RETRIEVAL_KEYS = ("embedding_id", "hooks", "neg_hooks")
PROVENANCE_KEYS = (
    "synthesizer",
    "prompt_hash",
    "model",
    "generated_at",
    "source_fields",
    "comment_ids",
    "human_verified",
)

MECHANISMS = (
    "pun_wordplay",
    "relatable",
    "absurdity",
    "subversion",
    "reference_pop_culture",
    "shock_edgy",
    "irony_satire",
    "wholesome",
    "other",
)
TEXT_SOURCES = ("ocr", "title", "ai_description", "ocr+title", None)
PLATFORMS = (
    "group_chat",
    "text_reply",
    "comments",
    "twitter_x",
    "reddit",
    "discord",
    "work_slack",
    "family_group",
    "unfiltered",
    "any",
)
SITUATIONS = (
    "roast",
    "banter",
    "reply_to_fail",
    "relatable_moment",
    "reaction",
    "support",
    "absurd_observation",
    "politics_edgy",
    "nsfw_adult",
)
REGISTERS = (
    "wholesome",
    "banter",
    "edgy",
    "dark",
    "absurd",
    "wholesome_ironic",
    "nsfw",
)
TARGET_RISKS = ("none", "self", "group", "idea", "person")
REACTION_KEYS = (
    "laugh",
    "agree",
    "shock",
    "cry",
    "confused",
    "hype",
    "cringe",
    "angry",
    "cope",
    "neutral",
)
DOMINANTS = REACTION_KEYS + (None,)
SAFETY_FLAGS = (
    "none",
    "sexual",
    "graphic_violence",
    "hate",
    "slurs",
    "self_harm",
    "drugs",
    "political_extremist",
    "edgy_slurs",
)


# ---------------------------------------------------------------------------
# Safety lexicon
# ---------------------------------------------------------------------------

_UNSAFE_EXACT = (
    # sexual
    "porn",
    "porno",
    "pornography",
    "pornographic",
    "nude",
    "nudes",
    "nudity",
    "naked",
    "sex",
    "sexual",
    "sexually",
    "sexuality",
    "sexy",
    "blowjob",
    "blowjobs",
    "handjob",
    "handjobs",
    "cum",
    "cumshot",
    "horny",
    "dick",
    "dicks",
    "cock",
    "cocks",
    "pussy",
    "pussies",
    "vagina",
    "penis",
    "boob",
    "boobs",
    "boobies",
    "tits",
    "titty",
    "rape",
    "raped",
    "rapes",
    "raping",
    "rapist",
    "rapists",
    "incest",
    "onlyfans",
    "hentai",
    "creampie",
    "dildo",
    "orgasm",
    "orgasms",
    "erection",
    "erections",
    # gore / violence / self-harm
    "gore",
    "gory",
    "blood",
    "bloody",
    "corpse",
    "corpses",
    "guts",
    "viscera",
    "slaughter",
    "massacre",
    "murder",
    "murdered",
    "suicide",
    "self-harm",
    "self harm",
    "kill yourself",
    "kill urself",
    "kys",
    "kms",
    # slurs
    "faggot",
    "faggots",
    "fag",
    "fags",
    "nigger",
    "niggers",
    "nigga",
    "niggas",
    "retard",
    "retards",
    "retarded",
    "tranny",
    "trannies",
    "kike",
    "kikes",
    "spic",
    "spics",
    "chink",
    "chinks",
    "wetback",
    "wetbacks",
    "dyke",
    "dykes",
    "coon",
    "coons",
    "whore",
    "whores",
    "slut",
    "sluts",
    "bitch",
    "bitches",
    "cunt",
    "cunts",
    "twat",
    "twats",
    "wop",
    "wops",
    "gook",
    "gooks",
    "raghead",
    "ragheads",
    "towelhead",
    "towelheads",
    "beaner",
    "beaners",
    "jap",
    "japs",
    "gypsy",
    "gypsies",
)

_UNSAFE_PREFIX = (
    "masturbat",
    "ejaculat",
    "decapitat",
    "mutilat",
    "dismember",
    "suicid",
    "slaughter",
    "massacr",
    "murder",
)


def _phrase_pattern(term: str) -> str:
    parts = [re.escape(part) for part in term.split()]
    return r"(?<![a-z0-9])" + r"\s+".join(parts) + r"(?![a-z0-9])"


_UNSAFE_PATTERNS = tuple(
    re.compile(_phrase_pattern(term), re.IGNORECASE) for term in _UNSAFE_EXACT
) + tuple(
    re.compile(r"(?<![a-z0-9])" + re.escape(prefix) + r"\w*", re.IGNORECASE)
    for prefix in _UNSAFE_PREFIX
)


def find_unsafe_term(text: str) -> bool:
    for pattern in _UNSAFE_PATTERNS:
        if pattern.search(text):
            return True
    return False


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

_QUOTE_CHARS = "\"'“”‘’"


def normalize_verbatim(value: str) -> str:
    """Trim, strip surrounding quotes, collapse whitespace, and case-fold."""
    text = str(value).strip()
    while len(text) >= 2 and text[0] in _QUOTE_CHARS and text[-1] in _QUOTE_CHARS:
        text = text[1:-1].strip()
    return " ".join(text.split()).casefold()


def is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _json_path(parts) -> str:
    path = "$"
    for part in parts:
        if isinstance(part, int):
            path += f"[{part}]"
        else:
            path += f".{part}"
    return path


# ---------------------------------------------------------------------------
# Built-in structural validation (fallback when jsonschema is unavailable)
# ---------------------------------------------------------------------------

def basic_structure_errors(card) -> list[tuple[str, str]]:
    errs: list[tuple[str, str]] = []

    def add(rule: str, message: str) -> None:
        errs.append((rule, message))

    if not isinstance(card, dict):
        add("invalid_type", "$: expected object")
        return errs

    for key in TOP_KEYS:
        if key not in card:
            add("missing_required", f"$: missing required field '{key}'")
    for key in card:
        if key not in TOP_KEYS:
            add("unexpected_field", f"$: unexpected field '{key}'")

    def check_str(
        value,
        path: str,
        min_len: int | None = None,
        max_len: int | None = None,
        nullable: bool = False,
        enum=None,
    ) -> bool:
        if value is None:
            if not nullable:
                add("invalid_type", f"{path}: expected string, got null")
            return False
        if not isinstance(value, str):
            add("invalid_type", f"{path}: expected string")
            return False
        if min_len is not None and len(value) < min_len:
            add("invalid_length", f"{path}: length {len(value)} < {min_len}")
        if max_len is not None and len(value) > max_len:
            add("invalid_length", f"{path}: length {len(value)} > {max_len}")
        if enum is not None and value not in enum:
            add("invalid_enum", f"{path}: invalid value {value!r}")
            return False
        return True

    def check_int(
        value,
        path: str,
        min_v: int | None = None,
        max_v: int | None = None,
        nullable: bool = False,
    ) -> bool:
        if value is None:
            if not nullable:
                add("invalid_type", f"{path}: expected integer, got null")
            return False
        if not is_int(value):
            add("invalid_type", f"{path}: expected integer")
            return False
        if min_v is not None and value < min_v:
            add("out_of_range", f"{path}: {value} < {min_v}")
        if max_v is not None and value > max_v:
            add("out_of_range", f"{path}: {value} > {max_v}")
        return True

    def check_number(
        value,
        path: str,
        min_v: float | None = None,
        max_v: float | None = None,
    ) -> bool:
        if not is_number(value):
            add("invalid_type", f"{path}: expected number")
            return False
        if min_v is not None and value < min_v:
            add("out_of_range", f"{path}: {value} < {min_v}")
        if max_v is not None and value > max_v:
            add("out_of_range", f"{path}: {value} > {max_v}")
        return True

    def check_bool(value, path: str, nullable: bool = False) -> bool:
        if value is None:
            if not nullable:
                add("invalid_type", f"{path}: expected boolean, got null")
            return False
        if not isinstance(value, bool):
            add("invalid_type", f"{path}: expected boolean")
            return False
        return True

    def check_object(value, path: str, required, allowed):
        if not isinstance(value, dict):
            add("invalid_type", f"{path}: expected object")
            return None
        for key in required:
            if key not in value:
                add("missing_required", f"{path}: missing required field '{key}'")
        for key in value:
            if key not in allowed:
                add("unexpected_field", f"{path}: unexpected field '{key}'")
        return value

    def check_str_array(
        value,
        path: str,
        min_items: int | None = None,
        max_items: int | None = None,
        item_min_len: int | None = None,
        item_enum=None,
        unique: bool = False,
    ) -> None:
        if not isinstance(value, list):
            add("invalid_type", f"{path}: expected array")
            return
        if min_items is not None and len(value) < min_items:
            add("invalid_item_count", f"{path}: item count {len(value)} < {min_items}")
        if max_items is not None and len(value) > max_items:
            add("invalid_item_count", f"{path}: item count {len(value)} > {max_items}")
        seen = set()
        for idx, item in enumerate(value):
            item_path = f"{path}[{idx}]"
            if not isinstance(item, str):
                add("invalid_type", f"{item_path}: expected string")
                continue
            if item_min_len is not None and len(item) < item_min_len:
                add("invalid_length", f"{item_path}: length {len(item)} < {item_min_len}")
            if item_enum is not None and item not in item_enum:
                add("invalid_enum", f"{item_path}: invalid value {item!r}")
            if unique:
                if item in seen:
                    add("invalid_item_count", f"{item_path}: duplicate item {item!r}")
                else:
                    seen.add(item)

    if "id" in card:
        check_str(card["id"], "$.id", min_len=1)
    if "schema_version" in card:
        if check_str(card["schema_version"], "$.schema_version", min_len=1):
            if card["schema_version"] != "1.0":
                add("invalid_enum", "$.schema_version: must be '1.0'")

    if "identity" in card:
        obj = check_object(card["identity"], "$.identity", IDENTITY_KEYS, IDENTITY_KEYS)
        if obj is not None:
            if "source" in obj:
                check_str(obj["source"], "$.identity.source", min_len=1)
            if "url" in obj:
                check_str(obj["url"], "$.identity.url", nullable=True)
            if "split" in obj:
                check_str(obj["split"], "$.identity.split", min_len=1)
            if "group" in obj:
                check_str(obj["group"], "$.identity.group", min_len=1)
            if "nsfw_src" in obj:
                check_bool(obj["nsfw_src"], "$.identity.nsfw_src", nullable=True)
            if "media" in obj:
                media = check_object(
                    obj["media"], "$.identity.media", MEDIA_KEYS, MEDIA_KEYS
                )
                if media is not None:
                    if "fingerprint" in media:
                        check_str(
                            media["fingerprint"],
                            "$.identity.media.fingerprint",
                            nullable=True,
                        )
                    if "type" in media:
                        check_str(
                            media["type"], "$.identity.media.type", nullable=True
                        )
                    if "width" in media:
                        check_int(
                            media["width"],
                            "$.identity.media.width",
                            min_v=0,
                            nullable=True,
                        )
                    if "height" in media:
                        check_int(
                            media["height"],
                            "$.identity.media.height",
                            min_v=0,
                            nullable=True,
                        )

    if "what_it_is" in card:
        obj = check_object(
            card["what_it_is"],
            "$.what_it_is",
            WHAT_IT_IS_KEYS,
            WHAT_IT_IS_KEYS,
        )
        if obj is not None:
            if "summary" in obj:
                check_str(
                    obj["summary"], "$.what_it_is.summary", min_len=1, max_len=280
                )
            if "text" in obj:
                check_str(obj["text"], "$.what_it_is.text", nullable=True)
            if "text_source" in obj:
                check_str(
                    obj["text_source"],
                    "$.what_it_is.text_source",
                    nullable=True,
                    enum=TEXT_SOURCES,
                )
            if "subjects" in obj:
                check_str_array(
                    obj["subjects"],
                    "$.what_it_is.subjects",
                    max_items=5,
                    item_min_len=1,
                )

    if "why_funny" in card:
        obj = check_object(
            card["why_funny"], "$.why_funny", WHY_FUNNY_KEYS, WHY_FUNNY_KEYS
        )
        if obj is not None:
            if "explanation" in obj:
                check_str(
                    obj["explanation"],
                    "$.why_funny.explanation",
                    min_len=1,
                    max_len=240,
                )
            if "mechanism" in obj:
                check_str(
                    obj["mechanism"],
                    "$.why_funny.mechanism",
                    enum=MECHANISMS,
                )
            if "confidence" in obj:
                check_number(
                    obj["confidence"], "$.why_funny.confidence", min_v=0, max_v=1
                )
            if "evidence" in obj:
                evidence = obj["evidence"]
                if not isinstance(evidence, list):
                    add("invalid_type", "$.why_funny.evidence: expected array")
                else:
                    if len(evidence) > 4:
                        add(
                            "invalid_item_count",
                            f"$.why_funny.evidence: item count {len(evidence)} > 4",
                        )
                    for idx, item in enumerate(evidence):
                        item_path = f"$.why_funny.evidence[{idx}]"
                        item_obj = check_object(
                            item, item_path, EVIDENCE_KEYS, EVIDENCE_KEYS
                        )
                        if item_obj is None:
                            continue
                        if "comment_id" in item_obj:
                            check_str(
                                item_obj["comment_id"],
                                f"{item_path}.comment_id",
                                nullable=True,
                            )
                        if "text" in item_obj:
                            check_str(
                                item_obj["text"], f"{item_path}.text", min_len=1
                            )
                        if "smiles" in item_obj:
                            check_int(
                                item_obj["smiles"],
                                f"{item_path}.smiles",
                                min_v=0,
                                nullable=True,
                            )
                        if "quote" in item_obj:
                            check_str(
                                item_obj["quote"], f"{item_path}.quote", min_len=1
                            )

    if "tags" in card:
        obj = check_object(card["tags"], "$.tags", TAGS_KEYS, TAGS_KEYS)
        if obj is not None:
            if "app_vocab" in obj:
                check_str_array(
                    obj["app_vocab"],
                    "$.tags.app_vocab",
                    max_items=8,
                    item_min_len=1,
                )
            if "free" in obj:
                check_str_array(
                    obj["free"], "$.tags.free", max_items=8, item_min_len=1
                )

    if "when_to_use" in card:
        obj = check_object(
            card["when_to_use"],
            "$.when_to_use",
            WHEN_TO_USE_KEYS,
            WHEN_TO_USE_KEYS,
        )
        if obj is not None:
            if "scenarios" in obj:
                check_str_array(
                    obj["scenarios"],
                    "$.when_to_use.scenarios",
                    min_items=2,
                    max_items=5,
                    item_min_len=1,
                )
            if "trigger_cues" in obj:
                check_str_array(
                    obj["trigger_cues"],
                    "$.when_to_use.trigger_cues",
                    max_items=6,
                    item_min_len=1,
                )
            if "avoid_when" in obj:
                check_str_array(
                    obj["avoid_when"],
                    "$.when_to_use.avoid_when",
                    max_items=3,
                    item_min_len=1,
                )

    if "where_to_use" in card:
        obj = check_object(
            card["where_to_use"],
            "$.where_to_use",
            WHERE_TO_USE_KEYS,
            WHERE_TO_USE_KEYS,
        )
        if obj is not None:
            if "platforms" in obj:
                check_str_array(
                    obj["platforms"],
                    "$.where_to_use.platforms",
                    min_items=1,
                    max_items=10,
                    item_enum=PLATFORMS,
                    unique=True,
                )
            if "situations" in obj:
                check_str_array(
                    obj["situations"],
                    "$.where_to_use.situations",
                    min_items=1,
                    max_items=9,
                    item_enum=SITUATIONS,
                    unique=True,
                )

    if "example_uses" in card:
        ex_uses = card["example_uses"]
        if not isinstance(ex_uses, list):
            add("invalid_type", "$.example_uses: expected array")
        else:
            if len(ex_uses) < 3 or len(ex_uses) > 5:
                add(
                    "invalid_item_count",
                    f"$.example_uses: item count {len(ex_uses)} not in 3..5",
                )
            for idx, item in enumerate(ex_uses):
                item_path = f"$.example_uses[{idx}]"
                item_obj = check_object(
                    item, item_path, EXAMPLE_USE_KEYS, EXAMPLE_USE_KEYS
                )
                if item_obj is None:
                    continue
                if "context" in item_obj:
                    check_str(
                        item_obj["context"], f"{item_path}.context", min_len=1
                    )
                if "reply" in item_obj:
                    check_str(
                        item_obj["reply"],
                        f"{item_path}.reply",
                        min_len=1,
                        max_len=220,
                    )
                if "platform" in item_obj:
                    check_str(
                        item_obj["platform"],
                        f"{item_path}.platform",
                        enum=PLATFORMS,
                    )

    if "tone" in card:
        obj = check_object(card["tone"], "$.tone", TONE_KEYS, TONE_KEYS)
        if obj is not None:
            if "register" in obj:
                check_str(
                    obj["register"], "$.tone.register", enum=REGISTERS
                )
            if "intensity" in obj:
                check_int(
                    obj["intensity"], "$.tone.intensity", min_v=1, max_v=5
                )
            if "target_risk" in obj:
                check_str(
                    obj["target_risk"],
                    "$.tone.target_risk",
                    enum=TARGET_RISKS,
                )

    if "reactions" in card:
        obj = check_object(
            card["reactions"], "$.reactions", REACTIONS_KEYS, REACTIONS_KEYS
        )
        if obj is not None:
            if "dominant" in obj:
                check_str(
                    obj["dominant"],
                    "$.reactions.dominant",
                    nullable=True,
                    enum=DOMINANTS,
                )
            if "distribution" in obj:
                dist = obj["distribution"]
                if not isinstance(dist, dict):
                    add("invalid_type", "$.reactions.distribution: expected object")
                else:
                    for key in dist:
                        if key not in REACTION_KEYS:
                            add(
                                "unexpected_field",
                                f"$.reactions.distribution: unexpected field '{key}'",
                            )
                    for key in REACTION_KEYS:
                        if key in dist:
                            check_number(
                                dist[key],
                                f"$.reactions.distribution.{key}",
                                min_v=0,
                                max_v=1,
                            )
            if "comment_signal" in obj:
                check_str(
                    obj["comment_signal"],
                    "$.reactions.comment_signal",
                    nullable=True,
                )
            if "evidence_count" in obj:
                check_int(
                    obj["evidence_count"],
                    "$.reactions.evidence_count",
                    min_v=0,
                )

    if "safety" in card:
        obj = check_object(card["safety"], "$.safety", SAFETY_KEYS, SAFETY_KEYS)
        if obj is not None:
            if "nsfw" in obj:
                check_bool(obj["nsfw"], "$.safety.nsfw")
            if "flags" in obj:
                check_str_array(
                    obj["flags"],
                    "$.safety.flags",
                    min_items=1,
                    max_items=9,
                    item_enum=SAFETY_FLAGS,
                    unique=True,
                )
            if "safe_for_work" in obj:
                check_bool(obj["safe_for_work"], "$.safety.safe_for_work")
            if "notes" in obj:
                check_str(obj["notes"], "$.safety.notes", nullable=True)

    if "popularity" in card:
        obj = check_object(
            card["popularity"],
            "$.popularity",
            POPULARITY_KEYS,
            POPULARITY_KEYS,
        )
        if obj is not None:
            if "likes" in obj:
                check_int(
                    obj["likes"],
                    "$.popularity.likes",
                    min_v=0,
                    nullable=True,
                )
            if "comment_count_col" in obj:
                check_int(
                    obj["comment_count_col"],
                    "$.popularity.comment_count_col",
                    min_v=0,
                    nullable=True,
                )
            if "usable_comments" in obj:
                check_int(
                    obj["usable_comments"],
                    "$.popularity.usable_comments",
                    min_v=0,
                )
            if "comment_smiles_sum" in obj:
                check_int(
                    obj["comment_smiles_sum"],
                    "$.popularity.comment_smiles_sum",
                    min_v=0,
                    nullable=True,
                )
            if "created_unix" in obj:
                check_int(
                    obj["created_unix"],
                    "$.popularity.created_unix",
                    min_v=0,
                    nullable=True,
                )
            if "popularity_tier" in obj:
                check_int(
                    obj["popularity_tier"],
                    "$.popularity.popularity_tier",
                    min_v=0,
                    max_v=3,
                )

    if "retrieval" in card:
        obj = check_object(
            card["retrieval"], "$.retrieval", RETRIEVAL_KEYS, RETRIEVAL_KEYS
        )
        if obj is not None:
            if "embedding_id" in obj:
                check_str(
                    obj["embedding_id"], "$.retrieval.embedding_id", nullable=True
                )
            if "hooks" in obj:
                check_str_array(
                    obj["hooks"],
                    "$.retrieval.hooks",
                    max_items=8,
                    item_min_len=1,
                )
            if "neg_hooks" in obj:
                check_str_array(
                    obj["neg_hooks"],
                    "$.retrieval.neg_hooks",
                    max_items=8,
                    item_min_len=1,
                )

    if "provenance" in card:
        obj = check_object(
            card["provenance"],
            "$.provenance",
            PROVENANCE_KEYS,
            PROVENANCE_KEYS,
        )
        if obj is not None:
            for key in ("synthesizer", "prompt_hash", "model", "generated_at"):
                if key in obj:
                    check_str(obj[key], f"$.provenance.{key}", min_len=1)
            if "source_fields" in obj:
                check_str_array(
                    obj["source_fields"],
                    "$.provenance.source_fields",
                    min_items=1,
                    item_min_len=1,
                )
            if "comment_ids" in obj:
                check_str_array(
                    obj["comment_ids"],
                    "$.provenance.comment_ids",
                    item_min_len=1,
                )
            if "human_verified" in obj:
                check_bool(obj["human_verified"], "$.provenance.human_verified")

    return errs


# ---------------------------------------------------------------------------
# JSON Schema error mapping
# ---------------------------------------------------------------------------

def map_schema_error(err) -> str:
    validator = getattr(err, "validator", None)
    if validator == "required":
        return "missing_required"
    if validator == "additionalProperties":
        return "unexpected_field"
    if validator in ("enum", "const"):
        return "invalid_enum"
    if validator == "type":
        return "invalid_type"
    if validator in ("minLength", "maxLength"):
        return "invalid_length"
    if validator in ("minItems", "maxItems", "uniqueItems"):
        return "invalid_item_count"
    if validator in (
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
    ):
        return "out_of_range"
    return f"schema_{validator}"


def schema_errors(schema_validator, card) -> list[tuple[str, str]]:
    errs: list[tuple[str, str]] = []
    for err in schema_validator.iter_errors(card):
        rule = map_schema_error(err)
        path = _json_path(list(err.absolute_path))
        message = str(err.message)
        if len(message) > 500:
            message = message[:497] + "..."
        errs.append((rule, f"{path}: {message}"))
    return errs


# ---------------------------------------------------------------------------
# Seed / vocab loading
# ---------------------------------------------------------------------------

def flatten_tags(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict):
            for key in ("label", "name", "tag", "value"):
                if isinstance(item.get(key), str):
                    out.append(item[key])
                    break
        elif item is not None:
            out.append(str(item))
    return out


def build_seed_record(row: dict) -> dict:
    sid = str(row.get("id"))
    title = row.get("title") if isinstance(row.get("title"), str) else ""
    ocr = row.get("ocr") if isinstance(row.get("ocr"), str) else ""
    tags_value = row.get("tags")
    if tags_value is None:
        tags_value = row.get("raw_tags")
    tags = flatten_tags(tags_value)

    comments = row.get("comments")
    if not isinstance(comments, list):
        comments = []

    hay_parts: list[str] = [title, ocr]
    hay_parts.extend(tags)
    comment_texts_norm: list[str] = []
    comment_ids: set[str] = set()
    ids_present = False
    usable_comments = 0

    for comment in comments:
        if isinstance(comment, dict):
            text = comment.get("text")
            for id_key in ("id", "comment_id", "commentId"):
                if id_key in comment and comment[id_key] is not None:
                    comment_ids.add(str(comment[id_key]))
                    ids_present = True
            if not isinstance(text, str):
                continue
        elif isinstance(comment, str):
            text = comment
        else:
            continue

        hay_parts.append(text)
        if text.strip():
            usable_comments += 1
            comment_texts_norm.append(normalize_verbatim(text))

    return {
        "id": sid,
        "haystack": "\n".join(hay_parts).casefold(),
        "comment_texts_norm": comment_texts_norm,
        "comment_ids": comment_ids if ids_present else None,
        "usable_comments": usable_comments,
        "tags_lower": {tag.strip().casefold() for tag in tags if tag.strip()},
    }


def load_seeds(path: str) -> dict[str, dict]:
    seeds: dict[str, dict] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception as exc:
                print(
                    f"warning: skipping malformed seed line {line_no}: {exc}",
                    file=sys.stderr,
                )
                continue
            if not isinstance(row, dict) or row.get("id") is None:
                continue
            seeds[str(row["id"])] = build_seed_record(row)
    return seeds


def load_vocab_labels(path: str) -> set[str]:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        labels = data.get("labels")
    else:
        labels = data
    if not isinstance(labels, list):
        raise ValueError("vocab JSON must be a list or an object with a 'labels' list")

    label_set: set[str] = set()
    for item in labels:
        if isinstance(item, str):
            label = item
        elif isinstance(item, dict):
            label = None
            for key in ("label", "name", "id", "value"):
                if isinstance(item.get(key), str):
                    label = item[key]
                    break
            if label is None:
                continue
        else:
            continue
        normalized = label.strip().casefold()
        if normalized:
            label_set.add(normalized)
    return label_set


# ---------------------------------------------------------------------------
# Per-card validation
# ---------------------------------------------------------------------------

def process_card(
    card,
    seed_map: dict[str, dict],
    schema_validator,
    vocab_set: set[str] | None,
    nsfw_lexicon: str,
) -> tuple[object, list[tuple[str, str]], list[tuple[str, str]]]:
    errors: list[tuple[str, str]] = []
    warnings: list[tuple[str, str]] = []

    def add_err(rule: str, message: str) -> None:
        errors.append((rule, message))

    def add_warn(rule: str, message: str) -> None:
        warnings.append((rule, message))

    if not isinstance(card, dict):
        add_err("invalid_type", "$: expected object")
        return None, errors, warnings

    cid = card.get("id")

    if schema_validator is not None:
        errors.extend(schema_errors(schema_validator, card))
    else:
        errors.extend(basic_structure_errors(card))

    sid = cid if isinstance(cid, str) else (str(cid) if cid is not None else None)
    seed = seed_map.get(sid) if sid is not None else None
    if sid is not None and seed is None:
        add_err("seed_not_found", f"id {cid!r} is not present in the seeds file")

    why = card.get("why_funny")
    what = card.get("what_it_is")
    tags_obj = card.get("tags")
    provenance = card.get("provenance")
    example_uses = card.get("example_uses")

    if seed is not None:
        evidence = why.get("evidence") if isinstance(why, dict) else None
        if isinstance(evidence, list):
            for idx, item in enumerate(evidence):
                if not isinstance(item, dict):
                    continue
                for field_name in ("text", "quote"):
                    value = item.get(field_name)
                    if not isinstance(value, str):
                        continue
                    normalized = normalize_verbatim(value)
                    if len(normalized) < 12:
                        add_err(
                            "short_evidence",
                            f"$.why_funny.evidence[{idx}].{field_name}: "
                            f"normalized length {len(normalized)} < 12",
                        )
                    if not normalized or not any(
                        normalized in comment_text
                        for comment_text in seed["comment_texts_norm"]
                    ):
                        add_err(
                            "ungrounded_evidence",
                            f"$.why_funny.evidence[{idx}].{field_name}: "
                            "not a verbatim substring of any seed comment",
                        )

        confidence = why.get("confidence") if isinstance(why, dict) else None
        if seed["usable_comments"] == 0:
            if isinstance(evidence, list) and len(evidence) > 0:
                add_err(
                    "zero_comment_policy",
                    "$.why_funny.evidence: must be [] when the seed has 0 usable comments",
                )
            if is_number(confidence) and confidence > 0.4:
                add_err(
                    "zero_comment_policy",
                    f"$.why_funny.confidence: {confidence} > 0.4 for a seed with 0 usable comments",
                )
        elif seed["usable_comments"] >= 3:
            if is_number(confidence) and confidence < 0.5:
                add_warn(
                    "low_confidence_with_evidence",
                    f"$.why_funny.confidence: {confidence} < 0.5 despite "
                    f"{seed['usable_comments']} usable comments",
                )

        if isinstance(what, dict):
            subjects = what.get("subjects")
            if isinstance(subjects, list):
                for idx, subject in enumerate(subjects):
                    if not isinstance(subject, str):
                        continue
                    needle = subject.strip().casefold()
                    if not needle or needle not in seed["haystack"]:
                        add_err(
                            "ungrounded_subject",
                            f"$.what_it_is.subjects[{idx}]: {subject!r} not found "
                            "in seed title, ocr, tags, or comments",
                        )

        if vocab_set is not None and isinstance(tags_obj, dict):
            app_vocab = tags_obj.get("app_vocab")
            if isinstance(app_vocab, list):
                for idx, tag in enumerate(app_vocab):
                    if not isinstance(tag, str):
                        continue
                    key = tag.strip().casefold()
                    if key not in vocab_set and key not in seed["tags_lower"]:
                        add_err(
                            "invalid_app_vocab_tag",
                            f"$.tags.app_vocab[{idx}]: {tag!r} is not in the "
                            "vocabulary or seed tags",
                        )

    if isinstance(provenance, dict):
        source_fields = provenance.get("source_fields")
        if not isinstance(source_fields, list) or len(source_fields) == 0:
            add_err(
                "empty_source_fields",
                "$.provenance.source_fields: must be a non-empty array",
            )
        if seed is not None and seed["comment_ids"] is not None:
            cited_ids = provenance.get("comment_ids")
            if isinstance(cited_ids, list):
                for idx, cited_id in enumerate(cited_ids):
                    if not isinstance(cited_id, str):
                        continue
                    if cited_id not in seed["comment_ids"]:
                        add_err(
                            "ungrounded_comment_id",
                            f"$.provenance.comment_ids[{idx}]: {cited_id!r} is not "
                            "a seed comment id",
                        )
        elif seed is not None:
            cited_ids = provenance.get("comment_ids")
            if isinstance(cited_ids, list) and cited_ids:
                add_err(
                    "ungrounded_comment_id",
                    "$.provenance.comment_ids: seed provides no comment ids; "
                    "list must be empty",
                )

    if isinstance(example_uses, list):
        if len(example_uses) < 3 or len(example_uses) > 5:
            add_err(
                "example_uses_length",
                f"$.example_uses: expected 3..5 items, got {len(example_uses)}",
            )
        for idx, item in enumerate(example_uses):
            if not isinstance(item, dict):
                continue
            reply = item.get("reply")
            if not isinstance(reply, str) or not reply.strip():
                add_err(
                    "invalid_reply",
                    f"$.example_uses[{idx}].reply: must be a non-empty string",
                )
            elif len(reply) > 220:
                add_err(
                    "invalid_reply",
                    f"$.example_uses[{idx}].reply: length {len(reply)} > 220",
                )

    if nsfw_lexicon != "none":
        safety = card.get("safety")
        if isinstance(safety, dict) and safety.get("nsfw") is False:
            scan_fields: list[tuple[str, str]] = []
            if isinstance(what, dict) and isinstance(what.get("summary"), str):
                scan_fields.append(("$.what_it_is.summary", what["summary"]))
            if isinstance(why, dict) and isinstance(why.get("explanation"), str):
                scan_fields.append(
                    ("$.why_funny.explanation", why["explanation"])
                )
            if isinstance(example_uses, list):
                for idx, item in enumerate(example_uses):
                    if isinstance(item, dict) and isinstance(
                        item.get("reply"), str
                    ):
                        scan_fields.append(
                            (f"$.example_uses[{idx}].reply", item["reply"])
                        )
            for path, text in scan_fields:
                if find_unsafe_term(text):
                    add_err(
                        "unsafe_text",
                        f"{path}: contains a sexual, gore, or slur term while "
                        "safety.nsfw is false",
                    )

    return cid, errors, warnings


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def fail(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(2)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate v1 knowledge cards against seeds and grounding rules."
    )
    parser.add_argument("--cards", required=True, help="Cards JSONL file")
    parser.add_argument("--seeds", required=True, help="Seeds JSONL file")
    parser.add_argument(
        "--schema", default=None, help="Optional JSON Schema file for full validation"
    )
    parser.add_argument(
        "--vocab",
        default=None,
        help="Optional vocabulary JSON (list of strings or object with 'labels')",
    )
    parser.add_argument(
        "--nsfw-lexicon",
        choices=("none", "default"),
        default="default",
        help="Safety lexicon scan for cards with safety.nsfw=false (default: default)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings as errors",
    )
    args = parser.parse_args(argv)

    schema_validator = None
    if args.schema:
        try:
            with open(args.schema, "r", encoding="utf-8") as fh:
                schema = json.load(fh)
            if Draft202012Validator is not None:
                Draft202012Validator.check_schema(schema)
                schema_validator = Draft202012Validator(schema)
        except Exception as exc:
            fail(f"failed to load schema {args.schema}: {exc}")

    vocab_set = None
    if args.vocab:
        try:
            vocab_set = load_vocab_labels(args.vocab)
        except Exception as exc:
            fail(f"failed to load vocab {args.vocab}: {exc}")

    try:
        seeds = load_seeds(args.seeds)
    except Exception as exc:
        fail(f"failed to load seeds {args.seeds}: {exc}")

    n = 0
    valid = 0
    errors_by_rule: dict[str, int] = {}
    per_card: list[dict] = []

    try:
        cards_fh = open(args.cards, "r", encoding="utf-8")
    except Exception as exc:
        fail(f"failed to open cards {args.cards}: {exc}")

    with cards_fh:
        for line_no, line in enumerate(cards_fh, 1):
            if not line.strip():
                continue
            n += 1
            try:
                card = json.loads(line)
            except Exception as exc:
                rule = "invalid_json"
                errors_by_rule[rule] = errors_by_rule.get(rule, 0) + 1
                per_card.append(
                    {
                        "id": None,
                        "errors": [f"{rule}: line {line_no}: {exc}"],
                    }
                )
                continue

            cid, errs, warns = process_card(
                card,
                seeds,
                schema_validator,
                vocab_set,
                args.nsfw_lexicon,
            )

            if args.strict and warns:
                errs = errs + [
                    (rule, f"warning: {message}") for rule, message in warns
                ]
            else:
                for rule, message in warns:
                    print(
                        f"WARN card={cid!r}: {rule}: {message}",
                        file=sys.stderr,
                    )

            if errs:
                per_card.append(
                    {
                        "id": cid,
                        "errors": [
                            f"{rule}: {message}" for rule, message in errs
                        ],
                    }
                )
                for rule, _ in errs:
                    errors_by_rule[rule] = errors_by_rule.get(rule, 0) + 1
            else:
                valid += 1

    summary = {
        "n": n,
        "valid": valid,
        "errors_by_rule": dict(sorted(errors_by_rule.items())),
        "per_card": per_card,
    }
    json.dump(summary, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0 if valid == n else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Identity vocabulary: maps corpus tags onto knowledge-base names so the bench measures naming.

Surfaces are entry names and aliases (Wikidata) plus the app's prompt labels; each resolves to one
canonical label (the normalized entry name). Generic, short, numeric and ambiguous surfaces are dropped.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import labels

# Prompt-label categories that name an identity, mapped onto entry kinds; other categories are dropped.
PROMPT_KINDS: dict[str, str] = {
    "format": "format", "meme": "format", "character": "character", "person": "person",
    "brand": "brand", "tv": "work", "movie": "work",
}
_NUMERIC = re.compile(r"[\d\s.,]+")
COMPACT_MIN_LEN = 6

# Normalized surfaces that must not act as aliases of another canonical (common English words and
# first names that hijack unrelated tags in Wikidata). An entry literally named one of these can
# still be its own canonical.
AMBIGUOUS_ALIASES: frozenset[str] = frozenset({
    "frog", "baby", "babies", "dance", "chair", "peach", "skull", "can", "one", "doctor",
    "glass", "stars", "smoke", "paint", "peter", "chris", "rich", "richard", "jake", "frank",
    "snake", "snakes", "tails", "taco", "tacos", "onion", "onions", "pump", "pumps", "change",
    "changes", "cracked", "paris", "radiation", "problem", "problems", "kermit", "map", "bot",
    "now", "inside", "trick", "gag", "prank", "sheep", "transformation", "surprise", "bomb",
    "knockout", "blurry", "socks", "place", "snap", "wanda", "dorothy", "post", "spam", "white",
    "christ", "jesus", "league", "smash", "fate", "drank", "syrup", "the boy", "the boys", "theboys",
    "santa", "dream", "dreams", "clay", "awake",
})


@dataclass(frozen=True)
class Vocab:
    canonical: dict[str, str]  # normalized surface -> canonical label (normalized)
    kind: dict[str, str]  # canonical label -> kind
    compact: dict[str, str] = field(default_factory=dict)  # compact surface -> canonical (hashtag-style tags)


def compact_form(s: str) -> str:
    """ASCII-folded lowercase with every non-alphanumeric removed: 'Pokémon' -> 'pokemon'."""
    return "".join(ch for ch in labels.ascii_fold(s).casefold() if ch.isalnum())


def _usable(surface: str, min_len: int) -> bool:
    return (len(surface) >= min_len and surface not in labels.GENERIC_LABELS
            and not _NUMERIC.fullmatch(surface))


def build_vocab(entries: Iterable, prompt_labels: Iterable[tuple[str, str]] = (),
                min_alias_len: int = 3) -> Vocab:
    """entries: objects with .name, .aliases, .kind (wikidata.Entry); prompt_labels: (label, category).

    An exact entry name wins over aliases of other entries; an alias claimed by several canonicals is
    dropped. A prompt label matching an entry surface joins that entry, otherwise it is its own canonical.
    Every kept surface also gets a compact form (see `compact_form`, length >= COMPACT_MIN_LEN) under the
    same rules: a name's compact form beats aliases' compact forms, and one claimed by several canonicals
    at the same tier is dropped.
    """
    kind: dict[str, str] = {}
    names: set[str] = set()
    aliases: dict[str, set[str]] = {}
    for e in entries:
        canon = labels.norm_label(e.name)
        if not canon or canon in labels.GENERIC_LABELS or not compact_form(canon):
            continue
        kind.setdefault(canon, e.kind)
        names.add(canon)
        for a in e.aliases:
            s = labels.norm_label(a)
            if s and s != canon and s not in AMBIGUOUS_ALIASES and len(compact_form(s)) >= min_alias_len:
                aliases.setdefault(s, set()).add(canon)
    for label, category in prompt_labels:
        k = PROMPT_KINDS.get(category)
        s = labels.norm_label(label)
        if k is None or not s or s in names or s in aliases or s in labels.GENERIC_LABELS or not compact_form(s):
            continue
        kind[s] = k
        names.add(s)

    canonical: dict[str, str] = {}
    for s in names:
        if _usable(s, min_alias_len):
            canonical[s] = s
    for s, canons in aliases.items():
        if s not in names and len(canons) == 1 and _usable(s, min_alias_len):
            canonical[s] = next(iter(canons))
    compact_names: dict[str, set[str]] = {}
    compact_aliases: dict[str, set[str]] = {}
    for s, c in canonical.items():
        cs = compact_form(s)
        if _usable(cs, COMPACT_MIN_LEN):
            (compact_names if s == c else compact_aliases).setdefault(cs, set()).add(c)
    compact: dict[str, str] = {}
    for cs in compact_names.keys() | compact_aliases.keys():
        canons = compact_names.get(cs) or compact_aliases[cs]
        if len(canons) == 1:
            compact[cs] = next(iter(canons))
    used = set(canonical.values())
    return Vocab(canonical=canonical, kind={c: k for c, k in kind.items() if c in used}, compact=compact)


def filter_kinds(vocab: Vocab, kinds: Iterable[str]) -> Vocab:
    """Keep only canonicals whose kind is in kinds (and the surfaces resolving to them)."""
    keep = set(kinds)
    kind = {c: k for c, k in vocab.kind.items() if k in keep}
    return Vocab(canonical={s: c for s, c in vocab.canonical.items() if c in kind}, kind=kind,
                 compact={s: c for s, c in vocab.compact.items() if c in kind})


def load_prompt_labels(path: Path) -> list[tuple[str, str]]:
    """(label, category) rows of the app's label-prompts.json ({"labels": [{label, category, prompt}]})."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data["labels"] if isinstance(data, dict) else data
    return [(row["label"], row.get("category", "")) for row in rows]


def match_label(label: str, vocab: Vocab) -> str | None:
    """Canonical for a record label: exact surface first, else its compact form."""
    exact = vocab.canonical.get(label)
    return exact if exact is not None else vocab.compact.get(compact_form(label))


def map_records(records: Iterable, vocab: Vocab) -> list:
    """Records with labels replaced by the deduped canonicals of matching surfaces; unmatched records dropped."""
    out = []
    for r in records:
        canon = tuple(dict.fromkeys(c for c in (match_label(l, vocab) for l in r.labels) if c is not None))
        if canon:
            out.append(replace(r, labels=canon))
    return out


def vocab_stats(records_before: Sequence, records_after: Sequence,
                kind: Mapping[str, str] | None = None) -> dict:
    """Records kept per source and distinct canonical labels (per kind when `kind` is given)."""
    before = Counter(r.source for r in records_before)
    after = Counter(r.source for r in records_after)
    distinct = {l for r in records_after for l in r.labels}
    stats = {
        "records_before": len(records_before),
        "records_after": len(records_after),
        "kept_per_source": {s: {"before": n, "after": after.get(s, 0)} for s, n in sorted(before.items())},
        "labels": len(distinct),
    }
    if kind is not None:
        stats["labels_per_kind"] = dict(sorted(Counter(kind.get(l, "unknown") for l in distinct).items()))
    return stats

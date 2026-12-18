"""Label normalization and generic-tag filtering shared by corpus and bench."""
from __future__ import annotations

import re
import string
import unicodedata
from collections.abc import Iterable

_WS = re.compile(r"\s+")
# ASCII punctuation plus common Unicode quote/dash/ellipsis characters.
_EDGE_PUNCT = string.punctuation + "\u2018\u2019\u201c\u201d\u2026\u2013\u2014\u00a1\u00bf"


def norm_label(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").casefold().strip()
    s = s.lstrip("#").replace("_", " ")
    s = _WS.sub(" ", s)
    return s.strip(_EDGE_PUNCT + " ")


GENERIC_LABELS: frozenset[str] = frozenset({
    "meme", "memes", "funny", "lol", "lmao", "lmfao", "relatable", "humor", "humour",
    "dank", "dank memes", "dankmemes", "shitpost", "joke", "jokes", "comedy", "ifunny",
    "fyp", "viral", "trending", "haha", "image", "picture", "photo", "text", "screenshot",
    "reaction", "repost", "cringe", "based", "true", "real", "facts", "mood", "me", "irl",
    "oc", "memes daily", "memesdaily", "funny memes",
})


def label_counts(records: Iterable) -> dict[str, tuple[int, int]]:
    """label -> (train count, eval count); each record counts once per label."""
    counts: dict[str, list[int]] = {}
    for r in records:
        col = 1 if r.split == "eval" else 0
        for lab in set(r.labels):
            counts.setdefault(lab, [0, 0])[col] += 1
    return {k: (v[0], v[1]) for k, v in counts.items()}

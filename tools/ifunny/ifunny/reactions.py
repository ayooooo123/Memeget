"""Reaction labels for comments and for meme text.

The app already ships 14 reply intents (`SocialReplyIntent` in the Android
reader: agree, cope, cringe, W, L, shocked, smug, laughing, crying, angry,
confused, I'm done, hype, sus). This module scores those same 14 labels from
comment text with a fixed, inspectable lexicon, so the corpus carries the labels
the phone's search already understands instead of an invented taxonomy.

Two rules keep it honest:

* A label is reported only when at least one cue matched. An unmatched comment
  gets `labels: []` and `confidence: 0`, never a guessed default.
* Every hit records the cue that matched, so a reviewer can audit a label
  without re-running a model and without trusting a black box.
"""

from __future__ import annotations

import re

# Cue lists are lower-case, matched on word boundaries. They are deliberately
# small and readable; grow them only with a measured reason.
REACTION_CUES: dict[str, tuple[str, ...]] = {
    "agree": ("this", "exactly", "fr fr", "real", "true", "facts", "based", "this guy gets it", "well said"),
    "cope": ("cope", "copium", "copium tank", "seethe", "malds", "malding", "coper", "huff"),
    "cringe": ("cringe", "cringy", "cringey", "secondhand embarrassment", "yikes", "oof"),
    "win": ("w", "w post", "w meme", "dub", "goated", "winner", "win"),
    "loss": ("l", "l post", "l meme", "loss", "skill issue", "took an l", "ratio"),
    "shocked": ("wait what", "what", "huh", "no way", "wtf", "how", "bruh what"),
    "smug": ("obviously", "as expected", "knew it", "called it", "told you"),
    "laughing": ("lmao", "lmfao", "lol", "haha", "hahaha", "hehe", "hysterical", "kek", "rofl"),
    "crying": ("crying", "im crying", "i'm crying", "tears", "sobbing", "😭", "dead", "im dead", "i'm dead"),
    "angry": ("angry", "mad", "raging", "furious", "pissed", "seething"),
    "confused": ("confused", "what does", "dont get it", "don't get it", "explain", "huh", "lost"),
    "done": ("im done", "i'm done", "done with", "uninstalling", "never again", "im out", "i'm out"),
    "hype": ("lets go", "let's go", "hype", "hyped", "pog", "poggers", "fire", "banger", "goat"),
    "sus": ("sus", "suspicious", "sketchy", "sussy", "fake", "ai generated", "repost"),
}

_DISPLAY = {
    "win": "W",
    "loss": "L",
    "done": "I'm done",
}

_WORD = {name: re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(c) for c in cues) + r")(?![a-z0-9])") for name, cues in REACTION_CUES.items()}

# Single-letter cues ("w", "l") are only a reaction on their own line or alone
# in the text; otherwise every sentence containing "w" would score a W.
_BARE_LETTER = {
    "win": re.compile(r"^\s*w\s*[.!]*\s*$", re.IGNORECASE),
    "loss": re.compile(r"^\s*l\s*[.!]*\s*$", re.IGNORECASE),
}


def label_names() -> list[str]:
    """The labels in a stable order, with their display spelling."""
    return [_DISPLAY.get(name, name) for name in REACTION_CUES]


def _display(name: str) -> str:
    return _DISPLAY.get(name, name)


def score_text(text: str) -> list[dict]:
    """Score one piece of text. Returns `[{label, cue, weight}]` in label order."""
    if not isinstance(text, str) or not text.strip():
        return []
    body = text.lower()
    hits: list[dict] = []
    for name, pattern in _WORD.items():
        if name in _BARE_LETTER:
            if _BARE_LETTER[name].match(text):
                hits.append({"label": _display(name), "cue": text.strip().lower()[:24], "weight": 1.0})
            continue
        found = pattern.search(body)
        if found:
            hits.append({"label": _display(name), "cue": found.group(0), "weight": 1.0})
    # A comment can carry more than one reaction ("lmao this is so cringe").
    hits.sort(key=lambda h: (h["label"], h["cue"]))
    return hits


def aggregate(comments: list[dict]) -> dict:
    """Per-meme reaction distribution over its comments.

    Returns counts, the share of comments that carried at least one label, and
    the top reaction. Empty input gives zero counts and no top label, which keeps
    "no comments yet" separate from "comments with no reaction".
    """
    counts: dict[str, int] = {name: 0 for name in [_DISPLAY.get(k, k) for k in REACTION_CUES]}
    labelled = 0
    total = 0
    for comment in comments:
        if not isinstance(comment, dict):
            continue
        text = comment.get("text") or ""
        if not str(text).strip():
            continue
        total += 1
        hits = score_text(str(text))
        if hits:
            labelled += 1
        for hit in hits:
            counts[hit["label"]] = counts.get(hit["label"], 0) + 1
    top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return {
        "comments": total,
        "labelled": labelled,
        "labelled_share": round(labelled / total, 4) if total else 0.0,
        "counts": counts,
        "top": top[0][0] if top and top[0][1] > 0 else "",
    }


def meme_text_reactions(record: dict) -> list[dict]:
    """Reaction cues in a meme's own words (title, caption, OCR). Not comments."""
    parts = [record.get("title", ""), record.get("caption", ""), record.get("ocr", "")]
    return score_text(" \n".join(p for p in parts if isinstance(p, str)))

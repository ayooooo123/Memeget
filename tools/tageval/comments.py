"""Deterministic comment sanitizer and pattern-based meme-intelligence extractor.

Reads a ``build.py`` manifest (and its ``vocab.json``) and writes a separate ``comment_intel.jsonl`` file without
mutating poster ``tags``. Every frequency table (boilerplate strings, common prose words/bigrams, and per-label
within-meme burstiness lift) is fit on ``split == "train"`` rows only so test rows never leak into thresholds.

Output schema (one JSON object per row with comments, or every row with ``--all-rows``):
  {
    "id": "ifunny:...",
    "split": "train",
    "group": 123,
    "n_raw_comments": 12,
    "n_clean_comments": 9,
    "dropped": {"url_only": 1, "boilerplate": 1, "short": 1},
    "tags": [
      {"label": "pokemon", "category": "work", "confidence": "high",
       "n_comments": 3, "smiles": 42, "lift": 38.4, "evidence": [0, 2, 5]}
    ],
    "signals": [
      {"kind": "sauce", "value": "The Flying Nun", "smiles": 17, "evidence": [1]},
      {"kind": "ai_claim", "value": "ai_claim", "n_comments": 2, "smiles": 18, "evidence": [3, 7]}
    ],
    "context": [{"index": 0, "smiles": 17, "text": "For context ..."}]   # omitted unless --include-context
  }

By default, raw comment text and free-text pattern snippets stay out of the output (``--include-context`` opts in
for local-only inspection). Even sanitized text is raw user prose and is not anonymized; keep it local.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

IDENTITY_CATEGORIES = frozenset({"character", "work", "format", "person", "brand"})

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_HANDLE_RE = re.compile(r"(?<![A-Za-z0-9_])@[A-Za-z0-9_.-]{2,}")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)")
_WS_RE = re.compile(r"\s+")
_TOK_RE = re.compile(r"[a-z0-9]+")
_NORM_KEY_RE = re.compile(r"[^a-z0-9 ]+")

# High-precision explicit patterns matched on sanitized comment text.
_SAUCE_RE = re.compile(
    r"(?:^|\b)(?:sauce|source|anime|movie|show|game|song|manga|character|artist)\s*[:=-]\s*([^\n.;!?]{2,80})",
    re.I,
)
_CALLED_RE = re.compile(
    r"\b(?:it'?s|this is|that'?s|the\s+(?:show|movie|game|anime|song|character))\s+"
    r"(?:is\s+)?(?:called|named)\s+[\"']?([A-Z0-9][^\n.,!?;\"']{2,55})",
)
_MENTIONED_RE = re.compile(r"\b([A-Za-z0-9][A-Za-z0-9' -]{1,32})\s+mentioned\b", re.I)
_CONTEXT_RE = re.compile(
    r"(?:^|\b)(?:for context|context\s*:|explanation\s*:|the joke is|for those who don'?t know|"
    r"in case you didn'?t know|fun fact\s*:|backstory\s*:)\s*([^\n]{15,240})",
    re.I,
)
_AI_RE = re.compile(
    r"\b(ai slop|ai generated|ai-generated|ai art|made with ai|this is ai|clearly ai|obviously ai)\b",
    re.I,
)
_MENTIONED_STOP = frozenset({
    "someone", "anyone", "nobody", "everybody", "everyone", "he", "she", "they", "you", "i", "it",
    "already", "just", "also", "never", "ever", "not", "been", "was", "were", "no deaths", "nothing",
})
_AMBIGUOUS_1W_PROSE = frozenset({
    "peter", "chris", "jake", "frank", "rich", "richard", "tails", "smoke",
    "snake", "snakes", "frog", "frogs", "hurt", "hurts", "dream", "dreams",
    "nope", "summer", "friday", "wednesday", "twilight", "community", "cancer",
    "lean", "drank", "taco", "tacos", "stars", "skull", "skulls", "onion",
    "onions", "pump", "pumps", "changes", "problems", "radiation", "christ",
    "jesus", "league", "smash", "paris", "santa", "trap", "drive", "chart",
    "reboot", "frozen", "africa", "portal", "ninja", "cows", "fate", "mine",
    "fancy", "awake", "harry", "sketch", "poland",
})


def sanitize_text(text: str) -> str:
    """Strip URLs, emails, @handles and US phone numbers, then collapse whitespace."""
    if not text:
        return ""
    s = _URL_RE.sub(" ", text)
    s = _EMAIL_RE.sub(" ", s)
    s = _HANDLE_RE.sub(" ", s)
    s = _PHONE_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def _norm_key(clean_text: str) -> str:
    return _WS_RE.sub(" ", _NORM_KEY_RE.sub("", clean_text.lower())).strip()


def _comment_smiles(comment: Mapping[str, Any]) -> int:
    try:
        return int(comment.get("smiles") or 0)
    except (TypeError, ValueError):
        return 0


@dataclass(frozen=True)
class CleanComment:
    index: int  # 0-based index into row["comments"]
    smiles: int
    reply: bool
    text: str
    tokens: tuple[str, ...]


@dataclass(frozen=True)
class ExtractorModel:
    """Unsupervised statistics and clean surface index fit on train rows only."""
    boilerplate: frozenset[str]
    surf_by_n: dict[int, dict[str, str]]  # n_words -> {normalized surface: canonical label}
    category: dict[str, str]
    lift: dict[str, float]  # train-fit within-meme burstiness lift per label
    min_words: int = 3
    min_chars: int = 12
    topic_min_lift: float = 30.0
    identity_min_lift: float = 25.0
    max_n: int = 5


def _tokenize_clean(text: str) -> tuple[str, ...]:
    folded = "".join(ch for ch in unicodedata.normalize("NFKD", text) if unicodedata.category(ch) != "Mn")
    return tuple(_TOK_RE.findall(folded.lower()))


def _scan_tokens(tokens: Sequence[str], surf_by_n: Mapping[int, Mapping[str, str]], max_n: int) -> set[str]:
    found: set[str] = set()
    n_toks = len(tokens)
    if not n_toks:
        return found
    used = [False] * n_toks
    for n in range(min(max_n, n_toks), 0, -1):
        smap = surf_by_n.get(n)
        if not smap:
            continue
        for i in range(n_toks - n + 1):
            if any(used[i : i + n]):
                continue
            lab = smap.get(" ".join(tokens[i : i + n]))
            if lab:
                found.add(lab)
                for j in range(i, i + n):
                    used[j] = True
    return found


def fit(
    rows: Sequence[Mapping[str, Any]],
    vocab: Mapping[str, Any],
    *,
    train_split: str = "train",
    boilerplate_min_memes: int = 5,
    top_stop_n: int = 150,
    max_1w_df: float = 0.008,
    max_2w_df: float = 0.005,
    min_words: int = 3,
    min_chars: int = 12,
    topic_min_lift: float = 30.0,
    identity_min_lift: float = 25.0,
    max_n: int = 5,
) -> ExtractorModel:
    """Fit boilerplate, prose-frequency filters, and label burstiness on ``train_split`` rows only."""
    train_rows = [r for r in rows if r.get("split") == train_split and r.get("comments")]

    # Pass 1: sanitize train comments; collect boilerplate meme counts and prose n-gram DF.
    norm_memes: dict[str, set[str]] = {}
    word_df: Counter[str] = Counter()
    bigram_df: Counter[str] = Counter()
    total_cmts = 0
    train_clean_tokens: list[list[tuple[str, ...]]] = []

    for row in train_rows:
        rid = str(row.get("id", ""))
        row_toks: list[tuple[str, ...]] = []
        for c in row.get("comments") or ():
            clean = sanitize_text(str(c.get("text", "")))
            if not clean:
                continue
            key = _norm_key(clean)
            if key:
                norm_memes.setdefault(key, set()).add(rid)
            toks = _tokenize_clean(clean)
            if not toks:
                continue
            total_cmts += 1
            for w in set(toks):
                word_df[w] += 1
            for i in range(len(toks) - 1):
                bigram_df[f"{toks[i]} {toks[i + 1]}"] += 1
            row_toks.append(toks)
        if row_toks:
            train_clean_tokens.append(row_toks)

    boilerplate = frozenset(k for k, rids in norm_memes.items() if len(rids) >= boilerplate_min_memes)
    top_stop = frozenset(w for w, _ in word_df.most_common(top_stop_n))
    denom = max(total_cmts, 1)

    # Collect train-observed raw tag forms when manifest rows carry `raw_tags`. Because build.py aggregates
    # `vocab.json` surfaces across all splits before splitting, non-canonical aliases must appear in train
    # `raw_tags` (when present) so test-only source aliases cannot leak into surface matching.
    train_raw_norms: set[str] = set()
    has_train_raw_tags = False
    for row in rows:
        if row.get("split") != train_split:
            continue
        rtags = row.get("raw_tags")
        if rtags:
            has_train_raw_tags = True
            for rt in rtags:
                nt = " ".join(_tokenize_clean(str(rt)))
                if nt:
                    train_raw_norms.add(nt)

    # Pass 2: build clean surface index from vocab.json using train-only prose DF and train-only aliases.
    # Use the explicit `surfaces` list when provided (do not silently re-inject `lab` if `surfaces` omitted it);
    # fall back to `{lab}` only when `surfaces` is absent or empty. When manifest rows carry `raw_tags`,
    # further restrict every surface to train-observed raw forms (keeping `lab` only for identity categories
    # from the static Wikidata/prompt KB, whose canonical name is not derived from held-out corpus counts).
    surf_by_n: dict[int, dict[str, str]] = {}
    category: dict[str, str] = {}
    for entry in vocab.get("labels") or ():
        lab = str(entry["label"])
        cat = str(entry.get("category", "topic"))
        category[lab] = cat
        raw_surfaces = entry.get("surfaces")
        surfaces = set(raw_surfaces) if raw_surfaces else {lab}
        lab_norm = " ".join(_tokenize_clean(lab))
        allow_kb_label = cat in IDENTITY_CATEGORIES
        for s in sorted(surfaces):
            raw_words = s.split()
            toks = _tokenize_clean(s)
            if not toks or len(toks) > max_n:
                continue
            # Reject surfaces whose non-ASCII symbol disappeared and shrunk token count (e.g. '\uf8ff watch').
            if len(toks) < len(raw_words):
                continue
            norm = " ".join(toks)
            if has_train_raw_tags and norm not in train_raw_norms and not (allow_kb_label and norm == lab_norm):
                continue
            if len(toks) == 1:
                if len(norm) < 4 or norm in _AMBIGUOUS_1W_PROSE:
                    continue
                if total_cmts >= 100 and (norm in top_stop or (word_df[norm] / denom > max_1w_df)):
                    continue
            else:
                if total_cmts >= 100 and all(t in top_stop for t in toks):
                    continue
                if len(toks) == 2 and total_cmts >= 100 and (bigram_df[norm] / denom > max_2w_df):
                    continue
            surf_by_n.setdefault(len(toks), {}).setdefault(norm, lab)

    # Pass 3: fit train-only within-meme burstiness lift per label: P(>=2 cmts | >=1 cmt) / P(>=1 cmt).
    n_train = max(len(train_clean_tokens), 1)
    single_df: Counter[str] = Counter()
    multi_df: Counter[str] = Counter()
    for row_toks in train_clean_tokens:
        cnt: Counter[str] = Counter()
        for toks in row_toks:
            for lab in _scan_tokens(toks, surf_by_n, max_n):
                cnt[lab] += 1
        for lab, k in cnt.items():
            single_df[lab] += 1
            if k >= 2:
                multi_df[lab] += 1
    lift = {lab: (multi_df[lab] / df) / max(df / n_train, 1.0 / n_train) for lab, df in single_df.items()}

    if len(train_rows) >= 50 and identity_min_lift > 0:
        rejected_identities = {
            lab for lab, df in single_df.items()
            if category.get(lab, "topic") in IDENTITY_CATEGORIES and df >= 25 and lift[lab] < identity_min_lift
        }
        if rejected_identities:
            surf_by_n = {
                n: filtered
                for n, smap in surf_by_n.items()
                if (filtered := {s: lab for s, lab in smap.items() if lab not in rejected_identities})
            }

    return ExtractorModel(
        boilerplate=boilerplate,
        surf_by_n=surf_by_n,
        category=category,
        lift=lift,
        min_words=min_words,
        min_chars=min_chars,
        topic_min_lift=topic_min_lift,
        identity_min_lift=identity_min_lift,
        max_n=max_n,
    )


def sanitize_comments(
    raw_comments: Sequence[Mapping[str, Any]],
    model: ExtractorModel,
) -> tuple[list[CleanComment], dict[str, int]]:
    """Sanitize one row's comments and drop URL-only, repeated boilerplate, and ultra-short reactions."""
    kept: list[CleanComment] = []
    dropped = {"url_only": 0, "boilerplate": 0, "short": 0}
    for idx, c in enumerate(raw_comments):
        raw = str(c.get("text", "")).strip()
        if not raw:
            dropped["short"] += 1
            continue
        clean = sanitize_text(raw)
        if not clean:
            dropped["url_only"] += 1
            continue
        key = _norm_key(clean)
        if not key:
            dropped["short"] += 1
            continue
        toks = _tokenize_clean(clean)
        # Explicit signals ("ai slop", "sauce: X", "X mentioned") survive boilerplate and short-comment drops.
        is_explicit = bool(_AI_RE.search(clean) or _SAUCE_RE.search(clean) or _MENTIONED_RE.search(clean))
        if not is_explicit and key in model.boilerplate:
            dropped["boilerplate"] += 1
            continue
        if not is_explicit and (len(key) < model.min_chars or len(toks) < model.min_words):
            dropped["short"] += 1
            continue
        kept.append(CleanComment(
            index=idx,
            smiles=_comment_smiles(c),
            reply=bool(c.get("is_reply") or c.get("reply")),
            text=clean,
            tokens=toks,
        ))
    return kept, dropped


def _extract_patterns(
    comments: Sequence[CleanComment],
    *,
    include_free_text: bool = False,
) -> list[dict[str, Any]]:
    """Run high-precision syntactic patterns over sanitized comments.

    Closed-class commenter claims (``ai_claim`` — commenters alleging AI origin, not verified) emit a normalized
    token always with all matching comment indices. Free-text captures (``sauce``, ``called``, ``mentioned``,
    ``context``) are emitted only when ``include_free_text=True`` so the default artifact leaks zero raw prose.
    """
    signals: list[dict[str, Any]] = []
    ai_evidence: list[int] = []
    ai_smiles = 0
    seen_vals: set[tuple[str, str]] = set()
    for c in comments:
        if _AI_RE.search(c.text):
            ai_evidence.append(c.index)
            ai_smiles += max(c.smiles, 0)
        if not include_free_text:
            continue
        for kind, rx in (("sauce", _SAUCE_RE), ("called", _CALLED_RE), ("mentioned", _MENTIONED_RE),
                         ("context", _CONTEXT_RE)):
            m = rx.search(c.text)
            if not m:
                continue
            val = m.group(1).strip(" \"'.,:;!?-")
            if not val:
                continue
            if kind == "mentioned" and val.lower() in _MENTIONED_STOP:
                continue
            k = (kind, val.lower())
            if k in seen_vals:
                continue
            seen_vals.add(k)
            signals.append({"kind": kind, "value": val, "smiles": c.smiles, "evidence": [c.index]})
    if ai_evidence:
        signals.insert(0, {
            "kind": "ai_claim",
            "value": "ai_claim",
            "n_comments": len(ai_evidence),
            "smiles": ai_smiles,
            "evidence": ai_evidence,
        })
    return signals


def extract_row(
    row: Mapping[str, Any],
    model: ExtractorModel,
    *,
    include_context: bool = False,
    max_context: int = 5,
    min_comments: int = 2,
) -> dict[str, Any]:
    """Extract evidence-linked comment intelligence for one manifest row.

    Does not copy or mutate ``row["tags"]``. With ``include_context=False`` (the default), the output holds only
    closed-vocabulary labels, closed-class signal flags, counts, and integer indices into ``row["comments"]`` —
    zero raw comment text.
    """
    raw_comments = list(row.get("comments") or ())
    clean_cmts, dropped = sanitize_comments(raw_comments, model)

    evidence: dict[str, list[int]] = {}
    smiles_sum: Counter[str] = Counter()
    for c in clean_cmts:
        for lab in _scan_tokens(c.tokens, model.surf_by_n, model.max_n):
            evidence.setdefault(lab, []).append(c.index)
            smiles_sum[lab] += max(c.smiles, 0)

    tags: list[dict[str, Any]] = []
    for lab, idxs in evidence.items():
        n_cmts = len(idxs)
        if n_cmts < min_comments:
            continue
        cat = model.category.get(lab, "topic")
        lift = round(model.lift.get(lab, 0.0), 2)
        if cat not in IDENTITY_CATEGORIES and lift < model.topic_min_lift:
            continue
        conf = "high" if (n_cmts >= 3 or (cat in IDENTITY_CATEGORIES and n_cmts >= 2)) else "medium"
        tags.append({
            "label": lab,
            "category": cat,
            "confidence": conf,
            "n_comments": n_cmts,
            "smiles": int(smiles_sum[lab]),
            "lift": lift,
            "evidence": idxs,
        })
    tags.sort(key=lambda t: (-t["n_comments"], -t["smiles"], t["label"]))

    signals = _extract_patterns(clean_cmts, include_free_text=include_context)

    out: dict[str, Any] = {
        "id": row["id"],
        "split": row.get("split", ""),
        "group": row.get("group"),
        "n_raw_comments": len(raw_comments),
        "n_clean_comments": len(clean_cmts),
        "dropped": dropped,
        "tags": tags,
        "signals": signals,
    }
    if include_context:
        ranked = sorted(clean_cmts, key=lambda c: (-c.smiles, c.index))[:max_context]
        out["context"] = [{"index": c.index, "smiles": c.smiles, "text": c.text} for c in ranked]
    return out


def extract_dataset(
    rows: Sequence[Mapping[str, Any]],
    vocab: Mapping[str, Any],
    *,
    include_context: bool = False,
    all_rows: bool = False,
    min_comments: int = 2,
    topic_min_lift: float = 30.0,
    identity_min_lift: float = 25.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fit on train rows only, then extract comment intelligence for every row with comments (or all rows)."""
    model = fit(rows, vocab, topic_min_lift=topic_min_lift, identity_min_lift=identity_min_lift)
    out: list[dict[str, Any]] = []
    n_with_tags = 0
    n_tag_instances = 0
    n_new_vs_poster = 0
    n_confirmed_vs_poster = 0
    signal_counts: Counter[str] = Counter()
    dropped_totals: Counter[str] = Counter()
    n_raw_total = 0
    n_clean_total = 0

    for row in rows:
        has_cmts = bool(row.get("comments"))
        if not has_cmts and not all_rows:
            continue
        rec = extract_row(row, model, include_context=include_context, min_comments=min_comments)
        out.append(rec)
        n_raw_total += rec["n_raw_comments"]
        n_clean_total += rec["n_clean_comments"]
        for k, v in rec["dropped"].items():
            dropped_totals[k] += v
        if rec["tags"]:
            n_with_tags += 1
            n_tag_instances += len(rec["tags"])
            poster = set(row.get("tags") or ())
            for t in rec["tags"]:
                if t["label"] in poster:
                    n_confirmed_vs_poster += 1
                else:
                    n_new_vs_poster += 1
        for sig in rec["signals"]:
            signal_counts[sig["kind"]] += 1

    stats = {
        "rows_processed": len(out),
        "raw_comments": n_raw_total,
        "clean_comments": n_clean_total,
        "dropped": dict(dropped_totals),
        "boilerplate_terms_fit": len(model.boilerplate),
        "rows_with_extracted_tags": n_with_tags,
        "extracted_tag_instances": n_tag_instances,
        "confirmed_poster_tags": n_confirmed_vs_poster,
        "new_candidate_tags": n_new_vs_poster,
        "signals": dict(signal_counts),
        "include_context": include_context,
    }
    return out, stats


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_comments_by_post(path: str | Path) -> list[dict[str, Any]]:
    """Read a collector ``export/comments.jsonl`` and group comments under each post (``content_id``).

    Preserves first-seen post order and file order of comments inside each post (replies included).
    Skips records with missing ``content_id`` or blank text. Each row uses ``id = "ifunny:<content_id>"``,
    ``split`` from the first non-empty split among the post's lines (else ``""``), ``group = None``, ``tags = []``.
    """
    rows: list[dict[str, Any]] = []
    by_post: dict[str, dict[str, Any]] = {}
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            entry = json.loads(line)
            content_id = str(entry.get("content_id") or "").strip()
            text = str(entry.get("text") or "").strip()
            if not content_id or not text:
                continue
            row = by_post.get(content_id)
            if row is None:
                row = {
                    "id": f"ifunny:{content_id}",
                    "split": "",
                    "group": None,
                    "tags": [],
                    "comments": [],
                }
                by_post[content_id] = row
                rows.append(row)
            split = str(entry.get("split") or "").strip()
            if not row["split"] and split:
                row["split"] = split
            row["comments"].append({
                "text": text,
                "smiles": _comment_smiles(entry),
                "reply": bool(entry.get("is_reply") or entry.get("reply")),
            })
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", help="build.py output dir containing manifest.jsonl and vocab.json")
    ap.add_argument("--comments-export", help="collector export/comments.jsonl path (per-post mode)")
    ap.add_argument("--vocab", help="vocab.json path (required with --comments-export)")
    ap.add_argument("--out", required=True, help="output comment_intel.jsonl path (separate from manifest.jsonl)")
    ap.add_argument("--min-comments", type=int, default=2, help="minimum distinct clean comments per extracted tag")
    ap.add_argument("--topic-min-lift", type=float, default=30.0,
                    help="train-fit burstiness lift cutoff for non-identity topic tags")
    ap.add_argument("--identity-min-lift", type=float, default=25.0,
                    help="train-fit burstiness lift cutoff for identity tags with >=25 train memes")
    ap.add_argument("--include-context", action="store_true",
                    help="include sanitized comment text and free-text pattern snippets (local-only, not anonymized)")
    ap.add_argument("--all-rows", action="store_true", help="emit rows even when they have no comments")
    args = ap.parse_args(argv)

    mode: str | None = None
    if args.comments_export:
        if not args.vocab:
            ap.error("--vocab is required with --comments-export")
        rows = load_comments_by_post(Path(args.comments_export))
        vocab = json.loads(Path(args.vocab).read_text(encoding="utf-8"))
        mode = "posts"
    else:
        if not args.data:
            ap.error("--data is required unless --comments-export is given")
        data_dir = Path(args.data)
        rows = _load_jsonl(data_dir / "manifest.jsonl")
        vocab = json.loads((data_dir / "vocab.json").read_text(encoding="utf-8"))

    records, stats = extract_dataset(
        rows, vocab,
        include_context=args.include_context,
        all_rows=args.all_rows,
        min_comments=args.min_comments,
        topic_min_lift=args.topic_min_lift,
        identity_min_lift=args.identity_min_lift,
    )
    if mode:
        stats["mode"] = mode
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps(stats, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

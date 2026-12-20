"""Build the tag-eval dataset: canonical tags per image, leak-free splits and a min-train label space.

Writes OUT/vocab.json and OUT/manifest.jsonl (formats in the tag-eval contract, section 1).

Raw corpus tags are filtered (tag_filters.json: meta words are excluded, junk is dropped, adult tags stay
but flag the row nsfw), resolved onto identity labels (app label-prompts + optional Wikidata entries via
vocab.build_vocab), and every other surviving tag becomes its own canonical label after merging surface
forms that share a compact form ('reaction image' / 'reactionimage') or differ by a trailing plural 's'.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
for _d in ("atlas", "finetune"):
    _p = str(_HERE.parent / _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bench  # noqa: E402
import corpus  # noqa: E402
import labels  # noqa: E402
import vocab as vocab_mod  # noqa: E402

DEFAULT_FILTERS = _HERE / "tag_filters.json"
DEFAULT_PROMPTS = (_HERE.parent.parent / "native" / "app" / "src" / "main" / "assets" / "knowledge"
                   / "label-prompts.json")
CATEGORIES = ("format", "character", "person", "work", "brand", "topic", "emotion", "action", "situation",
              "object", "setting", "tone")
# Wikidata entry kinds that are categories as-is; other kinds (event, phrase, other) are topics.
KIND_CATEGORY = {k: k for k in ("format", "person", "character", "work", "brand")}
# label-prompts.json categories that are renamed; other known categories pass through.
PROMPT_CATEGORY = {"tv": "work", "movie": "work", "meme": "format"}
_PATTERN_CHARS = frozenset("*?[")


@dataclass(frozen=True)
class Filters:
    """Term lists matched on normalized and compact forms; patterns are fnmatch on the normalized form."""
    exact: dict[str, str]  # normalized term -> class
    compact: dict[str, str]  # compact term -> class
    patterns: tuple[tuple[str, str], ...]  # (pattern, class)
    no_fold: frozenset[str] = frozenset()  # compact plural forms that never fold

    def classify(self, tag: str) -> str | None:
        """'nsfw', 'meta', 'drop' or None. Junk (no letters/digits, numbers, one character) is 'drop'."""
        n = labels.norm_label(tag)
        c = vocab_mod.compact_form(n)
        if len(c) < 2 or c.isdigit():
            return "drop"
        hit = self.exact.get(n) or self.compact.get(c)
        if hit:
            return hit
        for pat, cls in self.patterns:
            if fnmatch.fnmatchcase(n, pat):
                return cls
        return None


def make_filters(meta: Iterable[str] = (), nsfw: Iterable[str] = (), drop: Iterable[str] = (),
                 no_fold: Iterable[str] = ()) -> Filters:
    """On a term in several lists the first class wins in the order nsfw, meta, drop (rows keep their nsfw flag)."""
    exact: dict[str, str] = {}
    compact: dict[str, str] = {}
    patterns: list[tuple[str, str]] = []
    for cls, terms in (("nsfw", nsfw), ("meta", meta), ("drop", drop)):
        for t in terms:
            if _PATTERN_CHARS & set(t):  # before norm_label, which strips edge '*' and '['
                patterns.append((" ".join(t.casefold().split()), cls))
                continue
            n = labels.norm_label(t)
            if not n:
                continue
            exact.setdefault(n, cls)
            c = vocab_mod.compact_form(n)
            if c:
                compact.setdefault(c, cls)
    return Filters(exact=exact, compact=compact, patterns=tuple(patterns),
                   no_fold=frozenset(vocab_mod.compact_form(labels.norm_label(t)) for t in no_fold))


def load_filters(path: Path | str = DEFAULT_FILTERS) -> Filters:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return make_filters(data.get("meta", ()), data.get("nsfw", ()), data.get("drop", ()), data.get("no_fold", ()))


def prompt_categories(prompt_rows: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Normalized prompt label -> tag-eval category (tv/movie -> work); unknown categories are skipped."""
    out: dict[str, str] = {}
    for label, cat in prompt_rows:
        n = labels.norm_label(label)
        c = PROMPT_CATEGORY.get(cat, cat)
        if n and c in CATEGORIES:
            out.setdefault(n, c)
    return out


@dataclass
class Canonical:
    tags: list[tuple[str, ...]]  # per record: canonical labels (meta/drop removed), first-seen order
    nsfw: list[bool]  # per record: any raw tag (or its canonical) is nsfw
    surfaces: dict[str, set[str]]  # canonical -> normalized raw surfaces mapped onto it
    nsfw_labels: set[str]
    category: dict[str, str]  # canonical -> category
    raw_counts: Counter = field(default_factory=Counter)  # 'total' and per filter class, over raw tag occurrences


def _fold_target(key: str, keys: Mapping[str, str], no_fold: frozenset[str]) -> str | None:
    if len(key) > 3 and key.endswith("s") and not key.endswith("ss") and key not in no_fold:
        return keys.get(key[:-1])
    return None


def canonicalize(records: Sequence, vocab: vocab_mod.Vocab, filters: Filters,
                 categories: Mapping[str, str] | None = None,
                 fit_mask: Sequence[bool] | None = None) -> Canonical:
    """Per-record canonical tags.

    1. Each raw tag is classified by `filters`; meta and drop tags are removed, nsfw tags flag the row.
    2. A surviving tag matching `vocab` (exact surface, else compact form) takes its identity canonical.
    3. Other tags group by compact form; the group label is its prompt-label surface if any, else the most
       frequent surface (ties: with spaces, then alphabetical). Compact forms identical to an identity
       surface seen in the corpus join that identity.
    4. A group whose compact form is another seen form plus a trailing 's' folds into it (filters.no_fold
       excepted). Canonicals that are themselves meta/drop are removed.
    When ``fit_mask`` is given (e.g. ``split == "train"``), canonical spelling choice, identity-compact
    registration, plural folding targets, and ``nsfw_labels`` are derived from ``fit_mask`` rows first so
    held-out splits cannot influence canonical names or fold targets for train labels; held-out surfaces
    whose compact form matches a fit group still map onto that group's canonical label.
    Category: prompt category of the canonical, else Wikidata kind (format/person/character/work/brand),
    else 'topic'. `categories` is `prompt_categories(...)` output (prompt labels joined onto an identity
    give it their category).
    """
    categories = categories or {}
    if fit_mask is not None and len(fit_mask) != len(records):
        raise ValueError(f"fit_mask length {len(fit_mask)} != records length {len(records)}")
    raw_counts: Counter = Counter()
    nsfw_rows = [False] * len(records)
    nsfw_surfaces: set[str] = set()
    kept: list[list[str]] = []
    identity: dict[str, str] = {}  # surface -> identity canonical
    fit_identity: dict[str, str] = {}
    free_fit: Counter = Counter()  # fit-row surface counts (no identity match)
    free_all: Counter = Counter()  # all-row surface counts (no identity match)
    for i, r in enumerate(records):
        in_fit = True if fit_mask is None else bool(fit_mask[i])
        row: list[str] = []
        for raw in r.labels:
            n = labels.norm_label(raw)
            raw_counts["total"] += 1
            cls = filters.classify(n)
            if cls is not None:
                raw_counts[cls] += 1
            if cls in ("meta", "drop"):
                continue
            if cls == "nsfw":
                nsfw_rows[i] = True
                if in_fit:
                    nsfw_surfaces.add(n)
            if n not in identity and n not in free_all:
                c = vocab_mod.match_label(n, vocab)
                if c is not None:
                    identity[n] = c
            if n in identity:
                if in_fit:
                    fit_identity[n] = identity[n]
            else:
                free_all[n] += 1
                if in_fit:
                    free_fit[n] += 1
            row.append(n)
        kept.append(row)

    # compact key -> canonical: fit identity surfaces first, then fit free groups (using fit frequencies only),
    # then non-fit-only groups (which cannot enter train label space anyway).
    keys: dict[str, str] = {}
    for s, c in fit_identity.items():
        keys.setdefault(vocab_mod.compact_form(s), c)
    fit_identity_keys = set(keys)
    fit_groups: dict[str, list[str]] = {}
    for s in free_fit:
        fit_groups.setdefault(vocab_mod.compact_form(s), []).append(s)
    for k, members in fit_groups.items():
        if k in keys:
            continue
        keys[k] = min(members, key=lambda s: (s not in categories, -free_fit[s], " " not in s, s))
    fit_keys = dict(keys)
    folded = {k: t for k in fit_groups.keys() - fit_identity_keys
              if (t := _fold_target(k, fit_keys, filters.no_fold)) is not None}

    # Non-fit identity surfaces and free groups: join existing fit_keys/folded if their compact form matches;
    # otherwise resolve among held-out-only surfaces without altering any fit-row canonical or fold target.
    all_groups: dict[str, list[str]] = {}
    for s in free_all:
        all_groups.setdefault(vocab_mod.compact_form(s), []).append(s)
    for s, c in identity.items():
        keys.setdefault(vocab_mod.compact_form(s), c)
    extra_keys: set[str] = set()
    for k, members in all_groups.items():
        if k not in keys:
            keys[k] = min(members, key=lambda s: (s not in categories, -free_all[s], " " not in s, s))
            extra_keys.add(k)
    for k in extra_keys:
        if (t := _fold_target(k, fit_keys, filters.no_fold)) is not None:
            folded[k] = t

    resolve: dict[str, str] = dict(identity)
    for k, members in all_groups.items():
        target = folded.get(k, keys[k])
        for s in members:
            resolve[s] = target
    removed = {c for c in set(resolve.values()) if filters.classify(c) in ("meta", "drop")}

    surfaces: dict[str, set[str]] = {}
    for s, c in resolve.items():
        if c not in removed:
            surfaces.setdefault(c, set()).add(s)
    nsfw_labels = {c for c, ss in surfaces.items() if ss & nsfw_surfaces or filters.classify(c) == "nsfw"}

    tags: list[tuple[str, ...]] = []
    for i, row in enumerate(kept):
        canon = tuple(dict.fromkeys(c for c in (resolve[s] for s in row) if c not in removed))
        if any(c in nsfw_labels for c in canon):
            nsfw_rows[i] = True
        tags.append(canon)

    prompt_cat: dict[str, str] = {}
    for n, cat in categories.items():
        prompt_cat.setdefault(vocab_mod.match_label(n, vocab) or n, cat)
    category: dict[str, str] = {}
    for c in surfaces:
        cat = prompt_cat.get(c)
        if cat is None and c in vocab.kind:
            cat = KIND_CATEGORY.get(vocab.kind[c], "topic")
        category[c] = cat or "topic"
    return Canonical(tags=tags, nsfw=nsfw_rows, surfaces=surfaces, nsfw_labels=nsfw_labels,
                     category=category, raw_counts=raw_counts)


def _unit_hash(*parts) -> float:
    digest = hashlib.sha1(":".join(map(str, parts)).encode("utf-8")).hexdigest()
    return int(digest[:15], 16) / float(16 ** 15)


def assign_splits(records: Sequence, groups: Sequence[int], seed: int = 0, val_frac: float = 0.5) -> list[str]:
    """'train'|'val'|'test' per record; every group lands in one split.

    Groups take bench.group_split semantics over the corpus split (train/eval); each eval group then goes
    to 'val' when a hash of (seed, smallest member id) falls under `val_frac`, else to 'test'.
    """
    base = bench.group_split(groups, [r.split for r in records], seed=seed)
    first: dict[int, str] = {}
    for g, r in zip(np.asarray(groups).tolist(), records):
        if g not in first or r.id < first[g]:
            first[g] = r.id
    out = []
    for g, s in zip(np.asarray(groups).tolist(), base):
        if s == "eval":
            s = "val" if _unit_hash(seed, "val", first[g]) < val_frac else "test"
        out.append(s)
    return out


def build_label_space(rows: Iterable[Mapping], min_train: int = 5) -> list[str]:
    """Labels tagged on >= min_train train rows (rows: {'split', 'tags'}), sorted."""
    counts: Counter = Counter()
    for row in rows:
        if row["split"] == "train":
            counts.update(set(row["tags"]))
    return sorted(lab for lab, n in counts.items() if n >= min_train)


def _embedding_groups_and_vecs(paths: Sequence[str], cache_dir: Path, encoder_name: str,
                               threshold: float) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Near-duplicate group per row (smallest member index) and L2-normalized cached embeddings by row index."""
    import encoders

    enc = encoders.get(encoder_name)
    vecs, kept = encoders.cached_image_embeddings(enc, paths, Path(cache_dir))
    groups = np.arange(len(paths), dtype=np.int64)
    emb_by_row: dict[int, np.ndarray] = {}
    if kept:
        normed = encoders.l2_normalize(vecs)
        idx = np.asarray(kept, dtype=np.int64)
        groups[idx] = idx[bench.near_dup_groups(normed, threshold)]
        emb_by_row = {int(row_i): normed[pos] for pos, row_i in enumerate(kept)}
    return groups, emb_by_row


def embedding_groups(paths: Sequence[str], cache_dir: Path, encoder_name: str, threshold: float) -> np.ndarray:
    """Near-duplicate group per row (smallest member index); rows without an embedding stay alone."""
    return _embedding_groups_and_vecs(paths, cache_dir, encoder_name, threshold)[0]


def dedupe_cross_source(records: Sequence) -> tuple[list, int]:
    """Merge basedmemes records whose exact basename matches a kym record.

    Keeps the kym record (id, source, path, title, ocr, split, license_tier) with unioned labels (kym first,
    then new basedmemes labels preserving order) and drops the redundant basedmemes record.
    """
    kym_names = {os.path.basename(r.path) for r in records if r.source == "kym"}
    if not kym_names:
        return list(records), 0
    bm_labels: dict[str, list[str]] = {}
    merged = 0
    for r in records:
        if r.source == "basedmemes":
            name = os.path.basename(r.path)
            if name in kym_names:
                bm_labels.setdefault(name, []).extend(r.labels)
                merged += 1
    if not merged:
        return list(records), 0
    out = []
    for r in records:
        if r.source == "basedmemes" and os.path.basename(r.path) in kym_names:
            continue
        if r.source == "kym":
            extra = bm_labels.get(os.path.basename(r.path))
            if extra:
                seen = set(r.labels)
                added = tuple(lab for lab in dict.fromkeys(extra) if lab not in seen)
                if added:
                    r = replace(r, labels=tuple(r.labels) + added)
        out.append(r)
    return out, merged


MAX_COMMENTS = 40


def load_ifunny_comments(root: Path, max_per_image: int = MAX_COMMENTS) -> dict[str, list[dict]]:
    """{media file name: comments} from ``export/comments.jsonl``, joined through ``media/manifest.jsonl`` so every
    post of one image contributes. Each comment keeps ``text``, ``smiles`` and ``reply``; author names and ids are
    dropped. Most-smiled first, at most ``max_per_image``. A corpus without the comments file gives ``{}``."""
    root = Path(root)
    path = root / "export" / "comments.jsonl"
    if not path.exists():
        return {}
    by_post: dict[str, list[dict]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            c = json.loads(line)
            text = (c.get("text") or "").strip()
            if text:
                by_post.setdefault(str(c["content_id"]), []).append(
                    {"text": text, "smiles": int(c.get("smiles") or 0), "reply": bool(c.get("is_reply"))})
    out: dict[str, list[dict]] = {}
    seen: set[tuple[str, str]] = set()
    with open(root / "media" / "manifest.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            mp, pid = row.get("media_path"), str(row.get("id"))
            if mp and pid in by_post and (mp, pid) not in seen:
                seen.add((mp, pid))
                out.setdefault(mp, []).extend(by_post[pid])
    for mp, cs in out.items():
        cs.sort(key=lambda c: -c["smiles"])
        del cs[max_per_image:]
    return out


def load_ifunny_creators(root: Path) -> dict[str, tuple[str, str]]:
    """{media basename: (creator_id, creator_nick)} from ``export/memes.jsonl`` joined through
    ``media/manifest.jsonl`` (first post with non-empty creator id). Ephemeral: never written to outputs."""
    root = Path(root)
    memes_path = root / "export" / "memes.jsonl"
    manifest_path = root / "media" / "manifest.jsonl"
    if not memes_path.exists() or not manifest_path.exists():
        return {}
    by_post: dict[str, tuple[str, str]] = {}
    with open(memes_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            creator = row.get("creator") or {}
            cid = str(creator.get("id") or "").strip()
            if cid:
                pid = str(row.get("id"))
                by_post.setdefault(pid, (cid, str(creator.get("nick") or "").strip()))
    out: dict[str, tuple[str, str]] = {}
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            mp, pid = row.get("media_path"), str(row.get("id"))
            if mp and pid in by_post:
                out.setdefault(os.path.basename(mp), by_post[pid])
    return out


def clean_creator_spam(records: Sequence, splits: Sequence[str], filters: Filters,
                       creators: Mapping[str, tuple[str, str]],
                       embeddings: Mapping[int, np.ndarray] | np.ndarray | None = None,
                       *, seed: int = 0) -> tuple[list, dict]:
    """Strip creator vanity/bot/tag-stuffing spam tags, fitting all rules strictly on train rows.

    Returns (cleaned_records, summary_counts) with counts only (never creator ids or nicks).
    """
    if not creators:
        return list(records), {"vanity_tags": 0, "spam_pairs": 0, "tag_instances_removed": 0}
    if len(splits) != len(records):
        raise ValueError(f"splits length {len(splits)} != records length {len(records)}")

    tag_train_rows: Counter = Counter()
    creator_n_train: Counter = Counter()
    creator_nicks: dict[str, set[str]] = {}
    creator_tag_rows: dict[str, Counter] = {}
    creator_slots: Counter = Counter()
    creator_meta_drop_slots: Counter = Counter()
    creator_tag_sets: dict[str, set[frozenset[str]]] = {}
    row_creator: dict[int, str] = {}
    row_non_meta_tags: dict[int, set[str]] = {}

    for i, (r, s) in enumerate(zip(records, splits)):
        if r.source == "ifunny":
            cr = creators.get(os.path.basename(r.path))
            if cr is not None:
                row_creator[i] = cr[0]
        if s != "train":
            continue
        norm_tags = [labels.norm_label(raw) for raw in r.labels]
        for t in set(norm_tags):
            tag_train_rows[t] += 1
        cid = row_creator.get(i)
        if cid is None:
            continue
        _, nick = creators[os.path.basename(r.path)]
        creator_n_train[cid] += 1
        if nick:
            creator_nicks.setdefault(cid, set()).add(nick)
        creator_slots[cid] += len(norm_tags)
        non_meta: set[str] = set()
        for t in norm_tags:
            cls = filters.classify(t)
            if cls in ("meta", "drop"):
                creator_meta_drop_slots[cid] += 1
            else:
                non_meta.add(t)
        creator_tag_sets.setdefault(cid, set()).add(frozenset(norm_tags))
        ct = creator_tag_rows.setdefault(cid, Counter())
        for t in set(norm_tags):
            ct[t] += 1
        row_non_meta_tags[i] = non_meta

    # Rule 1: self-nick vanity tags (>= 5 train rows of creator, >= 80% single-creator share).
    vanity_tags: set[str] = set()
    for cid, nicks in creator_nicks.items():
        compact_nicks = {c for nk in nicks if len(c := vocab_mod.compact_form(labels.norm_label(nk))) >= 4}
        if not compact_nicks:
            continue
        for t, n_self in creator_tag_rows.get(cid, {}).items():
            if n_self < 5 or filters.classify(t) in ("meta", "drop"):
                continue
            if vocab_mod.compact_form(t) in compact_nicks and n_self / tag_train_rows[t] >= 0.80:
                vanity_tags.add(t)

    # Rule 2: meta-dominated constant-tag bots.
    spam_pairs: set[tuple[str, str]] = set()
    for cid, n_tr in creator_n_train.items():
        slots = creator_slots[cid]
        if n_tr < 40 or slots == 0:
            continue
        if creator_meta_drop_slots[cid] / slots >= 0.50 and len(creator_tag_sets[cid]) / n_tr <= 0.25:
            for t, cnt in creator_tag_rows[cid].items():
                if filters.classify(t) not in ("meta", "drop") and cnt / n_tr >= 0.70:
                    spam_pairs.add((cid, t))

    # Rule 3: visually-unaligned tag-stuffers (when embeddings are available).
    if embeddings is not None:
        is_array = isinstance(embeddings, np.ndarray)
        if is_array and len(embeddings) != len(records):
            raise ValueError(f"embeddings length {len(embeddings)} != records length {len(records)}")
        emb_by_row: dict[int, np.ndarray] = {}
        emb_rows_by_creator: dict[str, list[int]] = {}
        emb_rows_by_creator_tag: dict[str, dict[str, list[int]]] = {}
        emb_rows_by_tag: dict[str, list[int]] = {}
        for i, cid in row_creator.items():
            if splits[i] != "train":
                continue
            vec = embeddings[i] if is_array else embeddings.get(i)
            if vec is None:
                continue
            v = np.asarray(vec, dtype=np.float32)
            norm = float(np.linalg.norm(v))
            if not np.isfinite(norm) or norm <= 0.0:
                continue
            emb_by_row[i] = v / norm
            emb_rows_by_creator.setdefault(cid, []).append(i)
            ct_map = emb_rows_by_creator_tag.setdefault(cid, {})
            for t in row_non_meta_tags.get(i, ()):
                ct_map.setdefault(t, []).append(i)
                emb_rows_by_tag.setdefault(t, []).append(i)

        if emb_by_row:
            all_emb_rows = sorted(emb_by_row)
            if len(all_emb_rows) > 1000:
                rng = np.random.default_rng(seed)
                sample_rows = [int(i) for i in rng.choice(all_emb_rows, size=1000, replace=False)]
            else:
                sample_rows = all_emb_rows
            x_rand = np.stack([emb_by_row[i] for i in sample_rows])

            for cid, c_rows in emb_rows_by_creator.items():
                n_emb = len(c_rows)
                if n_emb < 30:
                    continue
                unaligned = 0
                for t, self_rows in emb_rows_by_creator_tag[cid].items():
                    if len(self_rows) < 25 or len(self_rows) / n_emb < 0.40:
                        continue
                    other_rows = [i for i in emb_rows_by_tag[t] if row_creator[i] != cid]
                    if len(other_rows) < 15:
                        continue
                    x_other = np.stack([emb_by_row[i] for i in other_rows])
                    c_other = x_other.mean(axis=0)
                    c_norm = float(np.linalg.norm(c_other))
                    if c_norm <= 0.0:
                        continue
                    c_other = c_other / c_norm
                    other_score = float((x_other @ c_other).mean())
                    rand_score = float((x_rand @ c_other).mean())
                    x_self = np.stack([emb_by_row[i] for i in self_rows])
                    self_score = float((x_self @ c_other).mean())
                    alignment = (self_score - rand_score) / max(other_score - rand_score, 0.02)
                    if alignment < 0.25:
                        spam_pairs.add((cid, t))
                        unaligned += 1
                if unaligned >= 3:
                    n_tr = creator_n_train[cid]
                    for t, cnt in creator_tag_rows[cid].items():
                        if filters.classify(t) not in ("meta", "drop") and cnt / n_tr >= 0.40:
                            spam_pairs.add((cid, t))

    cleaned = []
    removed_instances = 0
    for i, r in enumerate(records):
        cid = row_creator.get(i)
        new_labels = []
        changed = False
        for raw in r.labels:
            n = labels.norm_label(raw)
            if n in vanity_tags or (cid is not None and (cid, n) in spam_pairs):
                removed_instances += 1
                changed = True
            else:
                new_labels.append(raw)
        cleaned.append(replace(r, labels=tuple(new_labels)) if changed else r)

    summary = {
        "vanity_tags": len(vanity_tags),
        "spam_pairs": len(spam_pairs),
        "tag_instances_removed": removed_instances,
    }
    return cleaned, summary


def build(records: Sequence, vocab: vocab_mod.Vocab, filters: Filters, categories: Mapping[str, str] | None = None,
          groups: Sequence[int] | None = None, min_train: int = 5, seed: int = 0,
          comments: Mapping[str, list[dict]] | None = None,
          creators: Mapping[str, tuple[str, str]] | None = None,
          embeddings: Mapping[int, np.ndarray] | np.ndarray | None = None) -> tuple[dict, list[dict], dict]:
    """(vocab.json object, manifest rows, stats). ``comments`` maps an iFunny media file name to its post comments
    (``load_ifunny_comments``); rows of other sources get an empty list."""
    comments = comments or {}
    if groups is None:
        groups = np.arange(len(records), dtype=np.int64)
    splits = assign_splits(records, groups, seed=seed)
    creator_cleanup = None
    if creators:
        records, creator_cleanup = clean_creator_spam(records, splits, filters, creators, embeddings, seed=seed)
    canon = canonicalize(records, vocab, filters, categories, fit_mask=[s == "train" for s in splits])
    rows = [
        {"id": r.id, "source": r.source, "path": r.path, "split": s, "group": int(g), "raw_tags": list(r.labels),
         "tags": list(t), "nsfw": bool(f),
         "comments": list(comments.get(os.path.basename(r.path), [])) if r.source == "ifunny" else []}
        for r, s, g, t, f in zip(records, splits, np.asarray(groups).tolist(), canon.tags, canon.nsfw)
    ]
    space = set(build_label_space(rows, min_train))
    counts: dict[str, Counter] = {}
    for row in rows:
        row["tags"] = [t for t in row["tags"] if t in space]
        for t in row["tags"]:
            counts.setdefault(t, Counter())[row["source"]] += 1
    train_surfaces: set[str] = set()
    for row in rows:
        if row["split"] == "train":
            for raw in row["raw_tags"]:
                train_surfaces.add(labels.norm_label(raw))
    order = sorted(space, key=lambda lab: (-sum(counts[lab].values()), lab))
    vocab_json = {
        "format": "memeget-tag-vocab", "version": 1,
        "labels": [
            {"label": lab, "category": canon.category[lab],
             "surfaces": sorted(canon.surfaces[lab] & train_surfaces),
             "count": dict(sorted(counts[lab].items())), "flags": ["nsfw"] if lab in canon.nsfw_labels else []}
            for lab in order
        ],
    }
    total = canon.raw_counts["total"] or 1
    stats = {
        "rows": len(rows),
        "per_source_split": {src: dict(sorted(Counter(r["split"] for r in rows if r["source"] == src).items()))
                             for src in sorted({r["source"] for r in rows})},
        "labels": len(order),
        "labels_per_category": dict(sorted(Counter(canon.category[lab] for lab in order).items())),
        "nsfw_row_share": sum(r["nsfw"] for r in rows) / max(len(rows), 1),
        "rows_without_tags": sum(not r["tags"] for r in rows),
        "ifunny_rows_with_comments": sum(bool(r["comments"]) for r in rows if r["source"] == "ifunny"),
        "comments": sum(len(r["comments"]) for r in rows),
        "raw_tags": canon.raw_counts["total"],
        "raw_meta_share": canon.raw_counts["meta"] / total,
        "raw_drop_share": canon.raw_counts["drop"] / total,
        "raw_nsfw_share": canon.raw_counts["nsfw"] / total,
    }
    if creator_cleanup is not None:
        stats["creator_cleanup"] = creator_cleanup
    return vocab_json, rows, stats


def write(out: Path, vocab_json: dict, rows: Iterable[dict]) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.json").write_text(json.dumps(vocab_json, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp = out / "manifest.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, out / "manifest.jsonl")


def print_stats(stats: dict) -> None:
    print(f"rows: {stats['rows']}  labels: {stats['labels']}  rows without tags: {stats['rows_without_tags']}")
    print("per source / split:")
    for src, by in stats["per_source_split"].items():
        print(f"  {src:<12} " + "  ".join(f"{s}={n}" for s, n in by.items()))
    print("labels per category: " + "  ".join(f"{c}={n}" for c, n in stats["labels_per_category"].items()))
    print(f"nsfw rows: {stats['nsfw_row_share']:.1%}")
    print(f"ifunny rows with comments: {stats['ifunny_rows_with_comments']}  comments: {stats['comments']}")
    print(f"raw tags: {stats['raw_tags']}  dropped as meta: {stats['raw_meta_share']:.1%}  "
          f"dropped as drop: {stats['raw_drop_share']:.1%}  nsfw: {stats['raw_nsfw_share']:.1%}")
    if "cross_source_dups_merged" in stats:
        print(f"cross-source dups merged: {stats['cross_source_dups_merged']}")
    if "creator_cleanup" in stats:
        cc = stats["creator_cleanup"]
        print(f"creator cleanup: vanity_tags={cc['vanity_tags']}  spam_pairs={cc['spam_pairs']}  "
              f"tag_instances_removed={cc['tag_instances_removed']}")


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sources", nargs="+", default=None, choices=corpus.SOURCES)
    ap.add_argument("--entries", type=Path, default=None, help="Wikidata entries.jsonl (wikidata.save_entries)")
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS, help="app label-prompts.json")
    ap.add_argument("--filters", type=Path, default=DEFAULT_FILTERS)
    ap.add_argument("--emb-cache", type=Path, default=None, help="embedding cache dir; enables near-dup grouping")
    ap.add_argument("--emb-encoder", default="mobileclip_s2")
    ap.add_argument("--dedupe-cos", type=float, default=0.95)
    ap.add_argument("--no-dedupe-cross-source", action="store_true",
                    help="keep basedmemes records whose basename also exists in kym")
    ap.add_argument("--min-train", type=int, default=5)
    ap.add_argument("--max-per-source", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    records = corpus.load_all(corpus.default_roots(), args.sources, args.max_per_source)
    cross_source_dups_merged = 0
    if not args.no_dedupe_cross_source:
        records, cross_source_dups_merged = dedupe_cross_source(records)
    prompt_rows = vocab_mod.load_prompt_labels(args.prompts)
    entries = []
    if args.entries:
        import wikidata

        entries = wikidata.load_entries(args.entries)
    vocab = vocab_mod.build_vocab(entries, prompt_rows)
    groups = None
    embeddings = None
    if args.emb_cache:
        groups, embeddings = _embedding_groups_and_vecs([r.path for r in records], args.emb_cache,
                                                        args.emb_encoder, args.dedupe_cos)
        print(f"near-dup groups: {len(set(groups.tolist()))} for {len(records)} rows")
    comments = {}
    creators = {}
    if any(r.source == "ifunny" for r in records):
        ifunny_root = corpus.default_roots().ifunny
        comments = load_ifunny_comments(ifunny_root)
        if not comments:
            print("warning: no iFunny comments found (export/comments.jsonl missing or empty)", file=sys.stderr)
        creators = load_ifunny_creators(ifunny_root)
    vocab_json, rows, stats = build(records, vocab, load_filters(args.filters), prompt_categories(prompt_rows),
                                    groups, args.min_train, args.seed, comments, creators=creators,
                                    embeddings=embeddings)
    stats["cross_source_dups_merged"] = cross_source_dups_merged
    write(args.out, vocab_json, rows)
    print_stats(stats)


if __name__ == "__main__":
    main()

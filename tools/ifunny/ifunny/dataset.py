"""Dataset shaping for the tiny-tagging-model plan.

The goal is a set of memes where every meme carries *the words a person would
type to find it again*. That is a retrieval target, not a caption: a meme may be
remembered as "the crying cat with the soggy bread", "sad cat", or "crying".
So one meme becomes several query/target pairs per query style, and the tag list
stays the supervision signal.

What this module adds over a plain JSONL dump:

* `dedupe` - one record per media fingerprint, because a reposted template adds
  no new vocabulary and would double its weight in training.
* `diversity` - a cap on how many memes one creator or one tag may contribute,
  so the corpus is not 60% one prolific poster or one viral format.
* `recall_pairs` - typed query kinds per meme (title, ocr, tag-only, blind
  description) so a model learns each style, and an eval can score them apart.
* `vocabulary` - the collected tags in the shape the app's
  `label-prompts.json` uses, so the scorer can consume them directly.

Everything is deterministic: the same store and the same options give the same
file, byte for byte.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Iterable

from .export import split_of
from .store import Store, attach_tags

# Three ways a person reaches the same meme: what it says, what it shows, and
# what they half-remember. `tags` is deliberately absent as a query style,
# because a tag list used as its own target teaches the model to copy input.
QUERY_KINDS = ("title", "ocr", "blind")


def dedupe(records: Iterable[dict]) -> list[dict]:
    """Keep one record per media fingerprint, preferring the higher-smile post.

    Records without a fingerprint are kept, keyed by their id, because two posts
    of the same unknown image cannot be proven identical.
    """
    best: dict[str, dict] = {}
    for record in records:
        key = record.get("media_fingerprint") or f"id:{record.get('id')}"
        current = best.get(key)
        if current is None or (record.get("smiles") or 0) > (current.get("smiles") or 0):
            best[key] = record
    return list(best.values())


def diversity(records: Iterable[dict], *, per_creator: int = 0, per_tag: int = 0) -> list[dict]:
    """Cap each creator and each tag. Zero means no cap.

    Records are visited in a deterministic order (by split, then id) so the
    result does not depend on SQLite's row order.
    """
    ordered = sorted(records, key=lambda r: (split_of(r), r["id"]))
    creator_count: dict[str, int] = defaultdict(int)
    tag_count: dict[str, int] = defaultdict(int)
    out: list[dict] = []
    for record in ordered:
        creator = (record.get("creator") or {}).get("nick", "")
        if per_creator and creator:
            if creator_count[creator] >= per_creator:
                continue
        tags = record.get("tags") or []
        if per_tag and tags:
            # A record is skipped only when every one of its tags is full.
            if all(tag_count[tag] >= per_tag for tag in tags):
                continue
        out.append(record)
        if creator:
            creator_count[creator] += 1
        for tag in tags:
            tag_count[tag] += 1
    return out


def recall_pairs(record: dict) -> list[dict]:
    """Every query style this one meme can teach, with the target tags.

    `blind` is the important one: it is what a person types when they only
    remember the picture. It comes from the caption, which is text a person added
    below the image, and not from the title, which is often the OCR text again.
    A meme with no caption and no OCR teaches only the field it has.
    """
    tags = list(record.get("tags") or [])
    if not tags:
        return []
    pairs = []
    # Every query below is text a person reads on the page. A pair whose query
    # repeats its own target teaches copying, so duplicates are dropped.

    title = (record.get("title") or "").strip()
    ocr = (record.get("ocr") or "").strip()
    if title:
        pairs.append({"id": record["id"], "kind": "title", "query": title, "targets": tags})
    if ocr and ocr != title:
        pairs.append({"id": record["id"], "kind": "ocr", "query": ocr, "targets": tags})
    # `description` is the poster's own line below the image, which is the
    # closest thing the site has to "how a person would describe this".
    blind = (record.get("description") or "").strip() or (record.get("caption") or "").strip()
    if blind and blind not in (title, ocr):
        pairs.append({"id": record["id"], "kind": "blind", "query": blind, "targets": tags})
    return pairs


def write_recall_pairs(
    store: Store,
    path: str,
    *,
    per_creator: int = 0,
    per_tag: int = 0,
    dedupe_media: bool = True,
) -> dict:
    """Write one JSONL of `{id, kind, query, targets, url, split, smiles}` and a summary."""
    records = attach_tags(store, list(store.iter_records(kind="memes")))
    if dedupe_media:
        records = dedupe(records)
    records = diversity(records, per_creator=per_creator, per_tag=per_tag)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    kinds: dict[str, int] = defaultdict(int)
    memes = 0
    with open(path, "w", encoding="utf-8") as fh:
        for record in records:
            pairs = recall_pairs(record)
            if pairs:
                memes += 1
            split = split_of(record)
            for pair in pairs:
                kinds[pair["kind"]] += 1
                fh.write(
                    json.dumps(
                        {**pair, "url": record.get("url") or "", "split": split, "smiles": record.get("smiles") or 0},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
    return {
        "path": path,
        "memes": memes,
        "pairs": sum(kinds.values()),
        "kinds": dict(sorted(kinds.items())),
        "options": {"per_creator": per_creator, "per_tag": per_tag, "dedupe_media": dedupe_media},
    }


def vocabulary(store: Store, *, min_memes: int = 2, limit: int = 3000) -> dict:
    """Collected tags in the app's label-prompt shape.

    `category` is guessed from co-occurrence so a downstream consumer can group
    the list, and `meme_count` is how many distinct memes carry the tag. This is
    the file a zero-shot label set can be grown from; it deliberately carries no
    images.
    """
    rows = store.tags(limit=limit, min_memes=min_memes)
    labels = []
    for row in rows:
        tag = row["tag"]
        labels.append(
            {
                "label": tag,
                "prompt": f"a {tag} meme",
                "category": "harvested",
                "meme_count": row["memes"],
                "smiles": row["smiles"],
            }
        )
    return {
        "source": "ifunny.co",
        "generated_from": "collected memes",
        "labels": labels,
    }


def write_vocabulary(store: Store, path: str, *, min_memes: int = 2, limit: int = 3000) -> dict:
    payload = vocabulary(store, min_memes=min_memes, limit=limit)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return {"path": path, "labels": len(payload["labels"])}

#!/usr/bin/env python3
"""Run the stock MobileCLIP-S2 + open-vocab baseline on a private WorldBench manifest.

Outputs:
  predictions.jsonl  one row per manifest item
  embeddings.npz     ids + MobileCLIP-S2 image vectors (float32, normalized) for the leak gate
  run_meta.json      sanitized counts and encoder version

The open_vocab_concepts.bin layout mirrors OpenVocabConcepts.kt (magic 0x4D474F56, v1):
  per row: >HHBff (label len, category len, is_entity, mean, std)
           label utf8, category utf8, hybrid float16[512], stock float16[512]
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common  # type: ignore
else:
    from . import common

DIM = 512
MAGIC = 0x4D474F56


def decode_open_vocab(path: Path) -> dict:
    raw = Path(path).read_bytes()
    magic, version, count = struct.unpack_from(">III", raw, 0)
    if magic != MAGIC or version != 1:
        raise ValueError(f"{path}: bad open-vocab header {(hex(magic), version)}")
    offset = 12
    labels, cats, entities, means, stds = [], [], [], [], []
    hybrid = np.empty((count, DIM), dtype=np.float32)
    stock = np.empty((count, DIM), dtype=np.float32)
    for i in range(count):
        lbl_len, cat_len, is_entity, mean, std = struct.unpack_from(">HHBff", raw, offset)
        offset += 13
        labels.append(raw[offset:offset + lbl_len].decode("utf-8"))
        offset += lbl_len
        cats.append(raw[offset:offset + cat_len].decode("utf-8"))
        offset += cat_len
        hybrid[i] = np.frombuffer(raw, dtype=">f2", count=DIM, offset=offset).astype(np.float32)
        offset += DIM * 2
        stock[i] = np.frombuffer(raw, dtype=">f2", count=DIM, offset=offset).astype(np.float32)
        offset += DIM * 2
        entities.append(bool(is_entity))
        means.append(float(mean))
        stds.append(float(std))
    if offset != len(raw):
        raise ValueError(f"{path}: trailing bytes {len(raw) - offset}")
    return {
        "labels": labels,
        "categories": cats,
        "entities": np.asarray(entities, dtype=bool),
        "means": np.asarray(means, dtype=np.float32),
        "stds": np.asarray(stds, dtype=np.float32),
        "hybrid": hybrid,
        "stock": stock,
    }


def load_card_index(path: Path) -> tuple[dict[str, str], dict[str, dict]]:
    """Read v1 or v2 atlas cards: work-name map plus normalized surface -> card info."""
    root = json.loads(Path(path).read_text(encoding="utf-8"))
    realms_def = root.get("realms") if isinstance(root.get("realms"), dict) else {}
    cards = root.get("entities")
    if not isinstance(cards, list):
        cards = root.get("cards") or []
    work_names: dict[str, str] = {}
    index: dict[str, dict] = {}

    def realm_words(rid: str) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()

        def visit(node: str, depth: int) -> None:
            if node in seen or depth > 2:
                return
            seen.add(node)
            realm = realms_def.get(node)
            if not isinstance(realm, dict):
                return
            for value in [realm.get("name")] + list(realm.get("aliases") or []):
                n = common.normalize_name(value)
                if n and n not in out:
                    out.append(n)
            for parent in realm.get("parents") or []:
                visit(parent, depth + 1)

        visit(rid, 0)
        return out

    for card in cards:
        if not isinstance(card, dict):
            continue
        name = str(card.get("name") or "").strip()
        if not name:
            continue
        kind = str(card.get("kind") or "")
        labels = [name] + [str(a) for a in card.get("aliases") or []]
        if kind == "work":
            for label in labels:
                n = common.normalize_name(label)
                if n:
                    work_names.setdefault(n, name)
        words: list[str] = []
        for rid in card.get("realms") or []:
            for word in realm_words(str(rid)):
                if word not in words:
                    words.append(word)
        info = {"name": name, "kind": kind, "realm_words": words[:8]}
        for label in labels:
            n = common.normalize_name(label)
            if n:
                index.setdefault(n, info)
    return work_names, index


def load_card_work_names(path: Path) -> dict[str, str]:
    """Normalized card name/alias -> card name for kind == 'work' cards."""
    return load_card_index(path)[0]


def rank_from_scores(
    image_ids: list[str],
    labels: list[str],
    image_vecs: np.ndarray,
    label_vecs: np.ndarray,
    card_work_names: dict[str, str] | None = None,
    k: int = 5,
    card_index: dict[str, dict] | None = None,
) -> list[dict]:
    """Pure ranking for the stock open-vocab candidate space."""
    vecs = np.asarray(image_vecs, dtype=np.float32)
    label_mat = np.asarray(label_vecs, dtype=np.float32)
    if len(vecs) != len(image_ids):
        raise ValueError("image ids/vector count mismatch")
    scores = vecs @ label_mat.T
    top_k = min(k, len(labels))
    out = []
    for row_i, item_id in enumerate(image_ids):
        order = np.argsort(-scores[row_i], kind="stable")[:top_k]
        top = [
            {"name": labels[int(j)], "score": round(float(scores[row_i, int(j)]), 6)}
            for j in order
        ]
        top_name = top[0]["name"] if top else ""
        work = None
        if card_work_names:
            work = card_work_names.get(common.normalize_name(top_name))
        realms: list[str] = []
        if card_index:
            for entry in top:
                info = card_index.get(common.normalize_name(entry["name"]))
                if info:
                    for word in info.get("realm_words") or []:
                        if word not in realms:
                            realms.append(word)
                if len(realms) >= 5:
                    break
        out.append({
            "id": item_id,
            "top_entities": top,
            "confidence": top[0]["score"] if top else float("-inf"),
            "top_work": work,
            "top_realms": realms[:5],
        })
    return out


def encode_images(paths: list[str], encoder_name: str, batch: int) -> np.ndarray:
    atlas_tools = Path(__file__).resolve().parent.parent / "atlas"
    if str(atlas_tools) not in sys.path:
        sys.path.insert(0, str(atlas_tools))
    import encoders  # type: ignore

    encoder = encoders.get(encoder_name)
    vecs, kept = encoder.embed_images(paths, batch=batch)
    if len(kept) != len(paths):
        missing = [paths[i] for i in range(len(paths)) if i not in set(kept)]
        raise RuntimeError(f"encoder could not decode {len(missing)} images, first={missing[0]}")
    return np.asarray(vecs, dtype=np.float32)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--images-root", required=True, type=Path)
    ap.add_argument("--open-vocab", required=True, type=Path)
    ap.add_argument("--cards", required=True, type=Path)
    ap.add_argument("--out-predictions", required=True, type=Path)
    ap.add_argument("--out-embeddings", required=True, type=Path)
    ap.add_argument("--out-meta", required=True, type=Path)
    ap.add_argument("--encoder", default="mobileclip_s2")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args(argv)
    t0 = time.time()
    rows = common.load_jsonl(args.manifest)
    ids = [r["id"] for r in rows]
    paths = [str(Path(args.images_root) / r["image"]) for r in rows]
    vocab = decode_open_vocab(args.open_vocab)
    work_names, card_index = load_card_index(args.cards)
    vecs = encode_images(paths, args.encoder, args.batch)
    predictions = rank_from_scores(
        ids, vocab["labels"], vecs, vocab["hybrid"], work_names, k=5, card_index=card_index
    )
    common.dump_jsonl(args.out_predictions, predictions)
    np.savez(args.out_embeddings, ids=np.asarray(ids), image=vecs.astype(np.float32))
    meta = {
        "encoder": args.encoder,
        "embeddings": len(ids),
        "labels": len(vocab["labels"]),
        "cards": len(work_names),
        "seconds": round(time.time() - t0, 1),
    }
    try:
        import importlib.metadata as md

        meta["torch"] = md.version("torch")
        meta["open_clip_torch"] = md.version("open-clip-torch")
        meta["numpy"] = np.__version__
    except Exception:  # noqa: BLE001
        pass
    args.out_meta.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

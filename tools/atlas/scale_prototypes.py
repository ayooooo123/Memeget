#!/usr/bin/env python3
"""Embed clean Wikidata entity prompts into MobileCLIP-S2 text space for the scaled pack.

Only public Wikidata CC0 metadata is used (name/description/kind). No benchmark images,
labels or manifests are read, and no raw images are downloaded or uploaded.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from atlas_v2 import resolve_surface_conflicts
from encoders import get as get_encoder
from wikidata import Entry, load_entries


def prompt_for(entry: Entry, style: str = "kind") -> str:
    name = entry.name.strip()
    if style == "simple":
        return f"a photo of {name}"
    if style == "desc":
        description = entry.description.strip()
        if description:
            return f"{name}, {description}"
        return prompt_for(entry, "kind")
    if entry.kind == "person":
        return f"a photo of {name}"
    if entry.kind == "character":
        return f"a photo of {name}, a fictional character"
    if entry.kind == "work":
        return f"a poster or cover of {name}"
    if entry.kind == "format":
        return f"the internet meme {name}"
    if entry.kind == "brand":
        return f"the logo or brand {name}"
    return f"a photo of {name}"


def prompts_for(entry: Entry, style: str = "desc", *, lowercase: bool = False) -> list[str]:
    """Return one or more normalized prompts for an entity (supports multi-prompt ensembling)."""
    if style != "desc_ensemble":
        p = prompt_for(entry, style)
        return [p.lower() if lowercase else p]
    name = entry.name.strip()
    desc = entry.description.strip()
    p1 = f"{name}, {desc}" if desc else prompt_for(entry, "kind")
    if entry.kind == "person":
        p2 = f"a portrait photo of {name}" + (f", {desc}" if desc else "")
    elif entry.kind == "character":
        p2 = f"a scene of {name}" + (f", {desc}" if desc else ", fictional character")
    elif entry.kind == "work":
        p2 = f"a poster or screenshot of {name}" + (f", {desc}" if desc else "")
    elif entry.kind == "format":
        p2 = f"the internet meme {name}" + (f", {desc}" if desc else "")
    elif entry.kind == "brand":
        p2 = f"the brand or logo {name}" + (f", {desc}" if desc else "")
    else:
        p2 = f"a photo of {name}" + (f", {desc}" if desc else "")
    out = [p1] if p1 == p2 else [p1, p2]
    return [p.lower() for p in out] if lowercase else out


def embed_entries(
    entries: list[Entry],
    enc,
    *,
    style: str = "desc",
    reuse_by_key: dict[tuple[str, str], np.ndarray] | None = None,
) -> tuple[np.ndarray, int]:
    """Embed entries with optional multi-prompt averaging and prompt-keyed vector reuse."""
    lowercase = str(getattr(enc, "name", "")).startswith("siglip2")
    prompt_lists = [prompts_for(e, style, lowercase=lowercase) for e in entries]
    cache = reuse_by_key or {}
    reused = 0
    to_encode_texts: list[str] = []
    to_encode_slots: list[tuple[int, int]] = []  # (entry_idx, n_prompts)
    vecs = np.zeros((len(entries), int(enc.dim)), dtype=np.float32)
    for i, (e, plist) in enumerate(zip(entries, prompt_lists)):
        key = (e.qid, "\x1f".join(plist))
        hit = cache.get(key)
        if hit is not None and hit.shape == (int(enc.dim),):
            vecs[i] = hit
            reused += 1
        else:
            to_encode_slots.append((i, len(plist)))
            to_encode_texts.extend(plist)
    if to_encode_texts:
        raw = enc.embed_texts(to_encode_texts)
        pos = 0
        for i, count in to_encode_slots:
            if count == 1:
                v = raw[pos]
            else:
                v = raw[pos : pos + count].mean(axis=0)
                nrm = float(np.linalg.norm(v))
                if nrm > 0:
                    v = v / nrm
            vecs[i] = v
            pos += count
    return vecs, reused


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--entries", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prompt-style", choices=("simple", "kind", "desc", "desc_ensemble"), default="kind")
    ap.add_argument("--encoder", default="mobileclip_s2")
    ap.add_argument("--reuse-vecs", type=Path, default=None, help="Optional NPZ (ids, vecs, optional prompt_keys) to skip unchanged prompts")
    ap.add_argument("--reuse-prompts", type=Path, default=None, help="Optional JSONL ({id, prompt}) matching --reuse-vecs when prompt_keys is absent")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    entries = load_entries(args.entries)
    kept, dropped = resolve_surface_conflicts(entries)
    if args.limit and len(kept) > args.limit:
        kept = kept[: args.limit]
    enc = get_encoder(args.encoder)
    reuse_map: dict[tuple[str, str], np.ndarray] = {}
    if args.reuse_vecs and args.reuse_vecs.is_file():
        rz = np.load(args.reuse_vecs, allow_pickle=True)
        r_ids = [str(x) for x in rz["ids"]]
        r_vecs = np.asarray(rz["vecs"], dtype=np.float32)
        if "prompt_keys" in rz.files:
            r_keys = [str(x) for x in rz["prompt_keys"]]
            for qid, pk, v in zip(r_ids, r_keys, r_vecs):
                reuse_map[(qid, pk)] = v
        elif args.reuse_prompts and args.reuse_prompts.is_file():
            old_prompts = {}
            for line in args.reuse_prompts.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    old_prompts[str(obj["id"]).split(":", 1)[-1]] = str(obj.get("prompt") or obj.get("text") or "")
            for qid, v in zip(r_ids, r_vecs):
                p = old_prompts.get(qid)
                if p:
                    reuse_map[(qid, p)] = v
    print(json.dumps({"entries": len(entries), "kept": len(kept), "dropped": len(dropped), "style": args.prompt_style, "encoder": enc.name}), flush=True)
    t0 = time.time()
    lowercase = str(getattr(enc, "name", "")).startswith("siglip2")
    prompt_keys = ["\x1f".join(prompts_for(e, args.prompt_style, lowercase=lowercase)) for e in kept]
    vecs, reused = embed_entries(kept, enc, style=args.prompt_style, reuse_by_key=reuse_map)
    if vecs.shape != (len(kept), int(enc.dim)):
        raise SystemExit(f"bad vector shape {vecs.shape}")
    meta = {
        "encoder": enc.name,
        "dim": int(enc.dim),
        "prompt_style": args.prompt_style,
        "entries": len(kept),
        "reused": reused,
        "dropped_surface_conflicts": len(dropped),
        "seconds": round(time.time() - t0, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        ids=np.asarray([e.qid for e in kept]),
        vecs=vecs.astype(np.float32),
        prompt_keys=np.asarray(prompt_keys),
        meta=np.asarray(json.dumps(meta, sort_keys=True)),
    )
    print(json.dumps(meta, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

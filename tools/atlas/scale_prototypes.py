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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--entries", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prompt-style", choices=("simple", "kind", "desc"), default="kind")
    ap.add_argument("--encoder", default="mobileclip_s2")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    entries = load_entries(args.entries)
    kept, dropped = resolve_surface_conflicts(entries)
    if args.limit and len(kept) > args.limit:
        kept = kept[: args.limit]
    prompts = [prompt_for(e, args.prompt_style) for e in kept]
    print(json.dumps({"entries": len(entries), "kept": len(kept), "dropped": len(dropped), "style": args.prompt_style}), flush=True)
    enc = get_encoder(args.encoder)
    t0 = time.time()
    vecs = enc.embed_texts(prompts)
    if vecs.shape != (len(kept), 512):
        raise SystemExit(f"bad vector shape {vecs.shape}")
    meta = {
        "encoder": enc.name,
        "prompt_style": args.prompt_style,
        "entries": len(kept),
        "dropped_surface_conflicts": len(dropped),
        "seconds": round(time.time() - t0, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        ids=np.asarray([e.qid for e in kept]),
        vecs=vecs.astype(np.float32),
        meta=np.asarray(json.dumps(meta, sort_keys=True)),
    )
    print(json.dumps(meta, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

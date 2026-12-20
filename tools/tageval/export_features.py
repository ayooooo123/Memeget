"""Embed every manifest row once and export path-free training inputs for train_head.py / Colab.

    python export_features.py --manifest OUT/manifest.jsonl --encoder mobileclip_s2 --cache EMBDIR \
        --out features.npz [--tags-out tags.json] [--root-map OLD=NEW ...]

features.npz: ids (str), X (float16 [n,d], L2-normalized), split (str), encoder (str scalar).
tags.json:    compact {"ids":[...],"tags":[[...]],"split":[...]} for the same rows, in the same order.
comments.json (only with --comments-out): {"ids":[...],"comments":[[text,...]]}, the iFunny post comments. Raw
              user text that can name people; it is not anonymized, so keep it local unless the data owner approves.
Neither file contains images or paths. Rows whose image cannot be read are dropped (count printed).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "atlas"))
import encoders  # noqa: E402


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_root_map(items: Sequence[str]) -> list[tuple[str, str]]:
    out = []
    for item in items:
        old, sep, new = item.partition("=")
        if not sep or not old:
            raise ValueError(f"--root-map expects OLD=NEW, got {item!r}")
        out.append((old, new))
    return out


def remap(path: str, root_map: Sequence[tuple[str, str]]) -> str:
    for old, new in root_map:
        if path.startswith(old):
            return new + path[len(old) :]
    return path


def export(
    rows: Sequence[dict[str, Any]],
    encoder: encoders.Encoder,
    cache_dir: str | Path,
    out: str | Path,
    tags_out: str | Path | None = None,
    root_map: Sequence[tuple[str, str]] = (),
    batch: int = 32,
    comments_out: str | Path | None = None,
) -> dict[str, Any]:
    """Embed rows via the sqlite cache and write features.npz (+ tags.json); returns a summary dict."""
    paths = [remap(r["path"], root_map) for r in rows]
    vecs, kept = encoders.cached_image_embeddings(encoder, paths, Path(cache_dir), batch=batch)
    ids = [rows[i]["id"] for i in kept]
    split = [rows[i]["split"] for i in kept]
    np.savez(
        out,
        ids=np.array(ids, dtype=str),
        X=encoders.l2_normalize(vecs).astype(np.float16),
        split=np.array(split, dtype=str),
        encoder=np.array(encoder.name),
    )
    if tags_out is not None:
        doc = {"ids": ids, "tags": [list(rows[i].get("tags", [])) for i in kept], "split": split}
        Path(tags_out).write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    if comments_out is not None:
        doc = {"ids": ids, "comments": [[c["text"] for c in rows[i].get("comments", [])] for i in kept]}
        Path(comments_out).write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return {"rows": len(rows), "kept": len(kept), "dropped": len(rows) - len(kept), "dim": int(vecs.shape[1])}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--encoder", default="mobileclip_s2")
    ap.add_argument("--cache", required=True, help="embedding cache dir (sqlite per encoder)")
    ap.add_argument("--out", required=True, help="features.npz path")
    ap.add_argument("--tags-out", help="also write path-free {ids,tags,split} JSON for Colab")
    ap.add_argument("--comments-out", help="also write {ids,comments} JSON (raw user text; keep local)")
    ap.add_argument("--root-map", action="append", default=[], metavar="OLD=NEW", help="rewrite manifest path prefixes")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args(argv)
    summary = export(
        load_manifest(args.manifest), encoders.get(args.encoder), args.cache, args.out,
        args.tags_out, parse_root_map(args.root_map), args.batch, args.comments_out,
    )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())

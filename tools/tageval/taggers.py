"""Tag-eval taggers: score every vocab label for each image of a split and write top-k predictions JSONL.

CLI: taggers.py {zeroshot,knn,hybrid,head} --data OUT --encoder mobileclip_s2 --cache EMBDIR --split test
     --out P.jsonl [--k 10] [--alpha 0.5] [--head DIR] [--prompts label-prompts.json] [--root-map OLD=NEW ...]

Output rows: {"id": <manifest id>, "tags": [[label, score], ...]} sorted by score desc. Labels flagged `meta` in
vocab.json are never predicted (they never appear in manifest `tags`). Images that fail to embed get an empty list.
Scoring helpers are numpy-only; encoders and torch load lazily inside `main`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "atlas"))
from labels import norm_label  # noqa: E402

DEFAULT_PROMPTS = Path(__file__).resolve().parents[2] / "native/app/src/main/assets/knowledge/label-prompts.json"
FALLBACK_PROMPT = "a meme of {label}"
TAGGERS = ("zeroshot", "knn", "hybrid", "head")


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def candidate_labels(vocab: Mapping) -> list[str]:
    """Predictable labels of a vocab.json document, in file order: every label not flagged meta."""
    return [row["label"] for row in vocab["labels"] if "meta" not in row.get("flags", ())]


def parse_root_map(item: str) -> tuple[str, str]:
    """'OLD=NEW' -> (OLD, NEW) with trailing slashes stripped; splits on the first '='."""
    old, sep, new = item.partition("=")
    if not sep or not old:
        raise argparse.ArgumentTypeError(f"--root-map expects OLD=NEW, got {item!r}")
    return old.rstrip("/"), new.rstrip("/")


def remap_path(path: str, root_map: Sequence[tuple[str, str]]) -> str:
    """Rewrite the first matching OLD prefix (whole path components only) to NEW."""
    for old, new in root_map:
        if path == old or path.startswith(old + "/"):
            return new + path[len(old):]
    return path


def load_prompt_map(path: Path) -> dict[str, str]:
    """norm_label(label) -> prompt from the app's label-prompts.json; first entry wins on collisions."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    out: dict[str, str] = {}
    for row in doc.get("labels", ()):
        prompt = (row.get("prompt") or "").strip()
        if prompt:
            out.setdefault(norm_label(row.get("label", "")), prompt)
    return out


def prompt_for(label: str, prompt_map: Mapping[str, str]) -> str:
    return prompt_map.get(norm_label(label)) or FALLBACK_PROMPT.format(label=label)


def tag_ids(rows: Iterable[Mapping], index: Mapping[str, int]) -> list[list[int]]:
    """Per manifest row: label ids of its `tags` that are in `index` (deduped, order kept)."""
    return [list(dict.fromkeys(index[t] for t in row.get("tags", ()) if t in index)) for row in rows]


def predict_from_scores(scores: np.ndarray, label_names: Sequence[str], ids: Sequence[str], k: int) -> list[dict]:
    """Top-k finite scores per row as prediction rows; non-finite entries are abstentions (never emitted).
    Ties break toward the lower label index so output is deterministic."""
    scores = np.asarray(scores)
    if scores.shape != (len(ids), len(label_names)):
        raise ValueError(f"scores shape {scores.shape} != ({len(ids)}, {len(label_names)})")
    if k < 1:
        raise ValueError("k must be >= 1")
    out = []
    for rid, row in zip(ids, scores):
        idx = np.flatnonzero(np.isfinite(row))
        if idx.size > k:
            # Keep every entry tied with the k-th best so the tie-break below sees them all.
            kth = np.partition(row[idx], idx.size - k)[idx.size - k]
            idx = idx[row[idx] >= kth]
        order = idx[np.lexsort((idx, -row[idx]))][:k]
        out.append({"id": rid, "tags": [[label_names[j], float(row[j])] for j in order]})
    return out


def write_predictions(rows: Iterable[Mapping], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _embed(encoder, rows: Sequence[Mapping], root_map, cache: Path, batch: int) -> tuple[np.ndarray, np.ndarray]:
    """(vectors, row positions that embedded) for manifest rows, via the shared sqlite cache."""
    import encoders

    paths = [remap_path(r["path"], root_map) for r in rows]
    vecs, kept = encoders.cached_image_embeddings(encoder, paths, cache, batch=batch)
    return encoders.l2_normalize(vecs), np.asarray(kept, dtype=np.int64)


def _text_scores(encoder, query: np.ndarray, labels: Sequence[str], prompt_map: Mapping[str, str],
                 chunk: int = 256) -> np.ndarray:
    import bench
    import encoders

    if not getattr(encoder, "has_text", False):
        raise SystemExit(f"encoder {encoder.name} has no text tower; zeroshot/hybrid need one")
    prompts = [prompt_for(label, prompt_map) for label in labels]
    label_vecs = np.concatenate([encoders.l2_normalize(encoder.embed_texts(prompts[i:i + chunk]))
                                 for i in range(0, len(prompts), chunk)])
    return bench.zeroshot_scores(query, label_vecs)


def _head_scores(head_dir: Path, query: np.ndarray, encoder_name: str) -> tuple[np.ndarray, list[str]]:
    """Sigmoid scores of the train_head.py head and its label order (head.json['labels'])."""
    import torch

    meta = json.loads((head_dir / "head.json").read_text(encoding="utf-8"))
    if meta.get("encoder") not in (None, encoder_name):
        raise SystemExit(f"head was trained on {meta['encoder']!r}, not {encoder_name!r}")
    obj = torch.load(head_dir / "head.pt", map_location="cpu", weights_only=False)
    model = obj if isinstance(obj, torch.nn.Module) else _module_from_state(obj, torch)
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(np.ascontiguousarray(query, dtype=np.float32)))
    return torch.sigmoid(logits).numpy().astype(np.float32), list(meta["labels"])


def _module_from_state(obj, torch):
    """Linear stack (ReLU between layers) from a state_dict, or a dict holding one under 'state_dict'."""
    state = obj.get("state_dict", obj)
    weights = [k for k, v in state.items() if k.endswith("weight") and v.ndim == 2]
    if not weights:
        raise SystemExit("head.pt holds no Linear weights")
    layers: list = []
    for i, key in enumerate(weights):
        w = state[key]
        lin = torch.nn.Linear(w.shape[1], w.shape[0], bias=key[:-len("weight")] + "bias" in state)
        lin.weight.data.copy_(w)
        if lin.bias is not None:
            lin.bias.data.copy_(state[key[:-len("weight")] + "bias"])
        layers += [lin] if i == len(weights) - 1 else [lin, torch.nn.ReLU()]
    return torch.nn.Sequential(*layers)


def main(argv: Sequence[str] | None = None) -> None:
    import encoders

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tagger", choices=TAGGERS)
    ap.add_argument("--data", type=Path, required=True, help="build.py output dir (vocab.json, manifest.jsonl)")
    ap.add_argument("--encoder", default="mobileclip_s2")
    ap.add_argument("--cache", type=Path, default=encoders.CACHE_HOME, help="embedding cache dir")
    ap.add_argument("--split", default="test", choices=("train", "val", "test"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=10, help="tags emitted per image")
    ap.add_argument("--knn-k", type=int, default=3, help="neighbours averaged per label")
    ap.add_argument("--alpha", type=float, default=0.5, help="hybrid weight on knn")
    ap.add_argument("--prompts", type=Path, default=None, help=f"label-prompts.json (default {DEFAULT_PROMPTS})")
    ap.add_argument("--head", type=Path, default=None, help="dir holding head.pt + head.json (head tagger)")
    ap.add_argument("--root-map", type=parse_root_map, action="append", default=[], metavar="OLD=NEW")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args(argv)
    if args.tagger == "head" and args.head is None:
        ap.error("head tagger needs --head")

    vocab = json.loads((args.data / "vocab.json").read_text(encoding="utf-8"))
    labels = candidate_labels(vocab)
    index = {label: i for i, label in enumerate(labels)}
    manifest = load_jsonl(args.data / "manifest.jsonl")
    target = [r for r in manifest if r["split"] == args.split]
    ids = [r["id"] for r in target]
    encoder = encoders.get(args.encoder)
    q_vecs, q_kept = _embed(encoder, target, args.root_map, args.cache, args.batch)
    print(f"{args.split}: {q_kept.size}/{len(target)} images embedded with {encoder.name}", file=sys.stderr)

    names = labels
    if args.tagger == "head":
        scores, names = _head_scores(args.head, q_vecs, encoder.name)
        known = set(labels)
        scores[:, [j for j, n in enumerate(names) if n not in known]] = -np.inf
    else:
        import bench

        knn = zs = None
        if args.tagger in ("knn", "hybrid"):
            train = [r for r in manifest if r["split"] == "train" and any(t in index for t in r.get("tags", ()))]
            g_vecs, g_kept = _embed(encoder, train, args.root_map, args.cache, args.batch)
            g_ids = tag_ids([train[i] for i in g_kept.tolist()], index)
            print(f"train gallery: {g_kept.size}/{len(train)} tagged images", file=sys.stderr)
            knn = bench.knn_class_scores(q_vecs, g_vecs, g_ids, len(labels), k=args.knn_k)
        if args.tagger in ("zeroshot", "hybrid"):
            prompts = args.prompts or (DEFAULT_PROMPTS if DEFAULT_PROMPTS.exists() else None)
            zs = _text_scores(encoder, q_vecs, labels, load_prompt_map(prompts) if prompts else {})
        if args.tagger == "hybrid":
            scores = bench.hybrid_scores(knn, zs, args.alpha)
        else:
            scores = knn if knn is not None else zs

    full = np.full((len(target), len(names)), -np.inf, dtype=np.float32)
    full[q_kept] = scores
    rows = predict_from_scores(full, names, ids, args.k)
    write_predictions(rows, args.out)
    print(f"wrote {len(rows)} rows to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()

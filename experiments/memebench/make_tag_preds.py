"""Score a MemeBench tag head on one half's fixture items from the stock S2 vectors.

  make_tag_preds.py HEAD_DIR DATA HALF OUT.jsonl [--k 5] [--threshold 0.0] [--vocab VOCAB.json]

HEAD_DIR holds head.json and head.pt in the memeget-tag-head format (linear or mlp). DATA holds manifest.jsonl,
features.npz and bench-coco.npz. --vocab defaults to DATA/vocab.json and supplies tag categories (else "topic").
Writes one JSONL row per fixture item:
  {"id": ..., "tags": [[label, score, category], ...]}
sorted by score descending, at most --k entries with score >= --threshold.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load_head(head_dir: Path):
    import torch

    meta = json.loads((head_dir / "head.json").read_text(encoding="utf-8"))
    dim = int(meta["dim"])
    n_labels = len(meta["labels"])
    arch = meta["arch"]
    if arch == "linear":
        model = torch.nn.Linear(dim, n_labels)
    elif arch == "mlp":
        hidden = int(meta.get("hidden") or 1024)
        model = torch.nn.Sequential(
            torch.nn.Linear(dim, hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(hidden, n_labels),
        )
    else:
        raise SystemExit(f"unknown head arch: {arch}")
    state = torch.load(head_dir / "head.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("head", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("half", choices=["dev", "test"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=0.0)
    ap.add_argument("--vocab", type=Path)
    a = ap.parse_args()

    cat = {}
    vocab_path = a.vocab or (a.data / "vocab.json")
    if vocab_path.is_file():
        doc = json.loads(vocab_path.read_text(encoding="utf-8"))
        cat = {e["label"]: e.get("category", "topic") for e in doc["labels"]}

    split = {"dev": "val", "test": "test"}[a.half]
    memes = [json.loads(line) for line in open(a.data / "manifest.jsonl", encoding="utf-8") if line.strip()]
    memes = [r for r in memes if r["split"] == split]
    with np.load(a.data / "features.npz", allow_pickle=True) as z:
        feat_ids = z["ids"]
        feat_x = z["X"]
        row = {str(i): n for n, i in enumerate(feat_ids)}
        x_memes = np.asarray([feat_x[row[r["id"]]] for r in memes], dtype=np.float32)
    with np.load(a.data / "bench-coco.npz", allow_pickle=True) as z:
        coco_ids = [int(x) for x in z["ids"]]
        parity = 0 if a.half == "dev" else 1
        photos = [i for i, cid in enumerate(coco_ids) if cid % 2 == parity]
        x_photos = np.asarray(z["image"][photos], dtype=np.float32)

    ids = [r["id"] for r in memes] + [f"coco:{coco_ids[i]}" for i in photos]
    x = np.concatenate([x_memes, x_photos], axis=0)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    model, meta = load_head(a.head)
    labels = meta["labels"]
    import torch

    with torch.no_grad():
        scores = torch.sigmoid(model(torch.from_numpy(x))).numpy()

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for i, mid in enumerate(ids):
            s = scores[i]
            order = np.argsort(-s)[: a.k]
            tags = []
            for j in order:
                score = float(s[j])
                if score < a.threshold:
                    break
                label = str(labels[j])
                tags.append([label, round(score, 6), cat.get(label, "topic")])
            f.write(json.dumps({"id": mid, "tags": tags}, ensure_ascii=False) + "\n")
    print("tag_preds", a.half, len(ids), "items k=", a.k, "threshold=", a.threshold)


if __name__ == "__main__":
    main()

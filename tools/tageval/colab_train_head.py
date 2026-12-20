#!/usr/bin/env -S colab run --gpu T4 --timeout 3600
"""Self-contained multi-label tag head trainer (numpy + torch + stdlib only).

This single file is the training core: `train_head.py` imports it for local runs, and it runs as-is on a fresh
Colab VM (torch/numpy are preinstalled there), e.g. `colab run --gpu T4 colab_train_head.py --dir /content/data`.
It never touches images or image paths; inputs live in --dir (default: cwd):
- features.npz  from export_features.py: ids (str), X float16 [n,d] L2-normalized, split (str), optional encoder
- tags.json     from export_features.py --tags-out: {"ids":[...],"tags":[[...]],"split":[...]} (a manifest.jsonl also works)
- vocab.json    from build.py: label order = vocab order
Outputs in --out (default: --dir): head.pt (state_dict), head.json, predictions.jsonl for --predict-split.

head.pt layout: linear -> nn.Linear(d, L); mlp -> nn.Sequential(Linear(d, h), ReLU, Dropout, Linear(h, L)).
Scores are logits over L2-normalized float32 features; sigmoid gives the probabilities written to predictions.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

HEAD_FORMAT = "memeget-tag-head"


# ---------------------------------------------------------------- metrics (numpy)
def average_precision(scores: np.ndarray, y: np.ndarray) -> float:
    """AP = mean precision at the rank of each positive (stable sort, desc). NaN when no positives."""
    hit = np.asarray(y)[np.argsort(-np.asarray(scores), kind="stable")] > 0
    npos = int(hit.sum())
    if npos == 0:
        return float("nan")
    prec = np.cumsum(hit) / np.arange(1, hit.size + 1)
    return float(prec[hit].sum() / npos)


def macro_map(scores: np.ndarray, y: np.ndarray, min_pos: int = 1) -> float:
    """Mean AP over labels (columns) with >= min_pos positives; NaN when no label qualifies."""
    cols = np.flatnonzero((np.asarray(y) > 0).sum(axis=0) >= min_pos)
    if cols.size == 0:
        return float("nan")
    return float(np.mean([average_precision(scores[:, j], y[:, j]) for j in cols]))


# ---------------------------------------------------------------- inputs
def load_features(path: str | Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        out = {
            "ids": [str(i) for i in z["ids"]],
            "X": z["X"].astype(np.float32),
            "split": [str(s) for s in z["split"]] if "split" in z.files else None,
            "encoder": str(z["encoder"]) if "encoder" in z.files else None,
        }
    return out


def load_tags(path: str | Path) -> dict[str, tuple[list[str], str | None]]:
    """id -> (tags, split) from a compact tags.json ({ids,tags,split}) or a manifest.jsonl."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        doc = None  # JSONL: several objects
    if isinstance(doc, dict) and "ids" in doc:
        splits = doc.get("split") or [None] * len(doc["ids"])
        return {i: (list(t), s) for i, t, s in zip(doc["ids"], doc["tags"], splits)}
    out = {}
    for line in text.splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["id"]] = (list(row.get("tags", [])), row.get("split"))
    return out


def load_vocab_labels(path: str | Path) -> list[str]:
    return [e["label"] for e in json.loads(Path(path).read_text(encoding="utf-8"))["labels"]]


def label_matrix(ids: Sequence[str], tags: dict[str, tuple[list[str], Any]], labels: Sequence[str]) -> np.ndarray:
    """[n, L] float32 0/1 targets; ids without tags and tags outside the vocab contribute nothing."""
    col = {l: j for j, l in enumerate(labels)}
    y = np.zeros((len(ids), len(labels)), dtype=np.float32)
    for i, rid in enumerate(ids):
        for t in tags.get(rid, ((), None))[0]:
            j = col.get(t)
            if j is not None:
                y[i, j] = 1.0
    return y


# ---------------------------------------------------------------- model + loss (torch, lazy)
def asl_loss(logits, targets, gamma_neg: float = 4.0, gamma_pos: float = 0.0, clip: float = 0.05):
    """Asymmetric loss (Ridnik et al. 2021), summed over labels and averaged over the batch.

    With gamma_neg = gamma_pos = 0 and clip = 0 it equals BCE-with-logits (sum over labels, mean over rows).
    """
    import torch
    import torch.nn.functional as F

    p = torch.sigmoid(logits)
    log_pos = F.logsigmoid(logits)
    if clip > 0:  # probability shifting: easy negatives (p < clip) contribute nothing
        p_neg = (1 - p + clip).clamp(max=1)
        log_neg = torch.log(p_neg)
    else:
        p_neg = 1 - p
        log_neg = F.logsigmoid(-logits)
    loss = targets * log_pos + (1 - targets) * log_neg
    if gamma_neg > 0 or gamma_pos > 0:
        with torch.no_grad():  # focusing weights are treated as constants, as in the reference implementation
            pt = targets * p + (1 - targets) * p_neg
            w = torch.pow(1 - pt, targets * gamma_pos + (1 - targets) * gamma_neg)
        loss = loss * w
    return -loss.sum() / logits.shape[0]


def build_head(dim: int, n_labels: int, arch: str = "linear", hidden: int = 1024, dropout: float = 0.2):
    import torch.nn as nn

    if arch == "linear":
        return nn.Linear(dim, n_labels)
    if arch == "mlp":
        return nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_labels))
    raise ValueError(f"unknown arch {arch!r}; expected linear or mlp")


def resolve_device(name: str) -> str:
    import torch

    if name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if torch.backends.mps.is_available() else "cpu"
    return name


def _scores(model, X: np.ndarray, device: str, batch: int = 4096) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(np.ascontiguousarray(X[i : i + batch], dtype=np.float32)).to(device)
            out.append(torch.sigmoid(model(xb)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float32)


def train(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    *,
    arch: str = "linear",
    hidden: int = 1024,
    dropout: float = 0.2,
    epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch: int = 256,
    patience: int = 5,
    seed: int = 0,
    device: str = "cpu",
    gamma_neg: float = 4.0,
    gamma_pos: float = 0.0,
    clip: float = 0.05,
    log=print,
):
    """Train with AdamW + ASL; early-stop on val macro mAP; returns (best model on CPU, metrics dict)."""
    import torch

    if len(X_val) == 0 or not (Y_val > 0).any():
        raise ValueError("early stopping needs val rows with at least one positive label")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_head(X_train.shape[1], Y_train.shape[1], arch, hidden, dropout)
    last = model if arch == "linear" else model[-1]
    with torch.no_grad():  # start at the label prior so rare labels are not swamped early
        prior = np.clip(Y_train.mean(axis=0), 1e-4, 1 - 1e-4)
        last.bias.copy_(torch.from_numpy(np.log(prior / (1 - prior)).astype(np.float32)))
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    xt = torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float32)).to(device)
    yt = torch.from_numpy(np.ascontiguousarray(Y_train, dtype=np.float32)).to(device)
    gen = torch.Generator().manual_seed(seed)
    best_map, best_epoch, best_state, stale, epoch = -1.0, 0, None, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for idx in torch.randperm(len(xt), generator=gen).split(batch):
            idx = idx.to(device)
            loss = asl_loss(model(xt[idx]), yt[idx], gamma_neg, gamma_pos, clip)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        val_map = macro_map(_scores(model, X_val, device), Y_val)
        log(f"epoch {epoch} loss {total / max(len(xt), 1):.4f} val_map {val_map:.4f} ({time.time() - t0:.1f}s)")
        if val_map > best_map:
            best_map, best_epoch, stale = val_map, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    model.cpu().eval()
    return model, {"val_map": best_map, "epochs": epoch, "best_epoch": best_epoch}


# ---------------------------------------------------------------- outputs
def predict_rows(scores: np.ndarray, ids: Sequence[str], labels: Sequence[str], k: int = 10, min_score: float = 0.0):
    """Contract section 2 rows: {"id", "tags": [[label, score], ...]} sorted by score desc, at most k tags."""
    k = min(k, len(labels))
    for rid, s in zip(ids, scores):
        top = np.argsort(-s, kind="stable")[:k]
        yield {"id": rid, "tags": [[labels[j], round(float(s[j]), 6)] for j in top if s[j] >= min_score]}


def write_predictions(path: str | Path, rows) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
            n += 1
    return n


def save_head(out_dir: str | Path, model, meta: dict[str, Any]) -> Path:
    """Write head.pt (state_dict) and head.json (meta: labels, encoder, dim, arch, hidden, metrics, ...)."""
    import torch

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "head.pt")
    (out / "head.json").write_text(json.dumps({"format": HEAD_FORMAT, "version": 1, **meta}, indent=1), encoding="utf-8")
    return out / "head.json"


def load_head(path: str | Path):
    """(model in eval mode on CPU, meta) from a head dir or a head.json path; head.pt sits beside head.json."""
    import torch

    p = Path(path)
    meta_path = p / "head.json" if p.is_dir() else p
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model = build_head(meta["dim"], len(meta["labels"]), meta["arch"], meta.get("hidden") or 0)
    model.load_state_dict(torch.load(meta_path.with_name("head.pt"), map_location="cpu", weights_only=True))
    return model.eval(), meta


# ---------------------------------------------------------------- CLI
def build_parser(default_device: str, colab: bool) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    if colab:
        ap.add_argument("--dir", default=".", help="folder with features.npz, tags.json, vocab.json")
    ap.add_argument("--features", help="features.npz (default: DIR/features.npz)" if colab else "features.npz", required=not colab)
    ap.add_argument("--tags", help="tags.json or manifest.jsonl", required=not colab)
    ap.add_argument("--vocab", help="vocab.json", required=not colab)
    ap.add_argument("--out", required=not colab, help="output dir for head.pt, head.json, predictions.jsonl")
    ap.add_argument("--encoder", help="encoder name recorded in head.json (default: from features.npz)")
    ap.add_argument("--arch", choices=("linear", "mlp"), default="linear")
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gamma-neg", type=float, default=4.0)
    ap.add_argument("--gamma-pos", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=0.05)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default=default_device)
    ap.add_argument("--predict-split", default="test", help="split to write predictions for ('' to skip)")
    ap.add_argument("--pred-out", help="predictions path (default: OUT/predictions.jsonl)")
    ap.add_argument("--k", type=int, default=10, help="max tags per prediction row")
    ap.add_argument("--min-score", type=float, default=0.0, help="drop predicted tags below this probability")
    return ap


def run(args: argparse.Namespace) -> dict[str, Any]:
    base = Path(getattr(args, "dir", None) or ".")
    feats = load_features(args.features or base / "features.npz")
    tags = load_tags(args.tags or base / "tags.json")
    labels = load_vocab_labels(args.vocab or base / "vocab.json")
    out = Path(args.out or base)
    ids, X = feats["ids"], feats["X"]
    split = np.array(feats["split"] or [tags.get(i, ((), None))[1] for i in ids])
    Y = label_matrix(ids, tags, labels)
    tr, va = split == "train", split == "val"
    device = resolve_device(args.device)
    print(f"{len(ids)} rows ({int(tr.sum())} train, {int(va.sum())} val), {len(labels)} labels, dim {X.shape[1]}, device {device}")
    model, metrics = train(
        X[tr], Y[tr], X[va], Y[va], arch=args.arch, hidden=args.hidden, dropout=args.dropout, epochs=args.epochs,
        lr=args.lr, weight_decay=args.weight_decay, batch=args.batch, patience=args.patience, seed=args.seed,
        device=device, gamma_neg=args.gamma_neg, gamma_pos=args.gamma_pos, clip=args.clip,
    )
    meta = {
        "labels": labels,
        "encoder": args.encoder or feats["encoder"],
        "dim": int(X.shape[1]),
        "arch": args.arch,
        "hidden": args.hidden if args.arch == "mlp" else None,
        "metrics": metrics,
        "train": {"rows": int(tr.sum()), "lr": args.lr, "weight_decay": args.weight_decay, "batch": args.batch,
                  "seed": args.seed, "loss": {"gamma_neg": args.gamma_neg, "gamma_pos": args.gamma_pos, "clip": args.clip}},
    }
    save_head(out, model, meta)
    summary = {"out": str(out), **metrics}
    if args.predict_split:
        sel = np.flatnonzero(split == args.predict_split)
        scores = _scores(model, X[sel], "cpu") if sel.size else np.zeros((0, len(labels)), np.float32)
        pred_path = Path(args.pred_out or out / "predictions.jsonl")
        summary["predictions"] = write_predictions(
            pred_path, predict_rows(scores, [ids[i] for i in sel], labels, args.k, args.min_score))
    print(json.dumps(summary))
    return summary


def main(argv: Sequence[str] | None = None, default_device: str = "auto", colab: bool = True) -> int:
    run(build_parser(default_device, colab).parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())

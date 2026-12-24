#!/usr/bin/env python3
"""Fail-closed open-set identity gate calibration for Atlas pack scores.

A gate accepts a query only when the top-1 prototype score and the top-1/top-2 margin
both clear fixed thresholds. Thresholds are chosen on the calibration split (dev) to
maximize known coverage subject to known top-1 precision >= target and unknown
false-accept rate <= max_unknown_far. If no gate satisfies both constraints, the gate
fails closed (thresholds = +inf) instead of guessing.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import unicodedata

import numpy as np

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _normalize_name(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    text = _NON_ALNUM.sub(" ", text.lower()).strip()
    if text.startswith("the "):
        text = text[4:].strip()
    return " ".join(text.split())


@dataclass(frozen=True)
class Gate:
    score_min: float
    margin_min: float

    def accepts(self, top1: float, margin: float) -> bool:
        return top1 >= self.score_min and margin >= self.margin_min

    def to_dict(self) -> dict:
        def encode(value: float) -> float | None:
            return None if math.isinf(value) else float(value)

        fail_closed = (math.isinf(self.score_min) and self.score_min > 0) or (
            math.isinf(self.margin_min) and self.margin_min > 0
        )
        return {
            "score_min": encode(self.score_min),
            "margin_min": encode(self.margin_min),
            "fail_closed": bool(fail_closed),
        }


def gold_matches(pred_name: str, gold: dict) -> bool:
    pred = _normalize_name(pred_name)
    names = [gold.get("entity_name", "")] + list(gold.get("aliases") or [])
    return any(pred and pred == _normalize_name(name) for name in names)


def _item_values(rows: list[dict], scores: np.ndarray, names: list[str], split: str) -> dict[str, np.ndarray]:
    idx = [i for i, row in enumerate(rows) if row.get("split") == split]
    if not idx:
        raise ValueError(f"no rows for split {split!r}")
    if scores.shape[0] != len(rows) or scores.shape[1] != len(names):
        raise ValueError("scores shape must be (len(rows), len(names))")
    if not names:
        raise ValueError("names must not be empty")
    sub = np.asarray(scores[idx], dtype=np.float64)
    # Stable top-2 selection makes ties deterministic and never depends on input order.
    top1_idx = np.argmax(sub, axis=1)
    if sub.shape[1] > 1:
        top2_idx = np.argsort(-sub, axis=1, kind="stable")[:, 1]
    else:
        top2_idx = top1_idx
    top1 = sub[np.arange(len(idx)), top1_idx]
    top2 = sub[np.arange(len(idx)), top2_idx]
    margin = np.where(sub.shape[1] > 1, top1 - top2, np.inf)
    return {
        "idx": np.asarray(idx),
        "known": np.asarray([bool(rows[i].get("known")) for i in idx]),
        "correct": np.asarray(
            [bool(rows[i].get("known")) and gold_matches(names[int(top1_idx[j])], rows[i]["gold"]) for j, i in enumerate(idx)]
        ),
        "top1": top1,
        "margin": margin,
    }


def _score_gate(values: dict[str, np.ndarray], gate: Gate) -> dict:
    accepted = (values["top1"] >= gate.score_min) & (values["margin"] >= gate.margin_min)
    known = values["known"]
    unknown = ~known
    known_accepted = int(np.sum(accepted & known))
    correct_accepted = int(np.sum(accepted & known & values["correct"]))
    unknown_total = int(np.sum(unknown))
    unknown_accepted = int(np.sum(accepted & unknown))
    known_total = int(np.sum(known))
    return {
        "known_n": known_total,
        "known_accepted": known_accepted,
        "known_correct_accepted": correct_accepted,
        "coverage": known_accepted / known_total if known_total else 0.0,
        "precision": correct_accepted / known_accepted if known_accepted else 0.0,
        "unknown_n": unknown_total,
        "unknown_accepted": unknown_accepted,
        "unknown_far": unknown_accepted / unknown_total if unknown_total else 0.0,
        "accepted_total": known_accepted + unknown_accepted,
    }


def evaluate_gate(rows: list[dict], scores: np.ndarray, names: list[str], gate: Gate, *, split: str) -> dict:
    return _score_gate(_item_values(rows, scores, names, split), gate)


def stratified_kfold_indices(
    known_mask: np.ndarray,
    *,
    n_folds: int = 5,
    seed: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic stratified K-fold splits preserving known/unknown balance."""
    known_mask = np.asarray(known_mask, dtype=bool)
    n = len(known_mask)
    if n_folds < 2 or n < n_folds:
        raise ValueError(f"invalid n_folds={n_folds} for n={n}")
    rng = np.random.default_rng(int(seed))
    k_idx = np.flatnonzero(known_mask).copy()
    u_idx = np.flatnonzero(~known_mask).copy()
    rng.shuffle(k_idx)
    rng.shuffle(u_idx)
    k_parts = np.array_split(k_idx, n_folds)
    u_parts = np.array_split(u_idx, n_folds)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    all_idx = np.arange(n)
    for f in range(n_folds):
        val = np.sort(np.concatenate([k_parts[f], u_parts[f]]))
        val_mask = np.zeros(n, dtype=bool)
        val_mask[val] = True
        tr = all_idx[~val_mask]
        folds.append((tr, val))
    return folds


def _score_confidence_features(scores: np.ndarray) -> np.ndarray:
    """Scale-free per-query features for open-set confidence calibration."""
    s = np.asarray(scores, dtype=np.float64)
    n, m = s.shape
    if m < 2:
        raise ValueError("confidence features require at least 2 entities")
    k5 = min(5, m)
    part = np.partition(s, m - k5, axis=1)[:, m - k5 :]
    top5 = np.sort(part, axis=1)[:, ::-1]
    top1 = top5[:, 0]
    top2 = top5[:, 1]
    top5_v = top5[:, -1]
    mu = s.mean(axis=1)
    sd = s.std(axis=1) + 1e-6
    margin = top1 - top2
    z1 = (top1 - mu) / sd
    z_margin = margin / sd
    gap15 = top1 - top5_v
    return np.column_stack([top1, margin, z1, z_margin, gap15])


def _fit_logistic_l2(X: np.ndarray, y: np.ndarray, *, l2: float = 1.0, max_iter: int = 40) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Compact deterministic L2-regularized logistic regression via IRLS/Newton steps."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Z = (X - mu) / sd
    d = Z.shape[1]
    w = np.zeros(d + 1, dtype=np.float64)
    Z1 = np.hstack([Z, np.ones((len(Z), 1), dtype=np.float64)])
    reg = np.diag([l2] * d + [1e-4])
    for _ in range(max_iter):
        logits = np.clip(Z1 @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        grad = Z1.T @ (p - y) + reg @ w
        wt = np.maximum(p * (1.0 - p), 1e-6)
        H = (Z1.T * wt) @ Z1 + reg
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        w -= step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return w[:-1], float(w[-1]), mu, sd


@dataclass(frozen=True)
class ConfidenceCalibrator:
    weights: tuple[float, ...]
    bias: float
    feat_mean: tuple[float, ...]
    feat_std: tuple[float, ...]
    threshold: float

    def predict_proba(self, scores: np.ndarray, extra_features: np.ndarray | None = None) -> np.ndarray:
        X = _score_confidence_features(scores)
        if extra_features is not None:
            X = np.hstack([X, np.asarray(extra_features, dtype=np.float64)])
        mu = np.asarray(self.feat_mean, dtype=np.float64)
        sd = np.asarray(self.feat_std, dtype=np.float64)
        w = np.asarray(self.weights, dtype=np.float64)
        logits = np.clip(((X - mu) / sd) @ w + self.bias, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-logits))

    def to_dict(self) -> dict:
        return {
            "weights": list(self.weights),
            "bias": self.bias,
            "feat_mean": list(self.feat_mean),
            "feat_std": list(self.feat_std),
            "threshold": self.threshold if math.isfinite(self.threshold) else None,
            "fail_closed": not math.isfinite(self.threshold),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ConfidenceCalibrator":
        raw_t = data.get("threshold")
        tau = float("inf") if (raw_t is None or data.get("fail_closed")) else float(raw_t)
        return cls(
            weights=tuple(float(x) for x in data["weights"]),
            bias=float(data["bias"]),
            feat_mean=tuple(float(x) for x in data["feat_mean"]),
            feat_std=tuple(float(x) for x in data["feat_std"]),
            threshold=tau,
        )


def _pick_prob_threshold(
    probs: np.ndarray,
    known: np.ndarray,
    correct: np.ndarray,
    *,
    target_precision: float = 0.90,
    max_unknown_far: float = 0.10,
    min_accepted: int | None = None,
    epsilon: float = 1e-12,
) -> float:
    best_tau = float("inf")
    best_key = None
    n_k = int(np.sum(known))
    n_u = int(np.sum(~known))
    req_acc = int(min_accepted) if min_accepted is not None else (3 if n_k >= 10 else 1)
    for tau in np.unique(probs):
        acc = probs >= tau
        k_acc = int(np.sum(acc & known))
        if k_acc < req_acc:
            continue
        k_ok = int(np.sum(acc & known & correct))
        prec = k_ok / k_acc
        far = int(np.sum(acc & ~known)) / n_u if n_u else 0.0
        if prec + epsilon < target_precision or far > max_unknown_far + epsilon:
            continue
        key = (k_acc, prec, -far, -float(tau))
        if best_key is None or key > best_key:
            best_key = key
            best_tau = float(tau)
    return best_tau


def calibrate_confidence_oof(
    rows: list[dict],
    scores: np.ndarray,
    names: list[str],
    *,
    split: str = "dev",
    extra_features: np.ndarray | None = None,
    n_folds: int = 5,
    seed: int = 0,
    l2: float = 2.0,
    target_precision: float = 0.90,
    max_unknown_far: float = 0.10,
) -> tuple[ConfidenceCalibrator, dict]:
    """Fit a scale-free confidence calibrator with stratified K-fold OOF threshold selection."""
    idx = [i for i, r in enumerate(rows) if r.get("split") == split]
    sub_rows = [rows[i] for i in idx]
    sub_scores = np.asarray(scores, dtype=np.float64)[idx]
    sub_extra = None if extra_features is None else np.asarray(extra_features, dtype=np.float64)[idx]
    vals = _item_values(sub_rows, sub_scores, names, split)
    X = _score_confidence_features(sub_scores)
    if sub_extra is not None:
        X = np.hstack([X, sub_extra])
    known = vals["known"]
    correct = vals["correct"]
    y = (known & correct).astype(np.float64)
    if int(np.sum(known)) == 0 or int(np.sum(~known)) == 0 or int(np.sum(y)) == 0:
        cal = ConfidenceCalibrator(tuple([0.0] * X.shape[1]), 0.0, tuple([0.0] * X.shape[1]), tuple([1.0] * X.shape[1]), float("inf"))
        return cal, _score_gate(vals, Gate(float("inf"), float("inf")))

    folds = stratified_kfold_indices(known, n_folds=n_folds, seed=seed)
    oof_probs = np.zeros(len(sub_rows), dtype=np.float64)
    for tr, va in folds:
        if int(np.sum(y[tr])) == 0 or int(np.sum(y[tr])) == len(tr):
            oof_probs[va] = float(np.mean(y[tr]))
            continue
        w, b, mu, sd = _fit_logistic_l2(X[tr], y[tr], l2=l2)
        logits = np.clip(((X[va] - mu) / sd) @ w + b, -30.0, 30.0)
        oof_probs[va] = 1.0 / (1.0 + np.exp(-logits))

    # Threshold chosen strictly on out-of-fold probabilities to prevent in-sample overfitting.
    tau = _pick_prob_threshold(oof_probs, known, correct, target_precision=target_precision, max_unknown_far=max_unknown_far)
    oof_acc = oof_probs >= tau
    k_total = int(np.sum(known))
    u_total = int(np.sum(~known))
    k_acc = int(np.sum(oof_acc & known))
    k_ok = int(np.sum(oof_acc & known & correct))
    u_acc = int(np.sum(oof_acc & ~known))
    oof_metrics = {
        "known_n": k_total,
        "known_accepted": k_acc,
        "known_correct_accepted": k_ok,
        "coverage": k_ok / k_total if k_total else 0.0,
        "accepted_coverage": k_acc / k_total if k_total else 0.0,
        "precision": k_ok / k_acc if k_acc else 0.0,
        "unknown_n": u_total,
        "unknown_accepted": u_acc,
        "unknown_far": u_acc / u_total if u_total else 0.0,
        "accepted_total": k_acc + u_acc,
    }
    # Fit final weights on the full calibration split using the OOF-selected threshold.
    w_full, b_full, mu_full, sd_full = _fit_logistic_l2(X, y, l2=l2)
    cal = ConfidenceCalibrator(
        weights=tuple(float(v) for v in w_full),
        bias=float(b_full),
        feat_mean=tuple(float(v) for v in mu_full),
        feat_std=tuple(float(v) for v in sd_full),
        threshold=float(tau),
    )
    return cal, oof_metrics


def evaluate_confidence_calibrator(
    rows: list[dict],
    scores: np.ndarray,
    names: list[str],
    calibrator: ConfidenceCalibrator,
    *,
    split: str,
    extra_features: np.ndarray | None = None,
) -> dict:
    idx = [i for i, r in enumerate(rows) if r.get("split") == split]
    sub_rows = [rows[i] for i in idx]
    sub_scores = np.asarray(scores, dtype=np.float64)[idx]
    sub_extra = None if extra_features is None else np.asarray(extra_features, dtype=np.float64)[idx]
    vals = _item_values(sub_rows, sub_scores, names, split)
    probs = calibrator.predict_proba(sub_scores, extra_features=sub_extra)
    acc = probs >= calibrator.threshold
    known = vals["known"]
    correct = vals["correct"]
    k_total = int(np.sum(known))
    u_total = int(np.sum(~known))
    k_acc = int(np.sum(acc & known))
    k_ok = int(np.sum(acc & known & correct))
    u_acc = int(np.sum(acc & ~known))
    return {
        "known_n": k_total,
        "known_accepted": k_acc,
        "known_correct_accepted": k_ok,
        "coverage": k_ok / k_total if k_total else 0.0,
        "accepted_coverage": k_acc / k_total if k_total else 0.0,
        "precision": k_ok / k_acc if k_acc else 0.0,
        "unknown_n": u_total,
        "unknown_accepted": u_acc,
        "unknown_far": u_acc / u_total if u_total else 0.0,
        "accepted_total": k_acc + u_acc,
    }


def calibrate_gate(
    rows: list[dict],
    scores: np.ndarray,
    names: list[str],
    *,
    split: str = "dev",
    target_precision: float = 0.90,
    max_unknown_far: float = 0.10,
    epsilon: float = 1e-12,
) -> tuple[Gate, dict]:
    values = _item_values(rows, scores, names, split)
    fail_gate = Gate(float("inf"), float("inf"))
    if int(np.sum(values["known"])) == 0 or int(np.sum(~values["known"])) == 0:
        return fail_gate, _score_gate(values, fail_gate)
    score_values = np.unique(values["top1"])
    margin_values = np.unique(values["margin"])
    score_candidates = np.concatenate(([-np.inf], score_values))
    margin_candidates = np.concatenate(([-np.inf], margin_values))
    best_gate = fail_gate
    best_metrics = _score_gate(values, fail_gate)
    best_key = None
    for s in score_candidates:
        s_mask = values["top1"] >= s
        for m in margin_candidates:
            accepted = s_mask & (values["margin"] >= m)
            known_acc = accepted & values["known"]
            n_known = int(np.sum(known_acc))
            if n_known == 0:
                continue
            correct = int(np.sum(known_acc & values["correct"]))
            precision = correct / n_known
            n_unknown = int(np.sum(accepted & ~values["known"]))
            far = n_unknown / int(np.sum(~values["known"]))
            if precision + epsilon < target_precision or far > max_unknown_far + epsilon:
                continue
            gate = Gate(float(s), float(m))
            key = (n_known, precision, -far, -float(s), -float(m))
            if best_key is None or key > best_key:
                best_key = key
                best_gate = gate
                best_metrics = _score_gate(values, gate)
    return best_gate, best_metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", type=Path, required=True, help="NPZ with ids and scores (queries x entities)")
    ap.add_argument("--manifest", type=Path, required=True, help="JSONL rows with split, known, gold")
    ap.add_argument("--names", type=Path, required=True, help="JSON list of entity names in score column order")
    ap.add_argument("--calibrate-split", default="dev")
    ap.add_argument("--eval-split", default="test")
    ap.add_argument("--target-precision", type=float, default=0.90)
    ap.add_argument("--max-unknown-far", type=float, default=0.10)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    z = np.load(args.scores, allow_pickle=True)
    ids = [str(x) for x in z["ids"]]
    scores = np.asarray(z["scores"], dtype=np.float64)
    names = json.loads(args.names.read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in (json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip())}
    missing = [qid for qid in ids if qid not in by_id]
    if missing:
        raise SystemExit(f"manifest missing {len(missing)} score ids, first={missing[0]}")
    rows = [by_id[qid] for qid in ids]
    chosen, cal_metrics = calibrate_gate(
        rows,
        scores,
        names,
        split=args.calibrate_split,
        target_precision=args.target_precision,
        max_unknown_far=args.max_unknown_far,
    )
    eval_metrics = evaluate_gate(rows, scores, names, chosen, split=args.eval_split)
    report = {
        "calibrate_split": args.calibrate_split,
        "eval_split": args.eval_split,
        "target_precision": args.target_precision,
        "max_unknown_far": args.max_unknown_far,
        "gate": chosen.to_dict(),
        "calibrate_metrics": cal_metrics,
        "eval_metrics": eval_metrics,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

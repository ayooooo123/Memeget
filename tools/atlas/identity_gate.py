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

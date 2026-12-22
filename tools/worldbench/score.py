#!/usr/bin/env python3
"""Score WorldBench predictions against a frozen manifest.

Predictions are JSONL rows:
  {"id": "...", "top_entities": [{"name": "...", "score": 0.7}, ...],
   "top_work": {"name": "..."} | "..." | null,
   "top_realms": ["tv", "comedy", ...], "confidence": 0.7}

The test half is never used to select the confidence threshold: tau is selected on dev
known items at precision >= 0.90, then reused unchanged for test.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common  # type: ignore
else:
    from . import common


def index_predictions(rows: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for row in rows:
        item_id = row.get("id")
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("prediction row missing string id")
        if item_id in out:
            raise ValueError(f"duplicate prediction id: {item_id}")
        out[item_id] = row
    return out


def prediction_top_names(pred: dict | None, k: int = 5) -> list[str]:
    if not pred:
        return []
    raw = pred.get("top_entities")
    if raw is None:
        raw = pred.get("candidates")
    names = []
    for item in (raw or [])[:k]:
        if isinstance(item, str):
            name = item
        elif isinstance(item, dict):
            name = item.get("name") or item.get("label") or ""
        else:
            name = ""
        n = common.normalize_name(name)
        if n:
            names.append(n)
    return names


def prediction_confidence(pred: dict | None) -> float:
    if not pred:
        return float("-inf")
    for key in ("confidence", "top1_score"):
        if key in pred and pred[key] is not None:
            try:
                return float(pred[key])
            except (TypeError, ValueError):
                return float("-inf")
    raw = pred.get("top_entities") or pred.get("candidates") or []
    if raw and isinstance(raw[0], dict) and raw[0].get("score") is not None:
        try:
            return float(raw[0]["score"])
        except (TypeError, ValueError):
            return float("-inf")
    return float("-inf")


def prediction_work_names(pred: dict | None) -> set[str]:
    if not pred:
        return set()
    raw = pred.get("top_work")
    if not raw:
        return set()
    if isinstance(raw, str):
        n = common.normalize_name(raw)
        return {n} if n else set()
    if isinstance(raw, dict):
        out = set()
        for key in ("name", "aliases"):
            val = raw.get(key)
            if isinstance(val, str):
                n = common.normalize_name(val)
                if n:
                    out.add(n)
            elif isinstance(val, list):
                for x in val:
                    n = common.normalize_name(x)
                    if n:
                        out.add(n)
        return out
    return set()


def prediction_realm_set(pred: dict | None) -> set[str]:
    if not pred:
        return set()
    raw = pred.get("top_realms") or []
    return common.realm_set(raw[:5])


def item_values(row: dict, pred: dict | None) -> dict:
    """Per-item scores used by metrics and paired bootstrap."""
    if not row.get("known"):
        return {"known": False, "confidence": prediction_confidence(pred), "accepted": False}
    gold = row.get("gold") or {}
    gold_names = common.gold_aliases(gold)
    names = prediction_top_names(pred, 5)
    top1 = bool(names and names[0] in gold_names)
    top5 = any(n in gold_names for n in names)
    gold_work = common.work_aliases(gold.get("work"))
    if gold_work:
        work = bool(prediction_work_names(pred) & gold_work)
        has_work = True
    else:
        work = 0.0
        has_work = False
    gold_realms = common.realm_set(gold.get("realms") or [])
    pred_realms = prediction_realm_set(pred)
    recall = (len(gold_realms & pred_realms) / len(gold_realms)) if gold_realms else 0.0
    alt_names = set()
    alt = gold.get("wrong_kind_alt")
    if isinstance(alt, str):
        alt_names.add(common.normalize_name(alt))
    elif isinstance(alt, list):
        for a in alt:
            n = common.normalize_name(a)
            if n:
                alt_names.add(n)
    alt_names.discard("")
    wrong_kind = bool(names and names[0] in alt_names) if row.get("actor_vs_character") else False
    return {
        "known": True,
        "confidence": prediction_confidence(pred),
        "top1": 1.0 if top1 else 0.0,
        "top5": 1.0 if top5 else 0.0,
        "has_work": has_work,
        "work": 1.0 if work else 0.0,
        "realm_recall": float(recall),
        "actor_slice": bool(row.get("actor_vs_character")),
        "actor_top1": 1.0 if top1 else 0.0,
        "actor_wrong_kind": 1.0 if wrong_kind else 0.0,
    }


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def calibrate_tau(rows: list[dict], preds: dict[str, dict], split: str = "dev", p90: float = 0.90) -> dict:
    """Choose the highest-coverage confidence threshold whose dev-known top-1 precision >= p90."""
    known = [r for r in rows if r.get("split") == split and r.get("known")]
    vals = [item_values(r, preds.get(r["id"])) for r in known]
    n = len(vals)
    if n == 0:
        return {"threshold": float("inf"), "coverage": 0.0, "precision": 0.0, "accepted": 0, "correct": 0, "n_known": 0, "p90": p90}
    scored = sorted(vals, key=lambda v: v["confidence"], reverse=True)
    best = {"threshold": float("inf"), "coverage": 0.0, "precision": 0.0, "accepted": 0, "correct": 0}
    i = 0
    while i < n:
        threshold = scored[i]["confidence"]
        # Include every item tied at this confidence.
        j = i
        while j < n and scored[j]["confidence"] == threshold:
            j += 1
        accepted = j
        correct = sum(1 for v in scored[:j] if v["top1"] > 0.0)
        precision = correct / accepted if accepted else 0.0
        coverage = accepted / n
        if precision >= p90 and coverage > best["coverage"] - 1e-15:
            best = {
                "threshold": threshold,
                "coverage": coverage,
                "precision": precision,
                "accepted": accepted,
                "correct": correct,
            }
        i = j
    best["n_known"] = n
    best["p90"] = p90
    return best


def open_set_at_tau(rows: list[dict], preds: dict[str, dict], split: str, tau: float) -> dict:
    known = [r for r in rows if r.get("split") == split and r.get("known")]
    unknown = [r for r in rows if r.get("split") == split and not r.get("known")]
    kvals = [item_values(r, preds.get(r["id"])) for r in known]
    uvals = [item_values(r, preds.get(r["id"])) for r in unknown]
    k_acc = [v for v in kvals if v["confidence"] >= tau]
    u_acc = [v for v in uvals if v["confidence"] >= tau]
    coverage = len(k_acc) / len(known) if known else 0.0
    precision = _mean([v["top1"] for v in k_acc])
    far, far_lo, far_hi = common.wilson_ci(len(u_acc), len(unknown))
    return {
        "tau": tau,
        "known_n": len(known),
        "unknown_n": len(unknown),
        "known_accepted": len(k_acc),
        "known_correct_accepted": int(sum(v["top1"] for v in k_acc)),
        "coverage_at_p90": coverage,
        "precision_at_tau": precision,
        "unknown_accepted": len(u_acc),
        "unknown_false_accept_rate": far,
        "unknown_false_accept_ci95": [far_lo, far_hi],
    }


def shuffled_rows(rows: list[dict], seed: int) -> list[dict]:
    """Deterministic shuffled-label control: permute known gold labels within each split."""
    import random

    out = copy.deepcopy(rows)
    for split in common.SPLITS:
        known = [r for r in out if r.get("split") == split and r.get("known")]
        golds = [copy.deepcopy(r["gold"]) for r in known]
        rng = random.Random(seed + (0 if split == "dev" else 1))
        rng.shuffle(golds)
        for r, g in zip(known, golds):
            r["gold"] = g
    return out


def evaluate_split(
    rows: list[dict],
    preds: dict[str, dict],
    split: str,
    tau: float | None = None,
    p90: float = 0.90,
    shuffle_seed: int | None = None,
) -> dict:
    eval_rows = shuffled_rows(rows, shuffle_seed) if shuffle_seed is not None else rows
    split_rows = [r for r in eval_rows if r.get("split") == split]
    known = [r for r in split_rows if r.get("known")]
    unknown = [r for r in split_rows if not r.get("known")]
    missing = [r["id"] for r in split_rows if r.get("id") not in preds]
    vals = [item_values(r, preds.get(r["id"])) for r in known]
    top1 = [v["top1"] for v in vals]
    top5 = [v["top5"] for v in vals]
    work = [v["work"] for v in vals if v["has_work"]]
    realms = [v["realm_recall"] for v in vals]
    actor_vals = [v for v in vals if v["actor_slice"]]
    actor_top1 = [v["actor_top1"] for v in actor_vals]
    actor_wrong = [v["actor_wrong_kind"] for v in actor_vals]
    metrics = {
        "entity_top1": _mean(top1) or 0.0,
        "entity_top5": _mean(top5) or 0.0,
        "franchise_top1": _mean(work) or 0.0,
        "franchise_n": len(work),
        "realm_recall_at_5": _mean(realms) or 0.0,
        "actor_slice_top1": None if shuffle_seed is not None else (_mean(actor_top1) or 0.0),
        "actor_slice_wrong_kind_rate": None if shuffle_seed is not None else (_mean(actor_wrong) or 0.0),
        "actor_slice_n": len(actor_vals),
    }
    if tau is None:
        calib = calibrate_tau(eval_rows, preds, split=split, p90=p90)
        tau = calib["threshold"]
    else:
        calib = None
    open_set = open_set_at_tau(eval_rows, preds, split=split, tau=tau)
    return {
        "split": split,
        "n_items": len(split_rows),
        "n_known": len(known),
        "n_unknown": len(unknown),
        "missing_predictions": len(missing),
        "metrics": metrics,
        "open_set": open_set,
        "calibration": calib,
        "shuffle_seed": shuffle_seed,
    }


def bootstrap_split(rows: list[dict], preds: dict[str, dict], split: str, resamples: int = 2000, seed: int = 0) -> dict:
    known = [r for r in rows if r.get("split") == split and r.get("known")]
    vals = [item_values(r, preds.get(r["id"])) for r in known]
    out = {}
    for key in ("top1", "top5", "realm_recall"):
        out[f"{key}_mean_ci"] = common.bootstrap_mean_ci([v[key] for v in vals], resamples=resamples, seed=seed)
    actor = [v for v in vals if v["actor_slice"]]
    if actor:
        out["actor_slice_top1_mean_ci"] = common.bootstrap_mean_ci([v["actor_top1"] for v in actor], resamples=resamples, seed=seed)
        out["actor_slice_wrong_kind_mean_ci"] = common.bootstrap_mean_ci([v["actor_wrong_kind"] for v in actor], resamples=resamples, seed=seed)
    return out


def score_all(
    rows: list[dict],
    preds_rows: list[dict],
    p90: float = 0.90,
    shuffle_seed: int | None = None,
    dev_predictions_rows: list[dict] | None = None,
) -> dict:
    preds = index_predictions(preds_rows)
    dev_preds = index_predictions(dev_predictions_rows) if dev_predictions_rows is not None else preds
    eval_rows = shuffled_rows(rows, shuffle_seed) if shuffle_seed is not None else rows
    dev_calib = calibrate_tau(eval_rows, dev_preds, split="dev", p90=p90)
    tau = dev_calib["threshold"]
    dev = evaluate_split(rows, preds, split="dev", tau=tau, p90=p90, shuffle_seed=shuffle_seed)
    test = evaluate_split(rows, preds, split="test", tau=tau, p90=p90, shuffle_seed=shuffle_seed)
    out = {
        "dataset": common.DATASET,
        "p90_target": p90,
        "calibration": dev_calib,
        "dev": dev,
        "test": test,
        "bootstrap": {
            "dev": bootstrap_split(eval_rows, preds, "dev"),
            "test": bootstrap_split(eval_rows, preds, "test"),
        },
    }
    if shuffle_seed is not None:
        out["shuffle_seed"] = shuffle_seed
    return out


def score_dev_only(rows: list[dict], preds_rows: list[dict], p90: float = 0.90) -> dict:
    preds = index_predictions(preds_rows)
    calib = calibrate_tau(rows, preds, split="dev", p90=p90)
    dev = evaluate_split(rows, preds, split="dev", tau=calib["threshold"], p90=p90)
    return {"dataset": common.DATASET, "p90_target": p90, "calibration": calib, "dev": dev}


def paired_compare(
    rows: list[dict], base_pred_rows: list[dict], cand_pred_rows: list[dict], split: str,
    resamples: int = 2000, seed: int = 0,
) -> dict:
    """Paired item-level bootstrap of candidate minus base on dev or test."""
    base = index_predictions(base_pred_rows)
    cand = index_predictions(cand_pred_rows)
    known = [r for r in rows if r.get("split") == split and r.get("known")]
    bvals = [item_values(r, base.get(r["id"])) for r in known]
    cvals = [item_values(r, cand.get(r["id"])) for r in known]
    out = {}
    for key in ("top1", "top5", "realm_recall"):
        out[key] = common.paired_bootstrap_delta(
            [v[key] for v in bvals], [v[key] for v in cvals], resamples=resamples, seed=seed
        )
    works = [(b, c) for b, c in zip(bvals, cvals) if b["has_work"]]
    if works:
        out["work"] = common.paired_bootstrap_delta(
            [b["work"] for b, _ in works], [c["work"] for _, c in works], resamples=resamples, seed=seed
        )
    actor = [(b, c) for b, c in zip(bvals, cvals) if b["actor_slice"]]
    if actor:
        out["actor_slice_top1"] = common.paired_bootstrap_delta(
            [b["actor_top1"] for b, _ in actor], [c["actor_top1"] for _, c in actor],
            resamples=resamples, seed=seed,
        )
    return {"split": split, "deltas": out}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--predictions", required=True, type=Path)
    ap.add_argument("--split", choices=("dev", "test", "all"), default="all")
    ap.add_argument("--p90", type=float, default=0.90)
    ap.add_argument("--shuffle-gold-seed", type=int, default=None)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-predictions", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    rows = common.load_jsonl(args.manifest)
    preds = common.load_jsonl(args.predictions)
    if args.split == "dev":
        result = score_dev_only(rows, preds, p90=args.p90)
    elif args.split == "test":
        result = score_all(rows, preds, p90=args.p90, shuffle_seed=args.shuffle_gold_seed)
        result.pop("dev", None)
    else:
        result = score_all(rows, preds, p90=args.p90, shuffle_seed=args.shuffle_gold_seed)
    if args.base_predictions:
        base = common.load_jsonl(args.base_predictions)
        result["paired"] = {
            "dev": paired_compare(rows, base, preds, "dev", resamples=args.resamples, seed=args.seed),
            "test": paired_compare(rows, base, preds, "test", resamples=args.resamples, seed=args.seed),
        }
    text = json.dumps(result, indent=1, sort_keys=True)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

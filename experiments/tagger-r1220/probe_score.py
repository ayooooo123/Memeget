"""Score CocoSearchProbeTest ranks: R@1, R@5, R@10, MRR per arm, and paired bootstrap deltas of `add` against `stock`.

Usage: probe_score.py PROBE_DIR  (reads ranks-stock.json and ranks-add.json, writes probe-score.json)
Pass rule (fixed before the run): the 95% CI lower bound of the add-minus-stock delta is >= -0.01 for R@1, R@5 and MRR.
2,000 resamples, seed 0.
"""
import json
import sys

import numpy as np

d = sys.argv[1]
runs = {a: json.load(open(f"{d}/ranks-{a}.json")) for a in ("stock", "add")}
ranks = {a: np.array(r["ranks"]) for a, r in runs.items()}


def per_query(r):
    return {"R@1": r == 1, "R@5": (r >= 1) & (r <= 5), "R@10": (r >= 1) & (r <= 10),
            "MRR": np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)}


n = len(ranks["stock"])
idx = np.random.default_rng(0).integers(0, n, size=(2000, n))
out = {"n_queries": n, "tags": {a: {"stock": r["stockTags"], "total": r["tags"]} for a, r in runs.items()},
       "arms": {a: {k: float(v.mean()) for k, v in per_query(r).items()} for a, r in ranks.items()}, "add_vs_stock": {}}
base, cand = per_query(ranks["stock"]), per_query(ranks["add"])
for k in base:
    diff = cand[k].astype(float) - base[k].astype(float)
    boot = diff[idx].mean(1)
    out["add_vs_stock"][k] = {"delta": float(diff.mean()), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
out["pass"] = all(out["add_vs_stock"][k]["ci95"][0] >= -0.01 for k in ("R@1", "R@5", "MRR"))
json.dump(out, open(f"{d}/probe-score.json", "w"), indent=1)
print(json.dumps(out, indent=1))

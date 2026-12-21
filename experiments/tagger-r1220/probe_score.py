"""Score CocoSearchProbeTest ranks: R@1, R@5, R@10, MRR per arm, and paired bootstrap deltas against stock.

Usage: probe_score.py PROBE_DIR  (reads ranks-{stock,add,replace}.json, writes probe-score.json)
Pass rule (fixed before the run): for each candidate arm, the 95% CI lower bound of the delta vs stock is >= -0.01
for R@1, R@5 and MRR. 2,000 resamples, seed 0.
"""
import json
import sys

import numpy as np

d = sys.argv[1]
ranks = {a: np.array(json.load(open(f"{d}/ranks-{a}.json"))["ranks"]) for a in ("stock", "add", "replace")}


def per_query(r):
    return {"R@1": (r == 1) & (r > 0), "R@5": (r >= 1) & (r <= 5), "R@10": (r >= 1) & (r <= 10),
            "MRR": np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)}


rng = np.random.default_rng(0)
n = len(ranks["stock"])
idx = rng.integers(0, n, size=(2000, n))
out = {"n_queries": n, "arms": {}, "vs_stock": {}}
base = per_query(ranks["stock"])
for arm, r in ranks.items():
    out["arms"][arm] = {k: float(v.mean()) for k, v in per_query(r).items()}
for arm in ("add", "replace"):
    cand = per_query(ranks[arm])
    out["vs_stock"][arm] = {}
    for k in base:
        diff = cand[k].astype(float) - base[k].astype(float)
        boot = diff[idx].mean(1)
        out["vs_stock"][arm][k] = {"delta": float(diff.mean()), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
    out["vs_stock"][arm]["pass"] = all(out["vs_stock"][arm][k]["ci95"][0] >= -0.01 for k in ("R@1", "R@5", "MRR"))
json.dump(out, open(f"{d}/probe-score.json", "w"), indent=1)
print(json.dumps(out, indent=1))

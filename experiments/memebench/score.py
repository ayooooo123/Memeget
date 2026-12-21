"""Score MemeBench runs. Per-trial metrics for each flow, and paired bootstrap deltas of a candidate run vs a base run.

  score.py HALF DATA BASE_OUT [CAND_OUT --rules rules.json --base-fixture F --cand-fixture F]

BASE_OUT/CAND_OUT are build/memebench/out dirs (gate.jsonl, index.jsonl, search.jsonl, similar.jsonl).
Rules (rules.json, fixed before any candidate runs): every primary metric must have a delta CI lower bound >= -margin;
a "win" also needs at least one primary metric with a CI lower bound > 0. The climb score is the mean of the primary
metric means. Gate codes: 1 accepted, 0 rejected, anything else uncertain.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

from build_fixture import half_rows


def jl(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")]


def norm(s):
    return " ".join(s.lower().split())


def trials(half, data, out):
    out = Path(out)
    memes, coco, photos = half_rows(half, data)
    gold = {r["id"]: {norm(t) for t in r["tags"]} for r in memes}
    group = {r["id"]: r["group"] for r in memes}
    members = collections.defaultdict(set)
    for r in memes:
        members[r["group"]].add(r["id"])
    t = {}
    gate = {r["id"]: r for r in jl(out / "gate.jsonl")}
    ids_meme = sorted(gold)
    ids_photo = sorted(i for i in gate if i.startswith("coco:"))
    t["gate_meme_accept"] = {i: float(gate[i]["verdict"] == 1) for i in ids_meme}
    t["gate_meme_not_rejected"] = {i: float(gate[i]["verdict"] != 0) for i in ids_meme}
    t["gate_photo_reject"] = {i: float(gate[i]["verdict"] == 0) for i in ids_photo}
    t["gate_photo_not_accepted"] = {i: float(gate[i]["verdict"] != 1) for i in ids_photo}
    # Verdict rates saturate on host (no OCR, ~95% uncertain); the meme probability still separates memes from photos.
    t["gate_meme_p"] = {i: float(gate[i]["p"]) for i in ids_meme}
    t["gate_photo_1mp"] = {i: 1.0 - float(gate[i]["p"]) for i in ids_photo}
    index = {r["id"]: r for r in jl(out / "index.jsonl")}
    shown = {i: {norm(x[0]) for x in index[i]["tags"]} for i in index}
    t["tag_gold_recall"] = {i: len(gold[i] & shown[i]) / len(gold[i]) for i in ids_meme if gold[i]}
    t["tag_any_gold_hit"] = {i: float(bool(gold[i] & shown[i])) for i in ids_meme if gold[i]}
    t["tags_per_meme"] = {i: float(len(shown[i])) for i in ids_meme}
    t["tags_per_photo"] = {i: float(len(shown[i])) for i in ids_photo}
    search = {r["qid"]: r["hits"] for r in jl(out / "search.jsonl")}
    tag_pos = collections.defaultdict(set)
    for i, g in gold.items():
        for x in g:
            tag_pos[x].add(i)
    for k in ("cap_R@1", "cap_R@5", "cap_R@10", "cap_MRR", "tagq_AP@100"):
        t[k] = {}
    for qid, hits in search.items():
        kind, key = qid.split(":", 1)
        if kind == "cap":
            want = f"coco:{key}"
            rank = hits.index(want) + 1 if want in hits else 0
            t["cap_R@1"][qid] = float(rank == 1)
            t["cap_R@5"][qid] = float(0 < rank <= 5)
            t["cap_R@10"][qid] = float(0 < rank <= 10)
            t["cap_MRR"][qid] = 1.0 / rank if rank else 0.0
        else:
            rel = tag_pos[norm(key)]
            found, ap = 0, 0.0
            for n, h in enumerate(hits, 1):
                if h in rel:
                    found += 1
                    ap += found / n
            t["tagq_AP@100"][qid] = ap / min(len(rel), 100)
    t["similar_R@24"] = {}
    for r in jl(out / "similar.jsonl"):
        mates = members[group[r["id"]]] - {r["id"]}
        t["similar_R@24"][r["id"]] = len(mates & set(r["hits"])) / len(mates)
    return t


def gate_auc(t):
    """Probability that a random meme gets a higher gate p than a random photo (ties count half)."""
    m = np.array(list(t["gate_meme_p"].values()))
    p = 1.0 - np.array(list(t["gate_photo_1mp"].values()))
    allv = np.concatenate([m, p])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):  # average ranks over ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(m)].sum() - len(m) * (len(m) + 1) / 2) / (len(m) * len(p)))


def boot(diff, n_boot=2000, seed=0):
    idx = np.random.default_rng(seed).integers(0, len(diff), size=(n_boot, len(diff)))
    b = diff[idx].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def fidelity(base_fix, cand_fix):
    def vecs(p):
        f = json.load(open(p, encoding="utf-8"))
        return {it["id"]: np.asarray(it["imageVec"], dtype=np.float32) for it in f["items"]}
    b, c = vecs(base_fix), vecs(cand_fix)
    ids = sorted(b)
    B = np.stack([b[i] for i in ids])
    C = np.stack([c[i] for i in ids])
    cos = (B * C).sum(1)
    # Pairs = each item's 10 nearest neighbours in base space: the only pairs that reach the app's cosine cutoffs.
    sim = B @ B.T
    np.fill_diagonal(sim, -2)
    nn = np.argpartition(-sim, 10, axis=1)[:, :10]
    a_idx = np.repeat(np.arange(len(ids)), 10)
    b_idx = nn.ravel()
    pb = sim[a_idx, b_idx]
    pc = (C[a_idx] * C[b_idx]).sum(1)
    out_n = int((pb >= 0.68).sum())
    out = {"cos_to_base_mean": float(cos.mean()), "cos_to_base_p05": float(np.percentile(cos, 5)),
           "nn_pair_cos_mae": float(np.abs(pb - pc).mean()), "nn_pairs_at_or_above_0.68": out_n}
    # Per app cutoff, over all item pairs: which stock pairs at/above it stay at/above it (recall), and which candidate
    # pairs at/above it were at/above it in stock (precision). Shuffled vectors should score near 0.
    sim_c = C @ C.T
    iu = np.triu_indices(len(ids), 1)
    sb, sc = sim[iu], sim_c[iu]
    for th in (0.68, 0.80, 0.86, 0.88, 0.90):
        b_hi, c_hi = sb >= th, sc >= th
        both = int((b_hi & c_hi).sum())
        nb, nc = int(b_hi.sum()), int(c_hi.sum())
        # Quantile-matched: the candidate cutoff that keeps as many pairs as stock does. Separates a uniform cosine
        # scale shift (fixable by recalibrating the cutoff) from real loss of neighbours.
        qm = None
        if nb:
            th_c = float(np.partition(sc, len(sc) - nb)[len(sc) - nb])
            qm = {"cand_cutoff": th_c, "recall": int((b_hi & (sc >= th_c)).sum()) / nb}
        out[f"cut@{th}"] = {"stock_pairs": nb, "cand_pairs": nc, "recall": both / nb if nb else None,
                            "precision": both / nc if nc else None, "matched": qm}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("half", choices=["dev", "test"])
    ap.add_argument("data", type=Path)
    ap.add_argument("base")
    ap.add_argument("cand", nargs="?")
    ap.add_argument("--rules")
    ap.add_argument("--base-fixture")
    ap.add_argument("--cand-fixture")
    a = ap.parse_args()
    tb = trials(a.half, a.data, a.base)
    rep = {"half": a.half, "base": {k: {"n": len(v), "mean": float(np.mean(list(v.values()))) if v else None} for k, v in tb.items()}}
    rep["base"]["gate_auc"] = {"n": len(tb["gate_meme_p"]) + len(tb["gate_photo_1mp"]), "mean": gate_auc(tb)}
    if a.cand:
        rules = json.load(open(a.rules))
        tc = trials(a.half, a.data, a.cand)
        rep["cand"] = {k: {"n": len(v), "mean": float(np.mean(list(v.values()))) if v else None} for k, v in tc.items()}
        rep["cand"]["gate_auc"] = {"n": rep["base"]["gate_auc"]["n"], "mean": gate_auc(tc)}
        rep["delta"] = {}
        for k in tb:
            keys = sorted(set(tb[k]) & set(tc[k]))
            if len(keys) != len(tb[k]) or len(keys) != len(tc[k]):
                raise SystemExit(f"{k}: trial sets differ between runs")
            if not keys:
                continue
            d = np.array([tc[k][i] - tb[k][i] for i in keys])
            rep["delta"][k] = {"delta": float(d.mean()), "ci95": boot(d)}
        prim = rules["primary"]
        margin = rules["margin"]
        holds = {k: rep["delta"][k]["ci95"][0] >= -margin for k in prim}
        rep["no_loss"] = all(holds.values())
        rep["failing"] = [k for k, ok in holds.items() if not ok]
        win_margin = rules.get("win_margin", margin)
        rep["win"] = rep["no_loss"] and any(rep["delta"][k]["ci95"][0] >= win_margin for k in prim)
        rep["climb_score"] = {"base": float(np.mean([rep["base"][k]["mean"] for k in prim])),
                              "cand": float(np.mean([rep["cand"][k]["mean"] for k in prim]))}
        if a.base_fixture and a.cand_fixture:
            rep["fidelity"] = fidelity(a.base_fixture, a.cand_fixture)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

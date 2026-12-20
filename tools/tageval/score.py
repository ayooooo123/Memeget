"""Tag-eval scorer: how many of the tags a tagger adds to one meme image are correct.

Silver labels (manifest ``tags``) are PARTIAL: a predicted tag missing from silver is "unverified", not wrong, so
silver precision is agreement with source tags, not a bound on true precision (source tags can also be wrong).
Human-checked gold rows (``--gold``) override silver tags for their ids; they give true precision only when a person
judged every predicted tag. numpy only.

    score.py [score] P.jsonl --data OUT [--split test] [--gold gold.jsonl] [--out report.json]
    score.py compare A.jsonl B.jsonl --data OUT [--split test] [--gold gold.jsonl] [--out compare.json]

Conventions:
- recall@k / any-hit@k: mean over images with >= 1 truth tag.
- precision@k: hits / min(k, emitted tags); images with no emitted tags are excluded (abstention), see ``coverage``.
- AP per label over images ranked by that label's score; positives the tagger never emitted contribute precision 0.
  mAP = macro mean over labels with >= ``min_pos`` positives in the scored images.
- Bootstrap: resample images with replacement as integer weights; in AP a duplicated image's precision counts the
  images ranked before it plus itself once (no self-boost from its own copies).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

Pred = list[tuple[str, float]]

DEFAULT_KS = (1, 3, 5, 10)
MIN_POS = 5
N_BOOT = 1000
N_PERM = 20
SEED = 0


# ---------------------------------------------------------------- loading


def _read_jsonl(path: str | Path) -> Iterable[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_vocab(path: str | Path) -> dict[str, dict]:
    """vocab.json -> {label: entry} in file order."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    return {e["label"]: e for e in doc["labels"]}


def load_manifest(path: str | Path, split: str | None = None) -> list[dict]:
    """manifest.jsonl rows, optionally only those with ``split == split``."""
    return [r for r in _read_jsonl(path) if split is None or r.get("split") == split]


def load_predictions(path: str | Path) -> dict[str, Pred]:
    """predictions.jsonl -> {id: [(label, score), ...]} sorted by score desc, duplicate labels keep the best score.
    A repeated id replaces the earlier row."""
    out: dict[str, Pred] = {}
    for row in _read_jsonl(path):
        best: dict[str, float] = {}
        for lab, s in row.get("tags") or []:
            s = float(s)
            if lab not in best or s > best[lab]:
                best[lab] = s
        out[row["id"]] = sorted(best.items(), key=lambda t: -t[1])
    return out


def load_gold(path: str | Path) -> dict[str, dict[str, set[str]]]:
    """gold.jsonl -> {id: {"tags": set, "forbidden": set}}."""
    return {
        r["id"]: {"tags": set(r.get("tags") or []), "forbidden": set(r.get("forbidden") or [])}
        for r in _read_jsonl(path)
    }


# ---------------------------------------------------------------- per-image metrics


def _nanmean(v: np.ndarray) -> float:
    v = np.asarray(v, dtype=float)
    ok = ~np.isnan(v)
    return float(v[ok].mean()) if ok.any() else float("nan")


def _top(p: Pred, k: int) -> set[str]:
    return {lab for lab, _ in p[:k]}


def recall_at_k(preds: Sequence[Pred], truth: Sequence[set[str]], k: int, per_image: bool = False):
    """|top-k ∩ truth| / |truth| per image; NaN (excluded) where truth is empty."""
    v = np.full(len(truth), np.nan)
    for i, (p, t) in enumerate(zip(preds, truth)):
        if t:
            v[i] = len(_top(p, k) & t) / len(t)
    return v if per_image else _nanmean(v)


def any_hit_at_k(preds: Sequence[Pred], truth: Sequence[set[str]], k: int, per_image: bool = False):
    """1 if any top-k tag is in truth; NaN (excluded) where truth is empty."""
    v = np.full(len(truth), np.nan)
    for i, (p, t) in enumerate(zip(preds, truth)):
        if t:
            v[i] = float(bool(_top(p, k) & t))
    return v if per_image else _nanmean(v)


def precision_at_k(preds: Sequence[Pred], truth: Sequence[set[str]], k: int, per_image: bool = False):
    """|top-k ∩ truth| / min(k, emitted); NaN (excluded) where the tagger emitted nothing."""
    v = np.full(len(truth), np.nan)
    for i, (p, t) in enumerate(zip(preds, truth)):
        top = p[:k]
        if top:
            v[i] = sum(lab in t for lab, _ in top) / len(top)
    return v if per_image else _nanmean(v)


def judged_precision_at_k(
    preds: Sequence[Pred], tags: Sequence[set[str]], forbidden: Sequence[set[str]], k: int, per_image: bool = False
):
    """hits / (hits + forbidden hits) in top-k: precision over human-judged predictions only."""
    v = np.full(len(tags), np.nan)
    for i, (p, t, f) in enumerate(zip(preds, tags, forbidden)):
        top = _top(p, k)
        good, bad = len(top & t), len(top & f)
        if good + bad:
            v[i] = good / (good + bad)
    return v if per_image else _nanmean(v)


# ---------------------------------------------------------------- AP / mAP


class _Ranking:
    """One label's ranking: emitted image indices in score order, their relevance, and all positive indices."""

    __slots__ = ("label", "idx", "rel", "pos")

    def __init__(self, label: str, idx: np.ndarray, rel: np.ndarray, pos: np.ndarray):
        self.label, self.idx, self.rel, self.pos = label, idx, rel, pos


def _ap_weighted(r: _Ranking, W: np.ndarray) -> np.ndarray:
    """AP of one ranking under image weights W (b, n) -> (b,). W = ones gives plain AP.
    Each image's precision counts the weighted images ranked before it plus itself once, so duplicates drawn by a
    bootstrap resample do not inflate each other's precision."""
    w = W[:, r.idx]
    wpos = w * r.rel
    before_all = np.cumsum(w, axis=1) - w
    before_pos = np.cumsum(wpos, axis=1) - wpos
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = (before_pos + r.rel) / (before_all + 1.0)
        num = (wpos * prec).sum(axis=1)
        den = W[:, r.pos].sum(axis=1)
        return np.where(den > 0, num / den, np.nan)


def average_precision(scores: Sequence[float], relevant: Sequence[bool]) -> float:
    """AP of one label over images. ``scores[i]`` NaN = label not emitted for image i (counts as never retrieved,
    precision 0). Ties keep image order. NaN if there are no positives."""
    s = np.asarray(scores, dtype=float)
    rel = np.asarray(relevant, dtype=bool)
    emitted = np.flatnonzero(~np.isnan(s))
    idx = emitted[np.argsort(-s[emitted], kind="stable")]
    r = _Ranking("", idx, rel[idx].astype(float), np.flatnonzero(rel))
    return float(_ap_weighted(r, np.ones((1, len(s))))[0])


def _rankings(preds: Sequence[Pred], truth: Sequence[set[str]], min_pos: int) -> list[_Ranking]:
    pos: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(truth):
        for lab in t:
            pos[lab].append(i)
    hits: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for i, p in enumerate(preds):
        for lab, s in p:
            if lab in pos:
                hits[lab].append((s, i))
    out = []
    for lab in sorted(pos):
        if len(pos[lab]) < min_pos:
            continue
        items = sorted(hits.get(lab, []), key=lambda t: (-t[0], t[1]))
        idx = np.fromiter((i for _, i in items), dtype=np.int64, count=len(items))
        tset = set(pos[lab])
        rel = np.fromiter((i in tset for i in idx), dtype=float, count=len(idx))
        out.append(_Ranking(lab, idx, rel, np.asarray(pos[lab], dtype=np.int64)))
    return out


def _map_weighted(rankings: list[_Ranking], W: np.ndarray) -> np.ndarray:
    """Macro mAP per weight row (b,); NaN where no label has positive weight."""
    if not rankings:
        return np.full(W.shape[0], np.nan)
    aps = np.stack([_ap_weighted(r, W) for r in rankings], axis=1)
    ok = ~np.isnan(aps)
    cnt = ok.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, np.where(ok, aps, 0.0).sum(axis=1) / cnt, np.nan)


def per_label_ap(preds: Sequence[Pred], truth: Sequence[set[str]], min_pos: int = MIN_POS) -> dict[str, dict]:
    """{label: {"ap", "n_pos"}} for labels with >= min_pos positives."""
    rs = _rankings(preds, truth, min_pos)
    if not rs:
        return {}
    ones = np.ones((1, len(truth)))
    return {r.label: {"ap": float(_ap_weighted(r, ones)[0]), "n_pos": int(len(r.pos))} for r in rs}


def mean_ap(preds: Sequence[Pred], truth: Sequence[set[str]], min_pos: int = MIN_POS) -> float:
    return float(_map_weighted(_rankings(preds, truth, min_pos), np.ones((1, len(truth))))[0])


# ---------------------------------------------------------------- bootstrap


def group_codes(rows: Sequence[dict]) -> np.ndarray:
    """Dense int code per row from its manifest ``group`` (near-duplicate cluster); a row without one is its own group."""
    codes: dict = {}
    return np.array([codes.setdefault(r.get("group", ("row", i)), len(codes)) for i, r in enumerate(rows)], dtype=np.int64)


def bootstrap_counts(
    n: int, n_boot: int = N_BOOT, seed: int = SEED, chunk: int = 100, groups: np.ndarray | None = None
) -> Iterable[np.ndarray]:
    """Yield (b, n) row-weight matrices of resamples with replacement, deterministic for a seed.
    With ``groups`` (dense codes per row) whole groups are resampled, so near-duplicate reposts move together."""
    rng = np.random.default_rng(seed)
    g = np.arange(n) if groups is None else np.asarray(groups)
    m = int(g.max()) + 1 if n else 0
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        idx = rng.integers(0, m, size=(b, m)) + (np.arange(b) * m)[:, None]
        counts = np.bincount(idx.ravel(), minlength=b * m).reshape(b, m).astype(float)
        yield counts[:, g]
        done += b


def bootstrap_ci(
    stat: Callable[[np.ndarray], np.ndarray],
    n: int,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    level: float = 0.95,
    groups: np.ndarray | None = None,
) -> tuple[float, float]:
    """Percentile CI of ``stat`` over resamples of images, or of whole groups when ``groups`` is given.
    ``stat`` maps a (b, n) weight matrix to (b,) values."""
    if n == 0 or n_boot <= 0:
        return (float("nan"), float("nan"))
    vals = np.concatenate([stat(W) for W in bootstrap_counts(n, n_boot, seed, groups=groups)])
    vals = vals[~np.isnan(vals)]
    if not len(vals):
        return (float("nan"), float("nan"))
    a = (1 - level) / 2 * 100
    lo, hi = np.percentile(vals, [a, 100 - a])
    return (float(lo), float(hi))


def mean_stat(per_image: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Weighted nan-mean of per-image values, as a bootstrap stat."""
    ok = ~np.isnan(per_image)
    v = np.where(ok, per_image, 0.0)
    m = ok.astype(float)

    def stat(W: np.ndarray) -> np.ndarray:
        den = W @ m
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, (W @ v) / den, np.nan)

    return stat


def map_stat(preds: Sequence[Pred], truth: Sequence[set[str]], min_pos: int = MIN_POS):
    """mAP as a bootstrap stat; label set fixed by the full sample."""
    rs = _rankings(preds, truth, min_pos)
    return lambda W: _map_weighted(rs, W)


# ---------------------------------------------------------------- aggregate metrics


def metrics(preds: Sequence[Pred], truth: Sequence[set[str]], ks: Sequence[int] = DEFAULT_KS, min_pos: int = MIN_POS):
    """Headline metric block against ``truth`` (silver, gold-overridden)."""
    out: dict[str, float] = {}
    for k in ks:
        out[f"recall@{k}"] = recall_at_k(preds, truth, k)
    for k in ks:
        out[f"any_hit@{k}"] = any_hit_at_k(preds, truth, k)
    for k in ks:
        out[f"precision_silver@{k}"] = precision_at_k(preds, truth, k)
    rs = _rankings(preds, truth, min_pos)
    out["mAP"] = float(_map_weighted(rs, np.ones((1, len(truth))))[0])
    out["n_ap_labels"] = len(rs)
    return out


def permuted_control(
    preds: Sequence[Pred],
    truth: Sequence[set[str]],
    labels: Sequence[str],
    ks: Sequence[int] = DEFAULT_KS,
    n_perm: int = N_PERM,
    seed: int = SEED,
    min_pos: int = MIN_POS,
) -> dict[str, float]:
    """Mean metrics over ``n_perm`` random permutations of label names across ``labels`` (scores and ranks kept)."""
    rng = np.random.default_rng(seed)
    labels = list(labels)
    acc: dict[str, list[float]] = defaultdict(list)
    for _ in range(n_perm):
        mp = dict(zip(labels, (labels[j] for j in rng.permutation(len(labels)))))
        pp = [[(mp.get(lab, lab), s) for lab, s in p] for p in preds]
        for key, val in metrics(pp, truth, ks, min_pos).items():
            if key != "n_ap_labels":
                acc[key].append(val)
    return {key: _nanmean(np.asarray(v)) for key, v in acc.items()}


def per_category_recall(
    preds: Sequence[Pred], truth: Sequence[set[str]], category: dict[str, str], k: int = 5
) -> dict[str, dict]:
    """{category: {"recall@k", "n"}}: recall of each image's truth tags of that category (top-k over all tags)."""
    by_cat: dict[str, list[set[str]]] = defaultdict(lambda: [set() for _ in truth])
    for i, t in enumerate(truth):
        for lab in t:
            by_cat[category.get(lab, "unknown")][i].add(lab)
    out = {}
    for cat in sorted(by_cat):
        tc = by_cat[cat]
        out[cat] = {f"recall@{k}": recall_at_k(preds, tc, k), "n": sum(1 for t in tc if t)}
    return out


def _clean_float(x):
    if isinstance(x, float) and np.isnan(x):
        return None
    if isinstance(x, dict):
        return {k: _clean_float(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean_float(v) for v in x]
    return x


def align(
    vocab: dict[str, dict],
    rows: Sequence[dict],
    preds: dict[str, Pred],
    gold: dict[str, dict] | None = None,
) -> tuple[list[Pred], list[set[str]], dict]:
    """Align predictions and truth to manifest ``rows``: missing rows -> empty predictions, out-of-vocab predicted
    tags dropped, gold tags override silver. Returns (preds, truth, counts)."""
    gold = gold or {}
    ids = [r["id"] for r in rows]
    idset = set(ids)
    n_oov = 0
    aligned: list[Pred] = []
    for i in ids:
        p = preds.get(i, [])
        keep = [(lab, s) for lab, s in p if lab in vocab]
        n_oov += len(p) - len(keep)
        aligned.append(keep)
    truth: list[set[str]] = []
    n_gold = n_gold_oov = 0
    for r in rows:
        g = gold.get(r["id"])
        src = g["tags"] if g is not None else (r.get("tags") or [])
        t = {lab for lab in src if lab in vocab}
        if g is not None:
            n_gold += 1
            n_gold_oov += len(g["tags"]) - len(t)
        truth.append(t)
    counts = {
        "n_images": len(rows),
        "n_with_tags": sum(1 for t in truth if t),
        "n_missing_pred": sum(1 for i in ids if i not in preds),
        "n_empty_pred": sum(1 for p in aligned if not p),
        "n_extra_pred": sum(1 for i in preds if i not in idset),
        "n_oov_pred_tags": n_oov,
        "n_gold": n_gold,
        "n_gold_oov_tags": n_gold_oov,
    }
    return aligned, truth, counts


def score(
    vocab: dict[str, dict],
    rows: Sequence[dict],
    preds: dict[str, Pred],
    gold: dict[str, dict] | None = None,
    ks: Sequence[int] = DEFAULT_KS,
    min_pos: int = MIN_POS,
    n_boot: int = N_BOOT,
    n_perm: int = N_PERM,
    seed: int = SEED,
) -> dict:
    """Full report (JSON-serializable; NaN -> null)."""
    gold = gold or {}
    P, T, counts = align(vocab, rows, preds, gold)
    n = len(rows)
    counts["coverage"] = (1 - counts["n_empty_pred"] / n) if n else float("nan")
    head = metrics(P, T, ks, min_pos)
    counts["n_ap_labels"] = head.pop("n_ap_labels")
    kci = 5 if 5 in ks else ks[0]
    groups = group_codes(rows)
    ci = {
        f"recall@{kci}": bootstrap_ci(mean_stat(recall_at_k(P, T, kci, per_image=True)), n, n_boot, seed, groups=groups),
        "mAP": bootstrap_ci(map_stat(P, T, min_pos), n, n_boot, seed, groups=groups),
    }
    counts["n_groups"] = int(groups.max()) + 1 if n else 0
    control = permuted_control(P, T, list(vocab), ks, n_perm, seed, min_pos) if n_perm > 0 else {}

    gold_block = None
    gi = [i for i, r in enumerate(rows) if r["id"] in gold]
    if gi:
        gp = [P[i] for i in gi]
        gt = [T[i] for i in gi]
        gf = [gold[rows[i]["id"]]["forbidden"] for i in gi]
        gold_block = {"n": len(gi)}
        for k in ks:
            gold_block[f"precision_gold@{k}"] = precision_at_k(gp, gt, k)
        for k in ks:
            gold_block[f"precision_judged@{k}"] = judged_precision_at_k(gp, gt, gf, k)

    category = {lab: e.get("category", "unknown") for lab, e in vocab.items()}
    by_src: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_src[r.get("source") or r["id"].split(":", 1)[0]].append(i)
    per_source = {}
    for src in sorted(by_src):
        ix = by_src[src]
        m = metrics([P[i] for i in ix], [T[i] for i in ix], ks, min_pos)
        m["n"] = len(ix)
        m["n_with_tags"] = sum(1 for i in ix if T[i])
        per_source[src] = m

    ap = per_label_ap(P, T, min_pos)
    for lab, d in ap.items():
        d["category"] = category.get(lab, "unknown")

    return _clean_float(
        {
            "format": "memeget-tag-score",
            "version": 1,
            "counts": counts,
            "metrics": head,
            "ci95": {k: list(v) for k, v in ci.items()},
            "control": control,
            "gold": gold_block,
            "per_category": per_category_recall(P, T, category, kci),
            "per_source": per_source,
            "per_label_ap": dict(sorted(ap.items(), key=lambda kv: -kv[1]["ap"])),
            "config": {"ks": list(ks), "min_pos": min_pos, "n_boot": n_boot, "n_perm": n_perm, "seed": seed},
        }
    )


def compare(
    vocab: dict[str, dict],
    rows: Sequence[dict],
    preds_a: dict[str, Pred],
    preds_b: dict[str, Pred],
    gold: dict[str, dict] | None = None,
    k: int = 5,
    min_pos: int = MIN_POS,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    """Paired comparison B - A on recall@k and mAP: same images, same truth, same bootstrap resamples."""
    PA, T, ca = align(vocab, rows, preds_a, gold)
    PB, _, cb = align(vocab, rows, preds_b, gold)
    n = len(rows)
    ones = np.ones((1, n))
    groups = group_codes(rows)
    stats = {
        f"recall@{k}": (
            mean_stat(recall_at_k(PA, T, k, per_image=True)),
            mean_stat(recall_at_k(PB, T, k, per_image=True)),
        ),
        "mAP": (map_stat(PA, T, min_pos), map_stat(PB, T, min_pos)),
    }
    out: dict = {
        "format": "memeget-tag-compare",
        "version": 1,
        "n_images": n,
        "n_missing_pred": {"a": ca["n_missing_pred"], "b": cb["n_missing_pred"]},
        "metrics": {},
        "config": {"k": k, "min_pos": min_pos, "n_boot": n_boot, "seed": seed, "bootstrap_unit": "group"},
    }
    for name, (sa, sb) in stats.items():
        a, b = float(sa(ones)[0]), float(sb(ones)[0])
        lo, hi = bootstrap_ci(lambda W, sa=sa, sb=sb: sb(W) - sa(W), n, n_boot, seed, groups=groups)
        out["metrics"][name] = {"a": a, "b": b, "delta": b - a, "ci95": [lo, hi]}
    return _clean_float(out)


# ---------------------------------------------------------------- markdown


def _f(x) -> str:
    return "–" if x is None else f"{x:.3f}"


def format_markdown(rep: dict) -> str:
    c, m, ctl = rep["counts"], rep["metrics"], rep["control"] or {}
    lines = [
        f"images {c['n_images']} (with tags {c['n_with_tags']}), missing predictions {c['n_missing_pred']}, "
        f"empty {c['n_empty_pred']}, coverage {_f(c['coverage'])}, AP labels {c['n_ap_labels']}, gold {c['n_gold']}",
        "",
        "| metric | value | 95% CI | permuted control |",
        "|---|---|---|---|",
    ]
    for key, val in m.items():
        ci = rep["ci95"].get(key)
        cis = f"[{_f(ci[0])}, {_f(ci[1])}]" if ci else ""
        lines.append(f"| {key} | {_f(val)} | {cis} | {_f(ctl.get(key))} |")
    if rep.get("gold"):
        for key, val in rep["gold"].items():
            if key != "n":
                lines.append(f"| {key} (n={rep['gold']['n']}) | {_f(val)} | | |")
    src = rep["per_source"]
    if src:
        ks = rep["config"]["ks"]
        k = 5 if 5 in ks else ks[0]
        lines += ["", f"| source | n | recall@{k} | any_hit@{k} | precision_silver@{k} | mAP |", "|---|---|---|---|---|---|"]
        for s, d in src.items():
            lines.append(
                f"| {s} | {d['n']} | {_f(d[f'recall@{k}'])} | {_f(d[f'any_hit@{k}'])} "
                f"| {_f(d[f'precision_silver@{k}'])} | {_f(d['mAP'])} |"
            )
    cat = rep["per_category"]
    if cat:
        key = next(iter(next(iter(cat.values()))))
        lines += ["", f"| category | images | {key} |", "|---|---|---|"]
        for name, d in cat.items():
            lines.append(f"| {name} | {d['n']} | {_f(d[key])} |")
    return "\n".join(lines)


def format_compare_markdown(res: dict) -> str:
    lines = ["| metric | A | B | B − A | 95% paired CI |", "|---|---|---|---|---|"]
    for name, d in res["metrics"].items():
        lines.append(
            f"| {name} | {_f(d['a'])} | {_f(d['b'])} | {_f(d['delta'])} | [{_f(d['ci95'][0])}, {_f(d['ci95'][1])}] |"
        )
    mp = res["n_missing_pred"]
    lines.append(f"\nimages {res['n_images']}, missing predictions A {mp['a']}, B {mp['b']}")
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI


def _common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--data", help="dataset dir with vocab.json and manifest.jsonl")
    ap.add_argument("--vocab", help="vocab.json (default DATA/vocab.json)")
    ap.add_argument("--manifest", help="manifest.jsonl (default DATA/manifest.jsonl)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--gold", help="gold.jsonl: human-checked rows overriding silver tags")
    ap.add_argument("--min-pos", type=int, default=MIN_POS, help="min test positives for a label to enter mAP")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", help="JSON report path")


def _inputs(args) -> tuple[dict, list[dict], dict | None]:
    if not (args.data or (args.vocab and args.manifest)):
        raise SystemExit("need --data or both --vocab and --manifest")
    vocab = load_vocab(args.vocab or Path(args.data) / "vocab.json")
    rows = load_manifest(args.manifest or Path(args.data) / "manifest.jsonl", args.split)
    gold = load_gold(args.gold) if args.gold else None
    return vocab, rows, gold


def _write_json(path: str | Path, obj: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.write("\n")


def _main_score(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="score.py", description="Score tag predictions against silver/gold labels.")
    ap.add_argument("pred", help="predictions.jsonl")
    _common_args(ap)
    ap.add_argument("--k", default=",".join(map(str, DEFAULT_KS)), help="comma-separated cutoffs")
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    args = ap.parse_args(argv)
    vocab, rows, gold = _inputs(args)
    ks = [int(x) for x in args.k.split(",") if x]
    rep = score(vocab, rows, load_predictions(args.pred), gold, ks, args.min_pos, args.n_boot, args.n_perm, args.seed)
    rep["inputs"] = {"predictions": str(args.pred), "split": args.split, "gold": args.gold}
    out = args.out or str(Path(args.pred).with_suffix(".score.json"))
    _write_json(out, rep)
    print(format_markdown(rep))
    print(f"\nreport: {out}")
    return 0


def _main_compare(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="score.py compare", description="Paired comparison B - A.")
    ap.add_argument("a", help="baseline predictions.jsonl")
    ap.add_argument("b", help="candidate predictions.jsonl")
    _common_args(ap)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args(argv)
    vocab, rows, gold = _inputs(args)
    res = compare(
        vocab, rows, load_predictions(args.a), load_predictions(args.b), gold, args.k, args.min_pos, args.n_boot,
        args.seed,
    )
    res["inputs"] = {"a": str(args.a), "b": str(args.b), "split": args.split, "gold": args.gold}
    if args.out:
        _write_json(args.out, res)
    print(format_compare_markdown(res))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "compare":
        return _main_compare(argv[1:])
    if argv and argv[0] == "score":
        argv = argv[1:]
    return _main_score(argv)


if __name__ == "__main__":
    raise SystemExit(main())

"""Meme Atlas benchmark: how well do image encoders name a meme's format/character/entity.

Pure scoring functions use numpy + stdlib only; the CLI imports corpus/encoders lazily.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

import labels

_MEM_BUDGET = 1 << 23  # elements per float64 work matrix in knn_class_scores (~64 MB)
_DEFAULT_PROMPTS = (Path(__file__).resolve().parents[2]
                    / "native" / "app" / "src" / "main" / "assets" / "knowledge" / "label-prompts.json")


def label_space(records: Iterable, min_train: int = 3, min_eval: int = 1,
                exclude: Iterable[str] = labels.GENERIC_LABELS) -> list[str]:
    excluded = set(exclude)
    return sorted(
        name for name, (n_train, n_eval) in labels.label_counts(records).items()
        if name and name not in excluded and n_train >= min_train and n_eval >= min_eval
    )


def _label_csr(gallery_label_ids: Sequence[Sequence[int]], n_labels: int):
    """Rows grouped by label: (pair_rows sorted by label, present label ids, segment starts, counts)."""
    pair_rows = [r for r, ids in enumerate(gallery_label_ids) for _ in set(ids)]
    pair_labels = [l for ids in gallery_label_ids for l in sorted(set(ids))]
    rows = np.asarray(pair_rows, dtype=np.int64)
    labs = np.asarray(pair_labels, dtype=np.int64)
    if labs.size and (labs.min() < 0 or labs.max() >= n_labels):
        raise ValueError("gallery label id out of range")
    order = np.argsort(labs, kind="stable")
    rows, labs = rows[order], labs[order]
    present, starts, counts = np.unique(labs, return_index=True, return_counts=True)
    return rows, present, starts, counts


def knn_class_scores(query: np.ndarray, gallery: np.ndarray, gallery_label_ids: Sequence[Sequence[int]],
                     n_labels: int, k: int = 1, chunk: int = 256) -> np.ndarray:
    """[q, L] per-label mean of the top-k cosines among gallery rows carrying the label; -inf if none."""
    if k < 1:
        raise ValueError("k must be >= 1")
    query = np.asarray(query, dtype=np.float32)
    gallery = np.asarray(gallery, dtype=np.float32)
    out = np.full((len(query), n_labels), -np.inf, dtype=np.float32)
    rows, present, starts, counts = _label_csr(gallery_label_ids, n_labels)
    if present.size == 0 or len(query) == 0:
        return out
    n_pairs = rows.size
    if k > 1:
        seg = np.repeat(np.arange(present.size, dtype=np.float64) * 4.0, counts)
        take = np.minimum(counts, k)
        sel = np.concatenate([np.arange(s, s + t) for s, t in zip(starts, take)])
        sel_starts = np.concatenate([[0], np.cumsum(take)[:-1]])
        chunk = max(1, min(chunk, _MEM_BUDGET // n_pairs))
    for lo in range(0, len(query), chunk):
        sims = query[lo:lo + chunk] @ gallery.T
        pair_sims = sims[:, rows]
        if k == 1:
            out[lo:lo + chunk, present] = np.maximum.reduceat(pair_sims, starts, axis=1)
            continue
        # Sort descending within each label segment: segments are offset by 4 (cosines lie in [-1, 1]).
        key = seg - pair_sims.astype(np.float64)
        key.sort(axis=1)
        ranked = seg - key
        sums = np.add.reduceat(ranked[:, sel], sel_starts, axis=1)
        out[lo:lo + chunk, present] = (sums / take).astype(np.float32)
    return out


def zeroshot_scores(query: np.ndarray, label_vecs: np.ndarray) -> np.ndarray:
    return np.asarray(query, dtype=np.float32) @ np.asarray(label_vecs, dtype=np.float32).T


def fuse(mats: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """Weighted sum of per-row z-scores (over finite entries); any -inf input stays -inf."""
    if not mats or len(mats) != len(weights):
        raise ValueError("need one weight per matrix")
    total = np.zeros(mats[0].shape, dtype=np.float64)
    dead = np.zeros(mats[0].shape, dtype=bool)
    for mat, w in zip(mats, weights):
        m = np.asarray(mat, dtype=np.float64)
        finite = np.isfinite(m)
        dead |= ~finite
        n = np.maximum(finite.sum(axis=1, keepdims=True), 1)
        vals = np.where(finite, m, 0.0)
        mean = vals.sum(axis=1, keepdims=True) / n
        var = (np.where(finite, m - mean, 0.0) ** 2).sum(axis=1, keepdims=True) / n
        total += w * np.where(finite, (vals - mean) / np.maximum(np.sqrt(var), 1e-6), 0.0)
    total[dead] = -np.inf
    return total.astype(np.float32)


def raw_fuse(mats: list[np.ndarray]) -> np.ndarray:
    """Elementwise mean of raw scores; -inf wherever any input is -inf."""
    if not mats:
        raise ValueError("need at least one matrix")
    total = np.zeros(np.shape(mats[0]), dtype=np.float64)
    dead = np.zeros(total.shape, dtype=bool)
    for mat in mats:
        m = np.asarray(mat, dtype=np.float64)
        finite = np.isfinite(m)
        dead |= ~finite
        total += np.where(finite, m, 0.0)
    total /= len(mats)
    total[dead] = -np.inf
    return total.astype(np.float32)


def hybrid_scores(knn: np.ndarray, zs: np.ndarray, alpha: float) -> np.ndarray:
    """Raw-cosine blend alpha*knn + (1-alpha)*zs; zero-shot alone where the label has no gallery row."""
    knn = np.asarray(knn, dtype=np.float64)
    zs = np.asarray(zs, dtype=np.float64)
    finite = np.isfinite(knn)
    blend = alpha * np.where(finite, knn, 0.0) + (1.0 - alpha) * zs
    return np.where(finite, blend, zs).astype(np.float32)


def margin_conf(scores: np.ndarray) -> np.ndarray:
    """Per row: top-1 minus top-2 among finite entries; top-1 if only one finite entry; -inf if none."""
    s = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(s)
    n_finite = finite.sum(axis=1)
    out = np.full(len(s), -np.inf, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] == 0 or len(s) == 0:
        return out
    vals = np.where(finite, s, -np.inf)
    if s.shape[1] == 1:
        top1, top2 = vals[:, 0], np.full(len(s), -np.inf)
    else:
        part = -np.partition(-vals, 1, axis=1)
        top1, top2 = part[:, 0], part[:, 1]
    two = n_finite >= 2
    out[two] = top1[two] - top2[two]
    one = n_finite == 1
    out[one] = top1[one]
    return out


def best_ranks(scores: np.ndarray, targets: Sequence[Sequence[int]], label_names: Sequence[str]) -> np.ndarray:
    """0-based rank of the best-ranked target per query under (-score, name) order; -1 when no target."""
    name_rank = np.empty(len(label_names), dtype=np.int64)
    name_rank[np.argsort(np.asarray(label_names, dtype=object), kind="stable")] = np.arange(len(label_names))
    ranks = np.full(len(targets), -1, dtype=np.int64)
    for i, tgt in enumerate(targets):
        if not tgt:
            continue
        row = scores[i]
        best = len(label_names)
        for t in set(tgt):
            s = row[t]
            r = int(np.count_nonzero(row > s) + np.count_nonzero((row == s) & (name_rank < name_rank[t])))
            best = min(best, r)
        ranks[i] = best
    return ranks


def rank_metrics(scores: np.ndarray, targets: Sequence[Sequence[int]], label_names: Sequence[str]) -> dict:
    ranks = best_ranks(scores, targets, label_names)
    r = ranks[ranks >= 0]
    n = int(r.size)
    if n == 0:
        return {"top1": 0.0, "top5": 0.0, "mrr": 0.0, "n": 0, "skipped": int(ranks.size)}
    return {
        "top1": float(np.mean(r == 0)),
        "top5": float(np.mean(r < 5)),
        "mrr": float(np.mean(1.0 / (r + 1))),
        "n": n,
        "skipped": int(ranks.size - n),
    }


def _auroc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    if pos.size == 0 or neg.size == 0:
        return None
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="stable")
    sorted_v = allv[order]
    ranks = np.empty(allv.size, dtype=np.float64)
    # average 1-based ranks within ties
    _, first, counts = np.unique(sorted_v, return_index=True, return_counts=True)
    avg = first + (counts + 1) / 2.0
    ranks[order] = np.repeat(avg, counts)
    r_pos = ranks[: pos.size].sum()
    return float((r_pos - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


def open_set_metrics(known_conf, known_correct, unknown_conf) -> dict:
    """AUROC of known vs unknown queries by confidence, and coverage of known queries at precision >= 0.9."""
    kc = np.asarray(known_conf, dtype=np.float64)
    ok = np.asarray(known_correct, dtype=bool)
    uc = np.asarray(unknown_conf, dtype=np.float64)
    result = {"auroc": _auroc(kc, uc), "coverage_at_p90": 0.0, "threshold_at_p90": 0.0}
    if kc.size == 0:
        return result
    conf = np.concatenate([kc, uc])
    correct = np.concatenate([ok, np.zeros(uc.size, dtype=bool)])
    known = np.concatenate([np.ones(kc.size, dtype=bool), np.zeros(uc.size, dtype=bool)])
    order = np.argsort(-conf, kind="stable")
    conf, correct, known = conf[order], correct[order], known[order]
    accepted = np.arange(1, conf.size + 1)
    precision = np.cumsum(correct) / accepted
    coverage = np.cumsum(known) / kc.size
    # A threshold accepts every item with conf >= t, so only cut at the last item of a tie group.
    cut = np.append(conf[1:] != conf[:-1], True)
    valid = cut & (precision >= 0.9)
    if valid.any():
        i = int(np.flatnonzero(valid)[np.argmax(coverage[valid])])
        result["coverage_at_p90"] = float(coverage[i])
        result["threshold_at_p90"] = float(conf[i])
    return result


def heldout_labels(label_names: Iterable[str], frac: float = 0.2, seed: str = "atlas") -> set[str]:
    """Deterministic open-set split: the round(frac * n) labels with the smallest sha1(seed + label)."""
    names = sorted(set(label_names))
    keyed = sorted(names, key=lambda l: hashlib.sha1((seed + l).encode("utf-8")).hexdigest())
    return set(keyed[: int(round(frac * len(names)))])


def shuffled_knn_top1(query, gallery, gallery_label_ids, targets, label_names, perms: int = 10, seed: int = 0) -> float:
    """Control: kNN top-1 after randomly permuting which gallery row carries which labels."""
    if perms <= 0:
        return 0.0
    rng = np.random.default_rng(seed)
    tops = []
    for _ in range(perms):
        perm = rng.permutation(len(gallery_label_ids))
        ids = [gallery_label_ids[p] for p in perm]
        scores = knn_class_scores(query, gallery, ids, len(label_names), k=1)
        tops.append(rank_metrics(scores, targets, label_names)["top1"])
    return float(np.mean(tops))


# ---------------------------------------------------------------- CLI

def _top1_conf(m: np.ndarray) -> np.ndarray:
    return m.max(axis=1) if m.size else np.zeros(len(m))


def evaluate_method(name: str, scores_known: np.ndarray, scores_unknown: np.ndarray,
                    targets: Sequence[Sequence[int]], label_names: Sequence[str]) -> dict:
    """Rank metrics on known queries; open-set metrics with top-1 and margin confidence."""
    ranks = best_ranks(scores_known, targets, label_names)
    has_target = ranks >= 0
    correct = ranks[has_target] == 0
    by_top1 = open_set_metrics(_top1_conf(scores_known)[has_target], correct, _top1_conf(scores_unknown))
    by_margin = open_set_metrics(margin_conf(scores_known)[has_target], correct, margin_conf(scores_unknown))
    return {
        "method": name,
        **rank_metrics(scores_known, targets, label_names),
        **by_top1,
        **{f"{k}_margin": v for k, v in by_margin.items()},
    }


def _fmt(v) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def main(argv: Sequence[str] | None = None) -> None:
    import corpus
    import encoders

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--encoders", default="mobileclip_s2")
    ap.add_argument("--fuse", action="append", default=[], help="a+b: fused knn3 of the named encoders")
    ap.add_argument("--fuse-mode", choices=("raw", "z"), default="raw",
                    help="raw: mean of raw cosines; z: weighted per-row z-scores")
    ap.add_argument("--alphas", default="0.25,0.5,0.75",
                    help="comma list of kNN weights for hybrid@alpha (knn3 + zero-shot)")
    ap.add_argument("--sources", default=None, help="comma list; default all")
    ap.add_argument("--max-per-source", type=int, default=None)
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "memeget-atlas")
    ap.add_argument("--out", type=Path, default=Path("atlas-bench.json"))
    ap.add_argument("--shuffle-perms", type=int, default=10)
    ap.add_argument("--prompt", default="a meme of {label}")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--min-train", type=int, default=3)
    ap.add_argument("--vocab", type=Path, default=None, metavar="ENTRIES_JSONL",
                    help="restrict labels to the identity vocabulary of these Wikidata entries")
    ap.add_argument("--prompts", default=str(_DEFAULT_PROMPTS),
                    help="app label-prompts.json joined into the vocabulary; '' to skip")
    ap.add_argument("--kinds", default=None, help="comma list of canonical kinds to keep (needs --vocab)")
    ap.add_argument("--device", choices=("cpu", "mps"), default=None, help="sets ATLAS_DEVICE for encoders")
    args = ap.parse_args(argv)
    if args.kinds and args.vocab is None:
        ap.error("--kinds needs --vocab")
    if args.device:
        os.environ["ATLAS_DEVICE"] = args.device

    enc_names = [e for e in args.encoders.split(",") if e]
    try:
        alphas = [float(a) for a in args.alphas.split(",") if a.strip()]
    except ValueError:
        ap.error("--alphas must be a comma list of numbers")
    fuse_specs = [[p for p in spec.split("+") if p] for spec in args.fuse]
    for parts in fuse_specs:
        missing = set(parts) - set(enc_names)
        if missing:
            ap.error(f"--fuse names encoders not in --encoders: {sorted(missing)}")

    sources = args.sources.split(",") if args.sources else None
    records = corpus.load_all(corpus.default_roots(), sources=sources, max_per_source=args.max_per_source)
    voc = None
    vocab_counts = None
    if args.vocab is not None:
        import vocab
        import wikidata

        prompt_rows = vocab.load_prompt_labels(Path(args.prompts)) if args.prompts else []
        voc = vocab.build_vocab(wikidata.load_entries(args.vocab), prompt_rows)
        if args.kinds:
            voc = vocab.filter_kinds(voc, [k for k in args.kinds.split(",") if k])
        mapped = vocab.map_records(records, voc)
        vocab_counts = vocab.vocab_stats(records, mapped, voc.kind)
        vocab_counts["surfaces"] = len(voc.canonical)
        records = mapped
    space = label_space(records, min_train=args.min_train)
    held = heldout_labels(space)
    known_labels = [l for l in space if l not in held]
    index = {l: i for i, l in enumerate(known_labels)}
    space_set = set(space)

    gallery_recs, gallery_ids = [], []
    for r in records:
        ids = [index[l] for l in r.labels if l in index]
        if r.split == "train" and ids:
            gallery_recs.append(r)
            gallery_ids.append(ids)
    known_q, known_targets, unknown_q, unlabeled_eval = [], [], [], 0
    for r in records:
        if r.split != "eval":
            continue
        in_space = [l for l in r.labels if l in space_set]
        if not in_space:
            unlabeled_eval += 1
        elif all(l in held for l in in_space):
            unknown_q.append(r)
        else:
            known_q.append(r)
            known_targets.append([index[l] for l in in_space if l in index])
    query_recs = known_q + unknown_q

    counts = {
        "records_per_source": dict(Counter(r.source for r in records)),
        "labels": len(space),
        "known_labels": len(known_labels),
        "heldout_labels": len(held),
        "gallery": len(gallery_recs),
        "known_queries": len(known_q),
        "unknown_queries": len(unknown_q),
        "eval_without_space_label": unlabeled_eval,
        "encode_failures": {},
    }
    if voc is not None:
        vocab_counts["space_labels_per_kind"] = dict(sorted(Counter(voc.kind[l] for l in space).items()))
        counts["vocab"] = vocab_counts
    print(f"labels={len(space)} known={len(known_labels)} gallery={len(gallery_recs)} "
          f"known_q={len(known_q)} unknown_q={len(unknown_q)}", file=sys.stderr)

    results: list[dict] = []
    knn3_by_enc: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # name -> (kept query idx, knn3 scores)
    for enc_name in enc_names:
        t0 = time.perf_counter()
        enc = encoders.get(enc_name)
        g_vecs, g_kept = encoders.cached_image_embeddings(enc, [r.path for r in gallery_recs], args.cache, args.batch)
        q_vecs, q_kept = encoders.cached_image_embeddings(enc, [r.path for r in query_recs], args.cache, args.batch)
        counts["encode_failures"][enc_name] = {
            "gallery": len(gallery_recs) - len(g_kept),
            "queries": len(query_recs) - len(q_kept),
        }
        g_ids = [gallery_ids[i] for i in g_kept]
        order = np.argsort(np.asarray(q_kept, dtype=np.int64), kind="stable")  # known queries first
        q_idx = np.asarray(q_kept, dtype=np.int64)[order]
        q_vecs = q_vecs[order]
        n_known = int(np.count_nonzero(q_idx < len(known_q)))
        k_targets = [known_targets[i] for i in q_idx[:n_known].tolist()]

        def evaluate(name: str, scores: np.ndarray) -> dict:
            row = evaluate_method(name, scores[:n_known], scores[n_known:], k_targets, known_labels)
            results.append(row)
            return row

        for k in (1, 3):
            scores = knn_class_scores(q_vecs, g_vecs, g_ids, len(known_labels), k=k)
            row = evaluate(f"{enc_name}/knn{k}", scores)
            if k == 1:
                row["shuffled_top1"] = shuffled_knn_top1(
                    q_vecs[:n_known], g_vecs, g_ids, k_targets, known_labels, perms=args.shuffle_perms)
            else:
                knn3_by_enc[enc_name] = (q_idx, scores)
        if enc.has_text and known_labels:
            label_vecs = enc.embed_texts([args.prompt.format(label=l) for l in known_labels])
            zs = zeroshot_scores(q_vecs, label_vecs)
            evaluate(f"{enc_name}/zeroshot", zs)
            knn3 = knn3_by_enc[enc_name][1]
            for alpha in alphas:
                evaluate(f"{enc_name}/hybrid@{alpha:g}", hybrid_scores(knn3, zs, alpha))
        print(f"{enc_name}: {time.perf_counter() - t0:.1f}s", file=sys.stderr)

    for parts in fuse_specs:
        common = set(range(len(query_recs)))
        for p in parts:
            common &= set(knn3_by_enc[p][0].tolist())
        keep = np.asarray(sorted(common), dtype=np.int64)
        mats = []
        for p in parts:
            idx, scores = knn3_by_enc[p]
            pos = {q: i for i, q in enumerate(idx.tolist())}
            mats.append(scores[[pos[q] for q in keep.tolist()]])
        if args.fuse_mode == "raw":
            fused, suffix = raw_fuse(mats), "/knn3"
        else:
            fused, suffix = fuse(mats, [1.0 / len(parts)] * len(parts)), "/knn3z"
        n_known = int(np.count_nonzero(keep < len(known_q)))
        k_targets = [known_targets[i] for i in keep[:n_known].tolist()]
        results.append(evaluate_method("+".join(parts) + suffix, fused[:n_known], fused[n_known:],
                                       k_targets, known_labels))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"counts": counts, "results": results}, indent=2))
    print("| method | top1 | top5 | mrr | auroc | cov@p90 | auroc_m | cov@p90_m |")
    print("|---|---|---|---|---|---|---|---|")
    for r in results:
        print(f"| {r['method']} | {_fmt(r['top1'])} | {_fmt(r['top5'])} | {_fmt(r['mrr'])} "
              f"| {_fmt(r['auroc'])} | {_fmt(r['coverage_at_p90'])} "
              f"| {_fmt(r['auroc_margin'])} | {_fmt(r['coverage_at_p90_margin'])} |")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Context-to-meme selection evaluation (L3).

Stdlib only. Reads JSONL query, ranking, and library files supplied via CLI
arguments. Never embeds corpus paths or source names.
"""

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path

DEFAULT_PRIMARY = ["sel_R@1", "sel_R@5", "sel_MRR", "sel_nDCG@10"]
ALL_METRICS = ["sel_R@1", "sel_R@5", "sel_R@10", "sel_MRR", "sel_nDCG@10"]
DEFAULT_MARGIN = 0.01
DEFAULT_WIN_MARGIN = 0.01
DEFAULT_N_BOOT = 2000
DEFAULT_SEED = 0


class EvalError(Exception):
    pass


def iter_jsonl(path, label=None):
    p = Path(path)
    label = label or str(p)
    try:
        f = p.open("r", encoding="utf-8")
    except OSError as exc:
        raise EvalError(f"cannot open {label}: {exc}") from exc
    with f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvalError(f"{label}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise EvalError(f"{label}:{lineno}: expected a JSON object")
            yield label, lineno, obj


def require_qid(obj, label, lineno):
    qid = obj.get("qid")
    if not isinstance(qid, str) or not qid:
        raise EvalError(f"{label}:{lineno}: missing or invalid qid")
    return qid


def load_query_rows(path):
    rows = []
    seen = set()
    for label, lineno, obj in iter_jsonl(path, "queries"):
        qid = require_qid(obj, label, lineno)
        if qid in seen:
            raise EvalError(f"{label}:{lineno}: duplicate query qid: {qid}")
        seen.add(qid)
        rows.append(obj)
    return rows


def normalize_gold(obj, label, lineno):
    gold = obj.get("gold")
    if not isinstance(gold, list) or not gold:
        raise EvalError(f"{label}:{lineno}: gold must be a non-empty list")
    rels = {}
    for item in gold:
        if isinstance(item, str):
            mid, rel = item, 2
        elif isinstance(item, dict):
            mid = item.get("id")
            rel = item.get("rel", 2)
            if isinstance(rel, bool) or not isinstance(rel, (int, float)):
                raise EvalError(f"{label}:{lineno}: invalid gold rel: {rel!r}")
            if rel not in (1, 2):
                raise EvalError(f"{label}:{lineno}: gold rel must be 1 or 2")
            rel = int(rel)
        else:
            raise EvalError(f"{label}:{lineno}: invalid gold item")
        if not isinstance(mid, str) or not mid:
            raise EvalError(f"{label}:{lineno}: invalid gold id")
        rels[mid] = max(rels.get(mid, 0), rel)
    return rels


def load_queries(path):
    rows = load_query_rows(path)
    queries = []
    for idx, obj in enumerate(rows, 1):
        qid = obj["qid"]
        gold_rels = normalize_gold(obj, "queries", idx)
        queries.append(
            {
                "qid": qid,
                "split": obj.get("split", ""),
                "situation": obj.get("situation", ""),
                "gold": gold_rels,
            }
        )
    return queries


def load_rankings(path):
    rankings = {}
    for label, lineno, obj in iter_jsonl(path, "rankings"):
        qid = require_qid(obj, label, lineno)
        if qid in rankings:
            raise EvalError(f"{label}:{lineno}: duplicate ranking qid: {qid}")
        ranked = obj.get("ranked_ids")
        if not isinstance(ranked, list):
            raise EvalError(f"{label}:{lineno}: ranked_ids must be a list")
        for mid in ranked:
            if not isinstance(mid, str) or not mid:
                raise EvalError(f"{label}:{lineno}: invalid ranked id: {mid!r}")
        rankings[qid] = ranked
    return rankings


def query_metrics(gold_rels, ranked_ids):
    first_rank = None
    for rank, mid in enumerate(ranked_ids, 1):
        if mid in gold_rels:
            first_rank = rank
            break
    mrr = 0.0 if first_rank is None else 1.0 / first_rank

    def recall_at(k):
        return 1.0 if any(mid in gold_rels for mid in ranked_ids[:k]) else 0.0

    dcg = 0.0
    seen = set()
    for rank, mid in enumerate(ranked_ids[:10], 1):
        if mid in seen:
            continue
        seen.add(mid)
        rel = gold_rels.get(mid)
        if rel:
            dcg += ((2 ** rel) - 1) / math.log2(rank + 1)
    ideal_rels = sorted(gold_rels.values(), reverse=True)[:10]
    idcg = 0.0
    for rank, rel in enumerate(ideal_rels, 1):
        idcg += ((2 ** rel) - 1) / math.log2(rank + 1)
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "sel_R@1": recall_at(1),
        "sel_R@5": recall_at(5),
        "sel_R@10": recall_at(10),
        "sel_MRR": mrr,
        "sel_nDCG@10": ndcg,
    }


def summarize(per_query):
    n = len(per_query)
    if n == 0:
        raise EvalError("no queries to score")
    out = {}
    for metric in ALL_METRICS:
        total = 0.0
        for qid in per_query:
            total += per_query[qid][metric]
        out[metric] = {"n": n, "mean": total / n}
    return out


def score_rankings(queries, rankings):
    query_qids = [q["qid"] for q in queries]
    missing = [qid for qid in query_qids if qid not in rankings]
    if missing:
        sample = ", ".join(missing[:5])
        raise EvalError(
            f"rankings missing {len(missing)} query qid(s): {sample}"
            + (" ..." if len(missing) > 5 else "")
        )
    per_query = {}
    for q in queries:
        per_query[q["qid"]] = query_metrics(q["gold"], rankings[q["qid"]])
    return per_query, summarize(per_query)


def percentile(sorted_vals, p):
    if not sorted_vals:
        raise EvalError("empty bootstrap distribution")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * p
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def paired_bootstrap_ci(diffs_by_metric, n_boot, seed):
    if n_boot <= 0:
        raise EvalError("--n-boot must be positive")
    metrics = list(diffs_by_metric)
    n = len(diffs_by_metric[metrics[0]])
    if n == 0:
        raise EvalError("no paired queries for bootstrap")
    rng = random.Random(seed)
    samples = {m: [] for m in metrics}
    for _ in range(n_boot):
        indices = [rng.randrange(n) for _ in range(n)]
        for metric in metrics:
            vals = diffs_by_metric[metric]
            total = 0.0
            for idx in indices:
                total += vals[idx]
            samples[metric].append(total / n)
    cis = {}
    for metric in metrics:
        vals = sorted(samples[metric])
        cis[metric] = [percentile(vals, 0.025), percentile(vals, 0.975)]
    return cis


def load_rules(path):
    if not path:
        return {}
    try:
        with Path(path).open("r", encoding="utf-8") as f:
            rules = json.load(f)
    except OSError as exc:
        raise EvalError(f"cannot open rules file {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise EvalError(f"invalid rules JSON {path}: {exc}") from exc
    if not isinstance(rules, dict):
        raise EvalError("rules file must contain a JSON object")
    return rules


def resolve_eval_config(args, rules):
    primary = rules.get("primary", DEFAULT_PRIMARY)
    if not isinstance(primary, list) or not primary:
        raise EvalError("rules primary must be a non-empty list")
    for metric in primary:
        if metric not in ALL_METRICS:
            raise EvalError(f"unknown primary metric in rules: {metric!r}")
    margin = float(rules.get("margin", DEFAULT_MARGIN))
    win_margin = float(rules.get("win_margin", DEFAULT_WIN_MARGIN))
    boot = rules.get("bootstrap", {})
    if not isinstance(boot, dict):
        raise EvalError("rules bootstrap must be an object")
    n_boot = args.n_boot if args.n_boot is not None else int(boot.get("n", DEFAULT_N_BOOT))
    seed = args.seed if args.seed is not None else int(boot.get("seed", DEFAULT_SEED))
    if n_boot <= 0:
        raise EvalError("--n-boot must be positive")
    return primary, margin, win_margin, n_boot, seed


def write_jsonl(path, rows):
    out = Path(path)
    if out.parent and not out.parent.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            num = float(text)
        except ValueError:
            return None
        if math.isnan(num):
            return None
        return num
    return None


def cmd_score(args):
    rules = load_rules(args.rules)
    primary, margin, win_margin, n_boot, seed = resolve_eval_config(args, rules)

    queries = load_queries(args.queries)
    rankings = load_rankings(args.rankings)
    cand_per_query, cand_summary = score_rankings(queries, rankings)

    if args.baseline:
        baseline_rankings = load_rankings(args.baseline)
        base_per_query, base_summary = score_rankings(queries, baseline_rankings)
        diffs = {metric: [] for metric in primary}
        for q in queries:
            qid = q["qid"]
            for metric in primary:
                diffs[metric].append(
                    cand_per_query[qid][metric] - base_per_query[qid][metric]
                )
        cis = paired_bootstrap_ci(diffs, n_boot, seed)
        delta = {}
        failing = []
        for metric in primary:
            mean_diff = sum(diffs[metric]) / len(diffs[metric])
            ci = cis[metric]
            delta[metric] = {"delta": mean_diff, "ci95": ci}
            if ci[0] < -margin:
                failing.append(metric)
        no_loss = all(cis[metric][0] >= -margin for metric in primary)
        win = no_loss and any(cis[metric][0] >= win_margin for metric in primary)
        result = {
            "base": base_summary,
            "cand": cand_summary,
            "delta": delta,
            "no_loss": no_loss,
            "win": win,
            "failing": failing,
        }
    else:
        result = {
            "base": None,
            "cand": cand_summary,
            "delta": {},
            "no_loss": None,
            "win": None,
            "failing": [],
        }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def cmd_baseline(args):
    queries = load_query_rows(args.queries)
    library = []
    for label, lineno, obj in iter_jsonl(args.library, "library"):
        mid = obj.get("id")
        if not isinstance(mid, str) or not mid:
            raise EvalError(f"{label}:{lineno}: missing or invalid library id")
        library.append(obj)

    def sort_key(row):
        num = parse_number(row.get(args.key))
        if num is None:
            return (1, 0.0, row["id"])
        return (0, -num, row["id"])

    library.sort(key=sort_key)
    ranked_ids = [row["id"] for row in library]
    rows = [{"qid": obj["qid"], "ranked_ids": ranked_ids} for obj in queries]
    write_jsonl(args.out, rows)
    return 0


def cmd_shuffle(args):
    rows = load_query_rows(args.queries)
    if not rows:
        raise EvalError("queries file is empty")
    for obj in rows:
        if not isinstance(obj.get("situation"), str):
            raise EvalError(f"query {obj['qid']!r} has invalid situation")
    situations = [obj["situation"] for obj in rows]
    rng = random.Random(args.seed)
    original = list(situations)
    rng.shuffle(situations)

    # If a fixed point occurs, rotate the permuted list by one. If rotation
    # alone cannot remove every fixed point, try deterministic rotations of the
    # original order; this succeeds for distinct texts and never invents text.
    def is_derangement(values):
        return all(values[i] != original[i] for i in range(len(original)))

    n = len(rows)
    if n > 1 and not is_derangement(situations):
        situations = situations[1:] + situations[:1]
        if not is_derangement(situations):
            for shift in range(1, n):
                candidate = original[shift:] + original[:shift]
                if is_derangement(candidate):
                    situations = candidate
                    break

    out_rows = []
    for obj, situation in zip(rows, situations):
        new_obj = dict(obj)
        new_obj["situation"] = situation
        out_rows.append(new_obj)
    write_jsonl(args.out, out_rows)
    return 0


def cmd_validate(args):
    queries = load_query_rows(args.queries)
    rankings = {}
    duplicate_qids = []
    ranked_ids_seen = set()
    for label, lineno, obj in iter_jsonl(args.rankings, "rankings"):
        qid = require_qid(obj, label, lineno)
        if qid in rankings:
            duplicate_qids.append(qid)
            continue
        ranked = obj.get("ranked_ids")
        if not isinstance(ranked, list):
            raise EvalError(f"{label}:{lineno}: ranked_ids must be a list")
        for mid in ranked:
            if not isinstance(mid, str) or not mid:
                raise EvalError(f"{label}:{lineno}: invalid ranked id: {mid!r}")
        rankings[qid] = ranked
        ranked_ids_seen.update(ranked)

    query_qids = [obj["qid"] for obj in queries]
    query_set = set(query_qids)
    ranking_set = set(rankings)
    missing_qids = [qid for qid in query_qids if qid not in ranking_set]
    extra_qids = sorted(ranking_set - query_set)

    unknown_ids = []
    if args.library:
        library_ids = set()
        for label, lineno, obj in iter_jsonl(args.library, "library"):
            mid = obj.get("id")
            if not isinstance(mid, str) or not mid:
                raise EvalError(f"{label}:{lineno}: missing or invalid library id")
            library_ids.add(mid)
        unknown_ids = sorted(mid for mid in ranked_ids_seen if mid not in library_ids)

    errors = []
    if duplicate_qids:
        errors.append(f"duplicate ranking qids: {len(duplicate_qids)}")
    if missing_qids:
        errors.append(f"missing ranking qids: {len(missing_qids)}")
    if unknown_ids:
        errors.append(f"ranked ids absent from library: {len(unknown_ids)}")

    ok = not errors
    result = {
        "ok": ok,
        "queries": len(queries),
        "rankings": len(rankings),
        "missing_qids": missing_qids[:100],
        "extra_qids": extra_qids[:100],
        "duplicate_qids": duplicate_qids[:100],
        "unknown_ranked_ids": unknown_ids[:100],
        "errors": errors,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if ok else 1


def normalize_for_match(text):
    return re.sub(r"\s+", " ", str(text).strip()).casefold()


def collect_text_values(value, out):
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, dict):
        for key in sorted(value):
            collect_text_values(value[key], out)
    elif isinstance(value, list):
        for item in value:
            collect_text_values(item, out)


def load_docs(path, label="docs"):
    docs = {}
    for lbl, lineno, obj in iter_jsonl(path, label):
        doc_id = obj.get("id")
        if not isinstance(doc_id, str) or not doc_id:
            raise EvalError(f"{lbl}:{lineno}: missing or invalid doc id")
        if doc_id in docs:
            raise EvalError(f"{lbl}:{lineno}: duplicate doc id: {doc_id}")
        payload = {key: value for key, value in obj.items() if key != "id"}
        raw_texts = []
        collect_text_values(payload, raw_texts)
        docs[doc_id] = [
            norm
            for norm in (normalize_for_match(text) for text in raw_texts)
            if norm
        ]
    return docs


def cmd_substring(args):
    query_rows = load_query_rows(args.queries)
    library = []
    for label, lineno, obj in iter_jsonl(args.library, "library"):
        mid = obj.get("id")
        if not isinstance(mid, str) or not mid:
            raise EvalError(f"{label}:{lineno}: missing or invalid library id")
        library.append(obj)
    docs = load_docs(args.docs)

    token_re = re.compile(r"[a-z0-9']+")
    doc_cache = {}
    for row in library:
        mid = row["id"]
        texts = docs.get(mid, [])
        tokens = set()
        for text in texts:
            for token in token_re.findall(text):
                if len(token) >= 2:
                    tokens.add(token)
        doc_cache[mid] = (texts, tokens)

    out_rows = []
    for q in query_rows:
        situation = q.get("situation")
        if not isinstance(situation, str):
            raise EvalError(f"query {q['qid']!r} has invalid situation")
        q_norm = normalize_for_match(situation)
        q_tokens = {
            tok for tok in token_re.findall(q_norm) if len(tok) >= 2
        } or {q_norm}
        scored = []
        for row in library:
            mid = row["id"]
            texts, tokens = doc_cache[mid]
            exact = 1 if any(q_norm in text for text in texts) else 0
            overlap = len(q_tokens & tokens) / len(q_tokens)
            smiles = parse_number(row.get("smiles"))
            if smiles is None:
                smiles_key = (1, 0.0)
            else:
                smiles_key = (0, -smiles)
            scored.append((-exact, -overlap, smiles_key, mid))
        scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        out_rows.append(
            {"qid": q["qid"], "ranked_ids": [item[3] for item in scored]}
        )
    write_jsonl(args.out, out_rows)
    return 0


def cmd_leak(args):
    if args.min_len <= 0:
        raise EvalError("--min-len must be positive")
    query_rows = load_query_rows(args.queries)
    docs = load_docs(args.docs)
    total = 0
    examples = []
    for q in query_rows:
        situation = q.get("situation")
        if not isinstance(situation, str):
            continue
        s_norm = normalize_for_match(situation)
        if len(s_norm) < args.min_len:
            continue
        for doc_id, texts in docs.items():
            if any(s_norm in text for text in texts):
                total += 1
                if len(examples) < args.max_examples:
                    examples.append(
                        {
                            "qid": q["qid"],
                            "doc_id": doc_id,
                            "situation": situation[:160],
                        }
                    )
    result = {
        "ok": total == 0,
        "queries": len(query_rows),
        "docs": len(docs),
        "min_len": args.min_len,
        "leaks": total,
        "examples": examples,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if total == 0 else 1


def build_parser():
    parser = argparse.ArgumentParser(
        prog="context_eval.py",
        description="Evaluate context-to-meme selection rankings (L3).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser("score", help="score candidate rankings, optionally vs baseline")
    p_score.add_argument("--queries", required=True, help="queries JSONL path")
    p_score.add_argument("--rankings", required=True, help="candidate rankings JSONL path")
    p_score.add_argument("--baseline", help="baseline rankings JSONL path")
    p_score.add_argument("--rules", help="rules JSON path (defaults to built-in rules)")
    p_score.add_argument("--n-boot", type=int, default=None, help="bootstrap resamples (default 2000 or rules)")
    p_score.add_argument("--seed", type=int, default=None, help="bootstrap seed (default 0 or rules)")
    p_score.set_defaults(func=cmd_score)

    p_base = sub.add_parser("baseline", help="build a popularity baseline ranking file")
    p_base.add_argument("--queries", required=True, help="queries JSONL path")
    p_base.add_argument("--library", required=True, help="library JSONL path")
    p_base.add_argument("--out", required=True, help="output rankings JSONL path")
    p_base.add_argument("--key", default="smiles", help="numeric library field to sort descending")
    p_base.set_defaults(func=cmd_baseline)

    p_shuf = sub.add_parser("shuffle", help="permute situation texts across queries")
    p_shuf.add_argument("--queries", required=True, help="queries JSONL path")
    p_shuf.add_argument("--out", required=True, help="output shuffled queries JSONL path")
    p_shuf.add_argument("--seed", type=int, default=DEFAULT_SEED, help="permutation seed")
    p_shuf.set_defaults(func=cmd_shuffle)

    p_val = sub.add_parser("validate", help="validate query coverage and ranked ids")
    p_val.add_argument("--queries", required=True, help="queries JSONL path")
    p_val.add_argument("--rankings", required=True, help="rankings JSONL path")
    p_val.add_argument("--library", help="library JSONL path for ranked-id checks")
    p_val.set_defaults(func=cmd_validate)

    p_sub = sub.add_parser(
        "substring",
        help="build a lexical substring/token-overlap control ranking file",
    )
    p_sub.add_argument("--queries", required=True, help="queries JSONL path")
    p_sub.add_argument("--library", required=True, help="library JSONL path")
    p_sub.add_argument(
        "--docs",
        required=True,
        help="indexed docs JSONL path (id + text fields or texts list)",
    )
    p_sub.add_argument("--out", required=True, help="output rankings JSONL path")
    p_sub.set_defaults(func=cmd_substring)

    p_leak = sub.add_parser(
        "leak",
        help="fail if any query situation appears verbatim in indexed docs",
    )
    p_leak.add_argument("--queries", required=True, help="queries JSONL path")
    p_leak.add_argument("--docs", required=True, help="indexed docs JSONL path")
    p_leak.add_argument(
        "--min-len",
        type=int,
        default=15,
        help="minimum normalized situation length to check (default: 15)",
    )
    p_leak.add_argument(
        "--max-examples",
        type=int,
        default=20,
        help="maximum example leaks to print (default: 20)",
    )
    p_leak.set_defaults(func=cmd_leak)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except EvalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

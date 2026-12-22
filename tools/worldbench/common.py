"""Shared WorldBench constants, manifest helpers, normalization and statistics."""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Sequence

DATASET = "worldbench_v1"
SCHEMA_VERSION = 1
SPLITS = ("dev", "test")
TOTAL_ITEMS = 600
KNOWN_TOTAL = 300
UNKNOWN_TOTAL = 300
KNOWN_PER_SPLIT = 150
UNKNOWN_PER_SPLIT = 150
ACTOR_SLICE_TOTAL = 50
ACTOR_SLICE_PER_SPLIT = 25

# Per-half and total minimums from the frozen WorldBench v1 design.
PER_HALF_CATEGORY_MINIMUMS = {
    "tv_character": 30,
    "film_character": 18,
    "actor_personality": 24,
    "show_film_franchise": 18,
    "video_game": 18,
    "tech_founder_ceo": 18,
    "politics_public_figure": 15,
    "meme_format": 9,
}
CATEGORY_MINIMUMS = {k: v * 2 for k, v in PER_HALF_CATEGORY_MINIMUMS.items()}

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalize_name(value: Any) -> str:
    """Lowercase ASCII-folded name: strip punctuation, collapse spaces and a leading 'the'."""
    if value is None:
        return ""
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    text = _NON_ALNUM.sub(" ", text.lower()).strip()
    if text.startswith("the "):
        text = text[4:].strip()
    return " ".join(text.split())


def gold_aliases(gold: dict) -> set[str]:
    """All normalized names that count as a correct entity answer."""
    out = set()
    name = normalize_name(gold.get("entity_name"))
    if name:
        out.add(name)
    for alias in gold.get("aliases") or []:
        n = normalize_name(alias)
        if n:
            out.add(n)
    return out


def work_aliases(work: Any) -> set[str]:
    """Normalized aliases for a gold work/franchise entry (string or object)."""
    if not work:
        return set()
    if isinstance(work, str):
        n = normalize_name(work)
        return {n} if n else set()
    out = set()
    for key in ("name", "aliases"):
        val = work.get(key)
        if isinstance(val, str):
            n = normalize_name(val)
            if n:
                out.add(n)
        elif isinstance(val, list):
            for item in val:
                n = normalize_name(item)
                if n:
                    out.add(n)
    return out


def realm_set(values: Iterable[Any]) -> set[str]:
    return {normalize_name(v) for v in values if normalize_name(v)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            rows.append(row)
    return rows


def dump_jsonl(path: Path, rows: Sequence[dict]) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def image_digest(rows: Sequence[dict]) -> str:
    """Stable digest over every item id and declared image hash."""
    lines = [f"{r.get('id','')}:{r.get('image_sha256','')}\n" for r in sorted(rows, key=lambda r: str(r.get("id", "")))]
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. Returns (rate, low, high)."""
    if total <= 0:
        return 0.0, 0.0, 1.0
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return p, max(0.0, center - margin), min(1.0, center + margin)


def bootstrap_mean_ci(values: Sequence[float], resamples: int = 2000, seed: int = 0) -> dict:
    arr = [float(v) for v in values]
    if not arr:
        return {"n": 0, "mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rng = random.Random(seed)
    n = len(arr)
    means = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += arr[rng.randrange(n)]
        means.append(total / n)
    means.sort()

    def pick(q: float) -> float:
        idx = min(len(means) - 1, max(0, int(round(q * (len(means) - 1)))))
        return means[idx]

    return {
        "n": n,
        "mean": sum(arr) / n,
        "ci_low": pick(0.025),
        "ci_high": pick(0.975),
    }


def paired_bootstrap_delta(
    base: Sequence[float], candidate: Sequence[float], resamples: int = 2000, seed: int = 0
) -> dict:
    """Paired bootstrap of candidate minus base at the item level."""
    if len(base) != len(candidate):
        raise ValueError("paired series must have equal length")
    if not base:
        return {"n": 0, "delta": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    b = [float(v) for v in base]
    c = [float(v) for v in candidate]
    n = len(b)
    rng = random.Random(seed)
    deltas = []
    for _ in range(resamples):
        sb = 0.0
        sc = 0.0
        for _ in range(n):
            i = rng.randrange(n)
            sb += b[i]
            sc += c[i]
        deltas.append((sc - sb) / n)
    deltas.sort()

    def pick(q: float) -> float:
        idx = min(len(deltas) - 1, max(0, int(round(q * (len(deltas) - 1)))))
        return deltas[idx]

    mean_delta = sum(c) / n - sum(b) / n
    return {
        "n": n,
        "delta": mean_delta,
        "ci_low": pick(0.025),
        "ci_high": pick(0.975),
        "resamples": resamples,
        "seed": seed,
    }

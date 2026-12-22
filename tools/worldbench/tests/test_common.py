import math

from common import (
    bootstrap_mean_ci,
    gold_aliases,
    normalize_name,
    paired_bootstrap_delta,
    wilson_ci,
    work_aliases,
)


def test_normalize_name():
    assert normalize_name("  The  Gavin Belson!! ") == "gavin belson"
    assert normalize_name("Silicon Valley (TV series)") == "silicon valley tv series"
    assert normalize_name("Café") == "cafe"
    assert normalize_name(None) == ""


def test_gold_and_work_aliases():
    gold = {"entity_name": "The Matrix", "aliases": ["Matrix, The", ""]}
    assert gold_aliases(gold) == {"matrix", "matrix the"}
    assert work_aliases({"name": "Silicon Valley", "aliases": ["SV"]}) == {"silicon valley", "sv"}
    assert work_aliases(None) == set()


def test_wilson_ci_bounds():
    rate, low, high = wilson_ci(0, 150)
    assert rate == 0.0
    assert low == 0.0
    assert 0.0 < high < 0.05
    rate, low, high = wilson_ci(75, 150)
    assert math.isclose(rate, 0.5)
    assert low < rate < high


def test_bootstrap_deterministic_and_paired():
    vals = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    a = bootstrap_mean_ci(vals, resamples=200, seed=0)
    b = bootstrap_mean_ci(vals, resamples=200, seed=0)
    assert a == b
    assert a["n"] == 6
    assert a["ci_low"] <= a["mean"] <= a["ci_high"]

    base = [0.0, 0.0, 0.0, 0.0]
    cand = [1.0, 0.0, 0.0, 0.0]
    d = paired_bootstrap_delta(base, cand, resamples=200, seed=0)
    assert d["n"] == 4
    assert d["delta"] == 0.25
    assert d["ci_low"] >= 0.0
    assert d["ci_high"] <= 1.0
    assert d == paired_bootstrap_delta(base, cand, resamples=200, seed=0)

import math

import score


def _row(item_id, split, known, *, gold=None, slice_flag=False):
    return {
        "id": item_id,
        "split": split,
        "known": known,
        "category": "actor_personality" if known else "unknown",
        "actor_vs_character": slice_flag,
        "gold": gold,
    }


def _gold(name, *, work=None, realms=("tv", "comedy"), alt=None):
    return {
        "entity_name": name,
        "aliases": [name + " Alt"],
        "work": work,
        "realms": list(realms),
        "wrong_kind_alt": alt,
    }


def test_metrics_aliases_work_realms_and_actor_slice():
    rows = [
        _row("d1", "dev", True, gold=_gold("Gavin Belson", work="Silicon Valley", realms=("tech", "tv"), alt="Matt Ross"), slice_flag=True),
        _row("d2", "dev", True, gold=_gold("Other", work="Other Show")),
        _row("du", "dev", False),
    ]
    preds = {
        "d1": {
            "top_entities": [{"name": "Gavin Belson Alt", "score": 0.9}, {"name": "Other", "score": 0.1}],
            "confidence": 0.9,
            "top_work": "Silicon Valley",
            "top_realms": ["tv", "tech", "extra"],
        },
        "d2": {
            "top_entities": [{"name": "Wrong", "score": 0.8}],
            "confidence": 0.8,
            "top_work": "Wrong Show",
            "top_realms": ["tv"],
        },
        "du": {"top_entities": [{"name": "Gavin Belson", "score": 0.7}], "confidence": 0.7},
    }
    result = score.evaluate_split(rows, preds, "dev", tau=0.85)
    m = result["metrics"]
    assert m["entity_top1"] == 0.5
    assert m["entity_top5"] == 0.5
    assert m["franchise_top1"] == 0.5 and m["franchise_n"] == 2
    assert math.isclose(m["realm_recall_at_5"], (1.0 + 0.5) / 2)
    assert m["actor_slice_top1"] == 1.0
    assert m["actor_slice_wrong_kind_rate"] == 0.0
    assert m["actor_slice_n"] == 1
    os_ = result["open_set"]
    assert os_["known_accepted"] == 1
    assert os_["coverage_at_p90"] == 0.5
    assert os_["unknown_accepted"] == 0
    assert os_["unknown_false_accept_rate"] == 0.0


def test_wrong_kind_counts_as_error_on_actor_slice():
    rows = [_row("d1", "dev", True, gold=_gold("Gavin Belson", work="Silicon Valley", alt="Matt Ross"), slice_flag=True)]
    preds = {
        "d1": {"top_entities": [{"name": "Matt Ross", "score": 0.9}], "confidence": 0.9, "top_realms": ["tv"]}
    }
    result = score.evaluate_split(rows, preds, "dev", tau=0.5)
    m = result["metrics"]
    assert m["entity_top1"] == 0.0
    assert m["actor_slice_wrong_kind_rate"] == 1.0


def test_calibrate_tau_selects_dev_coverage_at_p90():
    rows = [
        _row("k1", "dev", True, gold=_gold("A")),
        _row("k2", "dev", True, gold=_gold("B")),
        _row("k3", "dev", True, gold=_gold("C")),
        _row("k4", "dev", True, gold=_gold("D")),
        _row("u1", "dev", False),
    ]
    preds = {
        "k1": {"top_entities": [{"name": "A", "score": 0.9}], "confidence": 0.9},
        "k2": {"top_entities": [{"name": "B", "score": 0.8}], "confidence": 0.8},
        "k3": {"top_entities": [{"name": "wrong", "score": 0.7}], "confidence": 0.7},
        "k4": {"top_entities": [{"name": "D", "score": 0.6}], "confidence": 0.6},
        "u1": {"top_entities": [{"name": "A", "score": 0.2}], "confidence": 0.2},
    }
    calib = score.calibrate_tau(rows, preds, split="dev", p90=0.90)
    assert calib["threshold"] == 0.8
    assert calib["accepted"] == 2
    assert calib["correct"] == 2
    assert math.isclose(calib["coverage"], 0.5)
    assert calib["precision"] == 1.0


def test_test_split_uses_dev_tau_and_test_unknown_far():
    rows = [
        _row("d1", "dev", True, gold=_gold("A")),
        _row("d2", "dev", True, gold=_gold("B")),
        _row("du", "dev", False),
        _row("t1", "test", True, gold=_gold("A")),
        _row("t2", "test", True, gold=_gold("B")),
        _row("tu", "test", False),
    ]
    preds = [
        {"id": "d1", "top_entities": [{"name": "A", "score": 0.9}], "confidence": 0.9},
        {"id": "d2", "top_entities": [{"name": "wrong", "score": 0.8}], "confidence": 0.8},
        {"id": "du", "top_entities": [{"name": "A", "score": 0.1}], "confidence": 0.1},
        {"id": "t1", "top_entities": [{"name": "A", "score": 0.95}], "confidence": 0.95},
        {"id": "t2", "top_entities": [{"name": "B", "score": 0.85}], "confidence": 0.85},
        {"id": "tu", "top_entities": [{"name": "B", "score": 0.95}], "confidence": 0.95},
    ]
    out = score.score_all(rows, preds)
    tau = out["calibration"]["threshold"]
    assert tau == 0.9
    assert out["test"]["open_set"]["tau"] == tau
    assert out["test"]["open_set"]["coverage_at_p90"] == 0.5
    assert out["test"]["open_set"]["unknown_accepted"] == 1
    assert out["test"]["open_set"]["unknown_false_accept_rate"] == 1.0


def test_shuffled_control_breaks_entity_top1_and_is_deterministic():
    rows = []
    preds = []
    for i in range(10):
        split = "dev" if i < 5 else "test"
        name = f"name{i}"
        rows.append(_row(f"id{i}", split, True, gold=_gold(name)))
        preds.append({"id": f"id{i}", "top_entities": [{"name": name, "score": 0.9}], "confidence": 0.9})
    out = score.score_all(rows, preds, shuffle_seed=0)
    assert out["dev"]["metrics"]["entity_top1"] < 1.0
    assert out["test"]["metrics"]["entity_top1"] < 1.0
    assert out["dev"]["metrics"]["actor_slice_top1"] is None
    assert out["shuffle_seed"] == 0
    assert score.shuffled_rows(rows, 0) == score.shuffled_rows(rows, 0)


def test_paired_compare_and_missing_predictions():
    rows = [_row(f"d{i}", "dev", True, gold=_gold(f"N{i}")) for i in range(4)]
    base = [{"id": f"d{i}", "top_entities": [{"name": f"N{i}" if i < 2 else "x", "score": 0.5}], "confidence": 0.5} for i in range(4)]
    cand = [{"id": f"d{i}", "top_entities": [{"name": f"N{i}" if i < 3 else "x", "score": 0.5}], "confidence": 0.5} for i in range(4)]
    cmp_ = score.paired_compare(rows, base, cand, "dev", resamples=100, seed=0)
    assert math.isclose(cmp_["deltas"]["top1"]["delta"], 0.25)
    assert cmp_["deltas"]["top1"]["n"] == 4
    partial = score.evaluate_split(rows, {r["id"]: base[i] for i, r in enumerate(rows[:-1])}, "dev", tau=0.0)
    assert partial["missing_predictions"] == 1
    assert partial["metrics"]["entity_top1"] == 0.5

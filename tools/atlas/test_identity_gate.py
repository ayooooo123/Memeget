import json

import numpy as np

import identity_gate as gate


def _rows():
    names = ["Alpha", "Beta", "Gamma"]
    rows = [
        {"id": "k1", "split": "dev", "known": True, "gold": {"entity_name": "Alpha", "aliases": []}},
        {"id": "k2", "split": "dev", "known": True, "gold": {"entity_name": "Beta", "aliases": ["B"]}},
        {"id": "k3", "split": "dev", "known": True, "gold": {"entity_name": "Gamma", "aliases": []}},
        {"id": "u1", "split": "dev", "known": False},
        {"id": "u2", "split": "dev", "known": False},
    ]
    scores = np.array(
        [
            [0.90, 0.10, 0.00],  # correct, high margin
            [0.10, 0.85, 0.00],  # correct, high margin
            [0.70, 0.10, 0.00],  # wrong top-1, lower score
            [0.20, 0.10, 0.00],  # unknown low
            [0.75, 0.10, 0.00],  # unknown below the clean score threshold
        ],
        dtype=np.float64,
    )
    return rows, scores, names


def test_calibrate_gate_selects_high_precision_known_only_region():
    rows, scores, names = _rows()
    chosen, metrics = gate.calibrate_gate(rows, scores, names)
    assert chosen.margin_min == 0.75
    assert chosen.accepts(0.90, 0.80)
    assert not chosen.accepts(0.90, 0.70)
    assert metrics["known_correct_accepted"] == 2
    assert metrics["known_accepted"] == 2
    assert metrics["precision"] == 1.0
    assert metrics["unknown_accepted"] == 0
    assert metrics["unknown_far"] == 0.0
    assert chosen.to_dict()["fail_closed"] is False
    assert gate.evaluate_gate(rows, scores, names, chosen, split="dev") == metrics


def test_gate_fails_closed_when_no_region_reaches_p90_precision():
    rows, scores, names = _rows()
    # Make every known top-1 wrong while leaving an appealing high-score distractor.
    scores[:, 0] = 0.0
    scores[:, 1] = 0.8
    scores[:, 2] = 0.0
    rows[0]["gold"] = {"entity_name": "Alpha", "aliases": []}
    rows[1]["gold"] = {"entity_name": "Alpha", "aliases": []}
    rows[2]["gold"] = {"entity_name": "Alpha", "aliases": []}
    chosen, metrics = gate.calibrate_gate(rows, scores, names)
    assert chosen.score_min == float("inf")
    assert chosen.margin_min == float("inf")
    assert not chosen.accepts(1e9, 1e9)
    assert metrics["coverage"] == 0.0
    assert chosen.to_dict()["fail_closed"] is True


def test_margin_gate_rejects_low_margin_unknown_and_matches_aliases():
    rows, scores, names = _rows()
    rows[1]["gold"] = {"entity_name": "Beta", "aliases": ["B"]}
    # An unknown with a high score but tiny margin must not be accepted by the high-margin gate.
    rows[4]["split"] = "dev"
    scores[4] = [0.95, 0.94, 0.0]
    chosen, metrics = gate.calibrate_gate(rows, scores, names)
    assert chosen.accepts(0.90, 0.80)
    assert not chosen.accepts(0.95, 0.01)
    assert metrics["unknown_far"] <= 0.10
    assert gate.gold_matches("beta", rows[1]["gold"])
    assert gate.gold_matches("B", rows[1]["gold"])
    assert gate.gold_matches("The Beta!", rows[1]["gold"])
    assert not gate.gold_matches("Gamma", rows[1]["gold"])


def test_cli_aligns_scores_by_id_and_writes_report(tmp_path):
    rows, scores, names = _rows()
    # Reverse the score row order relative to the manifest; the CLI must align by id.
    rows = list(reversed(rows))
    scores = scores[::-1]
    np.savez(tmp_path / "scores.npz", ids=np.asarray([r["id"] for r in rows]), scores=scores)
    (tmp_path / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (tmp_path / "names.json").write_text(json.dumps(names), encoding="utf-8")
    out = tmp_path / "gate.json"
    rc = gate.main(
        [
            "--scores",
            str(tmp_path / "scores.npz"),
            "--manifest",
            str(tmp_path / "manifest.jsonl"),
            "--names",
            str(tmp_path / "names.json"),
            "--calibrate-split",
            "dev",
            "--eval-split",
            "dev",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["gate"]["fail_closed"] is False
    assert report["calibrate_metrics"]["precision"] == 1.0
    assert report["eval_metrics"] == report["calibrate_metrics"]


def test_oof_confidence_calibrator_separates_known_and_unknown_and_fails_closed_on_noise():
    names = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]
    rng = np.random.default_rng(42)
    rows = []
    score_rows = []
    for i in range(20):
        rows.append({"id": f"k{i}", "split": "dev", "known": True, "gold": {"entity_name": "Alpha", "aliases": []}})
        s = rng.uniform(0.05, 0.12, size=5)
        s[0] = 0.38 + rng.uniform(0.0, 0.05) if i < 16 else 0.11
        if i >= 16:
            s[1] = 0.18
        score_rows.append(s)
    for i in range(20):
        rows.append({"id": f"u{i}", "split": "dev", "known": False, "gold": {}})
        s = rng.uniform(0.05, 0.15, size=5)
        score_rows.append(s)
    scores = np.asarray(score_rows, dtype=np.float64)
    cal, oof = gate.calibrate_confidence_oof(rows, scores, names, split="dev", n_folds=5, seed=0)
    assert oof["precision"] >= 0.90
    assert oof["unknown_far"] <= 0.10
    assert oof["coverage"] >= 0.70
    assert cal.to_dict()["fail_closed"] is False

    # Shuffled/pure-noise scores must fail closed.
    noise_scores = rng.uniform(0.0, 0.2, size=scores.shape)
    cal_noise, oof_noise = gate.calibrate_confidence_oof(rows, noise_scores, names, split="dev", n_folds=5, seed=0)
    assert cal_noise.to_dict()["fail_closed"] is True
    assert oof_noise["known_accepted"] == 0
    rt_ok = gate.ConfidenceCalibrator.from_dict(cal.to_dict())
    assert np.allclose(rt_ok.predict_proba(scores), cal.predict_proba(scores))
    assert rt_ok.threshold == cal.threshold
    rt_fail = gate.ConfidenceCalibrator.from_dict(cal_noise.to_dict())
    assert rt_fail.to_dict()["fail_closed"] is True

import json
import math

import numpy as np
import pytest

import score as sc


def _vocab(labels, category="topic"):
    return {lab: {"label": lab, "category": category, "surfaces": [lab], "count": {}, "flags": []} for lab in labels}


def test_recall_precision_any_hit_hand_computed():
    preds = [
        [("alpha", 0.9), ("beta", 0.8), ("gamma", 0.7)],
        [("echo", 0.5)],
        [],  # abstained: counts for recall, excluded from precision
    ]
    truth = [{"alpha", "gamma"}, {"delta"}, {"alpha"}]
    assert sc.recall_at_k(preds, truth, 1) == pytest.approx((0.5 + 0 + 0) / 3)
    assert sc.recall_at_k(preds, truth, 3) == pytest.approx((1 + 0 + 0) / 3)
    assert sc.any_hit_at_k(preds, truth, 1) == pytest.approx(1 / 3)
    assert sc.precision_at_k(preds, truth, 1) == pytest.approx((1 + 0) / 2)
    # image 0 emits 3 tags, 2 correct; image 1 emits 1 (capped by what it emitted), 0 correct
    assert sc.precision_at_k(preds, truth, 3) == pytest.approx((2 / 3 + 0) / 2)
    per = sc.precision_at_k(preds, truth, 3, per_image=True)
    assert math.isnan(per[2])


def test_images_without_truth_excluded_from_recall():
    preds = [[("alpha", 1.0)], [("alpha", 1.0)]]
    truth = [{"alpha"}, set()]
    assert sc.recall_at_k(preds, truth, 1) == 1.0
    assert sc.precision_at_k(preds, truth, 1) == 0.5  # unverified tag on untagged image lowers the bound


def test_average_precision_known_ranking():
    # ranks: img0 (pos), img1 (neg), img2 (pos); img3 positive never emitted -> precision 0
    ap = sc.average_precision([0.9, 0.8, 0.7, float("nan")], [True, False, True, True])
    assert ap == pytest.approx((1 + 2 / 3 + 0) / 3)
    assert sc.average_precision([0.1, 0.9], [True, False]) == pytest.approx(0.5)
    assert math.isnan(sc.average_precision([0.5, 0.4], [False, False]))


def test_per_label_ap_min_pos_and_mean():
    truth = [{"alpha"}] * 5 + [{"beta"}] * 2 + [set()] * 3
    preds = [[("alpha", 1.0)]] * 5 + [[("beta", 1.0)]] * 2 + [[("alpha", 0.5)]] * 3
    ap = sc.per_label_ap(preds, truth, min_pos=5)
    assert set(ap) == {"alpha"}
    assert ap["alpha"] == {"ap": pytest.approx(1.0), "n_pos": 5}
    assert sc.mean_ap(preds, truth, min_pos=2) == pytest.approx(1.0)


def test_gold_override_changes_precision():
    vocab = _vocab(["alpha", "beta"])
    rows = [{"id": "src:1", "source": "src", "split": "test", "tags": ["alpha"]}]
    preds = {"src:1": [("beta", 0.9)]}
    silver = sc.score(vocab, rows, preds, ks=(1,), n_boot=10, n_perm=1)
    assert silver["metrics"]["precision_silver@1"] == 0.0
    assert silver["gold"] is None
    gold = {"src:1": {"tags": {"beta"}, "forbidden": set()}}
    rep = sc.score(vocab, rows, preds, gold, ks=(1,), n_boot=10, n_perm=1)
    assert rep["metrics"]["precision_silver@1"] == 1.0
    assert rep["gold"]["precision_gold@1"] == 1.0
    assert rep["gold"]["precision_judged@1"] == 1.0
    assert rep["counts"]["n_gold"] == 1


def test_judged_precision_ignores_unjudged_tags():
    preds = [[("alpha", 0.9), ("beta", 0.8), ("gamma", 0.7)]]
    v = sc.judged_precision_at_k(preds, [{"alpha"}], [{"beta"}], 3)
    assert v == pytest.approx(0.5)  # gamma is neither confirmed nor forbidden


def test_missing_prediction_rows_count_as_empty():
    vocab = _vocab(["alpha"])
    rows = [{"id": f"src:{i}", "source": "src", "split": "test", "tags": ["alpha"]} for i in range(4)]
    preds = {"src:0": [("alpha", 1.0)], "src:9": [("alpha", 1.0)], "src:1": [("unknown", 1.0)]}
    rep = sc.score(vocab, rows, preds, ks=(1,), n_boot=10, n_perm=1)
    c = rep["counts"]
    assert (c["n_missing_pred"], c["n_empty_pred"], c["n_extra_pred"], c["n_oov_pred_tags"]) == (2, 3, 1, 1)
    assert rep["metrics"]["recall@1"] == pytest.approx(0.25)


def test_permutation_control_drops_perfect_tagger_to_chance():
    labels = [f"label{i}" for i in range(10)]
    truth = [{labels[i % 10]} for i in range(60)]
    preds = [[(next(iter(t)), 1.0)] for t in truth]
    assert sc.recall_at_k(preds, truth, 1) == 1.0
    ctl = sc.permuted_control(preds, truth, labels, ks=(1,), n_perm=20, seed=0)
    assert ctl["recall@1"] < 0.3  # chance = 0.1
    assert ctl["mAP"] < 0.5
    again = sc.permuted_control(preds, truth, labels, ks=(1,), n_perm=20, seed=0)
    assert again == ctl


def test_bootstrap_ci_constant_and_deterministic():
    v = np.full(30, 0.4)
    assert sc.bootstrap_ci(sc.mean_stat(v), 30, n_boot=50) == pytest.approx((0.4, 0.4))
    w = np.linspace(0, 1, 30)
    a = sc.bootstrap_ci(sc.mean_stat(w), 30, n_boot=200, seed=3)
    assert a == sc.bootstrap_ci(sc.mean_stat(w), 30, n_boot=200, seed=3)
    assert a[0] < 0.5 < a[1]

def test_bootstrap_resamples_whole_groups():
    rows = [{"group": 7}, {"group": 7}, {"group": 3}, {"group": 3}, {}]
    g = sc.group_codes(rows)
    assert g.tolist() == [0, 0, 1, 1, 2]
    for W in sc.bootstrap_counts(5, n_boot=200, seed=1, groups=g):
        assert np.array_equal(W[:, 0], W[:, 1]) and np.array_equal(W[:, 2], W[:, 3])
    # 10 copies of each of 4 values: rows treated as independent understate the spread.
    v = np.repeat([0.0, 0.2, 0.8, 1.0], 10)
    groups = np.repeat(np.arange(4), 10)
    lo_r, hi_r = sc.bootstrap_ci(sc.mean_stat(v), 40, n_boot=500, seed=0)
    lo_g, hi_g = sc.bootstrap_ci(sc.mean_stat(v), 40, n_boot=500, seed=0, groups=groups)
    assert hi_g - lo_g > 1.5 * (hi_r - lo_r)



def test_weighted_map_matches_plain_map():
    rng = np.random.default_rng(1)
    labels = ["alpha", "beta", "gamma"]
    truth = [set(rng.choice(labels, size=rng.integers(1, 3), replace=False)) for _ in range(40)]
    preds = [sorted(((lab, float(rng.random())) for lab in labels), key=lambda t: -t[1]) for _ in range(40)]
    plain = sc.mean_ap(preds, truth, min_pos=1)
    assert sc.map_stat(preds, truth, min_pos=1)(np.ones((1, 40)))[0] == pytest.approx(plain)


def test_compare_identical_gives_zero_delta():
    vocab = _vocab(["alpha", "beta", "gamma"])
    rows = [{"id": f"src:{i}", "source": "src", "split": "test", "tags": [["alpha", "beta", "gamma"][i % 3]]}
            for i in range(30)]
    preds = {r["id"]: [("alpha", 0.6), ("beta", 0.3 + 0.01 * i)] for i, r in enumerate(rows)}
    res = sc.compare(vocab, rows, preds, preds, n_boot=100)
    for d in res["metrics"].values():
        assert d["delta"] == 0.0
        assert d["ci95"][0] <= 0.0 <= d["ci95"][1]


def test_cli_score_and_compare(tmp_path, capsys):
    labels = ["alpha", "beta"]
    (tmp_path / "vocab.json").write_text(json.dumps(
        {"format": "memeget-tag-vocab", "version": 1, "labels": list(_vocab(labels).values())}))
    rows = [{"id": f"src:{i}", "source": "src", "path": "x.jpg", "split": "test" if i < 10 else "train",
             "group": i, "raw_tags": [], "tags": [labels[i % 2]], "nsfw": False} for i in range(12)]
    (tmp_path / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    pred = tmp_path / "p.jsonl"
    pred.write_text("".join(json.dumps({"id": r["id"], "tags": [[labels[i % 2], 0.9], [labels[1 - i % 2], 0.1]]}) + "\n"
                            for i, r in enumerate(rows)))
    assert sc.main([str(pred), "--data", str(tmp_path), "--n-boot", "20", "--n-perm", "2"]) == 0
    rep = json.loads((tmp_path / "p.score.json").read_text())
    assert rep["counts"]["n_images"] == 10
    assert rep["metrics"]["recall@1"] == 1.0
    assert rep["metrics"]["mAP"] == 1.0
    assert "| recall@5 |" in capsys.readouterr().out
    out = tmp_path / "cmp.json"
    assert sc.main(["compare", str(pred), str(pred), "--data", str(tmp_path), "--n-boot", "20", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["metrics"]["mAP"]["delta"] == 0.0

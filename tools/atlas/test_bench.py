from dataclasses import dataclass

import numpy as np
import pytest

import bench


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@dataclass(frozen=True)
class Rec:
    labels: tuple[str, ...]
    split: str


def test_label_space_thresholds_and_exclusions():
    recs = (
        [Rec(("drake", "meme"), "train")] * 3 + [Rec(("drake", "meme"), "eval")]
        + [Rec(("doge",), "train")] * 2 + [Rec(("doge",), "eval")]
        + [Rec(("wojak",), "train")] * 5
        + [Rec(("",), "train")] * 3 + [Rec(("",), "eval")]
    )
    assert bench.label_space(recs) == ["drake"]
    assert bench.label_space(recs, min_train=2) == ["doge", "drake"]
    assert bench.label_space(recs, min_eval=0, exclude=()) == ["drake", "meme", "wojak"]


def test_knn_max_vs_mean_of_top_k():
    query = np.array([[1.0, 0.0]], dtype=np.float32)
    gallery = _unit([[1, 0], [0.6, 0.8], [0, 1], [-1, 0]])
    cos = (query @ gallery.T)[0]
    ids = [[0], [0], [0], [1]]
    s1 = bench.knn_class_scores(query, gallery, ids, 2, k=1)
    s2 = bench.knn_class_scores(query, gallery, ids, 2, k=2)
    s9 = bench.knn_class_scores(query, gallery, ids, 2, k=9)
    assert s1[0, 0] == pytest.approx(cos[0])
    assert s2[0, 0] == pytest.approx((cos[0] + cos[1]) / 2)
    assert s9[0, 0] == pytest.approx(cos[:3].mean())  # fewer rows than k: mean of what exists
    assert s9[0, 1] == pytest.approx(cos[3])


def test_knn_missing_label_is_neg_inf_and_multilabel_rows():
    query = _unit([[1, 0], [0, 1]])
    gallery = _unit([[1, 0.1], [0.1, 1]])
    ids = [[0, 2], [2]]
    for k in (1, 3):
        s = bench.knn_class_scores(query, gallery, ids, 4, k=k)
        assert np.isneginf(s[:, 1]).all() and np.isneginf(s[:, 3]).all()
        cos = query @ gallery.T
        assert s[:, 0] == pytest.approx(cos[:, 0])
    s1 = bench.knn_class_scores(query, gallery, ids, 4, k=1)
    assert s1[:, 2] == pytest.approx((query @ gallery.T).max(axis=1))


def test_knn_chunking_matches_unchunked():
    rng = np.random.default_rng(0)
    query = _unit(rng.normal(size=(37, 16)))
    gallery = _unit(rng.normal(size=(80, 16)))
    ids = [list(rng.choice(12, size=rng.integers(1, 3), replace=False)) for _ in range(80)]
    for k in (1, 3):
        full = bench.knn_class_scores(query, gallery, ids, 15, k=k, chunk=1000)
        for chunk in (1, 5):
            np.testing.assert_allclose(bench.knn_class_scores(query, gallery, ids, 15, k=k, chunk=chunk), full,
                                       rtol=0, atol=1e-6)
        # brute-force reference
        cos = query @ gallery.T
        for label in range(15):
            rows = [r for r, ls in enumerate(ids) if label in ls]
            if not rows:
                assert np.isneginf(full[:, label]).all()
                continue
            ref = -np.sort(-cos[:, rows], axis=1)[:, :k].mean(axis=1)
            np.testing.assert_allclose(full[:, label], ref, atol=1e-5)


def test_zeroshot_is_dot_product():
    q = _unit([[1, 0], [0, 1]])
    l = _unit([[1, 1], [1, 0], [0, 1]])
    np.testing.assert_allclose(bench.zeroshot_scores(q, l), q @ l.T)


def test_fuse_zscores_and_keeps_neg_inf():
    a = np.array([[1.0, 2.0, 3.0, -np.inf]], dtype=np.float32)
    b = np.array([[30.0, 20.0, -np.inf, 0.0]], dtype=np.float32)
    out = bench.fuse([a, b], [0.5, 0.5])
    assert np.isneginf(out[0, 2]) and np.isneginf(out[0, 3])
    za = (np.array([1, 2, 3]) - 2) / np.std([1, 2, 3])
    zb = (np.array([30, 20, 0]) - np.mean([30, 20, 0])) / np.std([30, 20, 0])
    assert out[0, 0] == pytest.approx(0.5 * za[0] + 0.5 * zb[0], rel=1e-5)
    assert out[0, 1] == pytest.approx(0.5 * za[1] + 0.5 * zb[1], rel=1e-5)
    flat = bench.fuse([np.ones((1, 3), dtype=np.float32)], [1.0])
    assert np.isfinite(flat).all() and np.allclose(flat, 0)


def test_rank_metrics_tie_break_by_name_and_skips():
    names = ["b", "a", "c"]
    scores = np.zeros((4, 3), dtype=np.float32)
    scores[2] = [0.1, 0.5, 0.9]
    targets = [[0], [1], [0, 2], []]
    m = bench.rank_metrics(scores, targets, names)
    # q0: "b" ties with "a" and loses on name -> rank 2; q1: "a" wins tie -> rank 1; q2: best target "c" -> rank 1
    assert m["n"] == 3 and m["skipped"] == 1
    assert m["top1"] == pytest.approx(2 / 3)
    assert m["top5"] == pytest.approx(1.0)
    assert m["mrr"] == pytest.approx((0.5 + 1 + 1) / 3)


def test_auroc_perfect_and_chance():
    perfect = bench.open_set_metrics([0.9, 0.8], [True, True], [0.1, 0.2])
    assert perfect["auroc"] == pytest.approx(1.0)
    tied = bench.open_set_metrics([0.5, 0.5], [True, False], [0.5, 0.5, 0.5])
    assert tied["auroc"] == pytest.approx(0.5)
    inverted = bench.open_set_metrics([0.1], [True], [0.9])
    assert inverted["auroc"] == pytest.approx(0.0)


def test_coverage_at_p90_hand_computed():
    # sorted: .9 ok, .8 ok, .7 ok (3/3), .65 unknown (3/4), .6 wrong, .5 ok
    m = bench.open_set_metrics([0.9, 0.8, 0.7, 0.6, 0.5], [True, True, True, False, True], [0.65])
    assert m["coverage_at_p90"] == pytest.approx(3 / 5)
    assert m["threshold_at_p90"] == pytest.approx(0.7)
    # a tie with an unknown cannot be split by a threshold: precision 2/3 -> never reached
    tie = bench.open_set_metrics([0.9, 0.9], [True, True], [0.9])
    assert tie["coverage_at_p90"] == 0.0 and tie["threshold_at_p90"] == 0.0


def test_heldout_labels_deterministic():
    names = [f"label {i}" for i in range(100)]
    held = bench.heldout_labels(names)
    assert len(held) == 20 and held <= set(names)
    assert held == bench.heldout_labels(list(reversed(names)))
    assert held != bench.heldout_labels(names, seed="other")
    assert len(bench.heldout_labels(names, frac=0.5)) == 50


def test_shuffled_control_chance_on_random_high_on_clustered():
    rng = np.random.default_rng(1)
    n_labels, dim = 10, 32
    names = [f"l{i}" for i in range(n_labels)]

    g_lab = rng.integers(0, n_labels, size=300)
    q_lab = rng.integers(0, n_labels, size=200)
    gallery = _unit(rng.normal(size=(300, dim)))
    query = _unit(rng.normal(size=(200, dim)))
    ids, targets = [[int(l)] for l in g_lab], [[int(l)] for l in q_lab]
    assert bench.shuffled_knn_top1(query, gallery, ids, targets, names, perms=5, seed=0) < 0.25

    centers = _unit(rng.normal(size=(n_labels, dim)))
    gallery = _unit(centers[g_lab] + 0.1 * rng.normal(size=(300, dim)))
    query = _unit(centers[q_lab] + 0.1 * rng.normal(size=(200, dim)))
    real = bench.rank_metrics(bench.knn_class_scores(query, gallery, ids, n_labels), targets, names)["top1"]
    shuffled = bench.shuffled_knn_top1(query, gallery, ids, targets, names, perms=5, seed=0)
    assert real > 0.95
    assert shuffled < 0.3


def test_hybrid_blends_raw_and_falls_back_to_zeroshot():
    knn = np.array([[0.8, -np.inf, 0.2]], dtype=np.float32)
    zs = np.array([[0.4, 0.3, 0.6]], dtype=np.float32)
    out = bench.hybrid_scores(knn, zs, 0.25)
    assert out[0, 0] == pytest.approx(0.25 * 0.8 + 0.75 * 0.4)
    assert out[0, 1] == pytest.approx(0.3)  # no gallery row: zero-shot alone
    assert out[0, 2] == pytest.approx(0.25 * 0.2 + 0.75 * 0.6)
    assert np.isfinite(bench.hybrid_scores(knn, zs, 0.0)).all()
    one = bench.hybrid_scores(knn, zs, 1.0)
    finite = np.isfinite(knn)
    np.testing.assert_allclose(one[finite], knn[finite])
    assert one[0, 1] == pytest.approx(0.3)


def test_raw_fuse_mean_and_neg_inf():
    a = np.array([[0.2, 0.4, -np.inf]], dtype=np.float32)
    b = np.array([[0.6, -np.inf, 0.1]], dtype=np.float32)
    out = bench.raw_fuse([a, b])
    assert out[0, 0] == pytest.approx(0.4)
    assert np.isneginf(out[0, 1]) and np.isneginf(out[0, 2])
    np.testing.assert_allclose(bench.raw_fuse([a[:, :2]]), a[:, :2])


def test_margin_conf_ties_single_and_none():
    s = np.array([
        [0.9, 0.5, 0.1],
        [0.7, 0.7, 0.2],               # tie at the top -> 0
        [-np.inf, 0.4, -np.inf],       # one finite entry -> top1
        [-np.inf, -np.inf, -np.inf],   # nothing finite
    ], dtype=np.float32)
    m = bench.margin_conf(s)
    assert m[0] == pytest.approx(0.4)
    assert m[1] == pytest.approx(0.0)
    assert m[2] == pytest.approx(0.4)
    assert np.isneginf(m[3])
    assert bench.margin_conf(np.array([[0.3]]))[0] == pytest.approx(0.3)


def test_evaluate_method_reports_top1_and_margin_open_set():
    names = ["a", "b", "c"]
    known = np.array([[0.9, 0.1, 0.0], [0.2, 0.8, 0.1]], dtype=np.float32)
    unknown = np.array([[0.4, 0.39, 0.3]], dtype=np.float32)
    row = bench.evaluate_method("m", known, unknown, [[0], [1]], names)
    for key in ("method", "top1", "top5", "mrr", "n", "skipped", "auroc", "coverage_at_p90", "threshold_at_p90",
                "auroc_margin", "coverage_at_p90_margin", "threshold_at_p90_margin"):
        assert key in row
    assert row["top1"] == pytest.approx(1.0)
    assert row["auroc"] == pytest.approx(1.0) and row["auroc_margin"] == pytest.approx(1.0)
    assert row["threshold_at_p90_margin"] == pytest.approx(0.6)
    empty = bench.evaluate_method("e", known[:0], unknown[:0], [], names)
    assert empty["n"] == 0 and empty["auroc_margin"] is None

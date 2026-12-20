import json

import numpy as np
import pytest

import export_features
import train_head

torch = pytest.importorskip("torch")

LABELS = ["format_a", "topic_b", "emotion_c", "object_d"]


def _synthetic(n=320, d=16, seed=0):
    """Each row carries 1-2 labels; features = sum of label prototypes + small noise (linearly separable)."""
    rng = np.random.default_rng(seed)
    protos = rng.normal(size=(len(LABELS), d))
    Y = np.zeros((n, len(LABELS)), dtype=np.float32)
    for i in range(n):
        Y[i, rng.choice(len(LABELS), size=rng.integers(1, 3), replace=False)] = 1.0
    X = Y @ protos + 0.1 * rng.normal(size=(n, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    split = np.array(["train"] * (n // 2) + ["val"] * (n // 4) + ["test"] * (n - n // 2 - n // 4))
    return X.astype(np.float32), Y, split


def test_asl_equals_bce_without_focusing_or_clip():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(8, 5, generator=g) * 3
    targets = (torch.rand(8, 5, generator=g) > 0.5).float()
    got = train_head.asl_loss(logits, targets, gamma_neg=0.0, gamma_pos=0.0, clip=0.0)
    want = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="sum") / 8
    assert torch.allclose(got, want, atol=1e-5)
    # the default ASL down-weights easy negatives, so it must differ from BCE on the same batch
    assert not torch.allclose(train_head.asl_loss(logits, targets), want, atol=1e-3)


def test_average_precision_known_values():
    assert train_head.average_precision(np.array([0.9, 0.8, 0.7]), np.array([1, 0, 1])) == pytest.approx((1 + 2 / 3) / 2)
    assert np.isnan(train_head.average_precision(np.array([0.1, 0.2]), np.array([0, 0])))


@pytest.mark.parametrize("arch", ["linear", "mlp"])
def test_training_separable_set_reaches_high_val_map(arch):
    X, Y, split = _synthetic()
    tr, va = split == "train", split == "val"
    model, metrics = train_head.train(
        X[tr], Y[tr], X[va], Y[va], arch=arch, hidden=32, epochs=8, lr=0.03, batch=32, patience=8, log=lambda _: None
    )
    assert metrics["val_map"] > 0.9
    assert 1 <= metrics["best_epoch"] <= metrics["epochs"] <= 8


def test_cli_round_trips_label_order_and_writes_predictions(tmp_path):
    X, Y, split = _synthetic()
    ids = [f"src:{i}" for i in range(len(X))]
    np.savez(tmp_path / "features.npz", ids=np.array(ids), X=X.astype(np.float16), split=split, encoder=np.array("enc_x"))
    vocab_labels = list(reversed(LABELS))  # vocab order must win over any other ordering
    tags = [[LABELS[j] for j in np.flatnonzero(y)] + ["not_in_vocab"] for y in Y]
    (tmp_path / "tags.json").write_text(json.dumps({"ids": ids, "tags": tags, "split": split.tolist()}))
    (tmp_path / "vocab.json").write_text(json.dumps({"labels": [{"label": l, "category": "topic"} for l in vocab_labels]}))
    out = tmp_path / "head"
    train_head.main([
        "--features", str(tmp_path / "features.npz"), "--tags", str(tmp_path / "tags.json"),
        "--vocab", str(tmp_path / "vocab.json"), "--out", str(out), "--epochs", "3", "--lr", "0.03", "--k", "2",
    ])

    meta = json.loads((out / "head.json").read_text())
    assert meta["labels"] == vocab_labels
    assert (meta["encoder"], meta["dim"], meta["arch"]) == ("enc_x", 16, "linear")
    model, loaded = train_head.load_head(out)
    assert loaded["labels"] == vocab_labels
    assert model(torch.zeros(1, 16)).shape == (1, len(LABELS))

    rows = [json.loads(l) for l in (out / "predictions.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == [i for i, s in zip(ids, split) if s == "test"]
    for r in rows:
        assert len(r["tags"]) == 2 and {t for t, _ in r["tags"]} <= set(vocab_labels)
        assert r["tags"][0][1] >= r["tags"][1][1]


class _FakeEncoder:
    name = "fake_enc"
    dim = 3

    def embed_images(self, paths, batch=32):
        kept = [i for i, p in enumerate(paths) if not p.endswith("bad.img")]
        return np.array([[float(i + 1), 0.0, 1.0] for i in kept], dtype=np.float32).reshape(-1, 3), kept


def test_export_writes_normalized_path_free_files(tmp_path):
    img = tmp_path / "imgs"
    img.mkdir()
    rows = []
    for i, name in enumerate(["a.img", "bad.img", "c.img"]):
        (img / name).write_bytes(b"x")
        rows.append({"id": f"src:{i}", "path": f"/old/root/{name}", "split": "train", "tags": [f"t{i}"],
                     "comments": [{"text": f"comment {i}", "smiles": 1, "reply": False}]})
    summary = export_features.export(
        rows, _FakeEncoder(), tmp_path / "cache", tmp_path / "features.npz", tmp_path / "tags.json",
        root_map=export_features.parse_root_map([f"/old/root={img}"]), comments_out=tmp_path / "comments.json",
    )
    assert json.loads((tmp_path / "comments.json").read_text()) == {
        "ids": ["src:0", "src:2"], "comments": [["comment 0"], ["comment 2"]]}
    assert summary == {"rows": 3, "kept": 2, "dropped": 1, "dim": 3}
    feats = train_head.load_features(tmp_path / "features.npz")
    assert feats["ids"] == ["src:0", "src:2"] and feats["encoder"] == "fake_enc"
    assert np.allclose(np.linalg.norm(feats["X"], axis=1), 1.0, atol=1e-3)
    text = (tmp_path / "tags.json").read_text()
    assert "img" not in text and "root" not in text
    assert json.loads(text) == {"ids": ["src:0", "src:2"], "tags": [["t0"], ["t2"]], "split": ["train", "train"]}

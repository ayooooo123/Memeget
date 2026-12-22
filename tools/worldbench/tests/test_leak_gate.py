import json

import numpy as np
import pytest
from PIL import Image

import common
import leak_gate


def _image(path, seed, size=(64, 64)):
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr, "RGB").save(path, "PNG")
    return path


def _setup(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    clean = _image(images / "clean.png", seed=1)
    train = _image(images / "train.png", seed=2)
    row = {
        "id": "a",
        "image": "clean.png",
        "image_sha256": common.sha256_file(clean),
        "known": False,
        "source": {"url": "https://example.org/a", "site": "example.org", "title": "A", "license": "CC0"},
    }
    train_shas = {common.sha256_file(train): "train:1"}
    train_ph = [(leak_gate.phash_image(train), "train:1")]
    text = leak_gate.TextCorpus({"known tag"}, "some training comments", {"train:1"})
    train_emb = (["train:1"], np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
    bench_emb = (["a"], np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
    return images, clean, train, row, train_shas, train_ph, text, train_emb, bench_emb


def test_clean_image_passes_all_checks(tmp_path):
    images, clean, train, row, shas, phashes, text, train_emb, bench_emb = _setup(tmp_path)
    report = leak_gate.check_manifest(
        [row], images, shas, phashes, text, train_emb, bench_embeddings=bench_emb
    )
    assert report["passed"] is True
    assert report["failures"] == []
    assert report["checks"]["catalog_sources_checked"] is False


def test_exact_duplicate_fails_closed(tmp_path):
    images, clean, train, row, shas, phashes, text, train_emb, bench_emb = _setup(tmp_path)
    row["image"] = "train.png"
    row["image_sha256"] = common.sha256_file(train)
    report = leak_gate.check_manifest(
        [row], images, shas, phashes, text, train_emb, bench_embeddings=bench_emb
    )
    assert report["passed"] is False
    assert any("exact training image duplicate" in f for f in report["failures"])


def test_perceptual_hash_near_duplicate_fails(tmp_path):
    images, clean, train, row, shas, phashes, text, train_emb, bench_emb = _setup(tmp_path)
    phashes = [(leak_gate.phash_image(clean), "train:near")]
    report = leak_gate.check_manifest(
        [row], images, shas, phashes, text, train_emb, bench_embeddings=bench_emb
    )
    assert report["passed"] is False
    assert any("perceptual hash near duplicate" in f for f in report["failures"])


def test_embedding_near_duplicate_fails(tmp_path):
    images, clean, train, row, shas, phashes, text, train_emb, bench_emb = _setup(tmp_path)
    train_emb = (["train:1"], np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
    report = leak_gate.check_manifest(
        [row], images, shas, phashes, text, train_emb, bench_embeddings=bench_emb
    )
    assert report["passed"] is False
    assert any("embedding near duplicate" in f for f in report["failures"])


def test_gold_text_and_source_collision_fail(tmp_path):
    images, clean, train, row, shas, phashes, text, train_emb, bench_emb = _setup(tmp_path)
    row["known"] = True
    row["gold"] = {"entity_name": "Known Tag", "aliases": ["Other"], "entity_id": "Q1"}
    report = leak_gate.check_manifest(
        [row], images, shas, phashes, text, train_emb, bench_embeddings=bench_emb
    )
    assert report["passed"] is False
    assert any("gold entity phrase" in f for f in report["failures"])

    rows = [dict(row, gold={"entity_name": "Clean Name", "aliases": [], "entity_id": "Q2"},
                 source=dict(row["source"], post_id="train:1"))]
    report = leak_gate.check_manifest(
        rows, images, shas, phashes, text, train_emb, bench_embeddings=bench_emb
    )
    assert report["passed"] is False
    assert any("source post id collides" in f for f in report["failures"])


def test_catalog_source_checks_and_empty_index_fail_closed(tmp_path):
    images, clean, train, row, shas, phashes, text, train_emb, bench_emb = _setup(tmp_path)
    report = leak_gate.check_manifest(
        [row], images, shas, phashes, text, train_emb, bench_embeddings=bench_emb,
        catalog_shas={common.sha256_file(clean): "proto:1"},
    )
    assert report["passed"] is False
    assert any("catalog prototype duplicate" in f for f in report["failures"])
    assert report["checks"]["catalog_sources_checked"] is True

    with pytest.raises(ValueError, match="empty training SHA index"):
        leak_gate.check_manifest(
            [row], images, {}, phashes, text, train_emb, bench_embeddings=bench_emb
        )


def test_missing_benchmark_embedding_id_fails_closed(tmp_path):
    images, clean, train, row, shas, phashes, text, train_emb, bench_emb = _setup(tmp_path)
    with pytest.raises(ValueError, match="missing 1 manifest ids"):
        leak_gate.check_manifest(
            [row], images, shas, phashes, text, train_emb,
            bench_embeddings=(["other"], np.array([[0.0, 1.0, 0.0]], dtype=np.float32)),
        )

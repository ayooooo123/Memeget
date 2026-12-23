import json

import numpy as np
import pytest

import atlas_pack_v2 as pack
from wikidata import Entry


def _entry(qid, name, kind, desc="An entity"):
    return Entry(
        qid=qid,
        name=name,
        aliases=(),
        description=desc,
        kind=kind,
        year=2020,
        based_on=(),
        kym_id=None,
        kym_slug=None,
        image=None,
        enwiki=None,
        license="CC0",
    )


def _synthetic():
    entries = [
        _entry("Q1", "Alpha Person", "person"),
        _entry("Q2", "Beta Character", "character"),
        _entry("Q3", "Gamma Work", "work"),
        _entry("Q4", "Delta Format", "format"),
        _entry("Q5", "Epsilon Brand", "brand"),
    ]
    rng = np.random.default_rng(7)
    vecs = rng.normal(size=(len(entries), 512)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    by_qid = {e.qid: vecs[i] for i, e in enumerate(entries)}
    return entries, vecs, by_qid


def test_pack_roundtrip_layers_and_determinism():
    entries, vecs, by_qid = _synthetic()
    data = pack.build_pack(entries, by_qid, head_max=2, mid_max=2)
    assert data == pack.build_pack(entries, by_qid, head_max=2, mid_max=2)
    root = pack.read_pack(data)
    manifest = root["manifest"]
    assert manifest["entity_count"] == 5
    assert manifest["layers"] == {"head_int8": 2, "mid_int4": 2, "tail_binary": 1}
    assert manifest["license"]["fail_closed"] is True
    assert manifest["budget"]["max_pack_bytes"] == pack.MAX_PACK_BYTES
    attribution = json.loads(root["sections"]["attribution.json"])
    assert attribution["raw_images_included"] is False
    assert attribution["tmdb_included"] is False
    assert [c["kind"] for c in root["cards"]["entities"]] == ["person", "character", "work", "format", "brand"]


def test_pack_scores_recover_self_across_quantization_layers():
    entries, vecs, by_qid = _synthetic()
    data = pack.build_pack(entries, by_qid, head_max=2, mid_max=2)
    loaded = pack.load_pack(data)
    order = [pack.read_pack(data)["cards"]["entities"][i]["id"].split(":", 1)[1] for i in range(5)]
    queries = np.stack([by_qid[q] for q in order])
    scores = pack.score_pack(loaded, queries)
    assert scores.shape == (5, 5)
    top = scores.argmax(axis=1)
    assert top.tolist() == list(range(5))
    assert np.diag(scores).min() > 0.95


def test_pack_budget_and_missing_vectors_fail_closed():
    entries, vecs, by_qid = _synthetic()
    with pytest.raises(ValueError, match="missing prototype"):
        pack.build_pack(entries, {k: v for k, v in by_qid.items() if k != "Q1"})
    with pytest.raises(ValueError, match="exceeds text budget"):
        pack.build_pack(entries, by_qid, max_text_gz_bytes=10)
    with pytest.raises(ValueError, match="exceeds budget"):
        pack.build_pack(entries, by_qid, max_pack_bytes=100)
    bad = {k: (v * np.nan) for k, v in by_qid.items()}
    with pytest.raises(ValueError, match="non-finite"):
        pack.build_pack(entries, bad)

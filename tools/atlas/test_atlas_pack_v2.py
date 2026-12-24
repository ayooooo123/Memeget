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


def test_hadamard_int4_pack_recovers_fp32_without_tail_binary_and_applies_hubness():
    entries, vecs, by_qid = _synthetic()
    sitelinks = {"Q1": 5, "Q2": 50, "Q3": 100, "Q4": 10, "Q5": 2}
    hubness = {"Q1": 0.0, "Q2": 0.0, "Q3": 0.0, "Q4": 0.0, "Q5": 0.30}
    data = pack.build_pack(
        entries,
        by_qid,
        quant_mode="hadamard_int4",
        sitelinks_by_qid=sitelinks,
        hubness_bias_by_qid=hubness,
        hubness_lambda=0.5,
    )
    loaded = pack.load_pack(data)
    manifest = loaded[0]
    assert manifest["quant_mode"] == "hadamard_int4"
    assert manifest["layers"] == {"head_int8": 0, "mid_int4": 5, "tail_binary": 0}
    assert manifest["binary"]["bytes"] == 0
    order = [c["id"].split(":", 1)[1] for c in loaded[1]["entities"]]
    assert order == ["Q3", "Q2", "Q4", "Q1", "Q5"]
    queries = np.stack([by_qid[q] for q in order])
    scores = pack.score_pack(loaded, queries)
    assert scores.argmax(axis=1).tolist() == list(range(5))
    # Q5 has hubness bias 0.30 * 0.5 = 0.15 subtracted from its cosine score.
    assert 0.80 < float(scores[4, 4]) < 0.90
    assert float(scores[0, 0]) > 0.97


def test_hadamard_int4_supports_768_dim_vectors():
    rng = np.random.default_rng(7)
    vecs = rng.normal(size=(16, 768)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    codes, scales = pack.quantize_hadamard_int4(vecs)
    recon = pack.dequantize_hadamard_int4(codes, scales, 16, dim=768)
    cos = np.sum(vecs * recon, axis=1)
    assert float(cos.min()) > 0.985


def test_visual_sidecar_and_fail_closed_license_audit():
    entries, vecs, by_qid = _synthetic()
    vis_by_qid = {"Q1": vecs[0], "Q3": vecs[2]}
    face_by_qid = {"Q1": vecs[0]}
    good_attr = [
        {"qid": "Q1", "title": "File:Alpha.jpg", "license": "CC0 1.0", "description_url": "https://commons.wikimedia.org/wiki/File:Alpha.jpg", "artist": ""},
        {"qid": "Q3", "title": "File:Gamma.jpg", "license": "CC BY 4.0", "description_url": "https://commons.wikimedia.org/wiki/File:Gamma.jpg", "artist": "Photographer A"},
    ]
    # Positive control: PD/CC0 + attributed CC BY passes and boosts matched visual/face columns.
    data = pack.build_pack(
        entries,
        by_qid,
        quant_mode="hadamard_int4",
        visual_vecs_by_qid=vis_by_qid,
        face_vecs_by_qid=face_by_qid,
        visual_attribution=good_attr,
        allow_share_alike=False,
    )
    loaded = pack.load_pack(data)
    manifest = loaded[0]
    assert manifest["visual"]["rows"] == 2
    assert manifest["face"]["rows"] == 1
    assert manifest["visual_attribution"]["license_tier_counts"] == {"pd_cc0": 1, "cc_by": 1, "cc_by_sa": 0}
    s_text = pack.score_pack(loaded, vecs[:2])
    face_q_with_zero_masked = np.vstack([vecs[0:1], np.zeros((1, vecs.shape[1]), dtype=np.float32)])
    s_fused = pack.score_pack(
        loaded,
        vecs[:2],
        visual_weight=0.4,
        visual_floor=0.2,
        face_queries=face_q_with_zero_masked,
        face_mask=np.array([True, False]),
        face_weight=0.3,
        face_floor=0.2,
    )
    assert s_fused[0, 0] > s_text[0, 0] + 0.4
    assert np.allclose(s_fused[1], s_text[1])
    # Orthogonal query-side FWHT must match explicit unrotated dequantization within float32 tolerance.
    root = pack.read_pack(data)
    unrot = pack.dequantize_hadamard_int4(
        root["sections"]["int4.bin"], root["sections"]["int4-scales.bin"], len(entries), dim=pack.DIM
    )
    assert np.allclose(s_text, vecs[:2] @ unrot.T, atol=1e-5)

    # Negative controls: CC BY-SA blocked by default, missing CC BY attribution blocked, missing visual_attribution blocked.
    with pytest.raises(ValueError, match="visual_attribution is required"):
        pack.build_pack(entries, by_qid, quant_mode="hadamard_int4", visual_vecs_by_qid=vis_by_qid)
    sa_attr = good_attr + [
        {"qid": "Q2", "title": "File:Beta.jpg", "license": "CC BY-SA 4.0", "description_url": "https://commons.wikimedia.org/wiki/File:Beta.jpg", "artist": "B"},
    ]
    with pytest.raises(ValueError, match="CC BY-SA"):
        pack.build_pack(entries, by_qid, quant_mode="hadamard_int4", visual_vecs_by_qid=vis_by_qid, visual_attribution=sa_attr)
    bad_by_attr = [
        {"qid": "Q3", "title": "File:Gamma.jpg", "license": "CC BY 4.0", "description_url": "", "artist": ""},
    ]
    with pytest.raises(ValueError, match="missing required attribution"):
        pack.build_pack(entries, by_qid, quant_mode="hadamard_int4", visual_vecs_by_qid=vis_by_qid, visual_attribution=bad_by_attr)

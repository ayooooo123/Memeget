#!/usr/bin/env python3
"""Unit tests for entity-agnostic VLM entity parser, Atlas v2 grounder, and fail-closed calibrator."""
from __future__ import annotations

import math

import numpy as np

from vlm_grounder import (
    AtlasVlmGrounder,
    DEFAULT_VLM_GROUNDING_ENABLED,
    VlmAtlasCalibrator,
    VlmVerifyChoice,
    is_generic_descriptor,
    parse_vlm_entity_response,
)


def _sample_catalog() -> tuple[list[dict], dict[str, int]]:
    entities = [
        {
            "id": "wikidata:Q100",
            "name": "Starlight Odyssey",
            "aliases": ["Starlight"],
            "kind": "work",
            "summary": "Animated science fiction television series about Captain Vega.",
            "relations": [],
        },
        {
            "id": "wikidata:Q101",
            "name": "Captain Vega",
            "aliases": ["Vega"],
            "kind": "character",
            "summary": "Main protagonist of Starlight Odyssey.",
            "relations": [{"type": "from_work", "target": "Q100", "targetName": "Starlight Odyssey"}],
        },
        {
            "id": "wikidata:Q102",
            "name": "Star-Runner",
            "aliases": [],
            "kind": "work",
            "summary": "Action platformer video game.",
            "relations": [],
        },
        {
            "id": "wikidata:Q103",
            "name": "Horizon",
            "aliases": [],
            "kind": "work",
            "summary": "Science documentary television program.",
            "relations": [],
        },
        {
            "id": "wikidata:Q104",
            "name": "Horizon",
            "aliases": [],
            "kind": "brand",
            "summary": "Regional consumer electronics brand.",
            "relations": [],
        },
        {
            "id": "wikidata:Q105",
            "name": "Life",
            "aliases": [],
            "kind": "work",
            "summary": "Feature drama film.",
            "relations": [],
        },
        {
            "id": "wikidata:Q106",
            "name": "Elena Vance",
            "aliases": ["E. Vance"],
            "kind": "person",
            "summary": "Actress known for Starlight Odyssey.",
            "relations": [],
        },
    ]
    sitelinks = {"Q100": 95, "Q101": 60, "Q102": 45, "Q103": 40, "Q104": 12, "Q105": 55, "Q106": 70}
    return entities, sitelinks


def test_default_off_returns_empty_abstained_result() -> None:
    assert DEFAULT_VLM_GROUNDING_ENABLED is False
    ents, sl = _sample_catalog()
    grounder = AtlasVlmGrounder(ents, sitelinks=sl)
    prop = parse_vlm_entity_response(
        "DEPICTED: Captain Vega\nFRANCHISE: Starlight Odyssey\nKIND: character\nMENTIONED: NONE\nCONFIDENCE: high"
    )
    res = grounder.resolve(prop)
    assert res["enabled"] is False
    assert res["candidates"] == []
    assert res["top_candidate"] is None


def test_parse_handles_depict_variant_inline_and_none() -> None:
    prop = parse_vlm_entity_response(
        "DEPICT: Elena Vance FRANCHISE: Starlight Odyssey KIND: person MENTION: NONE CONFIDENCE: high",
        logprobs={"depicted_mean_lp": -0.02, "depicted_min_lp": -0.05},
    )
    assert prop.depicted == "Elena Vance"
    assert prop.franchise == "Starlight Odyssey"
    assert prop.kind == "person"
    assert prop.mentioned == ""
    assert prop.confidence == "high"
    assert math.isclose(prop.confidence_num, 1.0)
    assert math.isclose(prop.depicted_mean_lp or 0.0, -0.02)

    abstained = parse_vlm_entity_response(
        "DEPICTED: NONE\nFRANCHISE: N/A\nKIND: none\nMENTIONED: none\nCONFIDENCE: low"
    )
    assert abstained.is_abstained is True
    assert abstained.depicted == ""
    assert abstained.franchise == ""


def test_generic_descriptor_guard_blocks_everyday_nouns() -> None:
    assert is_generic_descriptor("a kitten") is True
    assert is_generic_descriptor("seal") is True
    assert is_generic_descriptor("alligator") is True
    assert is_generic_descriptor("black cat") is True
    assert is_generic_descriptor("two characters from a game") is True
    assert is_generic_descriptor("an old man") is True
    assert is_generic_descriptor("Captain Vega") is False
    assert is_generic_descriptor("Starlight Odyssey") is False
    animal_prop = parse_vlm_entity_response(
        "DEPICTED: Whiskers\nFRANCHISE: NONE\nKIND: animal\nMENTIONED: NONE\nCONFIDENCE: high"
    )
    assert animal_prop.is_abstained is True
    assert animal_prop.depicted == ""


def test_grounder_resolves_exact_compact_franchise_fallback_and_kind_disambiguation() -> None:
    ents, sl = _sample_catalog()
    grounder = AtlasVlmGrounder(ents, sitelinks=sl)

    # 1. Exact character + franchise linkage
    p1 = parse_vlm_entity_response(
        "DEPICTED: Captain Vega\nFRANCHISE: Starlight Odyssey\nKIND: character\nMENTIONED: NONE\nCONFIDENCE: high"
    )
    r1 = grounder.resolve(p1, enabled=True)
    assert r1["top_candidate"].entity_id == "wikidata:Q101"
    assert math.isclose(r1["top_candidate"].match_tier, 1.0)
    assert math.isclose(r1["top_candidate"].franchise_agree, 1.0)
    assert any(c.entity_id == "wikidata:Q100" for c in r1["candidates"])

    # 2. Out-of-catalog minor character falls back cleanly to in-catalog franchise
    p2 = parse_vlm_entity_response(
        "DEPICTED: Minor Guard #4\nFRANCHISE: Starlight Odyssey\nKIND: character\nMENTIONED: NONE\nCONFIDENCE: medium"
    )
    r2 = grounder.resolve(p2, enabled=True)
    assert r2["top_candidate"].entity_id == "wikidata:Q100"
    assert r2["top_candidate"].source == "franchise"

    # 3. Punctuation-stripped compact match ("StarRunner" -> "Star-Runner")
    p3 = parse_vlm_entity_response(
        "DEPICTED: StarRunner\nFRANCHISE: NONE\nKIND: video_game\nMENTIONED: NONE\nCONFIDENCE: high"
    )
    r3 = grounder.resolve(p3, enabled=True)
    assert r3["top_candidate"].entity_id == "wikidata:Q102"
    assert math.isclose(r3["top_candidate"].match_tier, 0.80)

    # 4. Homonym disambiguation using VLM KIND + visual score
    vis = np.array([0.05, 0.05, 0.05, 0.02, 0.45, 0.05, 0.05], dtype=np.float32)
    p4 = parse_vlm_entity_response(
        "DEPICTED: Horizon\nFRANCHISE: NONE\nKIND: brand_org\nMENTIONED: NONE\nCONFIDENCE: high"
    )
    r4 = grounder.resolve(p4, visual_scores=vis, enabled=True)
    assert r4["top_candidate"].entity_id == "wikidata:Q104"

    # 5. Common-word surface flagged cleanly
    p5 = parse_vlm_entity_response(
        "DEPICTED: Life\nFRANCHISE: NONE\nKIND: show_film\nMENTIONED: NONE\nCONFIDENCE: medium"
    )
    r5 = grounder.resolve(p5, enabled=True)
    assert r5["top_candidate"].entity_id == "wikidata:Q105"
    assert math.isclose(r5["top_candidate"].is_common_word, 1.0)


def test_calibrator_fail_closed_separable_and_roundtrip() -> None:
    # 1. Fail-closed on mathematically inseparable 50/50 paired duplicates
    rng = np.random.default_rng(7)
    X_half = rng.normal(0.0, 0.1, size=(12, len(VlmAtlasCalibrator.FEATURE_NAMES)))
    X_half[:, 0] = 1.0
    X_insep = np.vstack([X_half, X_half])
    y_insep = np.array([0.0] * 12 + [1.0] * 12, dtype=np.float64)
    cal_closed = VlmAtlasCalibrator.fit(X_insep, y_insep, target_precision=0.90)
    assert cal_closed.fail_closed is True
    assert math.isinf(cal_closed.threshold)
    assert not np.any(cal_closed.is_accepted(X_insep))

    # 2. Separable data: accepts high-confidence positives, rejects negatives & abstentions
    n_f = len(VlmAtlasCalibrator.FEATURE_NAMES)
    pos = np.tile(
        np.array([1.0, 1.0, 0.96, 0.92, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 0.99, 1.0, 0.6, 0.8, 0.8]),
        (20, 1),
    )
    pos += rng.normal(0.0, 0.02, size=pos.shape)
    pos[:, 0] = 1.0
    pos[:, 8] = 1.0
    neg = np.tile(
        np.array([1.0, 0.15, 0.30, 0.15, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5, 0.2, 0.0, -0.8, 0.0, 0.2]),
        (20, 1),
    )
    neg += rng.normal(0.0, 0.02, size=neg.shape)
    neg[:, 0] = 1.0
    neg[:, 8] = 0.0
    abstain = np.zeros((5, n_f), dtype=np.float64)
    X_sep = np.vstack([pos, neg, abstain])
    y_sep = np.array([1.0] * 20 + [0.0] * 25, dtype=np.float64)

    cal, oof_probs, oof_thr = VlmAtlasCalibrator.fit_oof_and_full(X_sep, y_sep, target_precision=0.90)
    assert cal.fail_closed is False
    assert math.isfinite(oof_thr)
    assert np.all(cal.is_accepted(pos))
    assert not np.any(cal.is_accepted(neg))
    assert not np.any(cal.is_accepted(abstain))

    restored = VlmAtlasCalibrator.from_dict(cal.to_dict())
    assert restored.fail_closed is False
    assert math.isclose(restored.threshold, cal.threshold)
    assert np.allclose(restored.predict_proba(X_sep), cal.predict_proba(X_sep))


def test_selective_pass2_verify_gate_features_and_calibrator() -> None:
    ents, sl = _sample_catalog()
    grounder = AtlasVlmGrounder(ents, sitelinks=sl)
    prop = parse_vlm_entity_response(
        "DEPICTED: Captain Vega\nFRANCHISE: Starlight Odyssey\nKIND: character\nMENTIONED: NONE\nCONFIDENCE: high"
    )
    res = grounder.resolve(prop, enabled=True)
    cand = res["top_candidate"]
    assert cand is not None
    vc_pos = VlmVerifyChoice(chosen=1, digit_probs={0: 0.01, 1: 0.96, 2: 0.03}, p_none=0.01)
    vc_neg = VlmVerifyChoice(chosen=0, digit_probs={0: 0.92, 1: 0.05, 2: 0.03}, p_none=0.92)
    f_pos = VlmAtlasCalibrator.extract_verify_gate_features(
        prop, cand, visual_scores=np.array([0.35, 0.12, 0.08, 0.05, 0.04]), verify_slot=1, verify_choice=vc_pos
    )
    f_neg = VlmAtlasCalibrator.extract_verify_gate_features(
        prop, cand, visual_scores=np.array([0.35, 0.12, 0.08, 0.05, 0.04]), verify_slot=1, verify_choice=vc_neg
    )
    assert f_pos.shape == (len(VlmAtlasCalibrator.VERIFY_FEATURE_NAMES),) == (21,)
    assert math.isclose(f_pos[17], 0.96, rel_tol=1e-6)
    assert math.isclose(f_pos[18], 0.99, rel_tol=1e-6)
    assert f_pos[19] == 1.0
    assert f_pos[20] > f_neg[20]
    assert f_neg[19] == 0.0
    w = tuple([0.0] * 17 + [1.5, 1.5, 1.0, 1.0])
    cal21 = VlmAtlasCalibrator(
        weights=w,
        bias=-1.0,
        mean=tuple([0.0] * 21),
        std=tuple([1.0] * 21),
        threshold=0.80,
        fail_closed=False,
        require_depicted_source=True,
    )
    rt = VlmAtlasCalibrator.from_dict(cal21.to_dict())
    assert len(rt.to_dict()["feature_names"]) == 21
    assert rt.is_accepted(f_pos)[0]
    assert not rt.is_accepted(f_neg)[0]

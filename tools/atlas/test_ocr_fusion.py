#!/usr/bin/env python3
"""Unit tests for clean entity-agnostic OCR+visual fusion and calibration."""
from __future__ import annotations

import math

import numpy as np

from ocr_fusion import (
    CleanOcrMatcher,
    DEFAULT_OCR_FUSION_ALPHA,
    DEFAULT_OCR_FUSION_ENABLED,
    OcrFusionCalibrator,
    fuse_visual_and_ocr,
    strip_meme_host_boilerplate,
)


def _sample_entities() -> list[dict]:
    return [
        {"id": "Q1", "name": "Galactic Voyager", "kind": "work", "aliases": ["Voyager Chronicles"]},
        {"id": "Q2", "name": "It", "kind": "work", "aliases": []},
        {"id": "Q3", "name": "You", "kind": "work", "aliases": []},
        {"id": "Q4", "name": "Life", "kind": "work", "aliases": []},
        {"id": "Q5", "name": "The Car", "kind": "work", "aliases": []},
        {"id": "Q6", "name": "HBO", "kind": "brand", "aliases": ["Home Box Office"]},
        {"id": "Q7", "name": "iFunny", "kind": "brand", "aliases": ["ifunny.co"]},
        {"id": "Q8", "name": "Arctic Explorer", "kind": "person", "aliases": []},
        {"id": "Q9", "name": "Ace", "kind": "work", "aliases": []},
    ]


def test_default_off_preserves_step6_visual_baseline() -> None:
    assert DEFAULT_OCR_FUSION_ENABLED is False
    assert math.isclose(DEFAULT_OCR_FUSION_ALPHA, 0.04, rel_tol=1e-6)

    entities = _sample_entities()
    visual_scores = np.array([0.20, 0.15, 0.10, 0.05, 0.04, 0.03, 0.02, 0.45, 0.01], dtype=np.float32)

    result = fuse_visual_and_ocr(
        visual_scores,
        entities,
        ocr_text="Galactic Voyager HBO",
        watermark_text="HBO",
    )

    assert result["enabled"] is False
    assert np.array_equal(result["adjusted_scores"], visual_scores)
    assert result["mentioned_entities"] == []
    assert result["ocr_matches"] == []
    assert result["watermarks"] == []
    assert result["depicted_entities"][0]["name"] == "Arctic Explorer"
    assert math.isclose(result["depicted_entities"][0]["ocr_strength"], 0.0)


def test_boilerplate_stripping_removes_meme_hosts_and_stock_marks() -> None:
    raw = "Galactic Voyager\nifunny.co\nmade with mematic\nimgflip.com\nshutterstock"
    cleaned = strip_meme_host_boilerplate(raw)
    lowered = cleaned.lower()
    assert "ifunny" not in lowered
    assert "mematic" not in lowered
    assert "imgflip" not in lowered
    assert "shutterstock" not in lowered
    assert "galactic voyager" in lowered

    matcher = CleanOcrMatcher(_sample_entities())
    matches = matcher.match(ocr_text="ifunny.co made with mematic imgflip.com")
    assert matches == []


def test_stopword_guard_blocks_common_words_and_the_stopword_titles() -> None:
    matcher = CleanOcrMatcher(_sample_entities())
    matches = matcher.match(
        caption_text="When you look at it in life inside the car",
        watermark_text="it\nyou\nlife",
    )
    assert matches == []


def test_glued_multiword_canonical_name_recovery() -> None:
    entities = [
        {"id": "Q100", "name": "Galactic Voyager", "kind": "work", "aliases": []},
        {"id": "Q101", "name": "Olympic Games 2022", "kind": "work", "aliases": []},
    ]
    matcher = CleanOcrMatcher(entities)
    matches = matcher.match(ocr_text="GALACTICVOYAGERSURPRISE OLYMPICGAMES2022")
    by_name = {m.name: m for m in matches}
    assert "Galactic Voyager" in by_name
    assert "Olympic Games 2022" in by_name
    assert math.isclose(by_name["Galactic Voyager"].strength, 0.90)
    assert by_name["Galactic Voyager"].match_type == "multiword"


def test_corner_watermark_matches_brand_only_and_rejects_work_titles() -> None:
    matcher = CleanOcrMatcher(_sample_entities())
    matches = matcher.match(watermark_text="HBO\nAce\nIt")
    names = [m.name for m in matches]
    assert names == ["HBO"]
    assert matches[0].match_type == "watermark"
    assert math.isclose(matches[0].strength, 0.80)


def test_short_contraction_and_longest_watermark_precedence() -> None:
    entities = [
        {"id": "Q200", "name": "It's", "kind": "work", "aliases": ["A.I."]},
        {"id": "Q201", "name": "Fox", "kind": "brand", "aliases": []},
        {"id": "Q202", "name": "Fox News", "kind": "brand", "aliases": []},
    ]
    matcher = CleanOcrMatcher(entities)
    assert matcher.match(caption_text="It's an A.I. demo") == []
    wm_matches = matcher.match(ocr_text="FOX NEWS LIVE")
    assert [m.name for m in wm_matches] == ["Fox News"]


def test_additive_fusion_ranking_boost_and_mentioned_vs_depicted_separation() -> None:
    entities = _sample_entities()
    # Arctic Explorer leads visually by 0.02, Galactic Voyager is #2 visually.
    visual_scores = np.array([0.40, 0.05, 0.05, 0.05, 0.05, 0.10, 0.02, 0.42, 0.01], dtype=np.float32)

    result = fuse_visual_and_ocr(
        visual_scores,
        entities,
        enabled=True,
        alpha=0.04,
        caption_text="Galactic Voyager",
        watermark_text="HBO",
        top_k=3,
    )

    assert result["enabled"] is True
    # Galactic Voyager gets +0.04 * 1.0 = 0.44 > Arctic Explorer (0.42).
    assert result["depicted_entities"][0]["name"] == "Galactic Voyager"
    assert math.isclose(result["depicted_entities"][0]["score"], 0.44, abs_tol=1e-5)
    assert result["depicted_entities"][1]["name"] == "Arctic Explorer"

    mentioned_names = [m["name"] for m in result["mentioned_entities"]]
    assert "Galactic Voyager" in mentioned_names
    assert "HBO" in mentioned_names
    assert "Arctic Explorer" not in mentioned_names
    assert [w["name"] for w in result["watermarks"]] == ["HBO"]


def test_ocr_fusion_calibrator_fail_closed_and_roundtrip() -> None:
    # 1. Fail-closed when precision target cannot be met (mathematically inseparable 50/50 pairs).
    rng = np.random.default_rng(7)
    X_half = rng.normal(0.0, 0.1, size=(10, 8))
    X_noise = np.vstack([X_half, X_half])
    y_noise = np.array([0.0] * 10 + [1.0] * 10, dtype=np.float64)
    cal_closed = OcrFusionCalibrator.fit(X_noise, y_noise, target_precision=0.95)
    assert math.isinf(cal_closed.threshold) and cal_closed.threshold > 0
    assert not np.any(cal_closed.is_accepted(X_noise))

    d_closed = cal_closed.to_dict()
    assert d_closed["threshold"] is None
    assert d_closed["fail_closed"] is True
    restored_closed = OcrFusionCalibrator.from_dict(d_closed)
    assert math.isinf(restored_closed.threshold) and restored_closed.threshold > 0

    # 2. Separable data: fits non-trivial threshold, accepts positives, rejects negatives, roundtrips.
    X_pos = np.tile(np.array([0.55, 0.20, 4.5, 0.30, 0.51, 0.16, 1.0, math.log1p(1.0)]), (15, 1))
    X_neg = np.tile(np.array([0.22, 0.01, 1.0, 0.04, 0.22, 0.01, 0.0, 0.0]), (15, 1))
    X_sep = np.vstack([X_pos, X_neg]) + rng.normal(0.0, 0.005, size=(30, 8))
    y_sep = np.array([1.0] * 15 + [0.0] * 15, dtype=np.float64)

    cal = OcrFusionCalibrator.fit(X_sep, y_sep, target_precision=0.90)
    assert math.isfinite(cal.threshold)
    assert bool(np.all(cal.is_accepted(X_pos)))
    assert not bool(np.any(cal.is_accepted(X_neg)))

    restored = OcrFusionCalibrator.from_dict(cal.to_dict())
    assert np.allclose(cal.predict_proba(X_sep), restored.predict_proba(X_sep))
    assert math.isclose(cal.threshold, restored.threshold)

    # 3. Feature extraction shape & values.
    fused = np.array([0.44, 0.42, 0.10, 0.05, 0.02], dtype=np.float32)
    vis = np.array([0.40, 0.42, 0.10, 0.05, 0.02], dtype=np.float32)
    feats = OcrFusionCalibrator.extract_features(
        fused,
        vis,
        [{"index": 0, "strength": 1.0}],
    )
    assert feats.shape == (8,)
    assert math.isclose(feats[6], 1.0)
    assert math.isclose(feats[7], math.log1p(1.0))

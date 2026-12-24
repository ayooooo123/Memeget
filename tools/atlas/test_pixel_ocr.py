#!/usr/bin/env python3
"""Unit tests for pixel-only OCR post-processing, layout splitting, and end-to-end inference."""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
from PIL import Image

from context_identifier import ContextGraph
from pixel_ocr import (
    MIN_OCR_SCORE,
    OcrBox,
    describe_ocr_engine,
    run_image_end_to_end,
    split_ocr_layout,
    to_reading_order_boxes,
)


def test_to_reading_order_boxes_mirrors_android_post_processor() -> None:
    boxes = [
        # Low-confidence noise must be dropped (< 0.30).
        OcrBox("NOISE", confidence=MIN_OCR_SCORE - 0.01, x=10, y=10, width=50, height=20),
        # Blank text or non-positive geometry must be dropped.
        OcrBox("   ", confidence=0.99, x=10, y=10, width=50, height=20),
        OcrBox("ZERO", confidence=0.99, x=10, y=10, width=0, height=20),
        # Line 2 (lower y) supplied out of order.
        OcrBox("world", confidence=0.92, x=220, y=102, width=80, height=28),
        OcrBox("hello", confidence=0.95, x=100, y=100, width=90, height=30),
        # Line 1 (higher y) supplied right-to-left with >= 0.50 vertical overlap.
        OcrBox("Williams?", confidence=0.91, x=260, y=24, width=140, height=36),
        OcrBox("Serena", confidence=0.96, x=120, y=20, width=120, height=36),
    ]

    ordered = to_reading_order_boxes(boxes)
    assert [b.text for b in ordered] == ["Serena", "Williams?", "hello", "world"]


def test_split_ocr_layout_impact_meme_with_corner_fragments() -> None:
    w, h = 1000, 1000
    boxes = [
        # Top Impact caption strip.
        OcrBox("Serena", 0.96, x=220, y=40, width=250, height=70),
        OcrBox("Williams?", 0.95, x=500, y=42, width=280, height=70),
        # Bottom Impact caption + adjacent bottom-right corner fragments.
        OcrBox("The forward deployed engineer?", 0.94, x=80, y=850, width=620, height=65),
        OcrBox("TEAMD.", 0.88, x=800, y=855, width=140, height=40),
        OcrBox("ASTS", 0.85, x=820, y=910, width=120, height=40),
    ]

    layout = split_ocr_layout(boxes, w, h)

    assert "Serena Williams?" in layout.caption_text
    assert "The forward deployed engineer?" in layout.caption_text
    assert "TEAMD." in layout.watermark_text
    assert "ASTS" in layout.watermark_text
    assert "TEAMD." not in layout.caption_text
    assert "ASTS" not in layout.caption_text
    assert len(layout.caption_xyxy) == 3


def test_split_ocr_layout_broadcast_corner_bug_and_lower_third_chyron() -> None:
    w, h = 1280, 720
    boxes = [
        # Top-right compact TV network bug.
        OcrBox("HBO", 0.97, x=1120, y=24, width=110, height=45),
        # Lower-third broadcast chyron with explicit delimiter.
        OcrBox("Jane Doe | CEO, TechCorp", 0.95, x=140, y=560, width=620, height=44),
    ]

    layout = split_ocr_layout(boxes, w, h)

    assert layout.watermark_text == "HBO"
    assert "Jane Doe | CEO, TechCorp" in layout.ocr_text
    assert layout.caption_text == ""
    assert layout.caption_xyxy == []


def test_split_ocr_layout_full_width_word_split_caption_not_peeled() -> None:
    w, h = 1000, 1000
    # Edge words ("Serena" at x=40..270 and "really?" at x=730..960) have x1 <= 0.28*W
    # and x >= 0.72*W, but share caption height and small word spacing so they must stay in caption.
    boxes = [
        OcrBox("Serena", 0.96, x=40, y=40, width=230, height=65),
        OcrBox("Williams", 0.95, x=300, y=40, width=260, height=65),
        OcrBox("is", 0.94, x=590, y=40, width=110, height=65),
        OcrBox("really?", 0.95, x=730, y=40, width=230, height=65),
    ]

    layout = split_ocr_layout(boxes, w, h)

    assert layout.caption_text == "Serena Williams is really?"
    assert layout.watermark_text == ""
    assert len(layout.caption_xyxy) == 4


def test_split_ocr_layout_multiline_top_white_header_bar() -> None:
    w, h = 1000, 1000
    boxes = [
        OcrBox("When Elon Musk", 0.96, x=80, y=50, width=520, height=60),
        OcrBox("buys another", 0.95, x=80, y=140, width=440, height=60),
        # Line 3 has cy=275 (0.275*H > 0.26*H), exercising top-stacked continuation.
        OcrBox("company", 0.97, x=80, y=250, width=320, height=50),
        # Gap = 70 > 1.2 * 50 = 60 with cy=390 (<= 0.42*H): must NOT continue into caption_text.
        OcrBox("LIVE STUDIO", 0.92, x=400, y=370, width=220, height=40),
    ]

    layout = split_ocr_layout(boxes, w, h)

    assert layout.caption_text == "When Elon Musk\nbuys another\ncompany"
    assert layout.ocr_text == "LIVE STUDIO"
    assert len(layout.caption_xyxy) == 3


def test_run_image_end_to_end_zero_ocr_boxes_preserves_original_pixels(tmp_path: Path) -> None:
    img_path = tmp_path / "clean_photo.jpg"
    rng = np.random.default_rng(7)
    arr = rng.integers(20, 235, size=(120, 160, 3), dtype=np.uint8)
    Image.fromarray(arr).save(img_path, format="JPEG", quality=95)

    captured: dict[str, np.ndarray] = {}

    def stub_ocr(_path: str | Path) -> tuple[list[OcrBox], tuple[int, int]]:
        return [], (160, 120)

    def stub_encode(full_rgb: np.ndarray, masked_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        captured["full"] = full_rgb
        captured["masked"] = masked_rgb
        scores = np.array([0.45, 0.12], dtype=np.float32)
        return scores, scores.copy()

    entities = [
        {"id": "Q1", "name": "Example Show", "kind": "work", "aliases": []},
        {"id": "Q2", "name": "Example Person", "kind": "person", "aliases": []},
    ]

    out = run_image_end_to_end(
        img_path,
        ocr_fn=stub_ocr,
        encode_fn=stub_encode,
        entities=entities,
    )

    assert out["layout"].caption_xyxy == []
    assert np.array_equal(captured["full"], captured["masked"])


def test_run_image_end_to_end_strict_signature_and_mention_vs_depicted(tmp_path: Path) -> None:
    params = set(inspect.signature(run_image_end_to_end).parameters.keys())
    forbidden = {"caption_text", "ocr_text", "watermark_text", "metadata", "meta"}
    assert params.isdisjoint(forbidden)
    assert "image_path" in params

    img_path = tmp_path / "impact_meme.jpg"
    arr = np.full((200, 300, 3), 128, dtype=np.uint8)
    # Paint bright caption strips so masking visibly alters masked_rgb.
    arr[0:35, :, :] = 250
    arr[165:200, :, :] = 250
    Image.fromarray(arr).save(img_path, format="JPEG", quality=95)

    entities = [
        {"id": "Q10", "name": "Serena Williams", "kind": "person", "aliases": []},
        {"id": "Q20", "name": "Tech Podcast", "kind": "work", "aliases": []},
    ]

    def stub_ocr(_path: str | Path) -> tuple[list[OcrBox], tuple[int, int]]:
        return (
            [
                OcrBox("Serena Williams?", 0.96, x=40, y=8, width=220, height=24),
                OcrBox("The forward deployed engineer?", 0.94, x=20, y=170, width=260, height=22),
            ],
            (300, 200),
        )

    def stub_encode(full_rgb: np.ndarray, masked_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert not np.array_equal(full_rgb, masked_rgb)
        # Full image reads "Serena Williams" from caption pixels; masked image collapses it.
        full_scores = np.array([0.42, 0.35], dtype=np.float32)
        masked_scores = np.array([0.05, 0.34], dtype=np.float32)
        return full_scores, masked_scores

    out = run_image_end_to_end(
        img_path,
        ocr_fn=stub_ocr,
        encode_fn=stub_encode,
        entities=entities,
        context_graph=ContextGraph(),
        use_context_identification=True,
    )

    ctx = out["context_result"]
    mentioned_names = [m["name"] for m in ctx["mentioned_entities"]]
    depicted_names = [d["name"] for d in ctx["depicted_entities"]]
    assert "Serena Williams" in mentioned_names
    assert "Serena Williams" not in depicted_names
    assert "Tech Podcast" in depicted_names

    engine_meta = describe_ocr_engine()
    assert engine_meta["engine"] == "rapidocr-onnxruntime"
    assert engine_meta["licenses"]["rapidocr"] == "Apache-2.0"


def test_run_image_end_to_end_defaults_to_off_preserving_step6_baseline(tmp_path: Path) -> None:
    img_path = tmp_path / "impact_meme_default_off.jpg"
    arr = np.full((200, 300, 3), 128, dtype=np.uint8)
    arr[0:35, :, :] = 250
    arr[165:200, :, :] = 250
    Image.fromarray(arr).save(img_path, format="JPEG", quality=95)

    entities = [
        {"id": "Q10", "name": "Serena Williams", "kind": "person", "aliases": []},
        {"id": "Q20", "name": "Tech Podcast", "kind": "work", "aliases": []},
    ]

    captured: dict[str, np.ndarray] = {}
    full_scores = np.array([0.42, 0.35], dtype=np.float32)

    def stub_ocr(_path: str | Path) -> tuple[list[OcrBox], tuple[int, int]]:
        return (
            [
                OcrBox("Serena Williams?", 0.96, x=40, y=8, width=220, height=24),
                OcrBox("The forward deployed engineer?", 0.94, x=20, y=170, width=260, height=22),
            ],
            (300, 200),
        )

    def stub_encode(full_rgb: np.ndarray, masked_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        captured["full"] = full_rgb
        captured["masked"] = masked_rgb
        return full_scores.copy(), full_scores.copy()

    out = run_image_end_to_end(
        img_path,
        ocr_fn=stub_ocr,
        encode_fn=stub_encode,
        entities=entities,
        context_graph=ContextGraph(),
    )

    assert np.array_equal(captured["full"], captured["masked"])
    assert out["context_identification_enabled"] is False
    assert out["context_result"]["abstain_reason"] == "disabled_default_off"
    assert np.array_equal(out["context_result"]["adjusted_scores"], full_scores)

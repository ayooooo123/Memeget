#!/usr/bin/env python3
"""Unit tests for pixel-only OCR post-processing, layout splitting, and caption masking."""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
from PIL import Image

from pixel_ocr import (
    MIN_OCR_SCORE,
    OcrBox,
    describe_ocr_engine,
    extract_caption_and_mask,
    mask_caption_bands,
    split_ocr_layout,
    to_reading_order_boxes,
)


def test_to_reading_order_boxes_mirrors_android_post_processor() -> None:
    boxes = [
        OcrBox("NOISE", confidence=MIN_OCR_SCORE - 0.01, x=10, y=10, width=50, height=20),
        OcrBox("   ", confidence=0.99, x=10, y=10, width=50, height=20),
        OcrBox("ZERO", confidence=0.99, x=10, y=10, width=0, height=20),
        OcrBox("world", confidence=0.92, x=220, y=102, width=80, height=28),
        OcrBox("hello", confidence=0.95, x=100, y=100, width=90, height=30),
        OcrBox("Williams?", confidence=0.91, x=260, y=24, width=140, height=36),
        OcrBox("Serena", confidence=0.96, x=120, y=20, width=120, height=36),
    ]

    ordered = to_reading_order_boxes(boxes)
    assert [b.text for b in ordered] == ["Serena", "Williams?", "hello", "world"]


def test_split_ocr_layout_impact_meme_with_corner_fragments() -> None:
    w, h = 1000, 1000
    boxes = [
        OcrBox("Serena", 0.96, x=220, y=40, width=250, height=70),
        OcrBox("Williams?", 0.95, x=500, y=42, width=280, height=70),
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
        OcrBox("HBO", 0.97, x=1120, y=24, width=110, height=45),
        OcrBox("Jane Doe | CEO, TechCorp", 0.95, x=140, y=560, width=620, height=44),
    ]

    layout = split_ocr_layout(boxes, w, h)

    assert layout.watermark_text == "HBO"
    assert "Jane Doe | CEO, TechCorp" in layout.ocr_text
    assert layout.caption_text == ""
    assert layout.caption_xyxy == []


def test_split_ocr_layout_full_width_word_split_caption_not_peeled() -> None:
    w, h = 1000, 1000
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
        OcrBox("company", 0.97, x=80, y=250, width=320, height=50),
        OcrBox("LIVE STUDIO", 0.92, x=400, y=370, width=220, height=40),
    ]

    layout = split_ocr_layout(boxes, w, h)

    assert layout.caption_text == "When Elon Musk\nbuys another\ncompany"
    assert layout.ocr_text == "LIVE STUDIO"
    assert len(layout.caption_xyxy) == 3


def test_extract_caption_and_mask_zero_boxes_preserves_pixels(tmp_path: Path) -> None:
    img_path = tmp_path / "clean_photo.png"
    rng = np.random.default_rng(7)
    arr = rng.integers(20, 235, size=(120, 160, 3), dtype=np.uint8)
    Image.fromarray(arr).save(img_path, format="PNG")

    out = extract_caption_and_mask(img_path, ocr_fn=lambda _p: ([], (160, 120)))

    assert out["layout"].caption_xyxy == []
    assert out["layout"].all_text == ""
    assert np.array_equal(out["masked_rgb"], arr)


def test_extract_caption_and_mask_masks_caption_boxes_only(tmp_path: Path) -> None:
    params = set(inspect.signature(extract_caption_and_mask).parameters.keys())
    forbidden = {"caption_text", "ocr_text", "watermark_text", "metadata", "meta", "entities"}
    assert params.isdisjoint(forbidden)
    assert "image_path" in params

    img_path = tmp_path / "impact_meme.png"
    arr = np.full((200, 300, 3), 80, dtype=np.uint8)
    arr[6:34, 40:260, :] = 250
    arr[166:194, 20:280, :] = 250
    Image.fromarray(arr).save(img_path, format="PNG")

    def stub_ocr(_path: str | Path) -> tuple[list[OcrBox], tuple[int, int]]:
        return (
            [
                OcrBox("Top caption", 0.96, x=40, y=8, width=220, height=24),
                OcrBox("Bottom caption", 0.94, x=20, y=168, width=260, height=24),
            ],
            (300, 200),
        )

    out = extract_caption_and_mask(img_path, ocr_fn=stub_ocr)

    assert out["layout"].caption_text == "Top caption\nBottom caption"
    assert not np.array_equal(out["masked_rgb"], arr)
    # Interior region untouched.
    assert np.array_equal(out["masked_rgb"][60:140, :, :], arr[60:140, :, :])
    # Caption bands masked to interior median color (80).
    assert int(out["masked_rgb"][15, 150, 0]) == 80
    assert int(out["masked_rgb"][180, 150, 0]) == 80

    # Fallback strip masking works when no boxes are supplied.
    fallback = mask_caption_bands(arr, ocr_boxes=None)
    assert int(fallback[10, 10, 0]) == 80
    assert int(fallback[190, 10, 0]) == 80

    engine_meta = describe_ocr_engine()
    assert engine_meta["engine"] == "rapidocr-onnxruntime"
    assert engine_meta["licenses"]["rapidocr"] == "Apache-2.0"

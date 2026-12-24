#!/usr/bin/env python3
"""Pixel-only OCR detection, reading-order grouping, and geometric layout splitting.

Derives caption bands, corner watermark bugs, and in-frame OCR text purely from image
pixels and OCR bounding-box geometry, with zero external metadata inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image

from mentioned_depicted import mask_caption_bands
from ocr_fusion import (
    CleanOcrMatcher,
    DEFAULT_OCR_FUSION_ALPHA,
    DEFAULT_OCR_FUSION_ENABLED,
    OcrFusionCalibrator,
    fuse_visual_and_ocr,
)

MIN_OCR_SCORE: float = 0.30
SAME_LINE_OVERLAP: float = 0.50

_CHYRON_ROLE_RE = re.compile(
    r"\b("
    r"ceo|cto|cfo|coo|president|vice president|senator|governor|mayor|rep|"
    r"professor|dr|host|anchor|correspondent|analyst|founder|co-founder|"
    r"director|editor|author|chair|chairman|chairwoman|minister|secretary|"
    r"chief|coach|manager|spokesperson|reporter|live|breaking"
    r")\b",
    re.IGNORECASE,
)

ENGINE_INFO: dict[str, Any] = {
    "engine": "rapidocr-onnxruntime",
    "models": "PP-OCRv3 mobile ONNX",
    "licenses": {
        "rapidocr": "Apache-2.0",
        "ppocr_v3_weights": "Apache-2.0",
        "onnxruntime": "MIT",
    },
    "documented_total_bytes": 13_709_164,
    "documented_mb": {
        "det": 2.43,
        "rec": 10.69,
        "cls": 0.59,
        "total": 13.71,
    },
    "android_reference": {
        "models": "OCR_CRAFT + OCR_CRNN",
        "total_mb": 39.28,
        "licenses": "MIT/Apache-2.0",
    },
}


@dataclass(frozen=True)
class OcrBox:
    """Axis-aligned OCR detection in pixel coordinates."""

    text: str
    confidence: float
    x: float
    y: float
    width: float
    height: float

    @property
    def x1(self) -> float:
        return self.x + self.width

    @property
    def y1(self) -> float:
        return self.y + self.height

    @property
    def cx(self) -> float:
        return self.x + self.width / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.height / 2.0

    def xyxy(self) -> tuple[int, int, int, int]:
        return (
            int(round(self.x)),
            int(round(self.y)),
            int(round(self.x1)),
            int(round(self.y1)),
        )


@dataclass(frozen=True)
class PixelLayoutSplit:
    """Geometric split of OCR detections into meme captions, corner watermarks, and in-frame text."""

    caption_boxes: list[OcrBox]
    watermark_boxes: list[OcrBox]
    inframe_boxes: list[OcrBox]
    all_boxes: list[OcrBox]
    caption_text: str
    watermark_text: str
    ocr_text: str
    all_text: str
    caption_xyxy: list[tuple[int, int, int, int]]


def group_reading_lines(
    boxes: Sequence[OcrBox],
    *,
    min_score: float = MIN_OCR_SCORE,
    same_line_overlap: float = SAME_LINE_OVERLAP,
) -> list[list[OcrBox]]:
    """Group OCR boxes into reading-order lines, mirroring Android OcrPostProcessor.kt."""
    kept: list[OcrBox] = []
    for box in boxes:
        trimmed = box.text.strip()
        if not trimmed:
            continue
        if float(box.confidence) < min_score:
            continue
        if float(box.width) <= 0.0 or float(box.height) <= 0.0:
            continue
        kept.append(
            OcrBox(
                text=trimmed,
                confidence=float(box.confidence),
                x=float(box.x),
                y=float(box.y),
                width=float(box.width),
                height=float(box.height),
            )
        )

    kept.sort(key=lambda b: b.cy)

    lines: list[tuple[float, float, list[OcrBox]]] = []
    for box in kept:
        d_top = box.y
        d_bottom = box.y1
        if lines:
            line_top, line_bottom, line_boxes = lines[-1]
            overlap = min(line_bottom, d_bottom) - max(line_top, d_top)
            shorter = min(line_bottom - line_top, d_bottom - d_top)
            if shorter > 0.0 and overlap >= same_line_overlap * shorter:
                line_boxes.append(box)
                lines[-1] = (min(line_top, d_top), max(line_bottom, d_bottom), line_boxes)
                continue
        lines.append((d_top, d_bottom, [box]))

    grouped: list[list[OcrBox]] = []
    for _, _, line_boxes in lines:
        line_boxes.sort(key=lambda b: b.x)
        grouped.append(line_boxes)
    return grouped


def to_reading_order_boxes(
    boxes: Sequence[OcrBox],
    *,
    min_score: float = MIN_OCR_SCORE,
    same_line_overlap: float = SAME_LINE_OVERLAP,
) -> list[OcrBox]:
    """Return reading-order OCR boxes, mirroring Android OcrPostProcessor.toReadingOrderRegions."""
    grouped = group_reading_lines(
        boxes,
        min_score=min_score,
        same_line_overlap=same_line_overlap,
    )
    return [box for line in grouped for box in line]


def _is_compact_corner_box(box: OcrBox, w: float, h: float) -> bool:
    if box.width > 0.32 * w or box.height > 0.14 * h:
        return False
    if len(box.text.strip()) > 24:
        return False
    in_x_corner = box.x <= 0.28 * w or box.x1 >= 0.72 * w
    in_y_corner = box.y <= 0.18 * h or box.y1 >= 0.82 * h
    return in_x_corner and in_y_corner


def _is_wide_centered_line(line: Sequence[OcrBox], w: float) -> bool:
    if not line:
        return False
    line_x0 = min(b.x for b in line)
    line_x1 = max(b.x1 for b in line)
    span = line_x1 - line_x0
    if span > 0.38 * w:
        return True
    # Centered across the middle 0.35*W..0.65*W band.
    return line_x0 <= 0.35 * w and line_x1 >= 0.65 * w


def _is_chyron_line(line_text: str) -> bool:
    if "|" in line_text:
        return True
    if any(sep in line_text for sep in (" - ", " — ", " – ")) and _CHYRON_ROLE_RE.search(line_text):
        return True
    return False


def split_ocr_layout(
    boxes: Sequence[OcrBox],
    image_width: int,
    image_height: int,
) -> PixelLayoutSplit:
    """Classify reading-order OCR boxes into caption, corner watermark, and in-frame regions."""
    lines = group_reading_lines(boxes)
    all_boxes = [box for line in lines for box in line]
    all_text = "\n".join(" ".join(box.text for box in line) for line in lines)

    if image_width <= 0 or image_height <= 0 or not lines:
        return PixelLayoutSplit(
            caption_boxes=[],
            watermark_boxes=[],
            inframe_boxes=[],
            all_boxes=all_boxes,
            caption_text="",
            watermark_text="",
            ocr_text="",
            all_text=all_text,
            caption_xyxy=[],
        )

    w = float(image_width)
    h = float(image_height)

    caption_lines: list[list[OcrBox]] = []
    watermark_lines: list[list[OcrBox]] = []
    inframe_lines: list[list[OcrBox]] = []

    prev_top_y1: float | None = None
    prev_top_h: float | None = None

    for line in lines:
        wide_centered = _is_wide_centered_line(line, w)
        line_wm: list[OcrBox] = []
        rem_line: list[OcrBox] = []
        widest_box = max(line, key=lambda b: b.width)
        max_line_h = max(b.height for b in line)

        for idx, box in enumerate(line):
            if _is_compact_corner_box(box, w, h):
                if not wide_centered:
                    line_wm.append(box)
                    continue
                # On a wide centered line, only peel off compact corner fragments that are
                # visually distinct from the caption (large horizontal gap or smaller height).
                outside_center = box.x1 <= 0.35 * w or box.x >= 0.65 * w
                strict_corner_edge = box.x1 <= 0.28 * w or box.x >= 0.72 * w
                if outside_center and strict_corner_edge and len(line) > 1:
                    gaps: list[float] = []
                    if idx > 0:
                        gaps.append(max(0.0, box.x - line[idx - 1].x1))
                    if idx + 1 < len(line):
                        gaps.append(max(0.0, line[idx + 1].x - box.x1))
                    nearest_gap = min(gaps) if gaps else 0.0
                    is_distinct_fragment = (
                        nearest_gap > max_line_h or box.height < 0.70 * widest_box.height
                    )
                    if is_distinct_fragment:
                        line_wm.append(box)
                        continue
            rem_line.append(box)

        if line_wm:
            watermark_lines.append(line_wm)
        if not rem_line:
            continue

        line_y0 = min(b.y for b in rem_line)
        line_y1 = max(b.y1 for b in rem_line)
        line_cy = (line_y0 + line_y1) / 2.0
        line_h = max(1.0, line_y1 - line_y0)
        line_text = " ".join(b.text for b in rem_line)

        is_top_strip = line_cy <= 0.26 * h
        is_top_continuation = (
            prev_top_y1 is not None
            and prev_top_h is not None
            and (line_y0 - prev_top_y1) <= 1.2 * prev_top_h
            and line_cy <= 0.42 * h
        )
        is_bottom_strip = line_cy >= 0.76 * h and not _is_chyron_line(line_text)

        if is_top_strip or is_top_continuation:
            caption_lines.append(rem_line)
            prev_top_y1 = line_y1
            prev_top_h = line_h
        elif is_bottom_strip:
            caption_lines.append(rem_line)
            prev_top_y1 = None
            prev_top_h = None
        else:
            inframe_lines.append(rem_line)
            prev_top_y1 = None
            prev_top_h = None

    caption_boxes = [box for line in caption_lines for box in line]
    watermark_boxes = [box for line in watermark_lines for box in line]
    inframe_boxes = [box for line in inframe_lines for box in line]

    return PixelLayoutSplit(
        caption_boxes=caption_boxes,
        watermark_boxes=watermark_boxes,
        inframe_boxes=inframe_boxes,
        all_boxes=all_boxes,
        caption_text="\n".join(" ".join(b.text for b in line) for line in caption_lines),
        watermark_text="\n".join(" ".join(b.text for b in line) for line in watermark_lines),
        ocr_text="\n".join(" ".join(b.text for b in line) for line in inframe_lines),
        all_text=all_text,
        caption_xyxy=[box.xyxy() for box in caption_boxes],
    )


def _infer_model_label(discovered_files: Mapping[str, int]) -> str:
    joined = " ".join(discovered_files.keys()).lower()
    if "pp-ocrv4" in joined:
        return "PP-OCRv4 mobile ONNX"
    if "pp-ocrv3" in joined:
        return "PP-OCRv3 mobile ONNX"
    if "ppocr" in joined or "pp-ocr" in joined:
        return "PP-OCR mobile ONNX"
    return ENGINE_INFO["models"]


def describe_ocr_engine() -> dict[str, Any]:
    """Return RapidOCR engine metadata, licenses, and discovered ONNX model sizes."""
    info: dict[str, Any] = {
        **ENGINE_INFO,
        "installed": False,
        "discovered_onnx_files": {},
        "total_bytes": ENGINE_INFO["documented_total_bytes"],
    }
    try:
        import rapidocr_onnxruntime  # type: ignore[import-not-found]
    except ImportError:
        return info

    pkg_dir = Path(rapidocr_onnxruntime.__file__).resolve().parent
    onnx_files = sorted(pkg_dir.rglob("*.onnx"))
    discovered: dict[str, int] = {}
    for path in onnx_files:
        try:
            discovered[str(path.relative_to(pkg_dir))] = path.stat().st_size
        except OSError:
            continue

    info["installed"] = True
    info["discovered_onnx_files"] = discovered
    if discovered:
        info["models"] = _infer_model_label(discovered)
        info["total_bytes"] = sum(discovered.values())
    return info


class RapidOcrEngine:
    """Lazy wrapper around rapidocr_onnxruntime.RapidOCR returning OcrBox detections."""

    ENGINE_INFO: dict[str, Any] = ENGINE_INFO

    def __init__(self, **rapidocr_kwargs: Any) -> None:
        self._kwargs = dict(rapidocr_kwargs)
        self._engine: Any = None

    def _ensure_engine(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

            self._engine = RapidOCR(**self._kwargs)
        return self._engine

    def detect(self, image_path: str | Path) -> tuple[list[OcrBox], tuple[int, int]]:
        """Run RapidOCR on an image file and return axis-aligned OcrBox detections + (w, h)."""
        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            width, height = rgb.size
            bgr = np.asarray(rgb, dtype=np.uint8)[:, :, ::-1].copy()
        raw_result, _elapse = self._ensure_engine()(bgr)
        boxes: list[OcrBox] = []
        if raw_result:
            for item in raw_result:
                if len(item) < 3:
                    continue
                pts, text, conf = item[0], item[1], item[2]
                xs = [float(p[0]) for p in pts]
                ys = [float(p[1]) for p in pts]
                x0, x1 = min(xs), max(xs)
                y0, y1 = min(ys), max(ys)
                boxes.append(
                    OcrBox(
                        text=str(text),
                        confidence=float(conf),
                        x=x0,
                        y=y0,
                        width=max(0.0, x1 - x0),
                        height=max(0.0, y1 - y0),
                    )
                )
        return boxes, (int(width), int(height))


def run_image_end_to_end(
    image_path: str | Path,
    *,
    ocr_fn: Callable[[str | Path], tuple[Sequence[OcrBox], tuple[int, int]]],
    encode_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    entities: Sequence[dict],
    matcher: CleanOcrMatcher | None = None,
    calibrator: Any | None = None,
    use_ocr_fusion: bool = DEFAULT_OCR_FUSION_ENABLED,
    ocr_fusion_alpha: float = DEFAULT_OCR_FUSION_ALPHA,
    top_k: int = 10,
) -> dict[str, Any]:
    """Run pixel-only OCR, geometric layout split, and optional clean OCR+visual fusion.

    Accepts ONLY `image_path` as the per-item input; no external caption, OCR, watermark,
    or metadata strings are permitted.
    """
    with Image.open(image_path) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)

    raw_boxes, (ocr_w, ocr_h) = ocr_fn(image_path)
    img_w = ocr_w if ocr_w > 0 else int(rgb.shape[1])
    img_h = ocr_h if ocr_h > 0 else int(rgb.shape[0])

    layout = split_ocr_layout(raw_boxes, img_w, img_h)
    if use_ocr_fusion and layout.caption_xyxy:
        masked_rgb = mask_caption_bands(rgb, ocr_boxes=layout.caption_xyxy)
    else:
        masked_rgb = rgb

    full_scores, _masked_scores = encode_fn(rgb, masked_rgb)

    fusion_result = fuse_visual_and_ocr(
        full_scores,
        entities,
        enabled=bool(use_ocr_fusion),
        alpha=float(ocr_fusion_alpha),
        ocr_text=layout.ocr_text,
        caption_text=layout.caption_text,
        watermark_text=layout.watermark_text,
        matcher=matcher,
        top_k=top_k,
    )

    calibrated_probability: float | None = None
    calibrated_accepted: bool | None = None
    if calibrator is not None:
        if isinstance(calibrator, OcrFusionCalibrator):
            feats = OcrFusionCalibrator.extract_features(
                fusion_result["adjusted_scores"],
                full_scores,
                fusion_result["ocr_matches"],
            )
            prob = float(calibrator.predict_proba(feats)[0])
            calibrated_probability = prob
            calibrated_accepted = bool(calibrator.is_accepted(feats)[0])
        else:
            scores_for_cal = np.asarray(
                fusion_result.get("adjusted_scores", full_scores),
                dtype=np.float32,
            ).reshape(1, -1)
            prob = float(calibrator.predict_proba(scores_for_cal)[0])
            calibrated_probability = prob
            calibrated_accepted = bool(prob >= float(calibrator.threshold))

    return {
        "ocr_boxes": list(layout.all_boxes),
        "layout": layout,
        "fusion_result": fusion_result,
        "ocr_fusion_enabled": bool(use_ocr_fusion),
        "calibrated_probability": calibrated_probability,
        "calibrated_accepted": calibrated_accepted,
    }

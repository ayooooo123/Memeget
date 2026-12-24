#!/usr/bin/env python3
"""Unit tests for tools/atlas/real_meme_eval.py."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from real_meme_eval import (
    compare_arms_with_bootstrap,
    evaluate_ocr_recall,
    evaluate_real_meme_predictions,
    manifest_sha256,
    validate_real_meme_manifest,
    verify_frozen_manifest,
    wilson_ci95,
)


def _make_sha(seed: int) -> str:
    return f"{seed:064x}"


def _make_row(
    idx: int,
    *,
    known: bool = True,
    entity_id: str | None = None,
    entity_name: str | None = None,
    entity_kind: str | None = "work",
    category: str = "broadcast_watermark",
    label_basis: str = "visible_title_or_logo",
    visible_names: list[str] | None = None,
    visible_watermarks: list[str] | None = None,
    mentioned_only_names: list[str] | None = None,
    is_caption_mismatch: bool = False,
) -> dict[str, Any]:
    if known and entity_id is None:
        entity_id = f"wikidata:Q{1000 + idx}"
    if known and entity_name is None:
        entity_name = f"Entity {idx}"
    if not known:
        entity_id = None
        entity_name = None
        entity_kind = None
        label_basis = "unknown_non_entity"
    return {
        "id": f"meme-{idx}",
        "image_path": f"fixtures/meme-{idx}.jpg",
        "sha256": _make_sha(idx + 1),
        "source": "ifunny",
        "source_url": f"https://example.org/memes/{idx}",
        "known": known,
        "category": category,
        "entity_id": entity_id,
        "entity_name": entity_name,
        "entity_aliases": [],
        "entity_kind": entity_kind,
        "label_basis": label_basis,
        "visible_names": list(visible_names or []),
        "visible_watermarks": list(visible_watermarks or []),
        "mentioned_only_names": list(mentioned_only_names or []),
        "is_caption_mismatch": is_caption_mismatch,
    }


def _make_pred(
    row: dict[str, Any],
    *,
    top1_id: str | None = None,
    top1_name: str | None = None,
    accepted: bool = True,
    mentioned_names: list[str] | None = None,
    depicted_names: list[str] | None = None,
) -> dict[str, Any]:
    tid = row["entity_id"] if top1_id is None else top1_id
    tname = row["entity_name"] if top1_name is None else top1_name
    return {
        "top50_ids": [tid] if tid else [],
        "top50_names": [tname] if tname else [],
        "top1_id": tid,
        "top1_name": tname,
        "accepted": accepted,
        "calibrated_prob": 0.95 if accepted else 0.15,
        "mentioned_names": list(mentioned_names or []),
        "depicted_names": list(depicted_names or ([tname] if tname else [])),
        "abstained_person": False,
    }


def test_validate_real_meme_manifest_accepts_valid_and_rejects_bad_rows() -> None:
    valid_rows = [
        _make_row(1, known=True, visible_watermarks=["HBO"]),
        _make_row(2, known=False, category="unknown"),
    ]
    assert validate_real_meme_manifest(valid_rows) == []

    face_only = _make_row(3, label_basis="face_only")
    errs_face = validate_real_meme_manifest([face_only])
    assert any("face_only" in e for e in errs_face)

    dup_a = _make_row(4)
    dup_b = _make_row(5)
    dup_b["sha256"] = dup_a["sha256"]
    errs_dup = validate_real_meme_manifest([dup_a, dup_b])
    assert any("duplicate sha256" in e for e in errs_dup)

    missing_eid = _make_row(6, known=True)
    missing_eid["entity_id"] = None
    errs_eid = validate_real_meme_manifest([missing_eid])
    assert any("entity_id" in e for e in errs_eid)


def test_verify_frozen_manifest_passes_and_rejects_tampering(tmp_path: Path) -> None:
    manifest_path = tmp_path / "real_meme_bench_v1.jsonl"
    rows = [
        _make_row(1, known=True, visible_names=["The Sopranos"], visible_watermarks=["HBO"]),
        _make_row(2, known=False, category="unknown"),
    ]
    manifest_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )

    expected = manifest_sha256(manifest_path)
    loaded = verify_frozen_manifest(manifest_path, expected)
    assert len(loaded) == 2
    assert loaded[0]["id"] == "meme-1"

    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8") + " ",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_frozen_manifest(manifest_path, expected)


def test_evaluate_ocr_recall_separates_exact_and_fuzzy_edit1() -> None:
    rows = [
        _make_row(1, visible_names=["Serena Williams"], visible_watermarks=["HBO"]),
        _make_row(2, visible_names=["Breaking Bad"], visible_watermarks=["HBO"]),
        _make_row(3, visible_names=["ESPN"], visible_watermarks=["ESPN"]),
    ]
    ocr_outputs = [
        {
            "ocr_text": "Serena Williams wins match",
            "caption_text": "",
            "watermark_text": "HBO",
            "boxes": [{"text": "HBO"}],
        },
        {
            "ocr_text": "Breakng Bad finale",  # 1-edit typo on len>=4 name
            "caption_text": "",
            "watermark_text": "H80",  # short watermark miss (len 3, edit dist 2)
            "boxes": [{"text": "H80"}],
        },
        {
            "ocr_text": "",
            "caption_text": "",
            "watermark_text": "",
            "boxes": [],
        },
    ]

    res = evaluate_ocr_recall(rows, ocr_outputs)
    assert res["name_recall"]["item_exact"]["hits"] == 1
    assert res["name_recall"]["item_exact"]["total"] == 3
    assert res["name_recall"]["item_fuzzy_edit1"]["hits"] == 2
    assert res["watermark_recall"]["all_text_item_exact"]["hits"] == 1
    assert res["watermark_recall"]["all_text_item_exact"]["total"] == 3
    assert res["watermark_recall"]["watermark_and_ocr_item_exact"]["hits"] == 1
    assert res["empty_ocr_rate"]["hits"] == 1
    assert res["empty_ocr_rate"]["total"] == 3


def test_evaluate_real_meme_predictions_decouples_error_attribution() -> None:
    rows = [
        _make_row(1, entity_id="wikidata:Q101", entity_name="The Sopranos", visible_watermarks=["HBO"]),
        _make_row(2, entity_id="wikidata:Q102", entity_name="Breaking Bad", visible_names=["Breaking Bad"]),
        _make_row(3, entity_id="wikidata:Q103", entity_name="Seinfeld", visible_names=["Seinfeld"]),
        _make_row(4, entity_id="wikidata:Q104", entity_name="The Office", visible_names=["The Office"]),
        _make_row(5, entity_id="wikidata:Q105", entity_name="Missing Show", visible_names=["Missing Show"]),
        _make_row(
            6,
            known=False,
            category="caption_mismatch",
            mentioned_only_names=["Serena Williams"],
            is_caption_mismatch=True,
        ),
        _make_row(
            7,
            known=False,
            category="caption_mismatch",
            mentioned_only_names=["LeBron James"],
            is_caption_mismatch=True,
        ),
    ]
    ocr_outputs = [
        {"ocr_text": "", "watermark_text": "", "all_boxes": []},  # OCR missed HBO
        {"ocr_text": "Breaking Bad", "watermark_text": "", "all_boxes": [{"text": "Breaking Bad"}]},
        {"ocr_text": "Seinfeld", "watermark_text": "", "all_boxes": [{"text": "Seinfeld"}]},
        {"ocr_text": "The Office", "watermark_text": "", "all_boxes": [{"text": "The Office"}]},
        {"ocr_text": "Missing Show", "watermark_text": "", "all_boxes": [{"text": "Missing Show"}]},
        {"ocr_text": "Serena Williams", "watermark_text": "", "all_boxes": [{"text": "Serena Williams"}]},
        {"ocr_text": "LeBron James", "watermark_text": "", "all_boxes": [{"text": "LeBron James"}]},
    ]
    preds = [
        # Row 1: OCR missed visible cue, model abstained with wrong top1
        _make_pred(rows[0], top1_id="wikidata:Q999", top1_name="Wrong", accepted=False),
        # Row 2: OCR hit, retrieval missed top1 AND wrongly accepted
        _make_pred(rows[1], top1_id="wikidata:Q998", top1_name="Wrong", accepted=True),
        # Row 3: OCR hit AND top1 right, but gate abstained
        _make_pred(rows[2], accepted=False),
        # Row 4: Correct and accepted
        _make_pred(rows[3], accepted=True),
        # Row 5: Gold QID absent from catalog
        _make_pred(rows[4], top1_id="wikidata:Q997", top1_name="Other", accepted=False),
        # Row 6: Unknown caption mismatch properly separated
        _make_pred(
            rows[5],
            top1_id=None,
            top1_name=None,
            accepted=False,
            mentioned_names=["Serena Williams"],
            depicted_names=[],
        ),
        # Row 7: Unknown caption mismatch hijacked into depicted_names
        _make_pred(
            rows[6],
            top1_id="wikidata:Q777",
            top1_name="LeBron James",
            accepted=True,
            mentioned_names=["LeBron James"],
            depicted_names=["LeBron James"],
        ),
    ]

    catalog_qids = {"wikidata:Q101", "wikidata:Q102", "wikidata:Q103", "wikidata:Q104"}
    res = evaluate_real_meme_predictions(
        rows, preds, ocr_outputs=ocr_outputs, catalog_qids=catalog_qids
    )
    eb = res["error_breakdown"]
    assert eb["ocr_missed_visible_cue"] == 1
    assert eb["ocr_hit_but_retrieval_missed"] == 1
    assert eb["ocr_hit_top1_right_but_gate_abstained"] == 1
    assert eb["correct_and_accepted"] == 1
    assert eb["wrong_accepted"] == 1
    assert eb["not_in_catalog"] == 1
    assert res["catalog_coverage"]["hits"] == 4
    assert res["catalog_coverage"]["total"] == 5
    assert res["caption_mismatch"]["total"] == 2
    assert res["caption_mismatch"]["depicted_hijacked"]["hits"] == 1
    assert res["caption_mismatch"]["separation_pass_rate"]["point"] == 0.5


def test_shuffled_control_collapses_perfect_arm_to_zero() -> None:
    rows = [_make_row(i, entity_id=f"wikidata:Q{200 + i}", entity_name=f"Show {i}") for i in range(10)]
    preds = [_make_pred(r, accepted=True) for r in rows]

    normal = evaluate_real_meme_predictions(rows, preds, shuffled_control=False)
    assert normal["top1"]["point"] == 1.0
    assert normal["known_precision"]["point"] == 1.0

    shuffled = evaluate_real_meme_predictions(rows, preds, shuffled_control=True, shuffle_seed=42)
    assert shuffled["top1"]["point"] == 0.0
    assert shuffled["known_precision"]["point"] == 0.0
    assert shuffled["overall_precision"]["point"] == 0.0


def test_compare_arms_with_bootstrap_deterministic_cis() -> None:
    rows = [_make_row(i, entity_id=f"wikidata:Q{300 + i}", entity_name=f"Title {i}") for i in range(20)]
    preds_a = [
        _make_pred(r, top1_id="wikidata:Q9999" if i < 12 else r["entity_id"], top1_name="Miss" if i < 12 else r["entity_name"], accepted=(i >= 12))
        for i, r in enumerate(rows)
    ]
    preds_b = [_make_pred(r, accepted=True) for r in rows]

    eval_a = evaluate_real_meme_predictions(rows, preds_a)
    eval_b = evaluate_real_meme_predictions(rows, preds_b)

    cmp_improve = compare_arms_with_bootstrap(rows, eval_a, eval_b, n_boot=2000, seed=0)
    assert cmp_improve["top1"]["delta"] == pytest.approx(0.6)
    assert cmp_improve["top1"]["ci_lo"] > 0.0
    assert cmp_improve["correct_and_accepted"]["ci_lo"] > 0.0

    cmp_same = compare_arms_with_bootstrap(rows, eval_b, eval_b, n_boot=2000, seed=0)
    assert cmp_same["top1"]["delta"] == 0.0
    assert cmp_same["top1"]["ci_lo"] == 0.0
    assert cmp_same["top1"]["ci_hi"] == 0.0
    assert cmp_same["known_precision"]["delta"] == 0.0
    assert cmp_same["known_precision"]["ci_lo"] == 0.0
    assert cmp_same["known_precision"]["ci_hi"] == 0.0

    ci_zero = wilson_ci95(0, 0)
    assert ci_zero["point"] == 0.0 and ci_zero["lo"] == 0.0 and ci_zero["hi"] == 0.0

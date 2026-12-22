import copy
import json

import pytest

import freeze
import helpers
from common import dump_jsonl, sha256_file


def test_valid_manifest_passes():
    rows = helpers.make_valid_manifest()
    assert freeze.validate_manifest(rows, verify_images=False) == []


def test_wrong_total_fails():
    rows = helpers.make_valid_manifest()[:-1]
    errors = freeze.validate_manifest(rows, verify_images=False)
    assert any("expected 600" in e for e in errors)


def test_category_minimum_fails():
    rows = helpers.make_valid_manifest()
    for row in rows:
        if row["split"] == "dev" and row["category"] == "tv_character":
            row["category"] = "meme_format"
            break
    errors = freeze.validate_manifest(rows, verify_images=False)
    assert any("tv_character" in e for e in errors)


def test_dev_test_image_overlap_fails():
    rows = helpers.make_valid_manifest()
    dev = next(r for r in rows if r["split"] == "dev")
    test = next(r for r in rows if r["split"] == "test")
    dev["image_sha256"] = test["image_sha256"]
    errors = freeze.validate_manifest(rows, verify_images=False)
    assert any("overlap" in e or "duplicate image_sha256" in e for e in errors)


def test_actor_slice_count_and_wrong_kind_fail():
    rows = helpers.make_valid_manifest()
    item = next(r for r in rows if r["actor_vs_character"])
    item["actor_vs_character"] = False
    errors = freeze.validate_manifest(rows, verify_images=False)
    assert any("actor_vs_character" in e for e in errors)

    rows = helpers.make_valid_manifest()
    item = next(r for r in rows if r["actor_vs_character"])
    item["gold"]["wrong_kind_alt"] = item["gold"]["entity_name"]
    errors = freeze.validate_manifest(rows, verify_images=False)
    assert any("wrong_kind_alt overlaps" in e for e in errors)


def test_source_annotation_and_work_fail_closed():
    rows = helpers.make_valid_manifest()
    rows[0]["source"].pop("url")
    errors = freeze.validate_manifest(rows, verify_images=False)
    assert any("source.url" in e for e in errors)

    rows = helpers.make_valid_manifest()
    rows[0]["annotation"]["consensus"] = False
    errors = freeze.validate_manifest(rows, verify_images=False)
    assert any("annotation.consensus" in e for e in errors)

    rows = helpers.make_valid_manifest()
    item = next(r for r in rows if r["known"] and r["category"] == "tv_character")
    item["gold"]["work"] = None
    errors = freeze.validate_manifest(rows, verify_images=False)
    assert any("needs gold.work" in e for e in errors)


def test_freeze_summary_requires_passing_leak_report(tmp_path):
    rows = helpers.make_valid_manifest()
    manifest = tmp_path / "manifest.jsonl"
    dump_jsonl(manifest, rows)
    rules = helpers.make_rules_file(tmp_path)
    leak = tmp_path / "leak.json"
    leak.write_text(json.dumps({"passed": True}))
    summary = freeze.freeze_summary(
        rows, manifest, leak, rules, verify_images=False, frozen_at="2026-12-22T00:00:00Z"
    )
    assert summary["frozen"] is True
    assert summary["counts"] == {"items": 600, "known": 300, "unknown": 300, "actor_vs_character": 50}
    assert summary["per_split"]["dev"]["known"] == 150
    assert summary["per_split"]["test"]["unknown"] == 150
    assert summary["manifest_sha256"] == sha256_file(manifest)
    text = json.dumps(summary)
    assert "Entity dev" not in text
    assert "https://example.org" not in text
    assert "image_digest_sha256" in summary

    leak.write_text(json.dumps({"passed": False}))
    with pytest.raises(ValueError, match="leak report"):
        freeze.freeze_summary(rows, manifest, leak, rules, verify_images=False)

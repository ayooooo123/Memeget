#!/usr/bin/env python3
"""Validate and freeze a WorldBench v1 manifest.

A freeze fails closed when any count, category minimum, split separation, actor-vs-character
slice count, image hash, source field, annotation field, rules digest or leakage report is
missing or inconsistent. The frozen summary is a public-safe receipt: it holds counts and
digests only, never item labels, source URLs or local paths.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common  # type: ignore
else:
    from . import common


HEX64 = set("0123456789abcdef")


def _is_sha256(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= HEX64


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_manifest(rows: list[dict], images_root: Path | None = None, verify_images: bool = True) -> list[str]:
    errors: list[str] = []
    if len(rows) != common.TOTAL_ITEMS:
        errors.append(f"expected {common.TOTAL_ITEMS} items, got {len(rows)}")

    ids = []
    image_shas = []
    source_urls = []
    source_post_ids = []
    entity_ids = []
    split_entity_ids = {s: set() for s in common.SPLITS}
    split_image_shas = {s: set() for s in common.SPLITS}
    split_source_urls = {s: set() for s in common.SPLITS}

    counts = Counter()
    known_by_split = Counter()
    unknown_by_split = Counter()
    category_by_split: dict[str, Counter] = {s: Counter() for s in common.SPLITS}
    category_total = Counter()
    slice_by_split = Counter()

    for index, row in enumerate(rows):
        item_id = row.get("id")
        prefix = f"item[{index}] id={item_id!r}"
        if not _nonempty_str(item_id):
            errors.append(f"{prefix}: missing id")
            continue
        ids.append(item_id)
        split = row.get("split")
        if split not in common.SPLITS:
            errors.append(f"{prefix}: split must be one of {common.SPLITS}")
            continue
        known = row.get("known")
        if not isinstance(known, bool):
            errors.append(f"{prefix}: known must be bool")
            continue
        counts["items"] += 1
        if known:
            known_by_split[split] += 1
        else:
            unknown_by_split[split] += 1

        category = row.get("category")
        if not _nonempty_str(category):
            errors.append(f"{prefix}: missing category")
        else:
            category_by_split[split][category] += 1
            category_total[category] += 1
            if not known and category != "unknown":
                errors.append(f"{prefix}: unknown item category must be 'unknown', got {category!r}")
            if known and category not in common.PER_HALF_CATEGORY_MINIMUMS:
                errors.append(f"{prefix}: unknown known-entity category {category!r}")

        slice_flag = row.get("actor_vs_character")
        if not isinstance(slice_flag, bool):
            errors.append(f"{prefix}: actor_vs_character must be bool")
            slice_flag = False
        if slice_flag:
            if not known:
                errors.append(f"{prefix}: actor_vs_character slice item must be known")
            slice_by_split[split] += 1

        image = row.get("image")
        if not _nonempty_str(image):
            errors.append(f"{prefix}: missing image path")
        elif Path(image).is_absolute():
            errors.append(f"{prefix}: image path must be relative")

        declared_sha = row.get("image_sha256")
        if not _is_sha256(declared_sha):
            errors.append(f"{prefix}: image_sha256 must be a lowercase sha256 hex string")
        else:
            image_shas.append(declared_sha)
            split_image_shas[split].add(declared_sha)
            if verify_images and images_root is not None and _nonempty_str(image) and not Path(image).is_absolute():
                path = Path(images_root) / image
                if not path.is_file():
                    errors.append(f"{prefix}: image file missing: {image}")
                else:
                    actual = common.sha256_file(path)
                    if actual != declared_sha:
                        errors.append(f"{prefix}: image sha256 mismatch for {image}")

        source = row.get("source")
        if not isinstance(source, dict):
            errors.append(f"{prefix}: missing source object")
        else:
            for key in ("url", "site", "title"):
                if not _nonempty_str(source.get(key)):
                    errors.append(f"{prefix}: source.{key} must be non-empty")
            if "license" not in source or not isinstance(source.get("license"), str):
                errors.append(f"{prefix}: source.license must be a string")
            if _nonempty_str(source.get("url")):
                source_urls.append(source["url"])
                split_source_urls[split].add(source["url"])
            if _nonempty_str(source.get("post_id")):
                source_post_ids.append(source["post_id"])

        annotation = row.get("annotation")
        if not isinstance(annotation, dict):
            errors.append(f"{prefix}: missing annotation object")
        else:
            if not _nonempty_str(annotation.get("labeler")):
                errors.append(f"{prefix}: annotation.labeler must be non-empty")
            if not _nonempty_str(annotation.get("review")):
                errors.append(f"{prefix}: annotation.review must be non-empty")
            if annotation.get("consensus") is not True:
                errors.append(f"{prefix}: annotation.consensus must be true at freeze")

        gold = row.get("gold")
        if not known:
            if gold is not None:
                errors.append(f"{prefix}: unknown item must have gold: null")
            continue
        if not isinstance(gold, dict):
            errors.append(f"{prefix}: known item needs a gold object")
            continue
        if not _nonempty_str(gold.get("entity_id")):
            errors.append(f"{prefix}: gold.entity_id must be non-empty")
        else:
            entity_ids.append(gold["entity_id"])
            split_entity_ids[split].add(gold["entity_id"])
        if not _nonempty_str(gold.get("entity_name")):
            errors.append(f"{prefix}: gold.entity_name must be non-empty")
        if not isinstance(gold.get("aliases", []), list):
            errors.append(f"{prefix}: gold.aliases must be a list")
        if not _nonempty_str(gold.get("kind")):
            errors.append(f"{prefix}: gold.kind must be non-empty")
        realms = gold.get("realms")
        if not isinstance(realms, list):
            errors.append(f"{prefix}: gold.realms must be a list")
        else:
            normalized = common.realm_set(realms)
            if len(normalized) < 2:
                errors.append(f"{prefix}: gold.realms needs at least 2 distinct realms")
        work = gold.get("work")
        if work is not None and not isinstance(work, (dict, str)):
            errors.append(f"{prefix}: gold.work must be object, string or null")
        if category in {
            "tv_character", "film_character", "show_film_franchise", "video_game"
        } and not work:
            errors.append(f"{prefix}: category {category} needs gold.work")
        if slice_flag:
            alt = gold.get("wrong_kind_alt")
            if isinstance(alt, str):
                alt_values = [alt]
            elif isinstance(alt, list):
                alt_values = [x for x in alt if isinstance(x, str)]
            else:
                alt_values = []
            if not alt_values:
                errors.append(f"{prefix}: actor_vs_character item needs gold.wrong_kind_alt")
            else:
                gold_names = common.gold_aliases(gold)
                bad = [a for a in alt_values if common.normalize_name(a) in gold_names]
                if bad:
                    errors.append(f"{prefix}: wrong_kind_alt overlaps gold aliases: {bad}")

    def check_duplicates(values: list[str], label: str):
        seen = set()
        dup = set()
        for v in values:
            if v in seen:
                dup.add(v)
            seen.add(v)
        if dup:
            errors.append(f"duplicate {label}: {len(dup)} repeated value(s)")

    check_duplicates(ids, "item id")
    check_duplicates(image_shas, "image_sha256")
    check_duplicates(source_urls, "source.url")
    check_duplicates(entity_ids, "known entity_id")
    if source_post_ids:
        check_duplicates(source_post_ids, "source.post_id")

    for split in common.SPLITS:
        if known_by_split[split] != common.KNOWN_PER_SPLIT:
            errors.append(f"{split}: expected {common.KNOWN_PER_SPLIT} known, got {known_by_split[split]}")
        if unknown_by_split[split] != common.UNKNOWN_PER_SPLIT:
            errors.append(f"{split}: expected {common.UNKNOWN_PER_SPLIT} unknown, got {unknown_by_split[split]}")
        if slice_by_split[split] != common.ACTOR_SLICE_PER_SPLIT:
            errors.append(f"{split}: expected {common.ACTOR_SLICE_PER_SPLIT} actor_vs_character, got {slice_by_split[split]}")
        for category, minimum in common.PER_HALF_CATEGORY_MINIMUMS.items():
            got = category_by_split[split][category]
            if got < minimum:
                errors.append(f"{split}: category {category} needs >= {minimum}, got {got}")

    if known_by_split["dev"] + known_by_split["test"] != common.KNOWN_TOTAL:
        errors.append("known total mismatch")
    if unknown_by_split["dev"] + unknown_by_split["test"] != common.UNKNOWN_TOTAL:
        errors.append("unknown total mismatch")
    if slice_by_split["dev"] + slice_by_split["test"] != common.ACTOR_SLICE_TOTAL:
        errors.append("actor-vs-character slice total mismatch")
    for category, minimum in common.CATEGORY_MINIMUMS.items():
        got = category_total[category]
        if got < minimum:
            errors.append(f"category total {category} needs >= {minimum}, got {got}")

    overlap_images = split_image_shas["dev"] & split_image_shas["test"]
    if overlap_images:
        errors.append(f"dev/test image_sha256 overlap: {len(overlap_images)}")
    overlap_urls = split_source_urls["dev"] & split_source_urls["test"]
    if overlap_urls:
        errors.append(f"dev/test source.url overlap: {len(overlap_urls)}")
    overlap_entities = split_entity_ids["dev"] & split_entity_ids["test"]
    if overlap_entities:
        errors.append(f"dev/test entity_id overlap: {len(overlap_entities)}")

    return errors


def freeze_summary(
    rows: list[dict],
    manifest_path: Path,
    leak_report_path: Path,
    rules_path: Path,
    images_root: Path | None = None,
    verify_images: bool = True,
    frozen_at: str | None = None,
) -> dict:
    errors = validate_manifest(rows, images_root=images_root, verify_images=verify_images)
    if errors:
        raise ValueError("manifest validation failed:\n- " + "\n- ".join(errors))
    leak = json.loads(Path(leak_report_path).read_text(encoding="utf-8"))
    if leak.get("passed") is not True:
        raise ValueError("leak report has passed != true; freeze fails closed")
    rules = Path(rules_path)
    if not rules.is_file():
        raise ValueError(f"rules file missing: {rules}")
    rules_obj = json.loads(rules.read_text(encoding="utf-8"))
    if rules_obj.get("dataset") != common.DATASET:
        raise ValueError("rules dataset does not match")
    if int(rules_obj.get("shuffle_seed", -1)) != 0:
        raise ValueError("rules shuffle_seed must be 0")
    if float(rules_obj.get("margin", 0.0)) != 0.01:
        raise ValueError("rules margin must be 0.01")
    if not isinstance(rules_obj.get("primary"), list) or not rules_obj["primary"]:
        raise ValueError("rules.primary must be a non-empty list")

    manifest_path = Path(manifest_path)
    manifest_sha = common.sha256_file(manifest_path)
    frozen_at = frozen_at or dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

    split_summary = {}
    for split in common.SPLITS:
        split_rows = [r for r in rows if r["split"] == split]
        known = [r for r in split_rows if r["known"]]
        split_summary[split] = {
            "items": len(split_rows),
            "known": len(known),
            "unknown": len(split_rows) - len(known),
            "actor_vs_character": sum(1 for r in split_rows if r["actor_vs_character"]),
            "categories": {
                cat: sum(1 for r in known if r["category"] == cat)
                for cat in common.PER_HALF_CATEGORY_MINIMUMS
            },
        }

    return {
        "dataset": common.DATASET,
        "schema_version": common.SCHEMA_VERSION,
        "frozen": True,
        "frozen_at": frozen_at,
        "manifest_sha256": manifest_sha,
        "image_digest_sha256": common.image_digest(rows),
        "counts": {
            "items": len(rows),
            "known": sum(1 for r in rows if r["known"]),
            "unknown": sum(1 for r in rows if not r["known"]),
            "actor_vs_character": sum(1 for r in rows if r["actor_vs_character"]),
        },
        "per_split": split_summary,
        "minimum_per_category_total": common.CATEGORY_MINIMUMS,
        "minimum_per_category_per_half": common.PER_HALF_CATEGORY_MINIMUMS,
        "minimum_actor_slice_per_split": common.ACTOR_SLICE_PER_SPLIT,
        "rules_sha256": hashlib.sha256(rules.read_bytes()).hexdigest(),
        "leak_report_sha256": common.sha256_file(Path(leak_report_path)),
        "leak_gate_passed": True,
        "shuffle_control_seed": 0,
        "annotation": {
            "method": "public_metadata_grounded_v1",
            "human_consensus": "not_run",
            "note": "Labels are derived from public Wikidata/Wikipedia metadata and checked by two deterministic rule passes; no human annotator pair was available for WorldBench v1.",
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--images-root", required=True, type=Path)
    ap.add_argument("--leak-report", required=True, type=Path)
    ap.add_argument("--rules", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--frozen-at", default=None)
    ap.add_argument("--skip-image-verify", action="store_true")
    args = ap.parse_args(argv)
    rows = common.load_jsonl(args.manifest)
    try:
        summary = freeze_summary(
            rows, args.manifest, args.leak_report, args.rules,
            images_root=args.images_root,
            verify_images=not args.skip_image_verify,
            frozen_at=args.frozen_at,
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    args.out.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"WORLD_BENCH_FROZEN items={summary['counts']['items']} manifest_sha256={summary['manifest_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

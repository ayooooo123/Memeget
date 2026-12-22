"""Synthetic manifest and prediction helpers for WorldBench unit tests."""
from __future__ import annotations

import hashlib

def make_valid_manifest() -> list[dict]:
    from common import PER_HALF_CATEGORY_MINIMUMS, SPLITS

    rows: list[dict] = []
    categories = []
    for cat, n in PER_HALF_CATEGORY_MINIMUMS.items():
        categories.extend([cat] * n)
    for split in SPLITS:
        known_rows = []
        for i, cat in enumerate(categories):
            item_id = f"wb1-{split}-k{i:04d}"
            work = None
            if cat in {"tv_character", "film_character", "show_film_franchise", "video_game"}:
                work = {"id": f"W-{split}-{i}", "name": f"Work {split} {i}", "aliases": [f"Show {split} {i}"]}
            gold = {
                "entity_id": f"Q{split}{i}",
                "entity_name": f"Entity {split} {i}",
                "aliases": [f"Alias {split} {i}"],
                "kind": "character" if "character" in cat else "person",
                "work": work,
                "realms": [f"realm_{i % 4}", "public"],
                "wrong_kind_alt": None,
            }
            row = {
                "id": item_id,
                "split": split,
                "known": True,
                "category": cat,
                "actor_vs_character": False,
                "image": f"images/{item_id}.jpg",
                "image_sha256": hashlib.sha256(item_id.encode("utf-8")).hexdigest(),
                "source": {
                    "url": f"https://example.org/{split}/{i}",
                    "site": "example.org",
                    "title": f"Item {i}",
                    "license": "CC0",
                },
                "annotation": {"labeler": "synthetic", "review": "synthetic-second-pass", "consensus": True},
                "gold": gold,
            }
            known_rows.append(row)
            rows.append(row)
        # First 25 known rows in each split are the actor-vs-character slice.
        for i, row in enumerate(known_rows[:25]):
            row["actor_vs_character"] = True
            row["gold"]["wrong_kind_alt"] = f"Wrong Kind {split} {i}"
        for i in range(150):
            item_id = f"wb1-{split}-u{i:04d}"
            rows.append({
                "id": item_id,
                "split": split,
                "known": False,
                "category": "unknown",
                "actor_vs_character": False,
                "image": f"images/{item_id}.jpg",
                "image_sha256": hashlib.sha256(item_id.encode("utf-8")).hexdigest(),
                "source": {
                    "url": f"https://example.org/unknown/{split}/{i}",
                    "site": "example.org",
                    "title": f"Unknown {i}",
                    "license": "CC0",
                },
                "annotation": {"labeler": "synthetic", "review": "synthetic-second-pass", "consensus": True},
                "gold": None,
            })
    return rows


def make_small_manifest() -> list[dict]:
    rows = make_valid_manifest()
    keep = []
    for r in rows:
        if r["id"].endswith("k0000") or r["id"].endswith("k0001") or r["id"].endswith("k0002") or r["id"].endswith("k0030") or r["id"].endswith("k0031") or r["id"].endswith("u0000") or r["id"].endswith("u0001"):
            keep.append(r)
    return keep


def make_rules_file(tmp_path):
    path = tmp_path / "rules.json"
    path.write_text('{"dataset":"worldbench_v1","margin":0.01,"shuffle_seed":0,"primary":["entity_top1"]}')
    return path

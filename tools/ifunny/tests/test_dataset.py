"""Dataset shaping tests: dedupe, caps, query kinds, vocabulary shape."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from ifunny import dataset, records
from ifunny.store import Store


def item(meme_id: str, **overrides) -> dict:
    base = {
        "id": meme_id,
        "link": f"https://ifunny.co/picture/{meme_id}",
        "url": "https://img.getfn.io/images/" + ("ab" * 20) + "_1.jpg",
        "type": "picture",
        "title": "a crying wojak in the rain",
        "description": "when the bread is soggy",
        "ocr": "cope",
        "tags": ["wojak", "crying"],
        "smiles": 1,
        "created": 1700000000,
        "creator": {"id": "u1", "nick": "ExamplePoster"},
    }
    base.update(overrides)
    return records.meme_record(base)


class DedupeTest(unittest.TestCase):
    def test_reposts_of_one_image_collapse_to_the_best_post(self) -> None:
        low = item("A", smiles=1)
        high = item("B", smiles=50)
        other = item("C", url="https://img.getfn.io/images/" + ("cd" * 20) + "_1.jpg")
        kept = dataset.dedupe([low, high, other])
        self.assertEqual(sorted(r["id"] for r in kept), ["B", "C"])

    def test_records_without_a_fingerprint_are_kept_separately(self) -> None:
        first = dict(item("A"), media_fingerprint="")
        second = dict(item("B"), media_fingerprint="")
        self.assertEqual(sorted(r["id"] for r in dataset.dedupe([first, second])), ["A", "B"])


class DiversityTest(unittest.TestCase):
    def test_a_creator_cap_is_respected(self) -> None:
        rows = [item(f"M{n}", creator={"id": "u1", "nick": "Prolific"}) for n in range(6)]
        capped = dataset.diversity(rows, per_creator=2)
        self.assertEqual(len(capped), 2)

    def test_a_tag_cap_allows_a_record_with_another_open_tag(self) -> None:
        rows = [
            item("M1", tags=["viral"]),
            item("M2", tags=["viral"]),
            item("M3", tags=["viral", "rare"]),
        ]
        capped = dataset.diversity(rows, per_tag=1)
        kept = sorted(r["id"] for r in capped)
        self.assertEqual(kept, ["M1", "M3"])
        self.assertIn("M3", kept)

    def test_zero_means_no_cap(self) -> None:
        rows = [item(f"M{n}", creator={"id": "u1", "nick": "P"}) for n in range(4)]
        self.assertEqual(len(dataset.diversity(rows, per_creator=0, per_tag=0)), 4)


class RecallPairTest(unittest.TestCase):
    def test_each_distinct_field_becomes_a_pair(self) -> None:
        pairs = dataset.recall_pairs(dict(item("M1")))
        self.assertEqual(sorted(p["kind"] for p in pairs), ["blind", "ocr", "title"])
        self.assertTrue(all(p["targets"] == ["wojak", "crying"] for p in pairs))

    def test_a_tag_list_is_never_its_own_query(self) -> None:
        kinds = {p["kind"] for p in dataset.recall_pairs(dict(item("M1")))}
        self.assertNotIn("tags", kinds)

    def test_ocr_equal_to_the_title_is_not_taught_twice(self) -> None:
        pairs = dataset.recall_pairs(dict(item("M1", ocr="a crying wojak in the rain")))
        self.assertEqual(sorted(p["kind"] for p in pairs), ["blind", "title"])

    def test_a_description_equal_to_the_title_is_not_taught_twice(self) -> None:
        pairs = dataset.recall_pairs(dict(item("M1", description="a crying wojak in the rain")))
        self.assertEqual(sorted(p["kind"] for p in pairs), ["ocr", "title"])

    def test_a_meme_without_tags_teaches_nothing(self) -> None:
        self.assertEqual(dataset.recall_pairs(dict(item("M1", tags=[]))), [])

    def test_no_description_means_no_blind_pair(self) -> None:
        record = dict(item("M1", description=""))
        kinds = {p["kind"] for p in dataset.recall_pairs(record)}
        self.assertNotIn("blind", kinds)

    def test_one_pair_per_kind_not_per_tag(self) -> None:
        pairs = dataset.recall_pairs(dict(item("M1")))
        self.assertEqual(len(pairs), len({p["kind"] for p in pairs}))


class DatasetFileTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="ifunny-dataset-")
        self.store = Store(os.path.join(self.tmp, "c.sqlite3"))
        self.store.upsert_meme(item("M1", smiles=10), source="t")
        self.store.upsert_meme(item("M2", url="https://img.getfn.io/images/" + ("ef" * 20) + "_1.jpg"), source="t")

    def tearDown(self) -> None:
        self.store.close()

    def test_recall_file_is_parseable_jsonl_with_a_split(self) -> None:
        path = os.path.join(self.tmp, "recall.jsonl")
        summary = dataset.write_recall_pairs(self.store, path)
        self.assertEqual(summary["memes"], 2)
        with open(path, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        self.assertEqual(len(rows), summary["pairs"])
        self.assertTrue(all(row["split"] in ("train", "validation", "test") for row in rows))
        self.assertTrue(all(row["url"] == f"https://ifunny.co/picture/{row['id']}" for row in rows), "each pair keeps its meme's source URL")

    def test_repeat_builds_are_byte_identical(self) -> None:
        first = os.path.join(self.tmp, "a.jsonl")
        second = os.path.join(self.tmp, "b.jsonl")
        dataset.write_recall_pairs(self.store, first)
        dataset.write_recall_pairs(self.store, second)
        with open(first, "rb") as fa, open(second, "rb") as fb:
            self.assertEqual(fa.read(), fb.read())

    def test_vocabulary_shape(self) -> None:
        payload = dataset.vocabulary(self.store, min_memes=1)
        self.assertEqual(len(payload["labels"]), 2)
        label = payload["labels"][0]
        self.assertEqual(set(label), {"label", "prompt", "category", "meme_count", "smiles"})
        self.assertEqual(label["prompt"], f"a {label['label']} meme")

    def test_vocabulary_floor(self) -> None:
        # Both memes carry both tags, so a floor of 3 drops everything.
        self.assertEqual(dataset.vocabulary(self.store, min_memes=3)["labels"], [])


if __name__ == "__main__":
    unittest.main()

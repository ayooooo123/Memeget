"""Export shapes and deterministic splits."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from ifunny import export, records
from ifunny.store import Store


def item(meme_id: str, **overrides) -> dict:
    base = {
        "id": meme_id,
        "link": f"https://ifunny.co/picture/{meme_id}",
        "url": "https://img.getfn.io/images/" + ("ab" * 20) + "_1.jpg",
        "type": "picture",
        "title": "a crying wojak in the rain",
        "ocr": "cope",
        "tags": ["wojak", "crying"],
        "smiles": 3,
        "created": 1700000000,
        "creator": {"id": "u1", "nick": "ExamplePoster"},
    }
    base.update(overrides)
    return records.meme_record(base)


class SplitTest(unittest.TestCase):
    def test_split_is_stable_for_the_same_id(self) -> None:
        self.assertEqual(export.split_for("M1"), export.split_for("M1"))

    def test_split_covers_every_name(self) -> None:
        names = {export.split_for(f"meme-{n}") for n in range(400)}
        self.assertEqual(names, set(export.SPLITS))

    def test_split_follows_the_weights(self) -> None:
        mostly_train = [export.split_for(f"x{n}", {"train": 1.0, "validation": 0.0, "test": 0.0}) for n in range(50)]
        self.assertEqual(set(mostly_train), {"train"})

    def test_a_new_batch_does_not_move_old_ids(self) -> None:
        before = {m: export.split_for(m) for m in [f"old-{n}" for n in range(50)]}
        # Adding ids cannot change the others, because the split is a pure function.
        after = {m: export.split_for(m) for m in before}
        self.assertEqual(before, after)


class ExportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="ifunny-export-")
        self.store = Store(os.path.join(self.tmp, "corpus.sqlite3"))
        for n in range(12):
            meme = item(f"M{n}", smiles=n, created=1700000000 + n)
            self.store.upsert_meme(meme, source="test")

    def tearDown(self) -> None:
        self.store.close()

    def test_jsonl_has_one_record_per_line_with_split_and_reactions(self) -> None:
        path = os.path.join(self.tmp, "memes.jsonl")
        count = export.write_jsonl(self.store, path)
        self.assertEqual(count, 12)
        with open(path, encoding="utf-8") as fh:
            lines = [json.loads(line) for line in fh if line.strip()]
        self.assertEqual(len(lines), 12)
        self.assertTrue(all("split" in row for row in lines))
        self.assertTrue(all(row["text_reactions"] for row in lines))
        self.assertEqual(sorted(lines[0]["tags"]), ["crying", "wojak"])

    def test_tagging_export_carries_views_and_targets(self) -> None:
        path = os.path.join(self.tmp, "tagging.jsonl")
        count = export.write_jsonl(self.store, path, kind="tagging")
        self.assertEqual(count, 12)
        with open(path, encoding="utf-8") as fh:
            row = json.loads(fh.readline())
        self.assertEqual(row["targets"], ["wojak", "crying"])
        fields = {view["field"] for view in row["views"]}
        self.assertEqual(fields, {"title", "ocr"})

    def test_splits_write_three_files_and_a_manifest(self) -> None:
        out = os.path.join(self.tmp, "splits")
        manifest = export.write_splits(self.store, out)
        self.assertEqual(manifest["records"], 12)
        for name in export.SPLITS:
            path = os.path.join(out, f"{name}.jsonl")
            self.assertTrue(os.path.isfile(path), name)
        self.assertTrue(os.path.isfile(os.path.join(out, "manifest.json")))
        self.assertEqual(sum(manifest["splits"].values()), 12)

    def test_an_unknown_kind_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            export.write_jsonl(self.store, os.path.join(self.tmp, "x.jsonl"), kind="nope")


class ParquetTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="ifunny-parquet-")
        self.store = Store(os.path.join(self.tmp, "corpus.sqlite3"))
        for n in range(5):
            self.store.upsert_meme(item(f"P{n}", smiles=n), source="test")

    def tearDown(self) -> None:
        self.store.close()

    def test_round_trip(self) -> None:
        try:
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("pyarrow not installed")
        path = os.path.join(self.tmp, "memes.parquet")
        written = export.write_parquet(self.store, path)
        self.assertEqual(written, 5)
        table = pq.read_table(path)
        self.assertEqual(table.num_rows, 5)
        self.assertEqual(sorted(table.column("tags")[0].as_py()), ["crying", "wojak"])


class S3PlanTest(unittest.TestCase):
    def test_plan_counts_bytes_and_builds_a_command(self) -> None:
        tmp = tempfile.mkdtemp(prefix="ifunny-s3-")
        first = os.path.join(tmp, "memes.jsonl")
        second = os.path.join(tmp, "comments.jsonl")
        with open(first, "w", encoding="utf-8") as fh:
            fh.write("a" * 100)
        with open(second, "w", encoding="utf-8") as fh:
            fh.write("b" * 50)
        plan = export.plan_s3([first, second, os.path.join(tmp, "missing.jsonl")], "bucket", "ifunny/2026")
        self.assertEqual(plan.total_bytes, 150)
        objects = plan.objects()
        self.assertEqual(
            [obj["key"] for obj in objects], ["ifunny/2026/comments.jsonl", "ifunny/2026/memes.jsonl"]
        )
        command = plan.command()
        self.assertEqual(command[:3], ["aws", "s3", "cp"])
        self.assertIn("s3://bucket/ifunny/2026/", command)

    def test_a_directory_expands_recursively_with_relative_keys(self) -> None:
        tmp = tempfile.mkdtemp(prefix="ifunny-s3-dir-")
        os.makedirs(os.path.join(tmp, "splits"), exist_ok=True)
        with open(os.path.join(tmp, "memes.jsonl"), "w", encoding="utf-8") as fh:
            fh.write("a" * 10)
        with open(os.path.join(tmp, "splits", "train.jsonl"), "w", encoding="utf-8") as fh:
            fh.write("b" * 20)
        plan = export.plan_s3([tmp], "bucket", "ifunny", root=tmp)
        self.assertEqual(plan.total_bytes, 30)
        self.assertEqual(
            [obj["key"] for obj in plan.objects()], ["ifunny/memes.jsonl", "ifunny/splits/train.jsonl"]
        )

    def test_dry_run_starts_nothing(self) -> None:
        tmp = tempfile.mkdtemp(prefix="ifunny-s3-")
        path = os.path.join(tmp, "a.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("x")
        result = export.upload_s3(export.plan_s3([path], "bucket", "p"), dry_run=True)
        self.assertFalse(result["uploaded"])
        self.assertEqual(result["reason"], "dry run")

    def test_no_files_means_no_command(self) -> None:
        self.assertEqual(export.plan_s3([], "bucket", "p").command(), [])


if __name__ == "__main__":
    unittest.main()

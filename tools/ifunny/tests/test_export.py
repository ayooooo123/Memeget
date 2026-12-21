"""Export shapes and deterministic splits."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from ifunny import dataset, export, media, records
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
        self.assertEqual(row["url"], f"https://ifunny.co/picture/{row['id']}")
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

    def test_a_comment_carries_the_split_of_its_meme(self) -> None:
        self.store.upsert_comments(
            [
                {"id": "C0", "content_id": "M0", "text": "lmao"},
                {"id": "C1", "content_id": "M11", "text": "cope"},
            ]
        )
        path = os.path.join(self.tmp, "comments.jsonl")
        self.assertEqual(export.write_jsonl(self.store, path, kind="comments"), 2)
        with open(path, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        expected = {record["id"]: export.split_of(record) for record in self.store.iter_records(kind="memes")}
        self.assertEqual(
            {row["content_id"]: row["split"] for row in rows},
            {"M0": expected["M0"], "M11": expected["M11"]},
            "a comment must answer with the same split as its meme",
        )
        self.assertEqual(
            {row["id"]: row["url"] for row in rows},
            {"C0": "https://ifunny.co/picture/M0", "C1": "https://ifunny.co/picture/M11"},
            "a comment must keep its source URL, the page of its meme",
        )

    def test_settled_ids_are_exported_with_their_status(self) -> None:
        self.store.mark_comment_check("M2", "empty")
        self.store.mark_comment_check("M0", "missing")
        path = os.path.join(self.tmp, "comment-checks.jsonl")
        self.assertEqual(export.write_jsonl(self.store, path, kind="comment-checks"), 2)
        with open(path, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        self.assertEqual(
            [(row["content_id"], row["status"]) for row in rows],
            [("M0", "missing"), ("M2", "empty")],
            "the file names each settled id and its status, sorted by id",
        )
        self.assertTrue(all(row["checked_at"] for row in rows))
        self.assertEqual([row["url"] for row in rows], ["https://ifunny.co/picture/M0", "https://ifunny.co/picture/M2"])

    def test_an_unknown_kind_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            export.write_jsonl(self.store, os.path.join(self.tmp, "x.jsonl"), kind="nope")


class RepostSplitTest(unittest.TestCase):
    """All posts of one picture must land in one split, in every output."""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="ifunny-repost-")
        self.store = Store(os.path.join(self.tmp, "corpus.sqlite3"))
        # `item` gives every post the same media URL, so these are two posts of
        # one picture. Their ids alone fall into two different splits, which is
        # how the same image ended up in train and also in test.
        first = "R0"
        second = next(f"R{n}" for n in range(1, 1000) if export.split_for(f"R{n}") != export.split_for(first))
        self.ids = {first, second}
        for meme_id in self.ids:
            self.store.upsert_meme(item(meme_id), source="test")

    def tearDown(self) -> None:
        self.store.close()

    def assert_one_split(self, output: str, *paths: str) -> None:
        splits: set[str] = set()
        for path in paths:
            with open(path, encoding="utf-8") as fh:
                splits |= {row["split"] for row in map(json.loads, fh) if row["id"] in self.ids}
        self.assertEqual(len(splits), 1, f"{output} put one picture into {sorted(splits)}")

    def test_every_output_puts_reposts_in_one_split(self) -> None:
        memes = os.path.join(self.tmp, "memes.jsonl")
        export.write_jsonl(self.store, memes)
        self.assert_one_split("memes.jsonl", memes)
        tagging = os.path.join(self.tmp, "tagging.jsonl")
        export.write_jsonl(self.store, tagging, kind="tagging")
        self.assert_one_split("tagging pairs", tagging)
        splits = os.path.join(self.tmp, "splits")
        export.write_splits(self.store, splits)
        self.assert_one_split("split files", *(os.path.join(splits, f"{name}.jsonl") for name in export.SPLITS))
        recall = os.path.join(self.tmp, "recall.jsonl")
        dataset.write_recall_pairs(self.store, recall, dedupe_media=False)
        self.assert_one_split("recall pairs", recall)
        media_dir = os.path.join(self.tmp, "media")
        os.makedirs(media_dir)
        record = item("R0")
        open(media.target_path(media_dir, record["media_fingerprint"], record["media_url"], record["media_type"]), "wb").close()
        manifest = os.path.join(media_dir, "manifest.jsonl")
        self.assertEqual(media.media_manifest(self.store, media_dir, manifest), 2)
        self.assert_one_split("media manifest", manifest)

    def test_parquet_puts_reposts_in_one_split(self) -> None:
        try:
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("pyarrow not installed")
        path = os.path.join(self.tmp, "memes.parquet")
        export.write_parquet(self.store, path)
        splits = set(pq.read_table(path).column("split").to_pylist())
        self.assertEqual(len(splits), 1, splits)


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
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="ifunny-s3-")
        self.first = os.path.join(self.tmp, "memes.jsonl")
        self.second = os.path.join(self.tmp, "comments.jsonl")
        with open(self.first, "w", encoding="utf-8") as fh:
            fh.write("a" * 100)
        with open(self.second, "w", encoding="utf-8") as fh:
            fh.write("b" * 50)

    def test_plan_counts_bytes_and_keys_relative_to_the_prefix(self) -> None:
        plan = export.plan_s3([self.first, self.second, os.path.join(self.tmp, "missing.jsonl")], "bucket", "ifunny/2026")
        self.assertEqual(plan.total_bytes, 150)
        self.assertEqual(
            [obj["key"] for obj in plan.objects()], ["ifunny/2026/comments.jsonl", "ifunny/2026/memes.jsonl"]
        )

    def test_one_copy_per_planned_file_and_no_recursive_directory(self) -> None:
        plan = export.plan_s3([self.first], "bucket", "ifunny")
        commands = plan.commands()
        self.assertEqual(len(commands), 1)
        self.assertEqual(
            commands[0],
            ["aws", "s3", "cp", "--only-show-errors", self.first, "s3://bucket/ifunny/memes.jsonl"],
        )
        self.assertNotIn("--recursive", commands[0])
        self.assertNotIn(self.tmp + "/", commands[0])

    def test_a_sibling_file_is_never_uploaded(self) -> None:
        """The bug: a recursive copy of the parent directory shipped every sibling.

        One planned file and one private neighbour were in the same directory.
        With `--recursive <dir>/` the neighbour went to the bucket even though
        the plan never listed it.
        """
        private = os.path.join(self.tmp, "private-notes.txt")
        with open(private, "w", encoding="utf-8") as fh:
            fh.write("not for a bucket")
        plan = export.plan_s3([self.first], "bucket", "ifunny")
        self.assertEqual([obj["local"] for obj in plan.objects()], [self.first])
        sources = [cmd[4] for cmd in plan.commands()]
        self.assertNotIn(private, sources)
        for cmd in plan.commands():
            self.assertNotEqual(cmd[4], self.tmp)
            self.assertTrue(os.path.isfile(cmd[4]), "each source must be a planned file")

    def test_the_shell_line_matches_the_per_file_commands(self) -> None:
        plan = export.plan_s3([self.first, self.second], "bucket", "ifunny")
        shell = plan.command()
        self.assertEqual(shell[:2], ["sh", "-c"])
        self.assertEqual(shell[2].count("aws s3 cp"), 2)
        self.assertNotIn("--recursive", shell[2])
        self.assertIn("s3://bucket/ifunny/memes.jsonl", shell[2])
        self.assertIn("s3://bucket/ifunny/comments.jsonl", shell[2])

    def test_a_directory_expands_recursively_with_relative_keys(self) -> None:
        os.makedirs(os.path.join(self.tmp, "splits"), exist_ok=True)
        with open(os.path.join(self.tmp, "splits", "train.jsonl"), "w", encoding="utf-8") as fh:
            fh.write("b" * 20)
        plan = export.plan_s3([self.tmp], "bucket", "ifunny", root=self.tmp)
        keys = [obj["key"] for obj in plan.objects()]
        self.assertIn("ifunny/splits/train.jsonl", keys)
        self.assertEqual(len(plan.commands()), len(plan.objects()))
        for cmd in plan.commands():
            self.assertTrue(os.path.isfile(cmd[4]))
            self.assertNotIn("--recursive", cmd)

    def test_dry_run_starts_nothing(self) -> None:
        result = export.upload_s3(export.plan_s3([self.first], "bucket", "p"), dry_run=True)
        self.assertFalse(result["uploaded"])
        self.assertEqual(result["reason"], "dry run")
        self.assertEqual(len(result["commands"]), 1)

    def test_no_files_means_no_command(self) -> None:
        self.assertEqual(export.plan_s3([], "bucket", "p").command(), [])
        self.assertEqual(export.plan_s3([], "bucket", "p").commands(), [])

    def test_upload_runs_exactly_the_planned_copies(self) -> None:
        """Run the real upload path against a fake `aws` on PATH."""
        private = os.path.join(self.tmp, "private-notes.txt")
        with open(private, "w", encoding="utf-8") as fh:
            fh.write("not for a bucket")
        bin_dir = tempfile.mkdtemp(prefix="ifunny-aws-")
        log = os.path.join(bin_dir, "calls.txt")
        fake = os.path.join(bin_dir, "aws")
        with open(fake, "w", encoding="utf-8") as fh:
            fh.write(f"#!/bin/sh\nprintf '%s\\n' \"$*\" >> {log}\n")
        os.chmod(fake, 0o755)
        old_path = os.environ.get("PATH", "")
        os.environ["PATH"] = bin_dir + os.pathsep + old_path
        try:
            result = export.upload_s3(export.plan_s3([self.first], "bucket", "ifunny"))
        finally:
            os.environ["PATH"] = old_path
        self.assertTrue(result["uploaded"], result)
        with open(log, encoding="utf-8") as fh:
            calls = [line.strip() for line in fh if line.strip()]
        self.assertEqual(len(calls), 1)
        self.assertIn("memes.jsonl", calls[0])
        self.assertNotIn("private-notes.txt", calls[0])
        self.assertNotIn("--recursive", calls[0])


if __name__ == "__main__":
    unittest.main()

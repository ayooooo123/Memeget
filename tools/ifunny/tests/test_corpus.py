"""Corpus pull tests: hash naming, dedupe, resume, byte ceiling, licence stamp.

No network. Each test builds a small Parquet file with real image bytes and
serves it from a local HTTP server, so the download path is exercised too.
"""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import tempfile
import threading
import unittest

from ifunny import corpus

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover - depends on the environment
    pa = None
    pq = None


def _payload(tag: str, size: int = 1024) -> bytes:
    return (tag.encode("utf-8") * ((size // len(tag)) + 1))[:size]


def _shard(rows: list[tuple[str, bytes, str, str]]) -> bytes:
    """Build a Parquet shard shaped like a Hugging Face image dataset."""
    table = pa.table(
        {
            "id": [r[0] for r in rows],
            "image": [{"bytes": r[1], "path": f"{r[0]}.jpg"} for r in rows],
            "label": [r[2] for r in rows],
            "text": [r[3] for r in rows],
        }
    )
    handle, path = tempfile.mkstemp(suffix=".parquet")
    os.close(handle)
    pq.write_table(table, path)
    with open(path, "rb") as fh:
        body = fh.read()
    os.remove(path)
    return body


class _Hub:
    """A stand-in for the Hugging Face tree API and file resolve endpoint."""

    def __init__(self, shards: dict[str, bytes]) -> None:
        self.shards = shards
        self.requests: list[str] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                outer.requests.append(self.path)
                if self.path.startswith("/api/datasets/"):
                    body = json.dumps(
                        [
                            {"type": "file", "path": name, "size": len(data)}
                            for name, data in sorted(outer.shards.items(), key=lambda kv: len(kv[1]))
                        ]
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                for name, data in outer.shards.items():
                    if self.path.endswith("/" + name.replace(" ", "%20")) or self.path.endswith("/" + name):
                        self.send_response(200)
                        self.send_header("content-type", "application/octet-stream")
                        self.send_header("content-length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return
                self.send_response(404)
                self.end_headers()

            def log_message(self, *_args):
                return

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@unittest.skipIf(pa is None, "pyarrow is needed to build a shard")
class PullTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="ifunny-pull-")
        self.out = os.path.join(self.tmp, "corpus")
        self.corpus = corpus.Corpus(name="Test/MemeSet", license="cc-by-nc-4.0", noncommercial=True)
        first = _shard(
            [
                ("a1", _payload("alpha"), "hateful", "text one"),
                ("a2", _payload("beta"), "hateful", "text two"),
                ("a3", _payload("alpha"), "hateful", "a repeat of the first image"),
            ]
        )
        second = _shard(
            [
                ("b1", _payload("gamma"), "funny", "text three"),
                ("b2", _payload("delta"), "funny", "text four"),
            ]
        )
        self.hub = _Hub({"task-a/train-00000.parquet": first, "task-b/train-00000.parquet": second})

    def tearDown(self) -> None:
        self.hub.close()

    def _patch(self) -> None:
        self._saved = (corpus.HUB,)
        corpus.HUB = self.hub.base

    def _unpatch(self) -> None:
        corpus.HUB = self._saved[0]

    def test_each_distinct_image_lands_once_named_by_its_hash(self) -> None:
        self._patch()
        try:
            report = corpus.pull(self.corpus, self.out, want=100)
        finally:
            self._unpatch()
        self.assertEqual(report.images_new, 4, "the repeated image must not be written twice")
        self.assertEqual(report.images_duplicate, 1)
        files = sorted(os.listdir(os.path.join(self.out, "images")))
        self.assertEqual(len(files), 4)
        with open(os.path.join(self.out, "manifest.jsonl"), encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(len(row["sha256"]), 64)
            self.assertTrue(os.path.isfile(os.path.join(self.out, row["image"])))
            with open(os.path.join(self.out, row["image"]), "rb") as fh:
                self.assertEqual(hashlib.sha256(fh.read()).hexdigest(), row["sha256"])

    def test_each_file_is_named_by_the_format_of_its_bytes(self) -> None:
        # MemeLens keeps PNG, GIF and WebP files beside its JPEGs. The old pull
        # named every file `.jpg`, which breaks a decoder that trusts the suffix.
        heads = {
            "j1": b"\xff\xd8\xff\xe0",
            "p1": b"\x89PNG\r\n\x1a\n",
            "g1": b"GIF89a",
            "w1": b"RIFF\x00\x04\x00\x00WEBPVP8 ",
            "t1": b"plain text",
        }
        hub = _Hub(
            {
                "mixed/train-00000.parquet": _shard(
                    [(key, head + _payload(key), "funny", key) for key, head in heads.items()]
                )
            }
        )
        saved = corpus.HUB
        corpus.HUB = hub.base
        try:
            corpus.pull(self.corpus, self.out, want=100)
        finally:
            corpus.HUB = saved
            hub.close()
        with open(os.path.join(self.out, "manifest.jsonl"), encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        suffixes = {row["source_id"]: os.path.splitext(row["image"])[1] for row in rows}
        self.assertEqual(suffixes, {"j1": ".jpg", "p1": ".png", "g1": ".gif", "w1": ".webp", "t1": ".bin"})
        for row in rows:
            self.assertTrue(os.path.isfile(os.path.join(self.out, row["image"])))

    def test_the_licence_travels_with_the_data(self) -> None:
        self._patch()
        try:
            corpus.pull(self.corpus, self.out, want=100)
        finally:
            self._unpatch()
        with open(os.path.join(self.out, "corpus.json"), encoding="utf-8") as fh:
            stamp = json.load(fh)
        self.assertEqual(stamp["license"], "cc-by-nc-4.0")
        self.assertIs(stamp["noncommercial"], True)
        with open(os.path.join(self.out, "manifest.jsonl"), encoding="utf-8") as fh:
            first = json.loads(fh.readline())
        self.assertEqual(first["license"], "cc-by-nc-4.0")
        self.assertIs(first["noncommercial"], True)
        self.assertEqual(
            first["url"],
            f"{self.hub.base}/datasets/{self.corpus.name}/resolve/main/{first['shard']}",
            "each row names the file it came from",
        )

    def test_a_rerun_resumes_and_downloads_nothing_again(self) -> None:
        self._patch()
        try:
            first = corpus.pull(self.corpus, self.out, want=100)
            second = corpus.pull(self.corpus, self.out, want=100)
            fetched = list(self.hub.requests)
        finally:
            self._unpatch()
        self.assertEqual(first.images_new, 4)
        self.assertEqual(second.images_new, 0)
        self.assertEqual(second.shards_done, 0)
        self.assertEqual(len([p for p in fetched if "parquet" in p]), 2, "only the tree call again")
        self.assertEqual(len(os.listdir(os.path.join(self.out, "images"))), 4)

    def test_a_resume_with_a_larger_goal_takes_only_the_new_images(self) -> None:
        self._patch()
        try:
            corpus.pull(self.corpus, self.out, want=2, shard_limit=1)
            rest = corpus.pull(self.corpus, self.out, want=100)
        finally:
            self._unpatch()
        # The first shard was stopped at the goal, so it is read again and its
        # three rows are duplicates; the second shard adds its two new images.
        self.assertEqual(rest.images_new, 2)
        self.assertEqual(rest.images_duplicate, 3)
        self.assertEqual(len(os.listdir(os.path.join(self.out, "images"))), 4)

    def test_a_resume_stops_at_the_same_total_as_a_fresh_run(self) -> None:
        # The goal is the store size. With 2 already held and the same goal of
        # 3, the resumed run must add exactly 1, not 3 more.
        self._patch()
        try:
            corpus.pull(self.corpus, self.out, want=2, shard_limit=1)
            rest = corpus.pull(self.corpus, self.out, want=3)
        finally:
            self._unpatch()
        self.assertEqual(rest.images_new, 1)
        self.assertEqual(rest.stopped_reason, "image goal reached")
        self.assertEqual(len(os.listdir(os.path.join(self.out, "images"))), 3)

    def test_the_goal_stops_the_run_early(self) -> None:
        self._patch()
        try:
            report = corpus.pull(self.corpus, self.out, want=2)
        finally:
            self._unpatch()
        self.assertEqual(report.images_new, 2)
        self.assertEqual(report.stopped_reason, "image goal reached")

    def test_an_excluded_config_never_appears(self) -> None:
        hub = _Hub(
            {
                "Hateful_en_FHM/train-00000.parquet": _shard([("f1", _payload("fhm"), "hateful", "x")]),
                "Hateful_en__Multi3Hate/train-00000.parquet": _shard(
                    [("m1", _payload("multi"), "hateful", "y")]
                ),
            }
        )
        saved = corpus.HUB
        corpus.HUB = hub.base
        try:
            shards = corpus.list_shards(corpus.MEMELENS)
        finally:
            corpus.HUB = saved
            hub.close()
        self.assertEqual([s["path"] for s in shards], ["Hateful_en__Multi3Hate/train-00000.parquet"])

    def test_the_exclusion_can_be_a_prefix(self) -> None:
        custom = corpus.Corpus(
            name="x/y", license="cc0-1.0", noncommercial=False, exclude=("blocked",)
        )
        self.assertTrue(corpus.excluded("blocked/train-00000.parquet", custom))
        self.assertTrue(corpus.excluded("blocked_extra/validation-0.parquet", custom))
        self.assertFalse(corpus.excluded("blockedness/train-00000.parquet", custom))
        self.assertFalse(corpus.excluded("okay/train-00000.parquet", custom))

    def test_the_store_stamp_counts_the_whole_store_after_a_resume(self) -> None:
        self._patch()
        try:
            corpus.pull(self.corpus, self.out, want=2, shard_limit=1)
            corpus.pull(self.corpus, self.out, want=100)
        finally:
            self._unpatch()
        with open(os.path.join(self.out, "corpus.json"), encoding="utf-8") as fh:
            stamp = json.load(fh)
        self.assertEqual(stamp["images"], 4)
        self.assertEqual(stamp["last_run_images"], 2)
        self.assertEqual(stamp["bytes"], sum(os.path.getsize(os.path.join(self.out, "images", n)) for n in os.listdir(os.path.join(self.out, "images"))))
        self.assertEqual(stamp["exclude"], [])


    def test_the_byte_ceiling_stops_the_run(self) -> None:
        self._patch()
        try:
            report = corpus.pull(self.corpus, self.out, want=100, max_bytes=2500)
        finally:
            self._unpatch()
        self.assertEqual(report.stopped_reason, "byte ceiling reached")
        self.assertLessEqual(report.bytes_written, 2500)
        self.assertEqual(len(os.listdir(os.path.join(self.out, "images"))), report.images_new)


    def test_a_missing_column_is_reported_not_crashed(self) -> None:
        table = pa.table({"id": ["x"], "label": ["y"], "text": ["z"]})
        handle, path = tempfile.mkstemp(suffix=".parquet")
        os.close(handle)
        pq.write_table(table, path)
        with open(path, "rb") as fh:
            body = fh.read()
        os.remove(path)
        hub = _Hub({"broken/train-00000.parquet": body})
        saved = corpus.HUB
        corpus.HUB = hub.base
        try:
            report = corpus.pull(self.corpus, self.out, want=10)
        finally:
            corpus.HUB = saved
            hub.close()
        self.assertEqual(report.images_new, 0)
        self.assertEqual(len(report.errors), 1)
        self.assertIn("image", report.errors[0])

    def test_shards_are_tried_smallest_first(self) -> None:
        self._patch()
        try:
            shards = corpus.list_shards(self.corpus)
        finally:
            self._unpatch()
        self.assertEqual([s["path"] for s in shards], ["task-b/train-00000.parquet", "task-a/train-00000.parquet"])


class CatalogueTest(unittest.TestCase):
    def test_the_known_corpus_states_its_licence(self) -> None:
        memelens = corpus.MEMELENS
        self.assertEqual(memelens.license, "cc-by-nc-4.0")
        self.assertIs(memelens.noncommercial, True)
        self.assertEqual(memelens.image_column, "image")


if __name__ == "__main__":
    unittest.main()

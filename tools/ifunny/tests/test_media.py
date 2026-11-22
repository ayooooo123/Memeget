"""Media download: byte ceiling, content-addressed names, and the manifest."""

from __future__ import annotations

import http.server
import json
import os
import tempfile
import threading
import time
import unittest

from ifunny import media
from ifunny.client import HttpClient
from ifunny.records import meme_record
from ifunny.store import Store


class _Cdn:
    """A tiny CDN that serves one fixed body, or one fixed status, to any path.

    `delay` holds the body back after the headers, so a test can keep two
    downloads open at the same time. `length` sets the declared content
    length, so a test can promise more bytes than the server sends.
    """

    def __init__(self, body: bytes, status: int = 200, delay: float = 0.0, length: int | None = None) -> None:
        self.body = body
        self.status = status
        self.delay = delay
        self.length = length
        self.requests: list[str] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                outer.requests.append(self.path)
                self.send_response(outer.status)
                self.send_header("content-type", "image/jpeg")
                self.send_header("content-length", str(len(outer.body) if outer.length is None else outer.length))
                self.end_headers()
                if outer.delay:
                    time.sleep(outer.delay)
                self.wfile.write(outer.body)

            def log_message(self, *_args):
                return

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class ByteCeilingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="ifunny-media-")
        self.cdn = _Cdn(b"x" * 100_000)

    def tearDown(self) -> None:
        self.cdn.close()

    def _store(self, count: int, url_base: str) -> Store:
        store = Store(os.path.join(self.tmp, "c.sqlite3"))
        for n in range(count):
            store.upsert_meme(
                meme_record(
                    {
                        "id": f"M{n}",
                        "url": f"{url_base}/images/{n}.jpg",
                        "type": "picture",
                        "media_url": f"{url_base}/images/{n}.jpg",
                        "tags": ["t"],
                        "smiles": count - n,
                    }
                ),
                source="t",
            )
        return store

    def test_the_ceiling_is_never_exceeded_and_no_partial_file_stays(self) -> None:
        store = self._store(3, self.cdn.base)
        client = HttpClient(self.cdn.base, requests_per_second=1000, cache_dir=None)
        out = os.path.join(self.tmp, "media")
        manifest = os.path.join(self.tmp, "manifest.jsonl")
        try:
            # One worker makes the reservation order fixed; with several, which
            # file meets the ceiling depends on thread timing.
            report = media.download_media(
                store, client, out, limit=3, max_bytes=250_000, media_types=("picture",), workers=1
            )
            media.media_manifest(store, out, manifest)
        finally:
            client.close()
            store.close()
        with open(manifest, encoding="utf-8") as fh:
            kept = sorted(json.loads(line)["id"] for line in fh)
        # The two highest-smile memes keep their files. The old loop took rows
        # from the end of the list, so the ceiling dropped the best one, M0.
        self.assertEqual(kept, ["M0", "M1"])
        self.assertEqual(report.bytes, 200_000)
        self.assertEqual(report.downloaded, 2)
        self.assertEqual(report.stopped_reason, "byte ceiling reached")
        leftovers = [name for name in os.listdir(out) if name.endswith(".part")]
        self.assertEqual(leftovers, [])
        self.assertEqual(sum(os.path.getsize(os.path.join(out, name)) for name in os.listdir(out)), report.bytes)

    def test_zero_budget_downloads_nothing(self) -> None:
        store = self._store(1, self.cdn.base)
        client = HttpClient(self.cdn.base, requests_per_second=1000, cache_dir=None)
        try:
            report = media.download_media(
                store,
                client,
                os.path.join(self.tmp, "media"),
                limit=1,
                max_bytes=0,
                media_types=("picture",),
                workers=1,
            )
        finally:
            client.close()
            store.close()
        self.assertEqual(report.downloaded, 0)
        self.assertEqual(report.stopped_reason, "byte ceiling reached")
        self.assertEqual(self.cdn.requests, [])

    def test_the_manifest_lists_only_files_on_disk(self) -> None:
        store = self._store(2, self.cdn.base)
        client = HttpClient(self.cdn.base, requests_per_second=1000, cache_dir=None)
        out = os.path.join(self.tmp, "media")
        try:
            media.download_media(
                store, client, out, limit=2, max_bytes=1_000_000, media_types=("picture",), workers=1
            )
        finally:
            client.close()
        manifest = os.path.join(out, "manifest.jsonl")
        rows = media.media_manifest(store, out, manifest)
        store.close()
        self.assertEqual(rows, 2)
        with open(manifest, encoding="utf-8") as fh:
            lines = [line for line in fh if line.strip()]
        self.assertEqual(len(lines), 2)
        for line in lines:
            # A relative path survives a move or an upload. An absolute one
            # names a folder that only this machine has.
            rel = json.loads(line)["media_path"]
            self.assertFalse(os.path.isabs(rel), rel)
            self.assertTrue(os.path.exists(os.path.join(out, rel)), rel)


class BlockedCdnTest(unittest.TestCase):
    """A 403 must stop the run, not spend a request on every remaining row."""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="ifunny-blocked-")
        self.cdn = _Cdn(b"denied", status=403)
        self.store = Store(os.path.join(self.tmp, "c.sqlite3"))
        for n in range(40):
            self.store.upsert_meme(
                meme_record(
                    {
                        "id": f"B{n}",
                        "url": f"{self.cdn.base}/images/{n}.jpg",
                        "type": "picture",
                        "media_url": f"{self.cdn.base}/images/{n}.jpg",
                        "smiles": 40 - n,
                    }
                ),
                source="t",
            )
        self.client = HttpClient(self.cdn.base, requests_per_second=1000, cache_dir=None)

    def tearDown(self) -> None:
        self.client.close()
        self.store.close()
        self.cdn.close()

    def test_a_403_ends_the_run_after_a_few_requests(self) -> None:
        report = media.download_media(
            self.store,
            self.client,
            os.path.join(self.tmp, "media"),
            limit=40,
            max_bytes=10_000_000,
            media_types=("picture",),
            workers=4,
        )
        self.assertEqual(report.stopped_reason, "cdn blocked")
        self.assertEqual(report.downloaded, 0)
        # One row may be in flight per worker, so allow the pool size. The old
        # code sent all 40 requests.
        self.assertLessEqual(len(self.cdn.requests), 4)



class PosterTest(unittest.TestCase):
    """A video's still is downloaded and listed like any other image."""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="ifunny-poster-")
        self.cdn = _Cdn(b"jpegbytes")
        self.store = Store(os.path.join(self.tmp, "c.sqlite3"))
        self.store.upsert_meme(
            {
                "id": "V1",
                "media_url": f"{self.cdn.base}/videos/{'ab' * 20}_1.mp4",
                "media_fingerprint": "ab" * 20,
                "media_type": "video",
                "poster": f"{self.cdn.base}/resize:640x/images/{'ab' * 20}_3.jpg",
                "title": "a video",
            },
            source="t",
        )
        self.client = HttpClient(self.cdn.base, requests_per_second=1000, cache_dir=None)

    def tearDown(self) -> None:
        self.client.close()
        self.store.close()
        self.cdn.close()

    def test_a_poster_is_saved_as_an_image_and_listed(self) -> None:
        out = os.path.join(self.tmp, "media")
        report = media.download_media(
            self.store, self.client, out, limit=5, max_bytes=1_000_000, media_types=("poster",), workers=1
        )
        self.assertEqual(report.downloaded, 1)
        # It must be a jpg under the video's hash, not the mp4 name.
        saved = os.path.join(out, "ab" * 20 + ".jpg")
        self.assertTrue(os.path.exists(saved))
        rows = media.media_manifest(self.store, out, os.path.join(out, "manifest.jsonl"))
        self.assertEqual(rows, 1, "a poster on disk must appear in the manifest")
        with open(os.path.join(out, "manifest.jsonl"), encoding="utf-8") as fh:
            line = json.loads(fh.readline())
        self.assertEqual(line["media_type"], "poster")
        self.assertEqual(line["media_path"], "ab" * 20 + ".jpg")

    def test_a_poster_is_filled_from_a_cached_page(self) -> None:
        cache = os.path.join(self.tmp, "cache")
        folder = os.path.join(cache, "pages")
        os.makedirs(folder)
        state = {
            "feed": {
                "items": [
                    {
                        "id": "V1",
                        "type": "video",
                        "thumb": {"m": "small", "xl": "https://example.test/640.jpg"},
                    }
                ]
            }
        }
        with open(os.path.join(folder, "x.body"), "w", encoding="utf-8") as fh:
            fh.write('<script>window.__INITIAL_STATE__ = ' + json.dumps(state) + ";</script>")
        # A row with no poster, as a crawl before the field existed left it.
        self.store._conn().execute("UPDATE memes SET poster = NULL")
        self.store._conn().commit()
        changed = media.backfill_posters(self.store, cache)
        self.assertEqual(changed, 1)
        self.assertEqual(self.store.meme("V1")["poster"], "https://example.test/640.jpg")


class SharedFileTest(unittest.TestCase):
    """Reposts share one CDN hash, so they share one file on disk."""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="ifunny-shared-")
        self.body = bytes(range(256)) * 200
        # The delay keeps each download open while the others start, which is
        # when the old code let two writers meet on one temp file.
        self.cdn = _Cdn(self.body, delay=0.3)
        self.client = HttpClient(self.cdn.base, requests_per_second=1000, cache_dir=None)

    def tearDown(self) -> None:
        self.client.close()
        self.cdn.close()

    def test_rows_that_share_a_hash_cost_one_request(self) -> None:
        store = Store(os.path.join(self.tmp, "c.sqlite3"))
        out = os.path.join(self.tmp, "media")
        try:
            for n in range(6):
                store.upsert_meme(
                    {
                        "id": f"S{n}",
                        "media_url": f"{self.cdn.base}/images/{'cd' * 20}_1.jpg",
                        "media_fingerprint": "cd" * 20,
                        "media_type": "picture",
                        "smiles": 10 - n,
                    },
                    source="t",
                )
            report = media.download_media(
                store, self.client, out, limit=6, max_bytes=100_000_000, media_types=("picture",), workers=4
            )
        finally:
            store.close()
        # The old code sent one request for each row that found no file yet,
        # and two of those writers could meet on one temp file. In the full
        # image pass, 19 of the 20 listed errors were that race.
        self.assertEqual(len(self.cdn.requests), 1)
        self.assertEqual((report.downloaded, report.shared, report.failed), (1, 5, 0), report.errors)
        with open(os.path.join(out, "cd" * 20 + ".jpg"), "rb") as fh:
            self.assertEqual(fh.read(), self.body)

    def test_two_writers_of_one_file_both_finish_with_the_whole_file(self) -> None:
        # Two runs that write into one folder at once, as an image pass and a
        # poster pass could, must each keep their own temp file.
        dest = os.path.join(self.tmp, "one.jpg")
        url = f"{self.cdn.base}/images/one.jpg"
        budget = media._Budget(10_000_000)
        results: list[object] = []

        def fetch() -> None:
            try:
                results.append(media._fetch_media(self.client, url, dest, budget))
            except OSError as err:
                results.append(err)

        threads = [threading.Thread(target=fetch) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(results, [len(self.body)] * 2)
        with open(dest, "rb") as fh:
            self.assertEqual(fh.read(), self.body)
        self.assertEqual([name for name in os.listdir(self.tmp) if name.endswith(".part")], [])


class ShortBodyTest(unittest.TestCase):
    """A body that the server cuts short must not be kept as a whole file."""

    def test_a_body_shorter_than_its_content_length_is_not_kept(self) -> None:
        tmp = tempfile.mkdtemp(prefix="ifunny-short-")
        # The same shape as the one cut-off image in the full image pass: the
        # server promised 165,362 bytes and closed after 65,536.
        cdn = _Cdn(b"x" * 65_536, length=165_362)
        store = Store(os.path.join(tmp, "c.sqlite3"))
        client = HttpClient(cdn.base, requests_per_second=1000, cache_dir=None)
        out = os.path.join(tmp, "media")
        try:
            store.upsert_meme(
                {
                    "id": "C1",
                    "media_url": f"{cdn.base}/images/{'ef' * 20}_1.jpg",
                    "media_fingerprint": "ef" * 20,
                    "media_type": "picture",
                },
                source="t",
            )
            report = media.download_media(
                store, client, out, limit=1, max_bytes=10_000_000, media_types=("picture",), workers=1
            )
        finally:
            client.close()
            store.close()
            cdn.close()
        # The old code renamed the 65,536 bytes into place and counted a download.
        self.assertEqual((report.downloaded, report.failed), (0, 1), report.errors)
        self.assertEqual(os.listdir(out), [])


class BudgetTest(unittest.TestCase):
    def test_a_file_that_aborts_returns_its_reserved_bytes(self) -> None:
        """A ceiling stop must not hold space that a later file could use.

        A file reserves as it writes. When a later chunk does not fit, the file
        gives back everything it reserved, so the budget returns to its start.
        """
        budget = media._Budget(150)
        reserved = 0
        for size in (100, 40):
            self.assertTrue(budget.take(size))
            reserved += size
        self.assertEqual(budget.remaining, 10)
        self.assertFalse(budget.take(100))
        budget.release(reserved)
        self.assertEqual(budget.remaining, 150)
        self.assertTrue(budget.take(120))
        self.assertEqual(budget.remaining, 30)

    def test_a_release_of_nothing_changes_nothing(self) -> None:
        budget = media._Budget(10)
        self.assertTrue(budget.take(4))
        budget.release(0)
        self.assertEqual(budget.remaining, 6)


class TargetPathTest(unittest.TestCase):
    def test_a_fingerprint_names_the_file_and_the_type_picks_the_extension(self) -> None:
        path = media.target_path("/tmp/x", "abc123", "https://img.getfn.io/images/abc123_1.mp4", "video")
        self.assertEqual(path, "/tmp/x/abc123.mp4")

    def test_an_unknown_extension_falls_back_to_the_media_type(self) -> None:
        path = media.target_path("/tmp/x", "", "https://img.getfn.io/images/abc", "picture")
        self.assertTrue(path.endswith(".jpg"))


if __name__ == "__main__":
    unittest.main()

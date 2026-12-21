"""End-to-end tests through the real CLI, against a local scripted server.

These run `main(argv)` exactly as an operator or another agent would, so a broken
option, a wrong default, or a JSON payload that is not parseable is caught here
rather than in a consumer.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import threading
import unittest

from ifunny import cli
from ifunny.comments import EMPTY_BODIES_BEFORE_STOP
from tests.test_client import _Server, _reply


def state_page(items: list[dict]) -> str:
    payload = {"feed": {"items": items, "pagination": {"hasNext": False, "next": ""}}}
    return (
        "<!DOCTYPE html><html><body><div id='App'></div>"
        "<script>window.__INITIAL_STATE__=" + json.dumps(payload) + "</script></body></html>"
    )


FEED_ITEMS = [
    {
        "id": "AAA111",
        "link": "https://ifunny.co/picture/AAA111",
        "canonical": "https://ifunny.co/picture/a-crying-wojak-AAA111",
        "url": "https://img.getfn.io/images/" + "1a" * 20 + "_1.jpg",
        "type": "picture",
        "title": "a crying wojak in the rain",
        "ocr": "cope",
        "tags": ["wojak", "crying", "gaming"],
        "smiles": 42,
        "comments": 3,
        "created": 1700000001,
        "creator": {"id": "u1", "nick": "ExamplePoster", "profileUrl": "/user/ExamplePoster"},
        "size": {"w": 640, "h": 480},
        "thumb": {"m": "https://imageproxy.getfn.io/x.jpg"},
    },
    {
        "id": "BBB222",
        "link": "https://ifunny.co/picture/BBB222",
        "url": "https://img.getfn.io/images/" + "2b" * 20 + "_1.jpg",
        "type": "video",
        "title": "distracted boyfriend",
        "ocr": "",
        "tags": ["template", "girlfriend"],
        "smiles": 7,
        "comments": 0,
        "created": 1700000002,
        "creator": {"id": "u2", "nick": "SecondPoster", "profileUrl": "/user/SecondPoster"},
        "size": {"w": 0, "h": 0},
    },
]


class CliTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.server = _Server()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.tmp = tempfile.mkdtemp(prefix="ifunny-cli-")
        self.db = os.path.join(self.tmp, "corpus.sqlite3")

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def run_cli(self, *argv: str) -> tuple[int, dict]:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = cli.main(["--db", self.db, *argv])
        text = buffer.getvalue().strip()
        return code, json.loads(text) if text else {}

    def paths_since(self, mark: int) -> list[str]:
        """Paths the server saw after `mark`, so a test can ignore its own setup."""
        return [r["path"] for r in self.server.requests[mark:]]

    def crawl(self) -> dict:
        self.server.behaviour = lambda handler: _reply(handler, 200, "text/html", state_page(FEED_ITEMS))
        code, payload = self.run_cli(
            "crawl",
            "--base", self.server.base,
            "--rate", "1000",
            "--no-cache",
            "--categories", "gaming",
            "--no-channels",
            "--no-top",
            "--no-tag-index",
            "--no-comments",
        )
        self.assertEqual(code, 0, payload)
        return payload


class CrawlCliTest(CliTestCase):
    def test_a_crawl_stores_the_feed(self) -> None:
        payload = self.crawl()
        self.assertEqual(payload["report"]["memes_new"], 2)
        self.assertEqual(payload["store"]["memes"], 2)
        self.assertEqual(payload["store"]["unique_tags"], 5)
        self.assertEqual(payload["transport"]["statuses"], {"200": 2})  # robots.txt + the one feed page

    def test_the_denial_leaves_an_empty_store_and_a_nonzero_exit(self) -> None:
        self.server.behaviour = lambda handler: _reply(handler, 401, "text/plain", "denied")
        code, payload = self.run_cli(
            "crawl", "--base", self.server.base, "--rate", "1000", "--no-cache", "--categories", "gaming",
            "--no-channels", "--no-top", "--no-tag-index",
        )
        self.assertEqual(code, 1)
        self.assertIn("401", payload["report"]["stop_reason"])
        self.assertEqual(payload["store"]["memes"], 0)
        self.assertNotIn("comments", payload)
        self.assertEqual(len(self.server.requests), 1)

    def test_default_crawl_grabs_comments_and_replies_via_local_server(self) -> None:
        def behaviour(handler):
            if handler.path == "/robots.txt":
                return _reply(handler, 200, "text/plain", "User-agent: *\nAllow: /\n")
            if handler.path == "/gaming":
                return _reply(handler, 200, "text/html", state_page(FEED_ITEMS))
            if handler.path == "/v4/content/AAA111/comments?limit=50":
                return _reply(handler, 200, "application/json", json.dumps({
                    "data": {"comments": {
                        "items": [{"id": "c1", "text": "sauce?", "num": {"smiles": 8, "replies": 1}}],
                        "paging": {"cursors": {"next": ""}, "hasNext": False},
                    }}
                }))
            if handler.path == "/v4/content/AAA111/comments/c1/replies?limit=50":
                return _reply(handler, 200, "application/json", json.dumps({
                    "data": {"replies": {
                        "items": [{"id": "r1", "text": "JoJo", "parent_comm_id": "c1", "is_reply": True, "num": {"smiles": 4}}],
                        "paging": {"cursors": {"next": ""}, "hasNext": False},
                    }}
                }))
            return _reply(handler, 404, "text/plain", f"unexpected {handler.path}")

        self.server.behaviour = behaviour
        code, payload = self.run_cli(
            "crawl",
            "--base", self.server.base,
            "--comments-api-base", self.server.base,
            "--rate", "1000",
            "--no-cache",
            "--categories", "gaming",
            "--no-channels",
            "--no-top",
            "--no-tag-index",
        )
        self.assertEqual(code, 0, payload)
        self.assertEqual(payload["comments"]["memes"], 1, "only AAA111 has comment_count > 0")
        self.assertEqual(payload["comments"]["comments_fetched"], 2)
        self.assertEqual(payload["comments"]["replies_fetched"], 1)
        self.assertEqual(payload["comments"]["comments_new"], 2)
        self.assertEqual(payload["store"]["comments"], 2)
        _, stored = self.run_cli("comments-for", "AAA111")
        by_id = {c["id"]: c for c in stored["results"]}
        self.assertEqual(by_id["r1"]["parent_id"], "c1")
        self.assertTrue(by_id["r1"]["is_reply"])

    def test_crawl_robots_block_on_comments_does_not_fail_clean_crawl(self) -> None:
        # Use a second local server whose robots.txt forbids comment fetching.
        api_server = _Server()
        api_thread = threading.Thread(target=api_server.serve_forever, daemon=True)
        api_thread.start()
        try:
            self.server.behaviour = lambda handler: _reply(handler, 200, "text/html", state_page(FEED_ITEMS))
            api_server.behaviour = lambda handler: _reply(handler, 200, "text/plain", "User-agent: *\nDisallow: /\n")
            code, payload = self.run_cli(
                "crawl",
                "--base", self.server.base,
                "--comments-api-base", api_server.base,
                "--rate", "1000",
                "--no-cache",
                "--categories", "gaming",
                "--no-channels",
                "--no-top",
                "--no-tag-index",
            )
            self.assertEqual(code, 0, payload)
            self.assertEqual(payload["comments"]["robots"], "blocked")
            self.assertIn("hint", payload["comments"])
        finally:
            api_server.shutdown()
            api_server.server_close()

    def test_crawl_keeps_results_when_comment_host_robots_connection_fails(self) -> None:
        # Allocate a closed ephemeral port so connecting for /robots.txt raises ConnectionRefusedError (OSError).
        import socket
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        dead_port = sock.getsockname()[1]
        sock.close()

        self.server.behaviour = lambda handler: _reply(handler, 200, "text/html", state_page(FEED_ITEMS))
        code, payload = self.run_cli(
            "crawl",
            "--base", self.server.base,
            "--comments-api-base", f"http://127.0.0.1:{dead_port}",
            "--rate", "1000",
            "--retries", "1",
            "--timeout", "2",
            "--no-cache",
            "--categories", "gaming",
            "--no-channels",
            "--no-top",
            "--no-tag-index",
        )
        self.assertEqual(code, 0, payload)
        self.assertEqual(payload["store"]["memes"], 2, "crawl results must be preserved")
        self.assertEqual(payload["comments"]["robots"], "unavailable")
        self.assertEqual(payload["comments"]["tried"], 0)
        self.assertTrue(payload["comments"]["errors"])

    def test_crawl_reports_stopped_and_resume_hint_after_inline_reply_throttle(self) -> None:
        limit = EMPTY_BODIES_BEFORE_STOP
        parents = [
            {"id": f"c{i}", "text": f"top {i}", "num": {"smiles": 100 - i, "replies": 1}}
            for i in range(limit + 1)
        ]

        def behaviour(handler):
            if handler.path == "/robots.txt":
                return _reply(handler, 200, "text/plain", "User-agent: *\nAllow: /\n")
            if handler.path == "/gaming":
                return _reply(handler, 200, "text/html", state_page(FEED_ITEMS))
            if handler.path == "/v4/content/AAA111/comments?limit=50":
                return _reply(handler, 200, "application/json", json.dumps({
                    "data": {"comments": {
                        "items": parents,
                        "paging": {"cursors": {"next": ""}, "hasNext": False},
                    }}
                }))
            if "/replies" in handler.path:
                return _reply(handler, 200, "application/json", "")
            return _reply(handler, 404, "text/plain", f"unexpected {handler.path}")

        self.server.behaviour = behaviour
        code, payload = self.run_cli(
            "crawl",
            "--base", self.server.base,
            "--comments-api-base", self.server.base,
            "--rate", "1000",
            "--retries", "1",
            "--no-cache",
            "--categories", "gaming",
            "--no-channels",
            "--no-top",
            "--no-tag-index",
        )
        self.assertEqual(code, 0, payload)
        self.assertEqual(payload["comments"]["robots"], "allowed",
                         "RunStopped must not be misclassified as robots unavailable")
        self.assertIn("stopped", payload["comments"])
        self.assertIn("--replies-only", payload["comments"]["stopped"])
        self.assertEqual(payload["comments"]["comments_new"], len(parents))

    def test_routes_lists_what_a_crawl_would_do(self) -> None:
        code, payload = self.run_cli("routes", "--categories", "gaming,memes")
        self.assertEqual(code, 0)
        paths = [r["path"] for r in payload["routes"]]
        self.assertEqual(paths[:2], ["/gaming", "/memes"])
        self.assertIn("/top-memes/day", paths)
        self.assertIn("/memepedia", paths)
        self.assertTrue(all(p.startswith("/channels/") for p in paths[2:-5]))

    def test_page_ladder_is_planned(self) -> None:
        code, payload = self.run_cli("routes", "--pages", "3", "--categories", "gaming", "--no-channels", "--no-top", "--no-tag-index",)
        self.assertEqual(code, 0)
        # Depth belongs to the route: the server honours /gaming/page3 and
        # serves nothing useful at /page3 for this purpose.
        route = payload["routes"][0]
        self.assertEqual(route["path"], "/gaming")
        self.assertEqual(route["paths"], 3)
        self.assertEqual(payload["total_requests"], 3)


class PullExitTest(CliTestCase):
    """The pull command must fail when a transfer failed, and only then."""

    def _run(self, s3: dict, errors: list[str] | None = None) -> int:
        from unittest import mock

        report = mock.Mock()
        report.errors = errors or []
        report.as_dict.return_value = {"images_new": 1}

        class FakeCorpus:
            name = "test/set"
            license = "cc0-1.0"
            exclude = ()

        with mock.patch("ifunny.cli.corpus_mod.pull", return_value=report), mock.patch(
            "ifunny.cli.export_mod.plan_s3", return_value=mock.Mock()
        ), mock.patch("ifunny.cli.export_mod.upload_s3_parallel", return_value=s3), mock.patch.dict(
            "ifunny.cli.corpus_mod.__dict__", {"MEMELENS": FakeCorpus()}
        ):
            code, _payload = self.run_cli(
                "pull", "--corpus", "memelens", "--out-dir", self.tmp,
                "--s3-bucket", "b", "--s3-parallel",
            )
        return code

    def test_a_failed_upload_exits_nonzero_even_without_a_reason(self) -> None:
        self.assertEqual(self._run({"uploaded": False, "failure_count": 7}), 1)

    def test_a_successful_upload_exits_zero(self) -> None:
        self.assertEqual(self._run({"uploaded": True, "uploaded_count": 50}), 0)

    def test_a_dry_run_exits_zero(self) -> None:
        self.assertEqual(self._run({"uploaded": False, "reason": "dry run"}), 0)

    def test_a_pull_error_exits_nonzero(self) -> None:
        self.assertEqual(self._run({"uploaded": True}, errors=["shard failed"]), 1)


class ExportUploadTest(CliTestCase):
    """The export command reports an upload the same way as `pull`."""

    def _run(self, s3: dict) -> tuple[int, dict]:
        from unittest import mock

        def upload(plan, *, log, **_options) -> dict:
            log("upload: 1/1 objects")
            return s3

        out = os.path.join(self.tmp, "export")
        with mock.patch("ifunny.cli.export_mod.upload_s3_parallel", side_effect=upload):
            return self.run_cli("export", "--format", "jsonl", "--out-dir", out, "--s3-bucket", "b", "--s3-parallel")

    def test_upload_progress_stays_out_of_the_json_result(self) -> None:
        # `run_cli` parses stdout as one JSON document. A progress line on
        # stdout, which `log=print` wrote, makes that parse fail.
        code, payload = self._run({"uploaded": True, "uploaded_count": 1})
        self.assertEqual(code, 0)
        self.assertTrue(payload["s3"]["uploaded"])

    def test_a_failed_upload_exits_nonzero(self) -> None:
        code, _payload = self._run({"uploaded": False, "failure_count": 1})
        self.assertEqual(code, 1)


class QueryCliTest(CliTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.crawl()

    def test_overview(self) -> None:
        code, payload = self.run_cli("overview")
        self.assertEqual(code, 0)
        self.assertEqual(payload["store"]["memes"], 2)
        self.assertEqual(payload["store"]["media_types"], {"picture": 1, "video": 1})

    def test_search(self) -> None:
        code, payload = self.run_cli("search", "wojak")
        self.assertEqual(code, 0)
        self.assertEqual([r["id"] for r in payload["results"]], ["AAA111"])

    def test_search_with_tag_filter(self) -> None:
        code, payload = self.run_cli("search", "--match-tags", "template")
        self.assertEqual(code, 0)
        self.assertEqual([r["id"] for r in payload["results"]], ["BBB222"])

    def test_tag_report(self) -> None:
        code, payload = self.run_cli("tag", "--min-memes", "1")
        self.assertEqual(code, 0)
        self.assertIn("wojak", [t["tag"] for t in payload["tags"]])

    def test_creator_report(self) -> None:
        code, payload = self.run_cli("creator", "ExamplePoster")
        self.assertEqual(code, 0)
        self.assertEqual(payload["creator"]["memes"], 1)
        self.assertEqual([r["id"] for r in payload["results"]], ["AAA111"])

    def test_similar(self) -> None:
        code, payload = self.run_cli("similar", "AAA111")
        self.assertEqual(code, 0)
        self.assertTrue(payload["found"])
        kinds = [g["kind"] for g in payload["groups"]]
        self.assertIn("same_creator", kinds)

    def test_comments_for_an_unknown_meme(self) -> None:
        code, payload = self.run_cli("comments-for", "nope")
        self.assertEqual(code, 0)
        self.assertFalse(payload["found"])
        self.assertEqual(payload["stored"], 0)

    def test_export_then_reimport_pages(self) -> None:
        out = os.path.join(self.tmp, "export")
        code, payload = self.run_cli("export", "--format", "jsonl", "--out-dir", out)
        self.assertEqual(code, 0)
        self.assertEqual(payload["jsonl"]["records"], 2)

    def test_export_with_a_dry_run_s3_plan(self) -> None:
        out = os.path.join(self.tmp, "export")
        code, payload = self.run_cli(
            "export", "--format", "jsonl", "--out-dir", out, "--s3-bucket", "example-bucket", "--s3-dry-run"
        )
        self.assertEqual(code, 0)
        self.assertFalse(payload["s3"]["uploaded"])

    def test_s3_plan_needs_no_store(self) -> None:
        path = os.path.join(self.tmp, "x.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("{}")
        code, payload = self.run_cli("s3-plan", "--files", path, "--bucket", "b")
        self.assertEqual(code, 0)
        self.assertEqual(payload["plan"]["total_bytes"], 2)

    def test_import_of_a_saved_export(self) -> None:
        path = os.path.join(self.tmp, "comments.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump([{"id": "c1", "content_id": "AAA111", "text": "lmao cope"}], fh)
        code, payload = self.run_cli("import", path)
        self.assertEqual(code, 0)
        self.assertEqual(payload["import"]["new"], 1)
        code, payload = self.run_cli("comments-for", "AAA111")
        self.assertEqual(payload["stored"], 1)
        self.assertEqual(
            sorted(hit["label"] for hit in payload["results"][0]["reactions"]), ["cope", "laughing"]
        )

    def test_comments_with_source_token_and_no_token_exits_with_a_hint(self) -> None:
        code, payload = self.run_cli("comments", "--ids", "AAA111", "--source", "token")
        self.assertEqual(code, 2)
        self.assertIn("token", json.dumps(payload).lower())

    def test_comments_blocks_on_robots_and_names_the_override(self) -> None:
        # The host says Disallow: / for everything.
        def behaviour(handler):
            if handler.path == "/robots.txt":
                return _reply(handler, 200, "text/plain", "User-agent: *\nDisallow: /\n")
            return _reply(handler, 200, "application/json", "{}")

        self.server.behaviour = behaviour
        mark = len(self.server.requests)
        code, payload = self.run_cli("comments", "--ids", "AAA111", "--api-base", self.server.base)
        self.assertEqual(code, 1, payload)
        self.assertEqual(payload["robots"], "blocked")
        self.assertIn("forbids /v4/content/AAA111/comments", payload["errors"][0])
        self.assertIn("--ignore-robots", payload["hint"])
        self.assertEqual(payload["comments_new"], 0)
        self.assertEqual(self.paths_since(mark), ["/robots.txt"], "only robots.txt may be read")

    def test_comments_reads_the_app_route_when_robots_allows_it(self) -> None:
        body = {
            "data": {
                "comments": {
                    "items": [{"id": "c1", "text": "lmao", "num": {"smiles": 5, "replies": 1}, "user": {"nick": "a"}}],
                    "paging": {"cursors": {"next": ""}, "hasNext": False},
                }
            }
        }
        replies = {
            "data": {
                "replies": {
                    "items": [{"id": "r1", "text": "sauce is bleach", "parent_comm_id": "c1", "is_reply": True, "num": {"smiles": 3}}],
                    "paging": {"cursors": {"next": ""}, "hasNext": False},
                }
            }
        }

        def behaviour(handler):
            if handler.path == "/robots.txt":
                return _reply(handler, 200, "text/plain", "User-agent: *\nAllow: /\n")
            if "/replies" in handler.path:
                return _reply(handler, 200, "application/json", json.dumps(replies))
            return _reply(handler, 200, "application/json", json.dumps(body))

        self.server.behaviour = behaviour
        code, payload = self.run_cli("comments", "--ids", "AAA111", "--api-base", self.server.base)
        self.assertEqual(code, 0, payload)
        self.assertEqual(payload["comments_fetched"], 2)
        self.assertEqual(payload["replies_fetched"], 1)
        self.assertEqual(payload["comments_new"], 2)
        self.assertEqual(payload["robots"], "allowed")
        self.assertEqual(payload["source"], "app")
        _, stored = self.run_cli("comments-for", "AAA111")
        by_id = {c["id"]: c for c in stored["results"]}
        self.assertEqual(by_id["r1"]["parent_id"], "c1")
        self.assertTrue(by_id["r1"]["is_reply"])

    def test_comments_replies_only_stores_marks_and_filters_ids_and_limit(self) -> None:
        # Seed 4 top-level comments across AAA111 and BBB222 via import.
        path = os.path.join(self.tmp, "seed.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump([
                {"id": "p_hi", "content_id": "AAA111", "text": "top", "smiles": 50},
                {"id": "p_empty", "content_id": "AAA111", "text": "mid", "smiles": 20},
                {"id": "p_404", "content_id": "AAA111", "text": "gone", "smiles": 10},
                {"id": "p_other", "content_id": "BBB222", "text": "other", "smiles": 99},
            ], fh)
        self.assertEqual(self.run_cli("import", path)[0], 0)

        def behaviour(handler):
            if handler.path == "/v4/content/AAA111/comments/p_hi/replies?limit=50":
                return _reply(handler, 200, "application/json", json.dumps({
                    "data": {"replies": {
                        "items": [{"id": "r_hi", "text": "reply!", "parent_comm_id": "p_hi", "is_reply": True, "num": {"smiles": 4}}],
                        "paging": {"cursors": {"next": ""}, "hasNext": False},
                    }}
                }))
            if handler.path == "/v4/content/AAA111/comments/p_empty/replies?limit=50":
                return _reply(handler, 200, "application/json", json.dumps({
                    "data": {"replies": {"items": [], "paging": {"cursors": {"next": ""}, "hasNext": False}}}
                }))
            if handler.path == "/v4/content/AAA111/comments/p_404/replies?limit=50":
                return _reply(handler, 404, "text/plain", "missing")
            return _reply(handler, 200, "application/json", json.dumps({
                "data": {"replies": {"items": [], "paging": {"cursors": {"next": ""}, "hasNext": False}}}
            }))

        self.server.behaviour = behaviour
        # First run: --ids AAA111 --limit 2 should pick only p_hi and p_empty (ordered smiles DESC) and skip BBB222.
        mark = len(self.server.requests)
        code, payload = self.run_cli(
            "comments", "--replies-only", "--ids", "AAA111", "--limit", "2",
            "--api-base", self.server.base, "--ignore-robots",
        )
        self.assertEqual(code, 0, payload)
        self.assertEqual(payload["mode"], "replies")
        self.assertEqual((payload["parents"], payload["tried"], payload["failed"]), (2, 2, 0))
        self.assertEqual((payload["replies_fetched"], payload["comments_new"], payload["settled"]), (1, 1, 1))
        self.assertEqual(self.paths_since(mark), [
            "/v4/content/AAA111/comments/p_hi/replies?limit=50",
            "/v4/content/AAA111/comments/p_empty/replies?limit=50",
        ])

        # Second run: --ids AAA111 --limit 0 tries only the remaining unchecked parent p_404 (not p_hi/p_empty/r_hi).
        mark2 = len(self.server.requests)
        code2, payload2 = self.run_cli(
            "comments", "--replies-only", "--ids", "AAA111", "--limit", "0",
            "--api-base", self.server.base, "--ignore-robots", "--rate", "100",
        )
        self.assertEqual(code2, 1, payload2)
        self.assertEqual((payload2["parents"], payload2["tried"], payload2["failed"], payload2["settled"]), (1, 1, 1, 1))
        self.assertEqual(set(self.paths_since(mark2)), {"/v4/content/AAA111/comments/p_404/replies?limit=50"})

        # Third run: all AAA111 parents are now checked (fetched/empty/missing); 0 pending.
        from ifunny.store import Store
        store = Store(self.db)
        try:
            checks = {r["comment_id"]: r["status"] for r in store.iter_reply_checks()}
            self.assertEqual(checks, {"p_hi": "fetched", "p_empty": "empty", "p_404": "missing"})
            self.assertEqual([r["id"] for r in store.pending_reply_parents()], ["p_other"])
        finally:
            store.close()

    def test_comments_replies_only_rejects_token_source_without_requests(self) -> None:
        mark = len(self.server.requests)
        code, payload = self.run_cli(
            "comments", "--replies-only", "--source", "token", "--api-token", "secret",
            "--api-base", self.server.base, "--ignore-robots",
        )
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["source"], "token")
        self.assertIn("--source app", payload["errors"][0])
        self.assertEqual(self.paths_since(mark), [], "no HTTP request may be sent")

    def test_comments_replies_only_page_cap_and_continuation_404_remain_pending(self) -> None:
        path = os.path.join(self.tmp, "seed_cap.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump([
                {"id": "p_cap", "content_id": "AAA111", "text": "two pages", "smiles": 50},
                {"id": "p_c404", "content_id": "AAA111", "text": "page2 404", "smiles": 40},
            ], fh)
        self.assertEqual(self.run_cli("import", path)[0], 0)

        def behaviour(handler):
            if handler.path == "/v4/content/AAA111/comments/p_cap/replies?limit=50":
                return _reply(handler, 200, "application/json", json.dumps({
                    "data": {"replies": {
                        "items": [{"id": "r_cap_1", "text": "page 1", "parent_comm_id": "p_cap", "is_reply": True}],
                        "paging": {"cursors": {"next": "cur2"}, "hasNext": True},
                    }}
                }))
            if handler.path == "/v4/content/AAA111/comments/p_cap/replies?limit=50&next=cur2":
                return _reply(handler, 200, "application/json", json.dumps({
                    "data": {"replies": {
                        "items": [{"id": "r_cap_2", "text": "page 2", "parent_comm_id": "p_cap", "is_reply": True}],
                        "paging": {"cursors": {"next": ""}, "hasNext": False},
                    }}
                }))
            if handler.path == "/v4/content/AAA111/comments/p_c404/replies?limit=50":
                return _reply(handler, 200, "application/json", json.dumps({
                    "data": {"replies": {
                        "items": [{"id": "r_c404_1", "text": "p1 kept", "parent_comm_id": "p_c404", "is_reply": True}],
                        "paging": {"cursors": {"next": "badcur"}, "hasNext": True},
                    }}
                }))
            if handler.path == "/v4/content/AAA111/comments/p_c404/replies?limit=50&next=badcur":
                return _reply(handler, 404, "text/plain", "cursor gone")
            return _reply(handler, 404, "text/plain", f"unexpected {handler.path}")

        self.server.behaviour = behaviour
        # First run with --reply-pages 1: p_cap stores r_cap_1 but stays unchecked (not complete).
        code1, p1 = self.run_cli(
            "comments", "--replies-only", "--ids", "AAA111", "--limit", "1", "--reply-pages", "1",
            "--api-base", self.server.base, "--ignore-robots", "--rate", "1000",
        )
        self.assertEqual(code1, 0, p1)
        self.assertEqual((p1["replies_fetched"], p1["comments_new"]), (1, 1))

        from ifunny.store import Store
        store = Store(self.db)
        try:
            self.assertEqual(store.reply_checked_ids(), set(), "page-capped parent must stay unchecked")
        finally:
            store.close()

        # Second uncapped run: p_cap finishes both pages and becomes 'fetched';
        # p_c404 stores page 1 (r_c404_1), reports an error, and is NOT marked 'missing'.
        code2, p2 = self.run_cli(
            "comments", "--replies-only", "--ids", "AAA111", "--limit", "0", "--reply-pages", "0",
            "--api-base", self.server.base, "--ignore-robots", "--rate", "1000", "--retries", "1",
        )
        self.assertEqual(code2, 1, p2)
        self.assertEqual(p2["failed"], 1)
        self.assertEqual(p2["settled"], 0, "continuation 404 must not settle parent as missing")
        store = Store(self.db)
        try:
            checks = {r["comment_id"]: r["status"] for r in store.iter_reply_checks()}
            self.assertEqual(checks, {"p_cap": "fetched"})
            self.assertEqual([r["id"] for r in store.pending_reply_parents()], ["p_c404"])
            ids_in_db = {r["id"] for r in store._conn().execute("SELECT id FROM comments").fetchall()}
            self.assertTrue({"r_cap_1", "r_cap_2", "r_c404_1"} <= ids_in_db)
        finally:
            store.close()


    def test_skip_done_leaves_a_memo_that_already_has_comments(self) -> None:
        body = {"data": {"comments": {"items": [{"id": "c1", "text": "lmao", "num": {"smiles": 5}}],
                                      "paging": {"cursors": {"next": ""}, "hasNext": False}}}}
        self.server.behaviour = lambda handler: _reply(handler, 200, "application/json", json.dumps(body))
        first, _ = self.run_cli("comments", "--ids", "AAA111", "--api-base", self.server.base, "--ignore-robots")
        self.assertEqual(first, 0)

        self.server.behaviour = lambda handler: _reply(handler, 200, "application/json", json.dumps(body))
        mark = len(self.server.requests)
        code, payload = self.run_cli(
            "comments", "--api-base", self.server.base, "--ignore-robots", "--skip-done", "--limit", "200"
        )
        paths = self.paths_since(mark)
        self.assertEqual(code, 0, payload)
        self.assertEqual(payload["memes"], len(paths), "one request per memo still to do")
        self.assertNotIn("/v4/content/AAA111/comments?limit=50", paths, "a finished memo is left out")

    def test_an_id_file_is_read_one_id_per_line(self) -> None:
        body = {"data": {"comments": {"items": [{"id": "c1", "text": "lmao", "num": {"smiles": 5}}],
                                      "paging": {"cursors": {"next": ""}, "hasNext": False}}}}
        self.server.behaviour = lambda handler: _reply(handler, 200, "application/json", json.dumps(body))
        path = os.path.join(self.tmp, "ids.txt")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("AAA111\n\nBBB222\n")
        mark = len(self.server.requests)
        code, payload = self.run_cli(
            "comments", "--ids-file", path, "--api-base", self.server.base, "--ignore-robots"
        )
        self.assertEqual(code, 0, payload)
        self.assertEqual(
            self.paths_since(mark),
            ["/v4/content/AAA111/comments?limit=50", "/v4/content/BBB222/comments?limit=50"],
            "one request per id, in file order, with the blank line dropped",
        )

    def test_the_override_is_recorded_in_the_result(self) -> None:
        body = {"data": {"comments": {"items": [{"id": "c2", "text": "ok", "num": {"smiles": 1}}],
                                      "paging": {"cursors": {"next": ""}, "hasNext": False}}}}

        def behaviour(handler):
            if handler.path == "/robots.txt":
                return _reply(handler, 200, "text/plain", "User-agent: *\nDisallow: /\n")
            return _reply(handler, 200, "application/json", json.dumps(body))

        self.server.behaviour = behaviour
        mark = len(self.server.requests)
        code, payload = self.run_cli(
            "comments", "--ids", "AAA111", "--api-base", self.server.base, "--ignore-robots"
        )
        self.assertEqual(code, 0, payload)
        self.assertEqual(payload["robots"], "not read")
        self.assertEqual(payload["comments_new"], 1)
        self.assertEqual(
            self.paths_since(mark), ["/v4/content/AAA111/comments?limit=50"], "robots.txt must not be read"
        )

    def test_a_run_of_empty_bodies_stops_the_run_and_reports_progress(self) -> None:
        # When it stops serving, the live app API answers 200 with no body.
        # Four runs once marked about 20,000 memes as failed in a few minutes.
        self.server.behaviour = lambda handler: _reply(handler, 200, "application/octet-stream", "")
        ids = ",".join(f"ID{n:03d}" for n in range(12))
        mark = len(self.server.requests)
        code, payload = self.run_cli(
            "comments", "--ids", ids, "--api-base", self.server.base, "--ignore-robots", "--rate", "50"
        )
        self.assertEqual(code, 3, payload)
        self.assertIn("empty body", payload["stopped"])
        self.assertEqual(len(self.paths_since(mark)), EMPTY_BODIES_BEFORE_STOP)
        self.assertEqual(
            (payload["tried"], payload["failed"]),
            (EMPTY_BODIES_BEFORE_STOP, EMPTY_BODIES_BEFORE_STOP),
            "the request that stopped the run is a failure and must be counted",
        )

    def test_the_result_counts_every_failure_not_only_the_listed_ones(self) -> None:
        self.server.behaviour = lambda handler: _reply(handler, 200, "text/html", "<html>busy</html>")
        ids = ",".join(f"ID{n:03d}" for n in range(25))
        code, payload = self.run_cli(
            "comments", "--ids", ids, "--api-base", self.server.base, "--ignore-robots", "--rate", "50"
        )
        self.assertEqual(code, 1, payload)
        self.assertEqual((payload["tried"], payload["failed"]), (25, 25))
        self.assertEqual(len(payload["errors"]), 20, "the list stays short; the count does not")

    def test_skip_done_also_filters_an_id_list(self) -> None:
        body = {"data": {"comments": {"items": [{"id": "c1", "text": "lmao", "num": {"smiles": 5}}],
                                      "paging": {"cursors": {"next": ""}, "hasNext": False}}}}
        self.server.behaviour = lambda handler: _reply(handler, 200, "application/json", json.dumps(body))
        first, _ = self.run_cli("comments", "--ids", "AAA111", "--api-base", self.server.base, "--ignore-robots")
        self.assertEqual(first, 0)
        mark = len(self.server.requests)
        code, payload = self.run_cli(
            "comments", "--ids", "AAA111,BBB222", "--api-base", self.server.base, "--ignore-robots", "--skip-done"
        )
        self.assertEqual(code, 0, payload)
        self.assertEqual(self.paths_since(mark), ["/v4/content/BBB222/comments?limit=50"])

    def test_an_empty_comment_page_is_settled_and_not_retried(self) -> None:
        body = {"data": {"comments": {"items": [], "paging": {"cursors": {"next": ""}, "hasNext": False}}}}
        self.server.behaviour = lambda handler: _reply(handler, 200, "application/json", json.dumps(body))
        code, payload = self.run_cli("comments", "--ids", "AAA111", "--api-base", self.server.base, "--ignore-robots")
        self.assertEqual(code, 0, payload)
        self.assertEqual((payload["tried"], payload["failed"]), (1, 0))
        self.assertEqual(payload["settled"], 1, "an empty page is a settled id")
        mark = len(self.server.requests)
        code, payload = self.run_cli(
            "comments", "--ids", "AAA111,BBB222", "--api-base", self.server.base, "--ignore-robots", "--skip-done"
        )
        self.assertEqual(code, 0, payload)
        self.assertEqual(self.paths_since(mark), ["/v4/content/BBB222/comments?limit=50"])

    def test_a_missing_meme_is_settled_and_not_retried(self) -> None:
        self.server.behaviour = lambda handler: _reply(handler, 404, "text/plain", "gone")
        code, payload = self.run_cli("comments", "--ids", "AAA111", "--api-base", self.server.base, "--ignore-robots")
        self.assertEqual(code, 1, payload)
        self.assertEqual((payload["tried"], payload["failed"]), (1, 1))
        self.assertEqual(payload["settled"], 1, "a gone content is a settled id")
        self.assertIn("NotFound", payload["errors"][0])
        mark = len(self.server.requests)
        code, payload = self.run_cli(
            "comments", "--ids", "AAA111,BBB222", "--api-base", self.server.base, "--ignore-robots", "--skip-done"
        )
        seen = self.paths_since(mark)
        self.assertEqual(set(seen), {"/v4/content/BBB222/comments?limit=50"}, seen)
        self.assertEqual(payload["tried"], 1, "the settled id is not tried again")

    def test_import_pages_from_saved_html(self) -> None:
        path = os.path.join(self.tmp, "page.html")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(state_page(FEED_ITEMS[:1]))
        code, payload = self.run_cli("import-pages", path, "--label", "saved")
        self.assertEqual(code, 0)
        self.assertEqual(payload["report"]["pages"], 1)

    def test_vacuum_reports_sizes(self) -> None:
        code, payload = self.run_cli("vacuum")
        self.assertEqual(code, 0)
        self.assertGreater(payload["after_bytes"], 0)


if __name__ == "__main__":
    unittest.main()

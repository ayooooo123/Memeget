"""Transport tests against a local server. No network, no live site.

The central test is the denial contract: a server that answers 200 only to a
browser-like fingerprint, and 401 to anything else. The default client sends one
truthful identity, so it must receive the 401, stop, and leave the store empty.
"""

from __future__ import annotations

import http.server
import os
import tempfile
import threading
import unittest

from ifunny import client as transport
from ifunny.store import Store
from ifunny import crawl as crawl_mod


class _Handler(http.server.BaseHTTPRequestHandler):
    """A scripted server. Each test installs the behaviour it needs."""

    server_version = "test/1.0"

    def log_message(self, *_args) -> None:  # keep the test output clean
        return

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        behaviour = self.server.behaviour  # type: ignore[attr-defined]
        self.server.requests.append(  # type: ignore[attr-defined]
            {"path": self.path, "headers": dict(self.headers)}
        )
        behaviour(self)


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.behaviour = lambda handler: _reply(handler, 200, "text/html", "")
        self.requests: list[dict] = []

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


def _reply(handler, status: int, content_type: str, body: str, extra: dict | None = None) -> None:
    payload = body.encode("utf-8")
    handler.send_response(status)
    handler.send_header("content-type", content_type)
    handler.send_header("content-length", str(len(payload)))
    for key, value in (extra or {}).items():
        handler.send_header(key, value)
    handler.end_headers()
    if payload:
        handler.wfile.write(payload)


def _browser_only(handler) -> None:
    agent = handler.headers.get("user-agent", "")
    if "Mozilla/5.0" not in agent:
        _reply(handler, 401, "text/plain", "denied")
        return
    _reply(handler, 200, "text/html", "<html>ok</html>")


class _ServerTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.server = _Server()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.tmp = tempfile.mkdtemp(prefix="ifunny-test-")

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def make(self, **kwargs) -> transport.HttpClient:
        kwargs.setdefault("base", self.server.base)
        kwargs.setdefault("requests_per_second", 1000.0)
        kwargs.setdefault("timeout", 5.0)
        kwargs.setdefault("respect_robots", False)
        return transport.HttpClient(**kwargs)


class DenialTest(_ServerTestCase):
    def test_a_truthful_identity_receives_401_and_the_run_stops(self) -> None:
        self.server.behaviour = _browser_only
        client = self.make()
        with self.assertRaises(transport.Unauthorized):
            client.get("/tags/gaming")
        self.assertTrue(client.stopped)
        self.assertEqual(len(self.server.requests), 1, "a denial must spend exactly one request")
        self.assertEqual(client.stats.requests, 1)
        self.assertIn("401", client.stopped_reason)
        with self.assertRaises(transport.RunStopped):
            client.get("/tags/gaming")
        self.assertEqual(len(self.server.requests), 1, "no request after the stop")

    def test_the_same_denial_leaves_the_store_empty(self) -> None:
        self.server.behaviour = _browser_only
        store = Store(os.path.join(self.tmp, "corpus.sqlite3"))
        client = self.make()
        routes = [crawl_mod.Route("/tags/gaming", "feed", "tag:gaming")]
        report = crawl_mod.crawl(store, client, routes)
        self.assertEqual(store.count("memes"), 0)
        self.assertIn("401", report.stop_reason)
        self.assertEqual(len(self.server.requests), 1)

    def test_a_caller_supplied_identity_is_sent_verbatim(self) -> None:
        self.server.behaviour = _browser_only
        client = self.make(user_agent="Mozilla/5.0 (Macintosh) Test")
        client.get("/tags/gaming")
        self.assertEqual(self.server.requests[0]["headers"]["user-agent"], "Mozilla/5.0 (Macintosh) Test")

    def test_403_also_stops(self) -> None:
        self.server.behaviour = lambda handler: _reply(handler, 403, "text/plain", "forbidden")
        client = self.make()
        with self.assertRaises(transport.Unauthorized):
            client.get("/page2")
        self.assertEqual(len(self.server.requests), 1)


class RobotsTest(_ServerTestCase):
    def test_disallowed_path_is_never_requested(self) -> None:
        def behaviour(handler):
            if handler.path == "/robots.txt":
                _reply(handler, 200, "text/plain", "User-agent: *\nDisallow: /search/\nDisallow: /fun/\n")
            else:
                _reply(handler, 200, "text/html", "<html/>")

        self.server.behaviour = behaviour
        client = self.make(respect_robots=True)
        with self.assertRaises(transport.RobotsDisallowed):
            client.get("/search/?q=cat")
        self.assertEqual([r["path"] for r in self.server.requests], ["/robots.txt"])

    def test_allowed_path_proceeds_and_robots_is_read_once(self) -> None:
        def behaviour(handler):
            if handler.path == "/robots.txt":
                _reply(handler, 200, "text/plain", "User-agent: *\nDisallow: /search/\n")
            else:
                _reply(handler, 200, "text/html", "<html/>")

        self.server.behaviour = behaviour
        client = self.make(respect_robots=True)
        client.get("/page2")
        client.get("/page3")
        paths = [r["path"] for r in self.server.requests]
        self.assertEqual(paths, ["/robots.txt", "/page2", "/page3"])

    def test_rule_matching_is_longest_wins_and_supports_wildcards(self) -> None:
        rules = transport.parse_robots(
            "User-agent: *\nDisallow: /a/\nAllow: /a/ok\nDisallow: /*?commentId=\nDisallow: /exact$\n"
        )
        self.assertFalse(transport.robots_allows(rules, "/a/x"))
        self.assertTrue(transport.robots_allows(rules, "/a/ok/1"))
        self.assertFalse(transport.robots_allows(rules, "/picture/x?commentId=5"))
        self.assertFalse(transport.robots_allows(rules, "/exact"))
        self.assertTrue(transport.robots_allows(rules, "/exactly"))

    def test_a_named_agent_group_does_not_apply(self) -> None:
        rules = transport.parse_robots("User-agent: Twitterbot\nAllow: /\nUser-agent: *\nDisallow: /x\n")
        self.assertFalse(transport.robots_allows(rules, "/x"))

    def test_empty_rules_allow_everything(self) -> None:
        self.assertTrue(transport.robots_allows([], "/anything"))


class RetryTest(_ServerTestCase):
    def test_429_is_retried_and_the_rate_drops(self) -> None:
        counts = {"n": 0}

        def behaviour(handler):
            counts["n"] += 1
            if counts["n"] == 1:
                _reply(handler, 429, "text/plain", "slow down", {"retry-after": "0"})
            else:
                _reply(handler, 200, "text/html", "<html/>")

        self.server.behaviour = behaviour
        client = self.make(requests_per_second=1000.0)
        response = client.get("/page2")
        self.assertEqual(response.status, 200)
        self.assertEqual(counts["n"], 2)
        self.assertLess(client.bucket.snapshot()["rate"], 1000.0)

    def test_backoff_has_a_floor(self) -> None:
        self.server.behaviour = lambda handler: _reply(handler, 503, "text/plain", "nope", {"retry-after": "0"})
        client = self.make(requests_per_second=10.0, rate_min=2.0, retries=1)
        with self.assertRaises(transport.TransportError):
            client.get("/page2")
        self.assertGreaterEqual(client.bucket.snapshot()["rate"], 2.0)

    def test_404_can_be_tolerated(self) -> None:
        self.server.behaviour = lambda handler: _reply(handler, 404, "text/html", "missing")
        client = self.make()
        self.assertEqual(client.get("/page500", allow_404=True).status, 404)
        with self.assertRaises(transport.NotFound):
            client.get("/page500")


    def test_a_first_404_is_asked_again_before_it_is_believed(self) -> None:
        # The live site dropped /girls/page35 once, then served it with items.
        counts = {"n": 0}

        def behaviour(handler):
            counts["n"] += 1
            if counts["n"] == 1:
                _reply(handler, 404, "text/html", "sorry")
            else:
                _reply(handler, 200, "text/html", "<html/>")

        self.server.behaviour = behaviour
        client = self.make(requests_per_second=1000.0)
        self.assertEqual(client.get("/girls/page35").status, 200)
        self.assertEqual(counts["n"], 2)

    def test_a_404_that_persists_still_raises(self) -> None:
        counts = {"n": 0}

        def behaviour(handler):
            counts["n"] += 1
            _reply(handler, 404, "text/html", "gone")

        self.server.behaviour = behaviour
        client = self.make(requests_per_second=1000.0)
        with self.assertRaises(transport.NotFound):
            client.get("/girls/page35")
        self.assertEqual(counts["n"], 3, "three attempts, then believe it")


class CacheTest(_ServerTestCase):
    def test_conditional_request_returns_the_cached_body_on_304(self) -> None:
        page = '<script>window.__INITIAL_STATE__={"feed":{"items":[{"id":"A1"}]}}</script>'
        etag = '"v1"'

        def behaviour(handler):
            if handler.headers.get("if-none-match") == etag:
                handler.send_response(304)
                handler.end_headers()
                return
            _reply(handler, 200, "text/html", page, {"etag": etag})

        self.server.behaviour = behaviour
        cache = os.path.join(self.tmp, "cache")
        client = self.make(cache_dir=cache)
        first = client.get("/page2")
        self.assertFalse(first.cache_hit)
        second = client.get("/page2")
        self.assertTrue(second.cache_hit)
        self.assertEqual(second.status, 200)
        self.assertEqual(second.text, page)
        self.assertEqual(client.stats.requests, 2)
        self.assertEqual(client.stats.not_modified, 1)


class RedirectTest(_ServerTestCase):
    def test_a_redirect_is_followed_once(self) -> None:
        def behaviour(handler):
            if handler.path == "/tags":
                _reply(handler, 301, "text/html", "", {"location": "/memepedia"})
            else:
                _reply(handler, 200, "text/html", "memepedia")

        self.server.behaviour = behaviour
        client = self.make()
        response = client.get("/tags")
        self.assertEqual(response.status, 200)
        self.assertEqual(response.text, "memepedia")


class IdentityTest(_ServerTestCase):
    def test_every_request_carries_the_one_configured_identity(self) -> None:
        self.server.behaviour = lambda handler: _reply(handler, 200, "text/html", "ok")
        client = self.make()
        for n in range(2, 8):
            client.get(f"/page{n}")
        agents = {r["headers"]["user-agent"] for r in self.server.requests}
        self.assertEqual(agents, {transport.DEFAULT_USER_AGENT})

    def test_a_pool_rotates_only_when_asked(self) -> None:
        self.server.behaviour = lambda handler: _reply(handler, 200, "text/html", "ok")
        pooled = transport.HttpClient(
            self.server.base,
            user_agent="first/1.0",
            requests_per_second=1000,
            cache_dir=None,
            user_agents=["first/1.0", "second/1.0"],
            rotate_seconds=(0.0, 0.0),
            seed=3,
        )
        try:
            for n in range(2, 10):
                pooled.get(f"/page{n}")
        finally:
            pooled.close()
        seen = {r["headers"]["user-agent"] for r in self.server.requests}
        self.assertTrue(seen <= {"first/1.0", "second/1.0"})
        self.assertGreater(len(seen), 1, "a pool with a zero window must change identity")

    def test_a_caller_can_name_itself(self) -> None:
        self.server.behaviour = lambda handler: _reply(handler, 200, "text/html", "ok")
        client = transport.HttpClient(self.server.base, user_agent="browser-like/1.0", requests_per_second=1000, cache_dir=None)
        try:
            client.get("/page2")
        finally:
            client.close()
        self.assertEqual(self.server.requests[0]["headers"]["user-agent"], "browser-like/1.0")


class StatsTest(_ServerTestCase):
    def test_counters_are_reported(self) -> None:
        self.server.behaviour = lambda handler: _reply(handler, 200, "text/html", "x" * 100)
        client = self.make()
        client.get("/page2")
        stats = client.stats_dict()
        self.assertEqual(stats["requests"], 1)
        self.assertEqual(stats["bytes"], 100)
        self.assertEqual(stats["statuses"], {"200": 1})
        self.assertIn("requests_per_second", stats)


if __name__ == "__main__":
    unittest.main()

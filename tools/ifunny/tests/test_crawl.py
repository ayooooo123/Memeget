"""Route planner tests: the paging ladder must hang off the route it belongs to.

The server honours a numeric page only under the route's own path. A planner
that appends `/pageN` to the origin repeats one route and starves the rest, and
that mistake is invisible in a route count, so it is pinned here.
"""

from __future__ import annotations

import time
import unittest

from ifunny import crawl


class PagePathTest(unittest.TestCase):
    def test_one_page_route_has_only_its_own_path(self) -> None:
        route = crawl.Route("/gaming", "feed")
        self.assertEqual(route.page_paths(), ["/gaming"])

    def test_the_ladder_hangs_off_the_route_path(self) -> None:
        route = crawl.Route("/memes", "feed", max_pages=3)
        self.assertEqual(route.page_paths(), ["/memes", "/memes/page2", "/memes/page3"])

    def test_a_trailing_slash_does_not_double(self) -> None:
        route = crawl.Route("/gaming/", "feed", max_pages=2)
        self.assertEqual(route.page_paths(), ["/gaming/", "/gaming/page2"])

    def test_a_nested_route_keeps_its_prefix(self) -> None:
        route = crawl.Route("/tags/cats", "feed", max_pages=2)
        self.assertEqual(route.page_paths(), ["/tags/cats", "/tags/cats/page2"])

    def test_the_root_ladder_stays_at_the_root(self) -> None:
        route = crawl.Route("/page1", "feed", max_pages=1)
        self.assertEqual(route.page_paths(), ["/page1"])


class PlanRoutesTest(unittest.TestCase):
    def test_every_category_is_planned_once(self) -> None:
        routes = crawl.plan_routes(categories=["gaming", "politics"], channels=[], top_memes=False, tag_index=False)
        self.assertEqual([r.path for r in routes], ["/gaming", "/politics"])

    def test_a_page_ladder_expands_the_route_count(self) -> None:
        routes = crawl.plan_routes(
            categories=["gaming"], channels=[], top_memes=False, tag_index=False, page_ladder=3
        )
        paths = [p for r in routes for p in r.page_paths()]
        self.assertIn("/gaming/page3", paths)
        self.assertNotIn("/page3", paths)



class ParallelCrawlTest(unittest.TestCase):
    """Fetching must use several threads, and a resume must skip stored pages."""

    def setUp(self) -> None:
        import json
        import os
        import tempfile
        import threading

        from ifunny.store import Store

        self.tmp = tempfile.mkdtemp(prefix="ifunny-crawl-")
        self.store = Store(os.path.join(self.tmp, "c.db"))
        self.threading = threading
        state = {
            "feed": {
                "items": [{"id": "abc123", "url": "https://img.getfn.io/a_1.jpg", "type": "picture"}],
                "pagination": {"next": ""},
            }
        }
        self.html = (
            "<html><body><script>window.__INITIAL_STATE__ = "
            + json.dumps(state)
            + ";</script></body></html>"
        )
        self.requests: list[str] = []
        outer = self

        class FakeClient:
            base = "https://ifunny.co"
            workers = 4
            stopped = False
            stopped_reason = ""

            class _Resp:
                def __init__(self, text: str) -> None:
                    self.text = text

            def get(self, path: str, *, referer=None, allow_404=False):
                # A real fetch takes time. Without a pause the first worker can
                # drain the whole plan and the thread assertion becomes a coin
                # flip, which is how it failed once in three full-suite runs.
                time.sleep(0.05)
                outer.requests.append(path)
                return FakeClient._Resp(outer.html)

        self.fake = FakeClient()

    def test_pages_are_fetched_on_several_threads(self) -> None:
        threads_seen: set[int] = set()
        lock = self.threading.Lock()
        original = self.fake.get

        def counting(path, *, referer=None, allow_404=False):
            with lock:
                threads_seen.add(self.threading.get_ident())
            return original(path, referer=referer, allow_404=allow_404)

        self.fake.get = counting
        routes = [crawl.Route("/memes", "feed", "memes", max_pages=8)]
        report = crawl.crawl(self.store, self.fake, routes)
        self.assertEqual(report.pages, 8)
        self.assertGreater(len(threads_seen), 1, "the crawl must use more than one thread")

    def test_a_resume_skips_pages_already_read(self) -> None:
        routes = [crawl.Route("/memes", "feed", "memes", max_pages=6)]
        crawl.crawl(self.store, self.fake, routes)
        self.assertEqual(len(self.requests), 6)
        self.requests.clear()
        crawl.crawl(self.store, self.fake, routes, resume=True)
        self.assertEqual(len(self.requests), 0, "a resume must not refetch a stored page")

    def test_a_new_page_is_still_fetched_on_a_resume(self) -> None:
        crawl.crawl(self.store, self.fake, [crawl.Route("/memes", "feed", "memes", max_pages=2)])
        self.requests.clear()
        crawl.crawl(self.store, self.fake, [crawl.Route("/memes", "feed", "memes", max_pages=4)], resume=True)
        self.assertEqual(len(self.requests), 2, "only the two new pages")

    def test_a_failed_page_counts_once_and_fails_its_route(self) -> None:
        from ifunny.client import TransportError

        original = self.fake.get

        def flaky(path, *, referer=None, allow_404=False):
            if path == "/memes/page2":
                raise TransportError("boom")
            return original(path, referer=referer, allow_404=allow_404)

        self.fake.get = flaky
        routes = [crawl.Route("/memes", "feed", "memes", max_pages=4)]
        report = crawl.crawl(self.store, self.fake, routes)
        # The first parallel version counted each failed page as a failed
        # route, so the full crawl, with 169 failed pages, reported 169 failed
        # routes out of 15.
        self.assertEqual(report.pages_failed, 1)
        self.assertEqual(report.routes_failed, 1)
        self.assertEqual(report.routes_done, 0)

    def test_a_clean_run_reports_every_route_done(self) -> None:
        routes = [crawl.Route("/memes", "feed", "memes", max_pages=3)]
        report = crawl.crawl(self.store, self.fake, routes)
        self.assertEqual(report.routes_done, 1)
        self.assertEqual(report.routes_failed, 0)
        self.assertEqual(report.pages_failed, 0)


if __name__ == "__main__":
    unittest.main()

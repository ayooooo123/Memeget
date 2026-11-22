"""Route planner tests: the paging ladder must hang off the route it belongs to.

The server honours a numeric page only under the route's own path. A planner
that appends `/pageN` to the origin repeats one route and starves the rest, and
that mistake is invisible in a route count, so it is pinned here.
"""

from __future__ import annotations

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


if __name__ == "__main__":
    unittest.main()

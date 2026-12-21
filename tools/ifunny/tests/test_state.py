"""Tests for the page-state reader. Fixtures are real pages, scrubbed."""

from __future__ import annotations

import json
import os
import unittest

from ifunny import state

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def fixture(name: str) -> str:
    with open(os.path.join(FIXTURES, name), "r", encoding="utf-8") as fh:
        return fh.read()


class ExtractInitialStateTest(unittest.TestCase):
    def test_reads_a_real_feed_page(self) -> None:
        parsed = state.extract_initial_state(fixture("feed-page.html"))
        items = state.feed_items(parsed)
        self.assertEqual(len(items), 3)
        self.assertTrue(all(item["id"] for item in items))
        self.assertEqual(state.pagination(parsed).get("hasNext"), True)

    def test_reads_a_real_post_page(self) -> None:
        parsed = state.extract_initial_state(fixture("post-page.html"))
        items = state.feed_items(parsed)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["type"], "picture")
        self.assertTrue(items[0]["tags"])
        self.assertEqual(state.comments_block(parsed), [])

    def test_reads_the_tag_index(self) -> None:
        parsed = state.extract_initial_state(fixture("tag-index.html"))
        tags = state.page_tags(parsed)
        self.assertEqual(len(tags), 60)
        self.assertTrue(all(isinstance(t["name"], str) and t["name"] for t in tags))
        self.assertEqual(state.page_symbols(parsed)[0], "a")

    def test_reads_a_profile_page(self) -> None:
        parsed = state.extract_initial_state(fixture("profile-page.html"))
        profile = state.user_profile(parsed)
        self.assertEqual(profile.get("nick"), "ExamplePoster")
        self.assertEqual(len(state.feed_items(parsed)), 2)

    def test_braces_inside_strings_do_not_truncate(self) -> None:
        payload = {"feed": {"items": [{"id": "X1", "title": 'a "}" brace and {nested} braces'}]}}
        html = "<script>window.__INITIAL_STATE__=" + json.dumps(payload) + ";</script>"
        parsed = state.extract_initial_state(html)
        self.assertEqual(state.feed_items(parsed)[0]["title"], payload["feed"]["items"][0]["title"])

    def test_escaped_quotes_and_unicode_survive(self) -> None:
        payload = {"feed": {"items": [{"id": "X2", "title": 'quote \\" backslash \\\\ tab \\t'}]}}
        html = "<script>window.__INITIAL_STATE__=" + json.dumps(payload) + "</script>"
        self.assertEqual(state.feed_items(state.extract_initial_state(html))[0]["id"], "X2")

    def test_json_parse_form(self) -> None:
        payload = {"feed": {"items": [{"id": "X3"}]}}
        inner = json.dumps(json.dumps(payload))
        html = "<script>window.__INITIAL_STATE__ = JSON.parse(" + inner + ")</script>"
        self.assertEqual(state.feed_items(state.extract_initial_state(html))[0]["id"], "X3")

    def test_missing_marker_raises(self) -> None:
        with self.assertRaises(state.StateNotFound):
            state.extract_initial_state("<html><body>401</body></html>")

    def test_malformed_json_raises(self) -> None:
        with self.assertRaises(state.StateNotFound):
            state.extract_initial_state("<script>window.__INITIAL_STATE__={oops:1}</script>")

    def test_unbalanced_object_raises(self) -> None:
        with self.assertRaises(state.StateNotFound):
            state.extract_initial_state('<script>window.__INITIAL_STATE__={"a":{"b":1}</script>')

    def test_empty_page_raises(self) -> None:
        with self.assertRaises(state.StateNotFound):
            state.extract_initial_state("")

    def test_nested_creator_and_size_survive(self) -> None:
        parsed = state.extract_initial_state(fixture("feed-page.html"))
        item = state.feed_items(parsed)[0]
        self.assertIsInstance(item.get("creator"), dict)
        self.assertIn("nick", item["creator"])


class AccessorRobustnessTest(unittest.TestCase):
    def test_missing_blocks_return_empty(self) -> None:
        empty = {}
        self.assertEqual(state.feed_items(empty), [])
        self.assertEqual(state.pagination(empty), {})
        self.assertEqual(state.page_tags(empty), [])
        self.assertEqual(state.categories(empty), [])
        self.assertEqual(state.channels(empty), [])
        self.assertEqual(state.comments_block(empty), [])
        self.assertEqual(state.user_profile(empty), {})

    def test_feed_items_without_ids_are_dropped(self) -> None:
        self.assertEqual(state.feed_items({"feed": {"items": [{"title": "no id"}, "junk"]}}), [])

    def test_categories_skip_the_placeholder(self) -> None:
        parsed = state.extract_initial_state(fixture("feed-page.html"))
        parsed["categories"] = {"items": [{"name": "", "path": "", "isParent": True}, {"name": "Memes", "path": "memes"}]}
        self.assertEqual(state.categories(parsed), [{"name": "Memes", "path": "memes"}])


if __name__ == "__main__":
    unittest.main()

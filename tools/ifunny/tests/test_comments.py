"""Reaction scoring and the authorized comment paths."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest import mock

from ifunny import comments as comments_mod, reactions
from ifunny.store import Store


class ScoringTest(unittest.TestCase):
    def test_one_cue_per_label_and_the_cue_is_reported(self) -> None:
        hits = reactions.score_text("lmao this is so cringe")
        labels = {h["label"]: h["cue"] for h in hits}
        self.assertEqual(labels["laughing"], "lmao")
        self.assertEqual(labels["cringe"], "cringe")

    def test_an_unmatched_comment_gets_no_label(self) -> None:
        self.assertEqual(reactions.score_text("the dog is outside"), [])

    def test_case_and_punctuation_do_not_matter(self) -> None:
        self.assertEqual(reactions.score_text("COPIUM!!")[0]["label"], "cope")

    def test_a_bare_letter_is_a_reaction_only_on_its_own(self) -> None:
        self.assertEqual(reactions.score_text("W")[0]["label"], "W")
        self.assertEqual(reactions.score_text("w")[0]["label"], "W")
        self.assertEqual([h for h in reactions.score_text("what a wonderful world") if h["label"] == "W"], [])

    def test_word_boundaries_hold(self) -> None:
        # "lol" inside "lollipop" must not fire.
        self.assertEqual(reactions.score_text("lollipop"), [])

    def test_empty_input(self) -> None:
        self.assertEqual(reactions.score_text(""), [])
        self.assertEqual(reactions.score_text(None), [])

    def test_aggregate_separates_no_comments_from_no_reaction(self) -> None:
        empty = reactions.aggregate([])
        self.assertEqual(empty["comments"], 0)
        self.assertEqual(empty["top"], "")
        quiet = reactions.aggregate([{"text": "the dog is outside"}])
        self.assertEqual(quiet["comments"], 1)
        self.assertEqual(quiet["labelled"], 0)
        self.assertEqual(quiet["top"], "")

    def test_aggregate_counts_and_share(self) -> None:
        summary = reactions.aggregate(
            [{"text": "lmao"}, {"text": "so cringe"}, {"text": "nothing here"}, {"text": ""}]
        )
        self.assertEqual(summary["comments"], 3)
        self.assertEqual(summary["labelled"], 2)
        self.assertAlmostEqual(summary["labelled_share"], 2 / 3, places=4)
        self.assertEqual(summary["counts"]["laughing"], 1)
        self.assertEqual(summary["counts"]["cringe"], 1)

    def test_meme_text_score_uses_title_caption_and_ocr(self) -> None:
        hits = reactions.meme_text_reactions({"title": "cope", "caption": "lmao", "ocr": "sussy"})
        labels = sorted(h["label"] for h in hits)
        self.assertEqual(labels, ["cope", "laughing", "sus"])

    def test_labels_are_the_fourteen_app_intents(self) -> None:
        names = reactions.label_names()
        self.assertEqual(len(names), 14)
        self.assertIn("W", names)
        self.assertIn("L", names)
        self.assertIn("I'm done", names)


class EnvelopeTest(unittest.TestCase):
    def test_the_four_plausible_shapes(self) -> None:
        entries = [{"id": "c1", "text": "lmao", "nick": "a"}]
        for body in (
            entries,
            {"data": entries},
            {"comments": entries},
            {"data": {"comments": entries}},
        ):
            out = comments_mod.squeeze_comments(body, content_id="m1")
            self.assertEqual([c["id"] for c in out], ["c1"], body)

    def test_an_unknown_envelope_is_an_error_not_an_empty_list(self) -> None:
        with self.assertRaises(comments_mod.CommentsUnavailable):
            comments_mod.squeeze_comments({"weird": {}}, content_id="m1")

    def test_entries_without_ids_are_dropped(self) -> None:
        out = comments_mod.squeeze_comments({"data": [{"text": "orphan"}, {"id": "c1", "text": "ok"}]}, content_id="m1")
        self.assertEqual([c["id"] for c in out], ["c1"])


class ImportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="ifunny-comments-")
        self.store = Store(os.path.join(self.tmp, "corpus.sqlite3"))

    def tearDown(self) -> None:
        self.store.close()

    def write(self, name: str, body: str) -> str:
        path = os.path.join(self.tmp, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(body)
        return path

    def test_json_array(self) -> None:
        path = self.write(
            "a.json",
            json.dumps(
                [
                    {"id": "c1", "content_id": "m1", "text": "lmao", "smiles": 4},
                    {"id": "c2", "content_id": "m1", "text": "cope"},
                ]
            ),
        )
        result = comments_mod.import_export(self.store, path)
        self.assertEqual(result["records"], 2)
        self.assertEqual(result["new"], 2)
        self.assertEqual(result["memes"], 1)
        self.assertEqual(self.store.comments_for("m1")[0]["reactions"][0]["label"], "laughing")

    def test_jsonl(self) -> None:
        path = self.write(
            "a.jsonl",
            '{"id":"c1","content_id":"m1","text":"lmao"}\n'
            '{"id":"c2","content_id":"m2","text":"cringe"}\n',
        )
        result = comments_mod.import_export(self.store, path)
        self.assertEqual(result["records"], 2)
        self.assertEqual(result["memes"], 2)

    def test_an_entry_without_content_id_is_an_error(self) -> None:
        path = self.write("a.json", json.dumps([{"id": "c1", "text": "orphan"}]))
        result = comments_mod.import_export(self.store, path)
        self.assertEqual(result["records"], 0)
        self.assertTrue(result["errors"])

    def test_a_missing_file_raises(self) -> None:
        with self.assertRaises(comments_mod.CommentsUnavailable):
            comments_mod.import_export(self.store, os.path.join(self.tmp, "nope.json"))

    def test_reimport_is_idempotent(self) -> None:
        path = self.write("a.json", json.dumps([{"id": "c1", "content_id": "m1", "text": "lmao"}]))
        comments_mod.import_export(self.store, path)
        second = comments_mod.import_export(self.store, path)
        self.assertEqual(second["new"], 0)
        self.assertEqual(self.store.count("comments"), 1)

    def test_reaction_summary_reads_stored_rows(self) -> None:
        path = self.write("a.json", json.dumps([{"id": "c1", "content_id": "m1", "text": "lmao cope"}]))
        comments_mod.import_export(self.store, path)
        summary = comments_mod.reaction_summary(self.store, "m1")
        self.assertEqual(summary["comments"], 1)
        self.assertEqual(summary["counts"]["laughing"], 1)


class StubClient:
    """Stands in for `HttpClient`: scripted bodies, recorded paths and headers."""

    base = "https://api.example"

    def __init__(self, *bodies) -> None:
        self.bodies = list(bodies)
        self.paths: list[str] = []
        self.headers: list[dict | None] = []

    def get_json(self, path: str, **kwargs):
        self.paths.append(path)
        self.headers.append(kwargs.get("extra_headers"))
        body = self.bodies.pop(0) if self.bodies else {}
        if isinstance(body, BaseException):
            raise body
        return body


class TokenGateTest(unittest.TestCase):
    def test_no_token_means_no_request(self) -> None:
        client = StubClient()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("IFUNNY_API_TOKEN", None)
            with self.assertRaises(comments_mod.CommentsUnavailable):
                list(comments_mod.fetch_comments(["m1"], client, source="token"))
        self.assertEqual(client.paths, [])

    def test_a_fault_on_one_meme_is_reported_and_the_run_continues(self) -> None:
        from ifunny.client import NotFound, TransportError

        client = StubClient(NotFound("404 /v1/content/m1/comments"), TransportError("boom"))
        out = list(comments_mod.fetch_comments(["m1", "m2"], client, token="t", source="token"))
        self.assertEqual(
            [(m, err.split()[:2]) for m, _c, err in out],
            [("m1", ["NotFound:", "404"]), ("m2", ["TransportError:", "boom"])],
        )

    def test_the_bearer_header_is_sent(self) -> None:
        client = StubClient({"data": [{"id": "c1", "text": "lmao"}]})
        out = list(comments_mod.fetch_comments(["m1"], client, token="secret", source="token"))
        self.assertEqual(client.headers, [{"authorization": "Bearer secret"}])
        self.assertEqual(client.paths, ["/v1/content/m1/comments?limit=50"])
        self.assertEqual(out[0][1][0]["id"], "c1")


def app_body(items: list[dict], next_cursor: str = "", has_next: bool = False) -> dict:
    """A body in the shape that `api.ifunny.mobi/v4/.../comments` returns."""
    return {
        "data": {
            "comments": {
                "items": items,
                "paging": {"cursors": {"prev": "1", "next": next_cursor}, "hasNext": has_next},
            }
        }
    }


def reply_body(items: list[dict], next_cursor: str = "", has_next: bool = False) -> dict:
    """A body in the shape that `api.ifunny.mobi/v4/.../comments/<id>/replies` returns."""
    return {
        "data": {
            "replies": {
                "items": items,
                "paging": {"cursors": {"prev": "1", "next": next_cursor}, "hasNext": has_next},
            }
        }
    }


class AppSourceTest(unittest.TestCase):
    """The app route needs no key: it goes through the caller's client."""

    def test_a_fresh_basic_token_from_the_published_pair(self) -> None:
        import base64
        import hashlib

        first, second = (base64.b64decode(comments_mod.app_auth_token()).decode() for _ in range(2))
        self.assertNotEqual(first, second, "each call must use a fresh nonce")
        nonce_and_id, digest = first.split(":")
        nonce, client_id = nonce_and_id.split("_")
        self.assertEqual(len(nonce), 72)
        self.assertEqual(client_id, comments_mod.APP_CLIENT_ID)
        expected = hashlib.sha1(f"{nonce}:{client_id}:{comments_mod.APP_CLIENT_SECRET}".encode()).hexdigest()
        self.assertEqual(digest, expected)

    def test_the_app_route_carries_no_bearer_and_reads_v4(self) -> None:
        client = StubClient(app_body([{"id": "c1", "text": "lmao", "num": {"smiles": 4}}]))
        out = list(comments_mod.fetch_comments(["m1"], client))
        self.assertEqual(client.headers, [None])
        self.assertEqual(client.paths, ["/v4/content/m1/comments?limit=50"])
        self.assertEqual((out[0][1][0]["id"], out[0][1][0]["smiles"]), ("c1", 4))

    def test_the_page_counter_follows_the_cursor(self) -> None:
        client = StubClient(
            app_body([{"id": "c1", "num": {"smiles": 9}}], next_cursor="50", has_next=True),
            app_body([{"id": "c2", "num": {"smiles": 2}}]),
            app_body([{"id": "c3", "num": {"smiles": 1}}]),
        )
        out = list(comments_mod.fetch_comments(["m1"], client, pages=3, top=5, sample=0))
        self.assertEqual(len(client.paths), 2, "hasNext false must stop the paging")
        self.assertIn("next=50", client.paths[1])
        self.assertEqual([c["id"] for c in out[0][1]], ["c1", "c2"], "highest smiles first")

    def test_a_cursor_with_reserved_characters_is_percent_encoded(self) -> None:
        client = StubClient(
            app_body([{"id": "c1", "num": {"smiles": 1}}], next_cursor="a b&c=d", has_next=True),
            app_body([{"id": "c2", "num": {"smiles": 0}}]),
        )
        list(comments_mod.fetch_comments(["m1"], client, pages=2, top=5, sample=0))
        self.assertTrue(client.paths[1].endswith("&next=a%20b%26c%3Dd"), client.paths[1])

    def test_a_body_that_is_not_the_app_shape_is_an_error(self) -> None:
        client = StubClient({"items": []})
        out = list(comments_mod.fetch_comments(["m1"], client))
        self.assertEqual(out[0][1], [])
        self.assertIn("not the app shape", out[0][2])

    def test_a_present_empty_page_is_a_post_with_no_comments(self) -> None:
        client = StubClient(app_body([]))
        out = list(comments_mod.fetch_comments(["m1"], client))
        self.assertEqual((out[0][1], out[0][2]), ([], ""), "an empty items list is not an error")

    def test_a_robots_refusal_ends_the_run_instead_of_blaming_one_meme(self) -> None:
        from ifunny.client import RobotsDisallowed

        client = StubClient(RobotsDisallowed("robots.txt for User-agent: * forbids /v4/content/m1/comments"))
        stream = comments_mod.fetch_comments(["m1", "m2"], client)
        with self.assertRaises(RobotsDisallowed):
            list(stream)

    def test_a_denied_identity_ends_the_run(self) -> None:
        from ifunny.client import Unauthorized

        client = StubClient(Unauthorized("401 invalid_client"))
        with self.assertRaises(Unauthorized):
            list(comments_mod.fetch_comments(["m1"], client))

    def test_a_row_of_empty_bodies_stops_the_run(self) -> None:
        from ifunny.client import EmptyBody, RunStopped

        limit = comments_mod.EMPTY_BODIES_BEFORE_STOP
        client = StubClient(*(EmptyBody("200 with an empty body") for _ in range(limit + 3)))
        rows = []
        with self.assertRaises(RunStopped):
            for row in comments_mod.fetch_comments([f"m{n}" for n in range(limit + 3)], client):
                rows.append(row)
        self.assertEqual(len(client.paths), limit, "the run stops instead of failing the rest of its list")
        self.assertEqual(len(rows), limit, "every failed request is yielded before the stop")
        self.assertTrue(all(err for _id, _c, err in rows), "each yielded row names its failure")

    def test_a_good_body_between_empty_ones_keeps_the_run_going(self) -> None:
        from ifunny.client import EmptyBody

        limit = comments_mod.EMPTY_BODIES_BEFORE_STOP
        empties = [EmptyBody("200 with an empty body") for _ in range(limit - 1)]
        more = [EmptyBody("200 with an empty body") for _ in range(limit - 1)]
        client = StubClient(*empties, app_body([{"id": "c1", "text": "lmao"}]), *more, app_body([]))
        out = list(comments_mod.fetch_comments([f"m{n}" for n in range(2 * limit)], client))
        self.assertEqual(len(out), 2 * limit, "scattered empty bodies blame single memes")
        self.assertEqual(sum(1 for _m, _c, err in out if err), 2 * (limit - 1))


class SelectionTest(unittest.TestCase):
    @staticmethod
    def _many(n: int) -> list[dict]:
        return [{"id": f"c{i}", "smiles": i} for i in range(n)]

    def test_a_small_set_is_kept_whole(self) -> None:
        items = self._many(5)
        self.assertEqual(len(comments_mod.select_comments(items)), 5)

    def test_the_top_comments_by_smiles_come_first(self) -> None:
        items = self._many(100)
        chosen = comments_mod.select_comments(items, top=20, sample=0)
        self.assertEqual([c["smiles"] for c in chosen], list(range(99, 79, -1)))

    def test_top_and_sample_never_overlap(self) -> None:
        items = self._many(100)
        chosen = comments_mod.select_comments(items, top=20, sample=30, seed=7)
        ids = [c["id"] for c in chosen]
        self.assertEqual(len(ids), 50)
        self.assertEqual(len(set(ids)), 50, "a comment must not appear twice")
        top_ids = {c["id"] for c in items[80:]}
        self.assertTrue(top_ids.issubset(set(ids)))

    def test_the_sample_repeats_for_the_same_seed(self) -> None:
        items = self._many(100)
        first = [c["id"] for c in comments_mod.select_comments(items, top=20, sample=20, seed=3)]
        second = [c["id"] for c in comments_mod.select_comments(items, top=20, sample=20, seed=3)]
        self.assertEqual(first, second)
        other = [c["id"] for c in comments_mod.select_comments(items, top=20, sample=20, seed=4)]
        self.assertNotEqual(first, other)

    def test_a_missing_smile_count_does_not_break_the_order(self) -> None:
        items = [{"id": "a"}, {"id": "b", "smiles": None}, {"id": "c", "smiles": 3}]
        chosen = comments_mod.select_comments(items, top=2, sample=0)
        self.assertEqual([c["id"] for c in chosen], ["c", "a"])


class RepliesTest(unittest.TestCase):
    def test_reply_page_envelope_and_parent_fallback(self) -> None:
        records, cursor, has_more = comments_mod.reply_page(
            reply_body(
                [
                    {"id": "r1", "text": "depth 1", "parent_comm_id": "c1", "is_reply": True, "num": {"smiles": 5}},
                    {"id": "r2", "text": "no parent field", "num": {"smiles": 2}},
                ],
                next_cursor="r2",
                has_next=True,
            ),
            content_id="m1",
            parent_id="c1",
        )
        self.assertEqual((cursor, has_more), ("r2", True))
        self.assertEqual([(r["id"], r["parent_id"], r["is_reply"]) for r in records], [
            ("r1", "c1", True),
            ("r2", "c1", True),
        ])

    def test_reply_page_bad_shape_raises(self) -> None:
        with self.assertRaises(comments_mod.CommentsUnavailable):
            comments_mod.reply_page({"data": {"comments": {"items": []}}}, content_id="m1", parent_id="c1")

    def test_fetch_comments_follows_reply_pages_skips_zero_reply_and_appends_after_selection(self) -> None:
        # Three top-level comments: c1 (replies=2), c2 (replies=0), c3 (replies=5, dropped by top=2/sample=0).
        client = StubClient(
            app_body([
                {"id": "c1", "text": "sauce?", "num": {"smiles": 10, "replies": 2}},
                {"id": "c2", "text": "lol", "num": {"smiles": 8, "replies": 0}},
                {"id": "c3", "text": "low", "num": {"smiles": 1, "replies": 5}},
            ]),
            reply_body([{"id": "r1", "text": "JoJo", "parent_comm_id": "c1", "is_reply": True}],
                       next_cursor="r1", has_next=True),
            reply_body([{"id": "r2", "text": "Part 3", "parent_comm_id": "r1", "is_reply": True}],
                       next_cursor="", has_next=False),
        )
        out = list(comments_mod.fetch_comments(["m1"], client, top=2, sample=0, replies=True, reply_pages=0))
        self.assertEqual(client.paths, [
            "/v4/content/m1/comments?limit=50",
            "/v4/content/m1/comments/c1/replies?limit=50",
            "/v4/content/m1/comments/c1/replies?limit=50&next=r1",
        ], "only selected top-level comments with reply_count > 0 fetch replies")
        meme_id, items, err = out[0]
        self.assertEqual((meme_id, err), ("m1", ""))
        self.assertEqual([c["id"] for c in items], ["c1", "c2", "r1", "r2"],
                         "replies are appended after top-level selection and not capped by top=2")
        self.assertEqual([(c["id"], c["parent_id"], c["is_reply"]) for c in items[2:]], [
            ("r1", "c1", True),
            ("r2", "r1", True),
        ])

    def test_fetch_comments_reply_pages_cap_and_no_replies_flag(self) -> None:
        client = StubClient(
            app_body([{"id": "c1", "text": "sauce?", "num": {"smiles": 10, "replies": 100}}]),
            reply_body([{"id": "r1", "text": "p1", "parent_comm_id": "c1"}], next_cursor="r1", has_next=True),
            reply_body([{"id": "r2", "text": "p2", "parent_comm_id": "c1"}], next_cursor="", has_next=False),
        )
        out = list(comments_mod.fetch_comments(["m1"], client, reply_pages=1))
        self.assertEqual(len(client.paths), 2, "reply_pages=1 stops after one reply page")
        self.assertEqual([c["id"] for c in out[0][1]], ["c1", "r1"])

        client_no = StubClient(app_body([{"id": "c1", "text": "sauce?", "num": {"smiles": 10, "replies": 5}}]))
        out_no = list(comments_mod.fetch_comments(["m1"], client_no, replies=False))
        self.assertEqual(client_no.paths, ["/v4/content/m1/comments?limit=50"])
        self.assertEqual([c["id"] for c in out_no[0][1]], ["c1"])

    def test_fetch_comments_skips_per_thread_error_and_keeps_meme(self) -> None:
        from ifunny.client import NotFound, TransportError

        logged: list[str] = []
        client = StubClient(
            app_body([
                {"id": "c1", "text": "first", "num": {"smiles": 9, "replies": 1}},
                {"id": "c2", "text": "second", "num": {"smiles": 5, "replies": 1}},
            ]),
            NotFound("404 thread gone"),
            reply_body([{"id": "r2", "text": "kept", "parent_comm_id": "c2"}]),
        )
        out = list(comments_mod.fetch_comments(["m1"], client, log=logged.append))
        self.assertEqual(out[0][2], "", "per-thread error does not fail the meme")
        self.assertEqual([c["id"] for c in out[0][1]], ["c1", "c2", "r2"])
        self.assertTrue(any("c1" in m for m in logged))

        # TransportError on a thread also skips cleanly.
        client2 = StubClient(
            app_body([{"id": "c1", "text": "first", "num": {"smiles": 9, "replies": 1}}]),
            TransportError("timeout"),
        )
        out2 = list(comments_mod.fetch_comments(["m1"], client2))
        self.assertEqual((out2[0][2], [c["id"] for c in out2[0][1]]), ("", ["c1"]))

    def test_fetch_comments_throttle_during_replies_yields_gathered_then_stops(self) -> None:
        from ifunny.client import EmptyBody, RunStopped

        limit = comments_mod.EMPTY_BODIES_BEFORE_STOP
        parents = [{"id": f"c{i}", "text": "t", "num": {"smiles": 100 - i, "replies": 1}} for i in range(limit + 2)]
        client = StubClient(
            app_body(parents),
            *(EmptyBody("empty") for _ in range(limit + 2)),
        )
        rows = []
        with self.assertRaises(RunStopped) as ctx:
            for row in comments_mod.fetch_comments(["m1", "m2"], client):
                rows.append(row)
        self.assertEqual(len(rows), 1, "gathered items for m1 are yielded before RunStopped")
        self.assertEqual(rows[0][0], "m1")
        self.assertEqual(rows[0][2], "", "meme yields its gathered top-level items with empty error")
        self.assertEqual(len(rows[0][1]), limit + 2)
        self.assertEqual(len(client.paths), 1 + limit, "stops right when empty-body streak hits threshold")
        self.assertIn("--replies-only", str(ctx.exception),
                      "inline reply throttle must tell operator how to resume missed reply threads")

    def test_fetch_replies_yields_per_parent_handles_not_found_empty_and_throttle(self) -> None:
        from ifunny.client import EmptyBody, NotFound, RunStopped

        client = StubClient(
            reply_body([{"id": "r1", "text": "ans", "parent_comm_id": "c1"}], next_cursor="r1", has_next=True),
            reply_body([{"id": "r2", "text": "more", "parent_comm_id": "c1"}]),
            reply_body([]),
            NotFound("404 gone"),
        )
        out = list(comments_mod.fetch_replies([("m1", "c1"), ("m1", "c2"), ("m2", "c3")], client))
        self.assertEqual([(cid, pid, [r["id"] for r in rs], bool(err), done) for cid, pid, rs, err, done in out], [
            ("m1", "c1", ["r1", "r2"], False, True),
            ("m1", "c2", [], False, True),
            ("m2", "c3", [], True, False),
        ])
        self.assertTrue(out[2][3].startswith("NotFound:"))

        limit = comments_mod.EMPTY_BODIES_BEFORE_STOP
        client_stop = StubClient(*(EmptyBody("empty") for _ in range(limit + 2)))
        seen = []
        with self.assertRaises(RunStopped) as ctx:
            for row in comments_mod.fetch_replies([("m1", f"p{i}") for i in range(limit + 2)], client_stop):
                seen.append(row)
        self.assertEqual(len(seen), limit)
        self.assertTrue(all(err and not done for _cid, _pid, _rs, err, done in seen))
        self.assertIn("--replies-only", str(ctx.exception))

    def test_reply_page_rejects_missing_or_non_list_items(self) -> None:
        for bad in (
            {"data": {"replies": {}}},
            {"data": {"replies": {"items": None}}},
            {"data": {"replies": {"items": "not-a-list"}}},
            {"data": {"replies": {"items": [], "paging": "bad"}}},
            {"data": {"replies": {"items": [], "paging": {"cursors": "bad"}}}},
        ):
            with self.assertRaises(comments_mod.CommentsUnavailable):
                comments_mod.reply_page(bad, content_id="m1", parent_id="c1")
        # In fetch_replies, malformed payload yields an error and complete=False (never empty).
        client = StubClient({"data": {"replies": {}}})
        out = list(comments_mod.fetch_replies([("m1", "c1")], client))
        self.assertEqual(len(out), 1)
        _cid, _pid, items, err, complete = out[0]
        self.assertEqual(items, [])
        self.assertTrue(err and not err.startswith("NotFound:"))
        self.assertFalse(complete)

    def test_fetch_replies_page_cap_sets_complete_false(self) -> None:
        client = StubClient(
            reply_body([{"id": "r1", "text": "p1", "parent_comm_id": "c1"}], next_cursor="cur1", has_next=True),
            reply_body([{"id": "r2", "text": "p2", "parent_comm_id": "c1"}], next_cursor="", has_next=False),
        )
        out = list(comments_mod.fetch_replies([("m1", "c1")], client, pages=1))
        self.assertEqual(len(client.paths), 1)
        _cid, _pid, items, err, complete = out[0]
        self.assertEqual([r["id"] for r in items], ["r1"])
        self.assertEqual(err, "")
        self.assertFalse(complete, "page-capped thread with hasNext=True must not be marked complete")

    def test_fetch_replies_continuation_404_keeps_page1_and_is_not_missing(self) -> None:
        from ifunny.client import NotFound

        client = StubClient(
            reply_body([{"id": "r1", "text": "p1", "parent_comm_id": "c1"}], next_cursor="cur1", has_next=True),
            NotFound("404 cursor expired"),
        )
        out = list(comments_mod.fetch_replies([("m1", "c1")], client))
        _cid, _pid, items, err, complete = out[0]
        self.assertEqual([r["id"] for r in items], ["r1"], "page 1 replies must not be discarded")
        self.assertTrue(err.startswith("ContinuationNotFound:"), f"got {err!r}")
        self.assertFalse(err.startswith("NotFound:"), "must not look like a missing parent")
        self.assertFalse(complete)

    def test_fetch_replies_detects_repeated_cursor_cycle(self) -> None:
        client = StubClient(
            reply_body([{"id": "r1", "text": "p1", "parent_comm_id": "c1"}], next_cursor="same", has_next=True),
            reply_body([{"id": "r1", "text": "p1", "parent_comm_id": "c1"}], next_cursor="same", has_next=True),
            reply_body([{"id": "r9", "text": "never"}], next_cursor="", has_next=False),
        )
        out = list(comments_mod.fetch_replies([("m1", "c1")], client, pages=0))
        self.assertEqual(len(client.paths), 2, "must stop as soon as cursor repeats")
        _cid, _pid, items, err, complete = out[0]
        self.assertIn("repeated cursor", err)
        self.assertFalse(complete)
        self.assertTrue(items)

    def test_fetch_replies_follows_advancing_cursor_across_zero_record_page_and_flags_missing_cursor(self) -> None:
        # Page 1 has only entries without id (squeezed to []), but hasNext=True with a valid cursor.
        client = StubClient(
            reply_body([{"text": "idless entry"}], next_cursor="cur2", has_next=True),
            reply_body([{"id": "r2", "text": "real reply", "parent_comm_id": "c1"}], next_cursor="", has_next=False),
        )
        out = list(comments_mod.fetch_replies([("m1", "c1")], client))
        self.assertEqual(client.paths, [
            "/v4/content/m1/comments/c1/replies?limit=50",
            "/v4/content/m1/comments/c1/replies?limit=50&next=cur2",
        ])
        _cid, _pid, items, err, complete = out[0]
        self.assertEqual([r["id"] for r in items], ["r2"])
        self.assertEqual((err, complete), ("", True))

        # hasNext=True with empty next cursor must report an error and complete=False.
        client_missing_cur = StubClient(
            reply_body([{"id": "r1", "text": "p1"}], next_cursor="", has_next=True),
        )
        out2 = list(comments_mod.fetch_replies([("m1", "c1")], client_missing_cur))
        self.assertIn("without next cursor", out2[0][3])
        self.assertFalse(out2[0][4])

    def test_fetch_replies_resets_empty_streak_on_not_found_and_transport_error(self) -> None:
        from ifunny.client import EmptyBody, NotFound, TransportError

        limit = comments_mod.EMPTY_BODIES_BEFORE_STOP
        # (limit - 1) empties, then a NotFound, then (limit - 1) empties, then TransportError, then (limit - 1) empties:
        # none are `limit` consecutive empty bodies, so RunStopped must NOT trigger.
        seq = (
            [EmptyBody("e")] * (limit - 1)
            + [NotFound("404")]
            + [EmptyBody("e")] * (limit - 1)
            + [TransportError("timeout")]
            + [EmptyBody("e")] * (limit - 1)
        )
        client = StubClient(*seq)
        parents = [("m1", f"p{i}") for i in range(len(seq))]
        out = list(comments_mod.fetch_replies(parents, client))
        self.assertEqual(len(out), len(seq), "interleaved 404/TransportError must reset empty-body streak")

if __name__ == "__main__":
    unittest.main()

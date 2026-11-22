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


class TokenGateTest(unittest.TestCase):
    def test_no_token_means_no_request(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("IFUNNY_API_TOKEN", None)
            with self.assertRaises(comments_mod.CommentsUnavailable):
                list(comments_mod.fetch_comments(["m1"]))

    def test_an_http_error_is_reported_per_meme_and_the_run_continues(self) -> None:
        import urllib.error

        calls = []

        def fake_urlopen(request, timeout=0):
            calls.append(request)
            if len(calls) == 1:
                raise urllib.error.HTTPError(request.full_url, 401, "denied", {}, None)
            raise urllib.error.URLError("boom")

        with mock.patch("urllib.request.urlopen", fake_urlopen):
            out = list(comments_mod.fetch_comments(["m1", "m2"], token="t"))
        self.assertEqual([(m, err.split(":")[0]) for m, _c, err in out], [("m1", "HTTP 401"), ("m2", "URLError")])

    def test_the_bearer_header_is_sent(self) -> None:
        import io

        captured = {}

        def fake_urlopen(request, timeout=0):
            captured["auth"] = request.get_header("Authorization")
            captured["url"] = request.full_url
            return io.BytesIO(json.dumps({"data": [{"id": "c1", "text": "lmao"}]}).encode())

        with mock.patch("urllib.request.urlopen", fake_urlopen):
            out = list(comments_mod.fetch_comments(["m1"], token="secret"))
        self.assertEqual(captured["auth"], "Bearer secret")
        self.assertIn("/v1/content/m1/comments", captured["url"])
        self.assertEqual(out[0][1][0]["id"], "c1")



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

if __name__ == "__main__":
    unittest.main()

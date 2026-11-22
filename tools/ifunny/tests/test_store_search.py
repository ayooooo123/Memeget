"""Store tests: idempotent writes, merges, sightings, search, export splits."""

from __future__ import annotations

import os
import tempfile
import unittest

from ifunny import records, search
from ifunny.store import Store, attach_tags


def item(**overrides) -> dict:
    base = {
        "id": "M1",
        "link": "https://ifunny.co/picture/M1",
        "url": "https://img.getfn.io/images/" + "ab" * 20 + "_1.jpg",
        "type": "picture",
        "title": "a crying wojak in the rain",
        "ocr": "DRAKE",
        "tags": ["wojak", "crying", "gaming"],
        "smiles": 10,
        "comments": 2,
        "created": 1700000000,
        "creator": {"id": "u1", "nick": "ExamplePoster"},
    }
    base.update(overrides)
    return base


class StoreTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="ifunny-store-")
        self.store = Store(os.path.join(self.tmp, "corpus.sqlite3"))

    def tearDown(self) -> None:
        self.store.close()

    def put(self, **overrides) -> str:
        return self.store.upsert_meme(records.meme_record(item(**overrides)), source="test")


class WriteTest(StoreTestCase):
    def test_insert_then_repeat_is_the_same(self) -> None:
        self.assertEqual(self.put(), "new")
        self.assertEqual(self.put(), "same")
        self.assertEqual(self.store.count("memes"), 1)

    def test_a_changed_count_is_an_update_and_is_kept(self) -> None:
        self.put()
        self.assertEqual(self.put(smiles=99), "updated")
        self.assertEqual(self.store.meme("M1")["smiles"], 99)

    def test_new_tags_merge_into_the_existing_row(self) -> None:
        self.put(tags=["wojak"])
        self.put(tags=["rain"])
        self.assertEqual(sorted(self.store.meme("M1")["tags"]), ["rain", "wojak"])

    def test_a_record_without_tags_updates_without_erasing_tags(self) -> None:
        self.put(tags=["wojak"])
        self.put(tags=[], smiles=44)
        self.assertEqual(self.store.meme("M1")["tags"], ["wojak"])

    def test_sightings_accumulate_per_source(self) -> None:
        self.store.upsert_meme(records.meme_record(item()), source="tag:gaming", seen_at="2026-01-01T00:00:00+00:00")
        self.store.upsert_meme(records.meme_record(item()), source="tag:memes", seen_at="2026-01-02T00:00:00+00:00")
        rows = self.store._conn().execute("SELECT source FROM sightings WHERE meme_id='M1' ORDER BY source").fetchall()
        self.assertEqual([r["source"] for r in rows], ["tag:gaming", "tag:memes"])

    def test_missing_id_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.store.upsert_meme({"title": "no id"})

    def test_comments_count_new_rows_once(self) -> None:
        first = [{"id": "c1", "content_id": "M1", "text": "lmao"}, {"id": "c2", "content_id": "M1", "text": "cope"}]
        self.assertEqual(self.store.upsert_comments(first), 2)
        self.assertEqual(self.store.upsert_comments(first), 0)
        self.assertEqual(self.store.count("comments"), 2)

    def test_unknown_table_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.store.count("memes; DROP TABLE memes")


class SearchTest(StoreTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.put(id="M1", title="a crying wojak in the rain", tags=["wojak", "crying"], smiles=10)
        self.put(id="M2", title="distracted boyfriend", ocr="LOOK AT THAT", tags=["template", "girlfriend"], smiles=30)
        self.put(id="M3", title="random cat picture", tags=["cat"], smiles=5, creator={"id": "u2", "nick": "Other"})

    def test_text_search_matches_title_and_ocr(self) -> None:
        result = search.search(self.store, "wojak")
        self.assertEqual([r["id"] for r in result["results"]], ["M1"])
        self.assertEqual(search.search(self.store, "LOOK")["results"][0]["id"], "M2")

    def test_prefix_matches_a_partial_word(self) -> None:
        self.assertEqual([r["id"] for r in search.search(self.store, "woja")["results"]], ["M1"])

    def test_and_semantics_need_every_token(self) -> None:
        self.assertEqual(search.search(self.store, "crying rain")["total"], 1)
        self.assertEqual(search.search(self.store, "crying cat")["total"], 0)

    def test_fts_operators_in_input_do_not_crash(self) -> None:
        for query in ('-', '"', 'a OR b', '*', 'wojak AND', 'NEAR('):
            search.search(self.store, query)

    def test_tag_filter_requires_every_tag(self) -> None:
        result = search.search(self.store, "", search.Filters(tags=["wojak", "crying"]))
        self.assertEqual([r["id"] for r in result["results"]], ["M1"])
        self.assertEqual(search.search(self.store, "", search.Filters(tags=["wojak", "cat"]))["total"], 0)

    def test_numeric_and_time_filters(self) -> None:
        filters = search.Filters(min_smiles=20)
        self.assertEqual([r["id"] for r in search.search(self.store, "", filters)["results"]], ["M2"])
        filters = search.Filters(created_after=1800000000)
        self.assertEqual(search.search(self.store, "", filters)["total"], 0)

    def test_empty_query_lists_by_smiles(self) -> None:
        self.assertEqual([r["id"] for r in search.search(self.store, "")["results"]], ["M2", "M1", "M3"])

    def test_paging_reports_total_and_offset(self) -> None:
        first = search.search(self.store, "", search.Filters(limit=2))
        self.assertEqual(first["total"], 3)
        self.assertEqual(len(first["results"]), 2)
        second = search.search(self.store, "", search.Filters(limit=2, offset=2))
        self.assertEqual(len(second["results"]), 1)

    def test_results_carry_tags(self) -> None:
        record = search.search(self.store, "wojak")["results"][0]
        self.assertEqual(sorted(record["tags"]), ["crying", "wojak"])


class TagAndCreatorTest(StoreTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.put(id="M1", tags=["wojak", "gaming"])
        self.put(id="M2", tags=["wojak", "crying"])
        self.put(id="M3", tags=["gaming"], creator={"id": "u9", "nick": "Third"})

    def test_tag_counts_are_distinct_memes(self) -> None:
        tags = {t["tag"]: t["memes"] for t in search.tag_report(self.store, min_memes=1)["tags"]}
        self.assertEqual(tags["wojak"], 2)
        self.assertEqual(tags["gaming"], 2)
        self.assertEqual(tags["crying"], 1)

    def test_default_floor_drops_singletons(self) -> None:
        tags = [t["tag"] for t in search.tag_report(self.store)["tags"]]
        self.assertEqual(sorted(tags), ["gaming", "wojak"])

    def test_creator_report(self) -> None:
        report = search.creator_report(self.store, "ExamplePoster")
        self.assertEqual(report["creator"]["memes"], 2)
        self.assertEqual(report["total"], 2)


class SimilarTest(StoreTestCase):
    def test_same_media_is_reported_as_exact(self) -> None:
        shared = "https://img.getfn.io/images/" + "cd" * 20 + "_1.jpg"
        self.put(id="M1", url=shared, tags=["template"])
        self.put(id="M2", url=shared, tags=["other"])
        groups = {g["kind"]: g for g in search.similar(self.store, "M1")["groups"]}
        self.assertEqual([r["id"] for r in groups["same_media"]["results"]], ["M2"])
        self.assertEqual(groups["same_media"]["certainty"], "exact")

    def test_shared_tags_are_scored_not_asserted(self) -> None:
        self.put(id="M1", tags=["wojak", "crying"])
        self.put(id="M2", tags=["wojak", "crying", "rain"])
        groups = {g["kind"]: g for g in search.similar(self.store, "M1")["groups"]}
        scored = {r["id"]: r for r in groups["shared_tags"]["results"]}
        self.assertAlmostEqual(scored["M2"]["jaccard"], 2 / 3, places=4)
        self.assertEqual(sorted(scored["M2"]["shared_tags"]), ["crying", "wojak"])

    def test_an_unknown_meme_reports_not_found(self) -> None:
        self.assertFalse(search.similar(self.store, "nope")["found"])


class OverviewTest(StoreTestCase):
    def test_counts_are_reported(self) -> None:
        self.put(id="M1", tags=["a1"])
        self.put(id="M2", tags=["a2"])
        overview = search.overview(self.store)
        self.assertEqual(overview["memes"], 2)
        self.assertEqual(overview["unique_tags"], 2)
        self.assertEqual(overview["creators"], 1)


class AttachTagsTest(StoreTestCase):
    def test_one_query_fills_tags(self) -> None:
        self.put(id="M1", tags=["x1", "x2"])
        rows = attach_tags(self.store, [{"id": "M1", "tags": []}])
        self.assertEqual(sorted(rows[0]["tags"]), ["x1", "x2"])


if __name__ == "__main__":
    unittest.main()

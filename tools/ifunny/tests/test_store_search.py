"""Store tests: idempotent writes, merges, sightings, search, export splits."""

from __future__ import annotations

import os
import sqlite3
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

    def test_the_poster_survives_a_write_and_a_read(self) -> None:
        # The column is added in place on an older database, so this pins both
        # the write and the read of a value the first schema did not have.
        poster = "https://imageproxy.getfn.io/resize:640x/images/ab_3.jpg"
        self.put(type="video", thumb={"m": "small", "xl": poster})
        self.assertEqual(self.store.meme("M1")["poster"], poster)
        conn = self.store._conn()
        stored = conn.execute("SELECT poster FROM memes WHERE id = 'M1'").fetchone()[0]
        self.assertEqual(stored, poster)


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

    def test_upsert_comments_backfills_parent_id_and_is_reply_without_clobbering(self) -> None:
        # Older import stored reply r1 without parent_id / is_reply.
        self.store.upsert_comments([
            {"id": "p1", "content_id": "M1", "text": "parent", "smiles": 10},
            {"id": "r1", "content_id": "M1", "text": "old reply", "smiles": 5, "parent_id": "", "is_reply": False},
        ])
        self.assertEqual({r["id"] for r in self.store.pending_reply_parents()}, {"p1", "r1"})
        # Re-fetching r1 with its parent relationship must persist parent_id and is_reply=1.
        self.assertEqual(self.store.upsert_comments([
            {"id": "r1", "content_id": "M1", "text": "old reply", "smiles": 6, "parent_id": "p1", "is_reply": True},
        ]), 0)
        row = self.store._conn().execute("SELECT parent_id, is_reply, smiles FROM comments WHERE id = 'r1'").fetchone()
        self.assertEqual((row["parent_id"], row["is_reply"], row["smiles"]), ("p1", 1, 6))
        self.assertEqual([r["id"] for r in self.store.pending_reply_parents()], ["p1"],
                         "corrected reply must no longer be treated as a pending top-level parent")
        # A subsequent upsert lacking parent_id must not erase the known relationship.
        self.store.upsert_comments([
            {"id": "r1", "content_id": "M1", "text": "updated text", "smiles": 7, "parent_id": "", "is_reply": False},
        ])
        row2 = self.store._conn().execute("SELECT parent_id, is_reply, text FROM comments WHERE id = 'r1'").fetchone()
        self.assertEqual((row2["parent_id"], row2["is_reply"], row2["text"]), ("p1", 1, "updated text"))

    def test_pending_reply_parents_handles_over_33000_content_ids(self) -> None:
        self.store.upsert_comments([
            {"id": "p_low", "content_id": "M_00001", "text": "a", "smiles": 5},
            {"id": "p_high", "content_id": "M_34999", "text": "b", "smiles": 99},
            {"id": "p_mid", "content_id": "M_17000", "text": "c", "smiles": 40},
            {"id": "p_other", "content_id": "OUTSIDE", "text": "d", "smiles": 500},
        ])
        many_ids = [f"M_{i:05d}" for i in range(35000)]
        rows = self.store.pending_reply_parents(content_ids=many_ids, limit=2)
        self.assertEqual([r["id"] for r in rows], ["p_high", "p_mid"],
                         "must exceed SQLite 32,766 parameter cap while keeping global smiles DESC and limit")

    def test_a_comment_check_survives_and_updates_in_place(self) -> None:
        self.store.mark_comment_check("M1", "empty")
        self.assertEqual(self.store.comment_checked_ids(), {"M1"})
        self.store.mark_comment_check("M1", "missing")
        self.store.mark_comment_check("M2", "empty")
        self.assertEqual(self.store.comment_checked_ids(), {"M1", "M2"})
        row = self.store._conn().execute("SELECT status FROM comment_checks WHERE content_id = 'M1'").fetchone()
        self.assertEqual(row["status"], "missing")
        with self.assertRaises(ValueError):
            self.store.mark_comment_check("M3", "maybe")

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


class MigrationTest(unittest.TestCase):
    """An older database must be repaired on open, not left half-migrated.

    The first release had no `memes.description` and a five-column `meme_fts`.
    Opening such a file adds the column, but FTS5 cannot gain one by ALTER, so
    the index has to be rebuilt from the source rows. Before that repair an
    update deleted the old index entry and then failed, and the meme silently
    stopped matching any search.
    """

    OLD_SCHEMA = """
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE memes (
          id TEXT PRIMARY KEY, url TEXT, page_url TEXT, media_url TEXT,
          media_fingerprint TEXT, media_type TEXT, title TEXT, caption TEXT,
          caption_bottom TEXT, ocr TEXT, smiles INTEGER DEFAULT 0,
          comment_count INTEGER DEFAULT 0, created INTEGER DEFAULT 0,
          published INTEGER DEFAULT 0, creator_id TEXT, creator_nick TEXT,
          width INTEGER DEFAULT 0, height INTEGER DEFAULT 0,
          is_featured INTEGER DEFAULT 0, republished INTEGER DEFAULT 0,
          risk INTEGER DEFAULT 0, thumb TEXT, origin_json TEXT, collector TEXT,
          collected_at TEXT, first_seen TEXT, last_seen TEXT
        );
        CREATE TABLE meme_tags (
          meme_id TEXT NOT NULL, tag TEXT NOT NULL, position INTEGER DEFAULT 0,
          PRIMARY KEY (meme_id, tag)
        );
        CREATE VIRTUAL TABLE meme_fts USING fts5(
          id UNINDEXED, title, caption, ocr, tags,
          tokenize = 'unicode61 remove_diacritics 2'
        );
        CREATE TABLE sightings (
          meme_id TEXT NOT NULL, source TEXT NOT NULL, seen_at TEXT NOT NULL,
          smiles INTEGER DEFAULT 0, comment_count INTEGER DEFAULT 0,
          PRIMARY KEY (meme_id, source, seen_at)
        );
        INSERT INTO memes(id, title, ocr) VALUES('OLD1', 'a crying cat', 'crying');
        INSERT INTO meme_tags VALUES('OLD1', 'cats', 0);
        INSERT INTO meme_fts(id, title, caption, ocr, tags)
          VALUES('OLD1', 'a crying cat', '', 'crying', 'cats');
    """

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="ifunny-migrate-")
        self.path = os.path.join(self.tmp, "old.sqlite3")
        import sqlite3

        conn = sqlite3.connect(self.path)
        conn.executescript(self.OLD_SCHEMA)
        conn.commit()
        conn.close()

    def test_opening_rebuilds_the_index_and_keeps_the_old_rows_findable(self) -> None:
        store = Store(self.path)
        try:
            columns = [row[1] for row in store._conn().execute("PRAGMA table_info(meme_fts)")]
            self.assertEqual(columns, ["id", "title", "caption", "description", "ocr", "tags"])
            self.assertEqual(search.search(store, "crying")["total"], 1)
            self.assertEqual(search.search(store, "cats")["total"], 1)
        finally:
            store.close()

    def test_an_update_after_migration_indexes_instead_of_breaking(self) -> None:
        store = Store(self.path)
        try:
            outcome = store.upsert_meme(
                records.meme_record(
                    item(id="OLD1", title="a crying cat", ocr="crying", tags=["cats"], smiles=99)
                ),
                source="test",
            )
            self.assertEqual(outcome, "updated")
            self.assertEqual(search.search(store, "crying")["total"], 1)
            self.assertEqual(store._conn().execute("SELECT COUNT(*) FROM meme_fts").fetchone()[0], 1)
        finally:
            store.close()

    def test_a_new_row_after_migration_is_searchable(self) -> None:
        store = Store(self.path)
        try:
            store.upsert_meme(records.meme_record(item(id="NEW1", title="waffle house", ocr="waffle")), source="test")
            self.assertEqual(search.search(store, "waffle")["total"], 1)
            self.assertEqual(store._conn().execute("SELECT COUNT(*) FROM meme_fts").fetchone()[0], 2)
        finally:
            store.close()

    def test_reopening_a_current_database_does_not_rebuild(self) -> None:
        Store(self.path).close()
        store = Store(self.path)
        try:
            before = store._conn().execute("SELECT COUNT(*) FROM meme_fts").fetchone()[0]
            store.close()
            store = Store(self.path)
            self.assertEqual(store._conn().execute("SELECT COUNT(*) FROM meme_fts").fetchone()[0], before)
        finally:
            store.close()


class IndexWriteTest(StoreTestCase):
    def test_an_update_writes_the_index_without_a_separate_delete(self) -> None:
        """One statement, because delete-then-insert loses the row on failure.

        The trace holds FTS5's own internal statements too, so the check is on
        the statements the store itself sends.
        """
        self.put(id="M1", title="a distinctive walrus", ocr="walrus")
        seen: list[str] = []
        conn = self.store._conn()
        conn.set_trace_callback(seen.append)
        try:
            self.put(id="M1", title="a different headline", smiles=11)
        finally:
            conn.set_trace_callback(None)
        writes = [sql.strip() for sql in seen if "meme_fts" in sql.lower() and not sql.strip().startswith("--")]
        deletes = [sql for sql in writes if sql.upper().startswith("DELETE FROM MEME_FTS")]
        self.assertEqual(deletes, [], "the index must never be cleared before it is refilled")
        self.assertTrue(any(sql.upper().startswith("INSERT OR REPLACE INTO MEME_FTS") for sql in writes))
        self.assertEqual(search.search(self.store, "headline")["total"], 1)
        self.assertEqual(search.search(self.store, "walrus")["total"], 0)

    def test_a_failed_index_write_keeps_the_previous_entry(self) -> None:
        """Make the insert fail, then prove the entry is still in the index.

        The index is swapped for a plain table holding the same row, with a
        trigger that aborts every insert. A delete-then-insert write removes the
        row and then dies, so the meme stops matching. A single-statement write
        dies before touching anything.
        """
        self.put(id="M1", title="a distinctive walrus", ocr="walrus")
        conn = self.store._conn()
        conn.execute("ALTER TABLE meme_fts RENAME TO meme_fts_backup")
        conn.execute(
            "CREATE TABLE meme_fts("
            "id TEXT, title TEXT, caption TEXT, description TEXT, ocr TEXT, tags TEXT)"
        )
        conn.execute("INSERT INTO meme_fts SELECT id, title, caption, description, ocr, tags FROM meme_fts_backup")
        conn.execute(
            "CREATE TRIGGER meme_fts_reject BEFORE INSERT ON meme_fts "
            "BEGIN SELECT RAISE(ABORT, 'index write refused'); END"
        )
        conn.commit()
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                self.store.upsert_meme(
                    records.meme_record(item(id="M1", title="a different headline")), source="test"
                )
            rows = conn.execute("SELECT COUNT(*) FROM meme_fts WHERE id = 'M1'").fetchone()[0]
            self.assertEqual(rows, 1, "a failed insert must not have removed the entry first")
        finally:
            conn.rollback()
            conn.execute("DROP TRIGGER meme_fts_reject")
            conn.execute("DROP TABLE meme_fts")
            conn.execute("ALTER TABLE meme_fts_backup RENAME TO meme_fts")
            conn.commit()


if __name__ == "__main__":
    unittest.main()

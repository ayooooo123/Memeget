"""Tests for record building. Pure functions, so the exact shapes are pinned."""

from __future__ import annotations

import unittest

from ifunny import records


def item(**overrides) -> dict:
    base = {
        "id": "Vvwhkh8qD",
        "link": "https://ifunny.co/picture/Vvwhkh8qD",
        "canonical": "https://ifunny.co/picture/when-people-who-waited-Vvwhkh8qD",
        "url": "https://img.getfn.io/images/" + "61016d724d955c70033b9a8dd85d2cdb6e128fef606bfda9b1d51deeeea3b0e6" + "_1.jpg",
        "type": "picture",
        "title": "When people who waited 13 years for GTA 6",
        "captionText": "",
        "captionBottomText": "",
        "ocr": "When people who waited 13 years",
        "tags": ["gtaiv", "years", "videogames", "gaming", "memesdaily"],
        "smiles": 5,
        "comments": 3,
        "created": 1795341793,
        "published": 1795341793,
        "creator": {"id": "53da", "nick": "ExamplePoster", "profileUrl": "/user/ExamplePoster"},
        "size": {"w": 634, "h": 556},
        "thumb": {"m": "https://imageproxy.getfn.io/crop:square/x_1.jpg"},
        "isFeatured": True,
        "republished": 0,
        "risk": 1,
    }
    base.update(overrides)
    return base


class MimeRecordTest(unittest.TestCase):
    def test_fields_map_one_to_one(self) -> None:
        record = records.meme_record(item(), origin={"route": "PageTag", "path": "/tags/gaming"})
        self.assertEqual(record["schema"], "ifunny.meme/1")
        self.assertEqual(record["id"], "Vvwhkh8qD")
        self.assertEqual(record["media_type"], "picture")
        self.assertEqual(record["creator"]["nick"], "ExamplePoster")
        self.assertEqual(record["size"], {"w": 634, "h": 556})
        self.assertEqual(record["origin"], {"route": "PageTag", "path": "/tags/gaming"})
        self.assertEqual(record["tags"], ["gtaiv", "years", "videogames", "gaming", "memesdaily"])

    def test_fingerprint_comes_from_the_cdn_path(self) -> None:
        record = records.meme_record(item())
        self.assertEqual(record["media_fingerprint"], "61016d724d955c70033b9a8dd85d2cdb6e128fef606bfda9b1d51deeeea3b0e6")

    def test_fingerprint_falls_back_to_a_url_hash(self) -> None:
        record = records.meme_record(item(url="https://example.test/a.jpg"))
        self.assertEqual(len(record["media_fingerprint"]), 32)
        self.assertTrue(record["media_fingerprint"].isalnum())

    def test_missing_id_is_dropped(self) -> None:
        self.assertIsNone(records.meme_record({"title": "no id"}))
        self.assertIsNone(records.meme_record(None))

    def test_the_largest_still_is_kept_as_the_poster(self) -> None:
        # thumb.m is 160 px, too small to train on; thumb.xl is 640 px.
        small = "https://imageproxy.getfn.io/crop:square,resize:160x/images/a_3.jpg"
        large = "https://imageproxy.getfn.io/resize:640x/images/a_3.jpg"
        record = records.meme_record(item(thumb={"m": small, "xl": large}))
        self.assertEqual(record["thumb"], small)
        self.assertEqual(record["poster"], large)

    def test_a_missing_xl_falls_back_to_the_larger_names(self) -> None:
        og = "https://imageproxy.getfn.io/resize:640x/images/b_3.jpg"
        record = records.meme_record(item(thumb={"m": "small", "og": og}))
        self.assertEqual(record["poster"], og)

    def test_no_thumb_means_no_poster(self) -> None:
        record = records.meme_record(item(thumb=None))
        self.assertEqual(record["poster"], "")


    def test_an_unlisted_media_type_is_kept_verbatim(self) -> None:
        # The site may add a media type; keeping the raw word is more useful to a
        # caller than flattening it to "unknown", and costs nothing.
        self.assertEqual(records.meme_record(item(type="Hologram"))["media_type"], "hologram")

    def test_empty_title_falls_back_to_fixed_title(self) -> None:
        record = records.meme_record(item(title="", fixedTitle="Fixed"))
        self.assertEqual(record["title"], "Fixed")

    def test_string_counts_are_parsed(self) -> None:
        record = records.meme_record(item(smiles="12", comments="7"))
        self.assertEqual(record["smiles"], 12)
        self.assertEqual(record["comment_count"], 7)

    def test_malformed_creator_and_size(self) -> None:
        record = records.meme_record(item(creator="nope", size=[1, 2]))
        self.assertEqual(record["creator"], {"id": "", "nick": "", "profile_url": ""})
        self.assertEqual(record["size"], {"w": 0, "h": 0})


class TagTest(unittest.TestCase):
    def test_normalization(self) -> None:
        self.assertEqual(records.normalize_tag("  #GTAIV "), "gtaiv")
        self.assertEqual(records.normalize_tag("Two   Words"), "two words")
        self.assertEqual(records.normalize_tag(None), "")

    def test_junk_is_dropped_and_order_kept(self) -> None:
        tags = records.usable_tags(["ok", "1", "!", "", None, "OK", "a", "gta6"])
        self.assertEqual(tags, ["ok", "gta6"])

    def test_non_list_is_empty(self) -> None:
        self.assertEqual(records.usable_tags("gtaiv"), [])
        self.assertEqual(records.usable_tags(None), [])


class MergeTest(unittest.TestCase):
    def test_counts_move_and_tags_add(self) -> None:
        older = records.meme_record(item(tags=["alpha", "beta"], smiles=5, comments=1))
        newer = records.meme_record(item(tags=["gamma"], smiles=9, comments=4))
        merged = records.merge_meme(older, newer)
        self.assertEqual(merged["smiles"], 9)
        self.assertEqual(merged["comment_count"], 4)
        self.assertEqual(sorted(merged["tags"]), ["alpha", "beta", "gamma"])

    def test_a_blank_field_does_not_erase_text(self) -> None:
        older = records.meme_record(item(ocr="written on the meme"))
        newer = records.meme_record(item(ocr=""))
        self.assertEqual(records.merge_meme(older, newer)["ocr"], "written on the meme")


class CommentRecordTest(unittest.TestCase):
    def test_api_shape(self) -> None:
        record = records.comment_record(
            {"id": "c1", "content_id": "m1", "text": "lmao", "nick": "someone", "smiles": 3, "date": 1700000000},
            content_id="m1",
        )
        self.assertEqual(record["schema"], "ifunny.comment/1")
        self.assertEqual(record["text"], "lmao")
        self.assertEqual(record["content_id"], "m1")
        self.assertEqual(record["smiles"], 3)

    def test_reply_flag(self) -> None:
        record = records.comment_record({"id": "c2", "text": "yes"}, content_id="m1", parent_id="c1")
        self.assertTrue(record["is_reply"])
        self.assertEqual(record["parent_id"], "c1")
        self.assertEqual(record["reply_count"], 0)

    def test_parent_comm_id_and_reply_count(self) -> None:
        top = records.comment_record(
            {"id": "c1", "text": "sauce?", "num": {"smiles": 12, "replies": 4}, "is_reply": False},
            content_id="m1",
        )
        self.assertFalse(top["is_reply"])
        self.assertEqual(top["parent_id"], "")
        self.assertEqual(top["reply_count"], 4)

        reply = records.comment_record(
            {"id": "c2", "text": "JoJo", "parent_comm_id": "c1", "num": {"smiles": 7, "replies": 1}},
            content_id="m1",
        )
        self.assertTrue(reply["is_reply"])
        self.assertEqual(reply["parent_id"], "c1")
        self.assertEqual(reply["reply_count"], 1)

        # Explicit parent_id takes precedence over parent_comm_id.
        explicit = records.comment_record(
            {"id": "c3", "text": "nested", "parent_id": "p_explicit", "parent_comm_id": "p_comm"},
            content_id="m1",
        )
        self.assertEqual(explicit["parent_id"], "p_explicit")
        self.assertTrue(explicit["is_reply"])

    def test_no_id_is_dropped(self) -> None:
        self.assertIsNone(records.comment_record({"text": "orphan"}, content_id="m1"))


if __name__ == "__main__":
    unittest.main()

import json

import numpy as np
import pytest

import build
import corpus
import vocab as vocab_mod


def rec(i, tags, split="train", source="src"):
    return corpus.Record(id=f"{source}:{i:04d}", source=source, path=f"/data/{i}.jpg", labels=tuple(tags),
                         title="", ocr="", split=split, license_tier="research_local")


FILTERS = build.make_filters(meta=["daily posts", "site word"], nsfw=["flagged term"], drop=["in", "* (title"])
EMPTY_VOCAB = vocab_mod.build_vocab([], [])


def test_filters_match_compact_form_patterns_and_junk():
    assert FILTERS.classify("dailyposts") == "meta"
    assert FILTERS.classify("#Daily_Posts") == "meta"
    assert FILTERS.classify("flaggedterm") == "nsfw"
    assert FILTERS.classify("in") == "drop"
    assert FILTERS.classify("anime (title") == "drop"
    assert FILTERS.classify("2012") == "drop"
    assert FILTERS.classify("x") == "drop"
    assert FILTERS.classify("daily") is None
    assert FILTERS.classify("inside") is None


def test_shipped_filter_file_loads_and_classifies_basics():
    f = build.load_filters()
    assert f.classify("funnymemes") == "meta"
    assert f.classify("the new 10") == "meta"
    assert f.classify("people of 2012") == "meta"
    assert f.classify("fpy") == "meta"
    assert f.classify("fummymemes") == "meta"
    assert f.classify("octobermemes2026") == "meta"
    assert f.classify("musician (name") == "drop"
    assert f.classify("smallboi") == "nsfw"
    assert f.classify("frog") is None


def test_compact_and_plural_merge():
    recs = [rec(0, ["reaction image", "cats"]), rec(1, ["reactionimage", "cat"]), rec(2, ["reaction image"])]
    c = build.canonicalize(recs, EMPTY_VOCAB, FILTERS)
    assert c.tags == [("reaction image", "cat"), ("reaction image", "cat"), ("reaction image",)]
    assert c.surfaces["reaction image"] == {"reaction image", "reactionimage"}
    assert c.surfaces["cat"] == {"cat", "cats"}
    assert c.category["cat"] == "topic"


def test_plural_does_not_fold_without_singular_or_on_double_s_or_no_fold():
    f = build.make_filters(no_fold=["lens"])
    recs = [rec(0, ["dogs", "glass", "glas", "lens", "len"])]
    c = build.canonicalize(recs, EMPTY_VOCAB, f)
    assert c.tags == [("dogs", "glass", "glas", "lens", "len")]


def test_meta_removed_nsfw_kept_with_row_flag():
    recs = [rec(0, ["site word", "frog"]), rec(1, ["flagged term", "frog"]), rec(2, ["frog", "in"])]
    c = build.canonicalize(recs, EMPTY_VOCAB, FILTERS)
    assert c.tags == [("frog",), ("flagged term", "frog"), ("frog",)]
    assert c.nsfw == [False, True, False]
    assert c.nsfw_labels == {"flagged term"}
    assert c.raw_counts == {"total": 6, "meta": 1, "nsfw": 1, "drop": 1}


def test_identity_vocab_and_categories():
    v = vocab_mod.build_vocab([], [("Alpha Character", "character"), ("Some Show", "tv")])
    cats = build.prompt_categories([("Alpha Character", "character"), ("Some Show", "tv"), ("Happy", "emotion")])
    recs = [rec(0, ["alphacharacter", "some show", "happy", "zebra"])]
    c = build.canonicalize(recs, v, FILTERS, cats)
    assert c.tags == [("alpha character", "some show", "happy", "zebra")]
    assert c.category == {"alpha character": "character", "some show": "work", "happy": "emotion",
                          "zebra": "topic"}


def test_no_group_spans_splits_and_val_carve_is_deterministic():
    n = 400
    splits = ["eval" if i % 3 == 0 else "train" for i in range(n)]
    recs = [rec(i, ["x1"], split=splits[i]) for i in range(n)]
    groups = np.asarray([i // 4 * 4 for i in range(n)])  # groups of 4 mixing train and eval
    a = build.assign_splits(recs, groups, seed=1)
    assert a == build.assign_splits(recs, groups, seed=1)
    by_group = {}
    for g, s in zip(groups.tolist(), a):
        by_group.setdefault(g, set()).add(s)
    assert all(len(s) == 1 for s in by_group.values())
    counts = {s: a.count(s) for s in ("train", "val", "test")}
    assert all(counts[s] > 0 for s in counts)
    held = [g for g, s in by_group.items() if s != {"train"}]
    assert 0.25 < sum(by_group[g] == {"val"} for g in held) / len(held) < 0.75


def test_without_groups_train_rows_stay_train():
    recs = [rec(i, ["x1"], split="eval" if i % 2 else "train") for i in range(50)]
    a = build.assign_splits(recs, np.arange(50))
    assert [s == "train" for s in a] == [r.split == "train" for r in recs]


def test_label_space_min_train():
    rows = [{"split": "train", "tags": ["a", "b"]}, {"split": "train", "tags": ["a", "a"]},
            {"split": "test", "tags": ["b", "c"]}, {"split": "val", "tags": ["c"]}]
    assert build.build_label_space(rows, 2) == ["a"]
    assert build.build_label_space(rows, 1) == ["a", "b"]


def test_build_writes_contract_files(tmp_path):
    recs = [rec(i, ["frog", "flagged term", "site word"] if i < 3 else ["frog", "rare"], source=s)
            for i, s in enumerate(["s1", "s1", "s2", "s2", "s2"])]
    vj, rows, stats = build.build(recs, EMPTY_VOCAB, FILTERS, min_train=3)
    build.write(tmp_path, vj, rows)
    loaded = json.loads((tmp_path / "vocab.json").read_text())
    assert loaded["format"] == "memeget-tag-vocab" and loaded["version"] == 1
    assert [(l["label"], l["count"], l["flags"]) for l in loaded["labels"]] == [
        ("frog", {"s1": 2, "s2": 3}, []), ("flagged term", {"s1": 2, "s2": 1}, ["nsfw"])]
    lines = [json.loads(x) for x in (tmp_path / "manifest.jsonl").read_text().splitlines()]
    assert lines[0]["raw_tags"] == ["frog", "flagged term", "site word"]
    assert lines[0]["tags"] == ["frog", "flagged term"] and lines[0]["nsfw"] is True
    assert lines[4]["tags"] == ["frog"] and lines[4]["nsfw"] is False
    assert stats["raw_meta_share"] == pytest.approx(3 / 13)


def test_vocab_surfaces_exclude_held_out_only_aliases():
    # Forward case: "reaction image" in train, compact alias "reactionimage" ONLY in eval.
    recs = [
        rec(0, ["reaction image"], split="train", source="s1"),
        rec(1, ["reaction image"], split="train", source="s1"),
        rec(2, ["reactionimage"], split="eval", source="s1"),
    ]
    vj, rows, _ = build.build(recs, EMPTY_VOCAB, FILTERS, min_train=2)
    assert rows[2]["split"] in ("val", "test")
    assert rows[2]["tags"] == ["reaction image"]
    entry = next(e for e in vj["labels"] if e["label"] == "reaction image")
    assert entry["surfaces"] == ["reaction image"]
    assert "reactionimage" not in entry["surfaces"]


def test_canonical_name_and_folding_ignore_held_out_counts():
    # Reverse case: train has "reactionimage" x2, eval has "reaction image" x3.
    # Canonical spelling MUST come from train ("reactionimage"), not held-out majority ("reaction image").
    # Also test plural folding: train has "widgets" x2, eval has singular "widget" x3 -> must NOT fold
    # train's "widgets" onto held-out-only "widget".
    recs = [
        rec(0, ["reactionimage", "widgets"], split="train", source="s1"),
        rec(1, ["reactionimage", "widgets"], split="train", source="s1"),
        rec(2, ["reaction image", "widget"], split="eval", source="s1"),
        rec(3, ["reaction image", "widget"], split="eval", source="s1"),
        rec(4, ["reaction image", "widget"], split="eval", source="s1"),
    ]
    vj, rows, _ = build.build(recs, EMPTY_VOCAB, FILTERS, min_train=2)
    by_lab = {e["label"]: e for e in vj["labels"]}
    assert "reactionimage" in by_lab and "reaction image" not in by_lab
    assert by_lab["reactionimage"]["surfaces"] == ["reactionimage"]
    # Held-out rows with "reaction image" still resolve onto train canonical "reactionimage".
    assert all("reactionimage" in r["tags"] for r in rows[2:])
    assert "widgets" in by_lab and "widget" not in by_lab
    assert by_lab["widgets"]["surfaces"] == ["widgets"]


def test_ifunny_comments_join_every_post_of_an_image(tmp_path):
    (tmp_path / "media").mkdir()
    (tmp_path / "export").mkdir()
    manifest = [{"id": "p1", "media_path": "a.jpg"}, {"id": "p2", "media_path": "a.jpg"},
                {"id": "p3", "media_path": "b.jpg"}, {"id": "p1", "media_path": "a.jpg"}]
    comments = [{"content_id": "p1", "text": "low", "smiles": 1, "nick": "name1", "is_reply": False},
                {"content_id": "p2", "text": "high", "smiles": 9, "nick": "name2", "is_reply": True},
                {"content_id": "p1", "text": "  ", "smiles": 50},
                {"content_id": "zz", "text": "orphan", "smiles": 3}]
    (tmp_path / "media" / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in manifest) + "\n")
    (tmp_path / "export" / "comments.jsonl").write_text("\n".join(json.dumps(c) for c in comments) + "\n")
    got = build.load_ifunny_comments(tmp_path)
    assert got == {"a.jpg": [{"text": "high", "smiles": 9, "reply": True}, {"text": "low", "smiles": 1, "reply": False}]}
    assert build.load_ifunny_comments(tmp_path, max_per_image=1)["a.jpg"] == [{"text": "high", "smiles": 9, "reply": True}]

    recs = [corpus.Record(id="ifunny:p1", source="ifunny", path="/c/media/a.jpg", labels=("frog",), title="", ocr="",
                          split="train", license_tier="research_local"),
            rec(1, ["frog"], source="kym")]
    rows = build.build(recs, EMPTY_VOCAB, FILTERS, min_train=1, comments=got)[1]
    assert [c["text"] for c in rows[0]["comments"]] == ["high", "low"]
    assert rows[1]["comments"] == []


def test_dedupe_cross_source_merges_exact_basename_matches():
    kym_dup = corpus.Record(id="kym:1", source="kym", path="/kym/Meme_A.jpg", labels=("alpha", "beta"),
                            title="Meme A", ocr="", split="train", license_tier="research_local")
    bm_dup = corpus.Record(id="basedmemes:1", source="basedmemes", path="/bm/Meme_A.jpg",
                           labels=("beta", "gamma", "alpha"), title="", ocr="", split="eval",
                           license_tier="research_local")
    bm_unique = corpus.Record(id="basedmemes:2", source="basedmemes", path="/bm/unique123.webp",
                              labels=("delta",), title="", ocr="", split="train", license_tier="research_local")
    other = corpus.Record(id="ifunny:1", source="ifunny", path="/if/Meme_A.jpg", labels=("epsilon",),
                          title="", ocr="", split="train", license_tier="research_local")
    out, merged = build.dedupe_cross_source([bm_dup, kym_dup, bm_unique, other])
    assert merged == 1
    assert [r.id for r in out] == ["kym:1", "basedmemes:2", "ifunny:1"]
    assert out[0].source == "kym"
    assert out[0].title == "Meme A"
    assert out[0].split == "train"
    assert out[0].labels == ("alpha", "beta", "gamma")
    assert out[1].labels == ("delta",)
    assert out[2].labels == ("epsilon",)


def test_load_ifunny_creators_joins_and_handles_missing(tmp_path):
    assert build.load_ifunny_creators(tmp_path) == {}
    (tmp_path / "media").mkdir()
    (tmp_path / "export").mkdir()
    manifest = [
        {"id": "p1", "media_path": "sub/a.jpg"},
        {"id": "p2", "media_path": "sub/a.jpg"},
        {"id": "p3", "media_path": "b.jpg"},
    ]
    memes = [
        {"id": "p1", "creator": {"id": "u1", "nick": "creator_one"}},
        {"id": "p2", "creator": {"id": "u2", "nick": "creator_two"}},
        {"id": "p3", "creator": {"id": "", "nick": "empty_id"}},
    ]
    (tmp_path / "media" / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in manifest) + "\n")
    (tmp_path / "export" / "memes.jsonl").write_text("\n".join(json.dumps(r) for r in memes) + "\n")
    assert build.load_ifunny_creators(tmp_path) == {"a.jpg": ("u1", "creator_one")}


def _ifunny_rec(i, tags, split="train"):
    return corpus.Record(id=f"ifunny:{i:04d}", source="ifunny", path=f"/if/img_{i}.jpg", labels=tuple(tags),
                         title="", ocr="", split=split, license_tier="research_local")


def test_clean_creator_spam_rule1_vanity_vs_shared():
    recs = []
    splits = []
    creators = {}
    # Creator u1 uses vanity tag matching nick on 6 train rows + 1 test row (100% share -> dropped everywhere).
    for i in range(6):
        recs.append(_ifunny_rec(i, ["vanityuser", "cat"]))
        splits.append("train")
        creators[f"img_{i}.jpg"] = ("u1", "Vanity_User")
    recs.append(_ifunny_rec(6, ["vanityuser", "dog"], split="eval"))
    splits.append("test")
    creators["img_6.jpg"] = ("u1", "Vanity_User")
    # Creator u2 has nick "cars" and uses "cars" on 5 train rows, but u3 also uses "cars" on 3 train rows
    # (5/8 = 62.5% < 80% -> preserved).
    for i in range(7, 12):
        recs.append(_ifunny_rec(i, ["cars"]))
        splits.append("train")
        creators[f"img_{i}.jpg"] = ("u2", "cars")
    for i in range(12, 15):
        recs.append(_ifunny_rec(i, ["cars"]))
        splits.append("train")
        creators[f"img_{i}.jpg"] = ("u3", "other_user")

    cleaned, summary = build.clean_creator_spam(recs, splits, FILTERS, creators)
    assert summary["vanity_tags"] == 1
    assert summary["tag_instances_removed"] == 7
    assert all("vanityuser" not in r.labels for r in cleaned[:7])
    assert cleaned[6].labels == ("dog",)
    assert all(r.labels == ("cars",) for r in cleaned[7:15])


def test_clean_creator_spam_rule2_meta_dominated_bot():
    recs = []
    splits = []
    creators = {}
    # Bot u_bot: 40 train rows + 2 test rows, mostly meta tags + constant "celebrity" on every row.
    for i in range(42):
        recs.append(_ifunny_rec(i, ["daily posts", "site word", "celebrity"], split="train" if i < 40 else "eval"))
        splits.append("train" if i < 40 else "test")
        creators[f"img_{i}.jpg"] = ("u_bot", "bot_acc")
    # Normal user u_ok: uses "celebrity" genuinely.
    recs.append(_ifunny_rec(100, ["celebrity", "cat"]))
    splits.append("train")
    creators["img_100.jpg"] = ("u_ok", "normal_acc")

    cleaned, summary = build.clean_creator_spam(recs, splits, FILTERS, creators)
    assert summary["spam_pairs"] == 1
    assert summary["tag_instances_removed"] == 42
    assert all("celebrity" not in r.labels for r in cleaned[:42])
    assert cleaned[42].labels == ("celebrity", "cat")


def test_clean_creator_spam_rule3_visual_alignment():
    rng = np.random.default_rng(7)
    dim = 16
    recs = []
    splits = []
    creators = {}
    vecs = {}
    idx = 0

    def unit(v):
        v = np.asarray(v, dtype=np.float32)
        return v / np.linalg.norm(v)

    # 3 distinct visual directions for genuine topics t0, t1, t2.
    dirs = [np.eye(dim, dtype=np.float32)[k] for k in range(3)]
    noise_dir = np.eye(dim, dtype=np.float32)[8]

    # Genuine creators: 20 train rows per topic clustered around dirs[k].
    for k, tag in enumerate(("topic0", "topic1", "topic2")):
        for j in range(20):
            recs.append(_ifunny_rec(idx, [tag]))
            splits.append("train")
            creators[f"img_{idx}.jpg"] = (f"u_gen_{j % 4}", f"gen_{j % 4}")
            vecs[idx] = unit(dirs[k] + 0.05 * rng.normal(size=dim))
            idx += 1

    # Background random iFunny rows so rand_score is low.
    for j in range(60):
        recs.append(_ifunny_rec(idx, ["misc_bg"]))
        splits.append("train")
        creators[f"img_{idx}.jpg"] = (f"u_bg_{j % 5}", f"bg_{j % 5}")
        vecs[idx] = unit(rng.normal(size=dim))
        idx += 1

    # Coherent creator u_good: 35 train rows tagged topic0, visually aligned with dirs[0].
    good_start = idx
    for j in range(35):
        recs.append(_ifunny_rec(idx, ["topic0"]))
        splits.append("train")
        creators[f"img_{idx}.jpg"] = ("u_good", "good_creator")
        vecs[idx] = unit(dirs[0] + 0.05 * rng.normal(size=dim))
        idx += 1

    # Tag-stuffer u_spam: 35 train rows tagged topic0, topic1, topic2, AND unique_spam,
    # but all images point along orthogonal noise_dir -> all 3 unaligned -> triggers stripping of all heavy tags!
    spam_start = idx
    for j in range(35):
        recs.append(_ifunny_rec(idx, ["topic0", "topic1", "topic2", "unique_spam"]))
        splits.append("train")
        creators[f"img_{idx}.jpg"] = ("u_spam", "spam_creator")
        vecs[idx] = unit(noise_dir + 0.05 * rng.normal(size=dim))
        idx += 1

    cleaned, summary = build.clean_creator_spam(recs, splits, FILTERS, creators, embeddings=vecs, seed=0)
    assert summary["spam_pairs"] == 4
    # Coherent creator keeps topic0.
    assert all(r.labels == ("topic0",) for r in cleaned[good_start:spam_start])
    # Tag-stuffer has all 4 heavy tags stripped (rows kept even with empty labels).
    assert all(r.labels == () for r in cleaned[spam_start:])


def test_clean_creator_spam_fits_strictly_on_train():
    recs = []
    splits = []
    creators = {}
    # Vanity tag appears 10 times ONLY in test, 0 times in train -> must NOT trigger stripping.
    for i in range(10):
        recs.append(_ifunny_rec(i, ["testonlynick"], split="eval"))
        splits.append("test")
        creators[f"img_{i}.jpg"] = ("u_test", "testonlynick")
    # Meta-dominated bot has 45 rows ONLY in val -> must NOT trigger Rule 2.
    for i in range(10, 55):
        recs.append(_ifunny_rec(i, ["daily posts", "site word", "celebrity"], split="eval"))
        splits.append("val")
        creators[f"img_{i}.jpg"] = ("u_valbot", "valbot")

    cleaned, summary = build.clean_creator_spam(recs, splits, FILTERS, creators)
    assert summary == {"vanity_tags": 0, "spam_pairs": 0, "tag_instances_removed": 0}
    assert cleaned[0].labels == ("testonlynick",)
    assert cleaned[10].labels == ("daily posts", "site word", "celebrity")

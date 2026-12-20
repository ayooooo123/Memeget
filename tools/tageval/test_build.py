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

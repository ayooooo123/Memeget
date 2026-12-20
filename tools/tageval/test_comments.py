import json

import comments


def _vocab():
    return {
        "format": "memeget-tag-vocab",
        "version": 1,
        "labels": [
            {"label": "pokemon", "category": "work", "surfaces": ["pokemon", "pocket monsters"]},
            {"label": "cyberpunk 2077", "category": "work", "surfaces": ["cyberpunk 2077", "cp2077"]},
            {"label": "apple watch", "category": "brand", "surfaces": ["apple watch", "\uf8ff watch"]},
            {"label": "gamefreak", "category": "topic", "surfaces": ["gamefreak"]},
            {"label": "people", "category": "topic", "surfaces": ["people"]},
        ],
    }


def _cmt(text, smiles=5, reply=False):
    return {"text": text, "smiles": smiles, "reply": reply}


def test_sanitize_strips_urls_handles_emails_and_phones():
    raw = "Hey @user_name check https://ifunny.co/pic/123 or www.example.com mail a.b@test.org call 555-123-4567 please!"
    got = comments.sanitize_text(raw)
    assert got == "Hey check or mail call please!"
    assert "@" not in got
    assert "http" not in got
    assert "555" not in got
    assert comments.sanitize_text("https://ifunny.co/picture/abc123") == ""


def test_boilerplate_and_short_reactions_dropped_while_explicit_signals_survive():
    # Both "hell yeah brother" and "ai slop" appear across 5 distinct train memes -> both enter model.boilerplate.
    train_rows = [
        {"id": f"ifunny:t{i}", "split": "train", "group": i, "tags": [],
         "comments": [_cmt("hell yeah brother", smiles=10), _cmt("ai slop", smiles=8),
                      _cmt(f"some unique sentence {i} about nothing here")]}
        for i in range(5)
    ]
    model = comments.fit(train_rows, _vocab(), boilerplate_min_memes=5)
    assert "hell yeah brother" in model.boilerplate
    assert "ai slop" in model.boilerplate

    row = {
        "id": "ifunny:x1", "split": "test", "group": 99, "tags": ["original_poster_tag"],
        "comments": [
            _cmt("https://ifunny.co/picture/reaction1", smiles=50),      # 0: url_only
            _cmt("Hell yeah brother!", smiles=20),                       # 1: boilerplate -> dropped
            _cmt("nice", smiles=15),                                     # 2: short -> dropped
            _cmt("ai slop", smiles=12),                                  # 3: in boilerplate + short, explicit -> kept
            _cmt("Pokemon crystal is the best Pokemon game", smiles=9),  # 4: substantive
            _cmt("I still play Pokemon every weekend", smiles=4),        # 5: substantive
            _cmt("clearly AI generated trash", smiles=6),                # 6: second AI claim -> aggregated
        ],
    }
    rec = comments.extract_row(row, model, include_context=False)
    assert rec["dropped"] == {"url_only": 1, "boilerplate": 1, "short": 1}
    assert rec["n_raw_comments"] == 7 and rec["n_clean_comments"] == 4
    # Poster tags are never mutated or copied into rec["tags"].
    assert row["tags"] == ["original_poster_tag"]
    assert [t["label"] for t in rec["tags"]] == ["pokemon"]
    assert rec["tags"][0]["evidence"] == [4, 5]
    assert rec["tags"][0]["smiles"] == 13
    assert rec["signals"] == [{
        "kind": "ai_claim", "value": "ai_claim", "n_comments": 2, "smiles": 18, "evidence": [3, 6],
    }]


def test_default_output_leaks_zero_raw_comment_text():
    secret_prose = "SUPER_UNIQUE_COMMENTER_SENTENCE_9911"
    secret_handle = "@SecretHandle42"
    secret_sauce = "The Flying Nun Special Episode"
    row = {
        "id": "ifunny:leak1", "split": "test", "group": 1, "tags": ["poster_only"],
        "comments": [
            _cmt(f"Sauce: {secret_sauce} {secret_handle} {secret_prose}", smiles=40),
            _cmt(f"Pokemon mentioned! {secret_prose} check https://ifunny.co/p/xyz", smiles=30),
            _cmt(f"For context: {secret_prose} about Pokemon and Gamefreak", smiles=20),
            _cmt("It's called The Flying Nun and Pokemon fans love Gamefreak", smiles=10),
        ],
    }
    train_rows = [
        {"id": f"ifunny:tr{i}", "split": "train", "group": i + 10, "tags": [],
         "comments": [_cmt("Gamefreak really needs a bigger budget for this"),
                      _cmt("classic gamefreak move on the new release")]}
        for i in range(2)
    ] + [
        {"id": f"ifunny:bg{i}", "split": "train", "group": i + 100, "tags": [],
         "comments": [_cmt(f"ordinary background sentence number {i} with unrelated words here")]}
        for i in range(65)
    ]
    records, stats = comments.extract_dataset(train_rows + [row], _vocab(), include_context=False)
    by_id = {r["id"]: r for r in records}
    test_rec = by_id["ifunny:leak1"]
    blob = json.dumps(test_rec)

    assert "context" not in test_rec
    assert secret_prose not in blob
    assert secret_handle not in blob
    assert "SecretHandle42" not in blob
    assert secret_sauce not in blob
    assert "ifunny.co" not in blob
    assert stats["include_context"] is False
    # Closed-vocabulary extracted tags and integer evidence links are still present.
    extracted = {t["label"]: t for t in test_rec["tags"]}
    assert "pokemon" in extracted and extracted["pokemon"]["evidence"] == [1, 2, 3]
    assert "gamefreak" in extracted and extracted["gamefreak"]["evidence"] == [2, 3]

    # Opt-in include_context surfaces sanitized patterns & context, still with handles/URLs stripped.
    opt_records, _ = comments.extract_dataset(train_rows + [row], _vocab(), include_context=True)
    opt_rec = {r["id"]: r for r in opt_records}["ifunny:leak1"]
    opt_blob = json.dumps(opt_rec)
    assert secret_handle not in opt_blob and "SecretHandle42" not in opt_blob and "ifunny.co" not in opt_blob
    assert any(s["kind"] == "sauce" and secret_sauce in s["value"] for s in opt_rec["signals"])
    assert any(s["kind"] == "context" for s in opt_rec["signals"])
    assert len(opt_rec["context"]) == 4


def test_fit_uses_train_split_only_no_test_leakage():
    # "gamefreak" is bursty ONLY in test rows, never in train rows; "repeated_test_spam" repeats ONLY in test.
    train_rows = [
        {"id": f"ifunny:tr{i}", "split": "train", "group": i, "tags": [],
         "comments": [_cmt("ordinary train comment without any target terms")]}
        for i in range(10)
    ]
    test_rows = [
        {"id": f"ifunny:te{i}", "split": "test", "group": 100 + i, "tags": [],
         "comments": [
             _cmt("repeated test spam line here"),
             _cmt("gamefreak needs to fix the frame rate"),
             _cmt("yeah gamefreak dropped the ball again"),
         ]}
        for i in range(6)
    ]
    model = comments.fit(train_rows + test_rows, _vocab(), boilerplate_min_memes=5)
    assert "repeated test spam line here" not in model.boilerplate
    assert "gamefreak" not in model.lift

    # Because gamefreak is a topic (not identity) with train lift 0 < 30, it is NOT emitted from test-only leakage.
    rec = comments.extract_row(test_rows[0], model)
    assert rec["tags"] == []


def test_nonascii_shrunk_alias_rejected():
    # "\uf8ff watch" has 2 raw words but only 1 ASCII token ("watch") -> must not match ordinary "watch".
    train_rows = [
        {"id": "ifunny:t0", "split": "train", "group": 0, "tags": [],
         "comments": [_cmt("watch this funny clip right now"), _cmt("I love to watch cartoons all day")]}
    ]
    model = comments.fit(train_rows, _vocab())
    assert "watch" not in model.surf_by_n.get(1, {})
    assert "apple watch" in model.surf_by_n.get(2, {})
    rec = comments.extract_row(train_rows[0], model)
    assert rec["tags"] == []


def test_cli_writes_separate_artifact_without_touching_manifest(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "vocab.json").write_text(json.dumps(_vocab()), encoding="utf-8")
    manifest_rows = [
        {"id": "ifunny:1", "source": "ifunny", "split": "train", "group": 1, "tags": ["poster_tag"],
         "comments": [_cmt("Cyberpunk 2077 runs great now"), _cmt("Yeah CP2077 fixed almost everything")]},
        {"id": "kym:1", "source": "kym", "split": "test", "group": 2, "tags": ["kym_tag"], "comments": []},
    ]
    manifest_path = data_dir / "manifest.jsonl"
    original_manifest = "\n".join(json.dumps(r) for r in manifest_rows) + "\n"
    manifest_path.write_text(original_manifest, encoding="utf-8")

    out_path = tmp_path / "comment_intel.jsonl"
    rc = comments.main(["--data", str(data_dir), "--out", str(out_path)])
    assert rc == 0
    assert manifest_path.read_text(encoding="utf-8") == original_manifest
    out_rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(out_rows) == 1 and out_rows[0]["id"] == "ifunny:1"
    assert [t["label"] for t in out_rows[0]["tags"]] == ["cyberpunk 2077"]
    assert out_rows[0]["tags"][0]["evidence"] == [0, 1]
    assert "context" not in out_rows[0]


def test_fit_drops_test_only_vocab_aliases_when_train_raw_tags_present():
    # "test_only_alias" is in vocab.json surfaces (from test split) but never appears in train raw_tags,
    # whereas "cp2077" DOES appear in train raw_tags.
    vocab = {
        "format": "memeget-tag-vocab",
        "version": 1,
        "labels": [
            {"label": "cyberpunk 2077", "category": "work",
             "surfaces": ["cyberpunk 2077", "cp2077", "test_only_alias"]},
        ],
    }
    train_rows = [
        {"id": "ifunny:t0", "split": "train", "group": 0, "tags": ["cyberpunk 2077"],
         "raw_tags": ["cp2077"], "comments": [_cmt("cp2077 looks cool today")]},
    ]
    test_rows = [
        {"id": "ifunny:e0", "split": "test", "group": 1, "tags": ["cyberpunk 2077"],
         "raw_tags": ["test_only_alias"],
         "comments": [
             _cmt("this test_only_alias meme is wild"),
             _cmt("another test_only_alias sighting here"),
         ]},
        {"id": "ifunny:e1", "split": "test", "group": 2, "tags": ["cyberpunk 2077"],
         "raw_tags": ["cp2077"],
         "comments": [
             _cmt("playing cp2077 all weekend long"),
             _cmt("cp2077 patches fixed almost everything"),
         ]},
    ]
    model = comments.fit(train_rows + test_rows, vocab)
    assert "test only alias" not in model.surf_by_n.get(3, {})
    assert "cp2077" in model.surf_by_n.get(1, {})
    assert comments.extract_row(test_rows[0], model)["tags"] == []
    assert [t["label"] for t in comments.extract_row(test_rows[1], model)["tags"]] == ["cyberpunk 2077"]


def test_load_comments_by_post_groups_in_order_with_replies_and_split(tmp_path):
    export_path = tmp_path / "comments.jsonl"
    lines = [
        {"id": "c1", "content_id": "postA", "text": "top comment one", "smiles": 12, "is_reply": False, "split": ""},
        {"id": "c2", "content_id": "postB", "text": "   ", "smiles": 99, "is_reply": False, "split": "test"},
        {"id": "c3", "content_id": "postB", "text": "post B top comment", "smiles": 5, "is_reply": False, "split": "test"},
        {"id": "r1", "content_id": "postA", "text": "reply on post A", "smiles": 7, "is_reply": True, "split": "train"},
        {"id": "c4", "content_id": "", "text": "missing content id", "smiles": 3, "is_reply": False, "split": "train"},
    ]
    export_path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    rows = comments.load_comments_by_post(export_path)
    assert [r["id"] for r in rows] == ["ifunny:postA", "ifunny:postB"]
    assert rows[0]["split"] == "train" and rows[0]["group"] is None and rows[0]["tags"] == []
    assert rows[0]["comments"] == [
        {"text": "top comment one", "smiles": 12, "reply": False},
        {"text": "reply on post A", "smiles": 7, "reply": True},
    ]
    assert rows[1]["split"] == "test"
    assert rows[1]["comments"] == [{"text": "post B top comment", "smiles": 5, "reply": False}]


def test_per_post_train_only_fit_and_cli_with_replies(tmp_path, capsys):
    import pytest

    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_text(json.dumps(_vocab()), encoding="utf-8")
    export_path = tmp_path / "comments.jsonl"
    export_lines = [
        # Train post with ordinary text (no "gamefreak")
        *[{"id": f"tr{i}", "content_id": f"pTr{i}", "text": f"ordinary train discussion number {i}",
           "smiles": 1, "is_reply": False, "split": "train"} for i in range(10)],
        # Post 1 (test): top-level + reply both mention Cyberpunk 2077 / CP2077 -> reply contributes to tag!
        {"id": "c1", "content_id": "POST_1", "text": "Cyberpunk 2077 looks awesome now",
         "smiles": 15, "is_reply": False, "split": "test"},
        {"id": "r1", "content_id": "POST_1", "text": "yeah CP2077 really turned it around @secret_user",
         "smiles": 9, "is_reply": True, "split": "test"},
        # Post 2..7 (test): "gamefreak" appears ONLY in test posts -> must not leak into train lift
        *[{"id": f"te{i}a", "content_id": f"POST_GF_{i}", "text": "gamefreak really dropped the ball",
           "smiles": 4, "is_reply": False, "split": "test"} for i in range(6)],
        *[{"id": f"te{i}b", "content_id": f"POST_GF_{i}", "text": "classic gamefreak frame rate issue",
           "smiles": 3, "is_reply": True, "split": "test"} for i in range(6)],
    ]
    export_path.write_text("\n".join(json.dumps(x) for x in export_lines) + "\n", encoding="utf-8")

    # Missing --vocab exits 2.
    out_path = tmp_path / "post_intel.jsonl"
    with pytest.raises(SystemExit) as exc:
        comments.main(["--comments-export", str(export_path), "--out", str(out_path)])
    assert exc.value.code == 2

    rc = comments.main(["--comments-export", str(export_path), "--vocab", str(vocab_path), "--out", str(out_path)])
    assert rc == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["mode"] == "posts"
    assert stats["include_context"] is False

    out_rows = {r["id"]: r for r in (json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines())}
    assert "ifunny:POST_1" in out_rows
    p1 = out_rows["ifunny:POST_1"]
    assert [t["label"] for t in p1["tags"]] == ["cyberpunk 2077"]
    assert p1["tags"][0]["evidence"] == [0, 1]
    assert "context" not in p1
    assert "secret_user" not in json.dumps(p1)
    # Test-only bursty topic ("gamefreak") must not fire on test posts (no test leakage).
    assert out_rows["ifunny:POST_GF_0"]["tags"] == []


def test_per_post_mode_excludes_held_out_alias_via_build_vocab(tmp_path):
    # End-to-end leak check: build.py produces vocab.json with train-only surfaces, so even per-post mode
    # (where rows carry no raw_tags) never matches an alias that only appeared in val/test raw_tags.
    from types import SimpleNamespace
    import build as build_mod
    import corpus as corpus_mod
    import vocab as vocab_mod

    recs = [
        corpus_mod.Record(id="s1:0", source="s1", path="/data/0.jpg", labels=("cyberpunk",),
                          title="", ocr="", split="train", license_tier="research_local"),
        corpus_mod.Record(id="s1:1", source="s1", path="/data/1.jpg", labels=("cyberpunk",),
                          title="", ocr="", split="train", license_tier="research_local"),
        corpus_mod.Record(id="s1:2", source="s1", path="/data/2.jpg", labels=("cyberpunks",),
                          title="", ocr="", split="eval", license_tier="research_local"),
    ]
    filters = build_mod.make_filters(meta=[], nsfw=[], drop=[])
    v = vocab_mod.build_vocab([SimpleNamespace(name="cyberpunk", kind="work", aliases=())], [])
    vj, _, _ = build_mod.build(recs, v, filters, min_train=2)
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_text(json.dumps(vj), encoding="utf-8")

    export_path = tmp_path / "comments.jsonl"
    lines = [
        {"id": "c1", "content_id": "POST_HELD", "text": "cyberpunks are everywhere now",
         "smiles": 10, "is_reply": False, "split": "test"},
        {"id": "r1", "content_id": "POST_HELD", "text": "those cyberpunks look wild",
         "smiles": 8, "is_reply": True, "split": "test"},
        {"id": "c2", "content_id": "POST_TRAIN", "text": "cyberpunk looks great today",
         "smiles": 10, "is_reply": False, "split": "test"},
        {"id": "r2", "content_id": "POST_TRAIN", "text": "cyberpunk world design rules",
         "smiles": 8, "is_reply": True, "split": "test"},
    ]
    export_path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    out_path = tmp_path / "post_intel.jsonl"
    assert comments.main(["--comments-export", str(export_path), "--vocab", str(vocab_path),
                          "--out", str(out_path)]) == 0
    out_rows = {r["id"]: r for r in (json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines())}
    assert out_rows["ifunny:POST_HELD"]["tags"] == []
    assert [t["label"] for t in out_rows["ifunny:POST_TRAIN"]["tags"]] == ["cyberpunk"]


def test_reversed_split_canonical_spelling_does_not_leak_into_comments(tmp_path):
    # Reverse case end-to-end: train has "reactionimage" x2, eval has "reaction image" x3.
    # Neither build.py nor comments.py (manifest OR per-post mode) may adopt/match "reaction image".
    import build as build_mod
    import corpus as corpus_mod
    import vocab as vocab_mod

    recs = [
        corpus_mod.Record(id="s1:0", source="s1", path="/data/0.jpg", labels=("reactionimage",),
                          title="", ocr="", split="train", license_tier="research_local"),
        corpus_mod.Record(id="s1:1", source="s1", path="/data/1.jpg", labels=("reactionimage",),
                          title="", ocr="", split="train", license_tier="research_local"),
        corpus_mod.Record(id="s1:2", source="s1", path="/data/2.jpg", labels=("reaction image",),
                          title="", ocr="", split="eval", license_tier="research_local"),
        corpus_mod.Record(id="s1:3", source="s1", path="/data/3.jpg", labels=("reaction image",),
                          title="", ocr="", split="eval", license_tier="research_local"),
        corpus_mod.Record(id="s1:4", source="s1", path="/data/4.jpg", labels=("reaction image",),
                          title="", ocr="", split="eval", license_tier="research_local"),
    ]
    vj, _, _ = build_mod.build(recs, vocab_mod.build_vocab([], []), build_mod.make_filters(meta=[], nsfw=[], drop=[]),
                               min_train=2)
    assert [e["label"] for e in vj["labels"]] == ["reactionimage"]
    assert vj["labels"][0]["surfaces"] == ["reactionimage"]

    # Even if an older pre-fix vocab.json had label="reaction image" with surfaces=["reactionimage"],
    # comments.py must NOT inject unobserved `label` into surf_by_n.
    legacy_vocab = {
        "format": "memeget-tag-vocab",
        "version": 1,
        "labels": [{"label": "reaction image", "category": "topic", "surfaces": ["reactionimage"]}],
    }
    train_rows = [
        {"id": "ifunny:t0", "split": "train", "group": 0, "tags": ["reaction image"],
         "raw_tags": ["reactionimage"], "comments": [_cmt("reactionimage is good")]},
    ]
    m_per_post = comments.fit([], legacy_vocab)
    assert "reaction image" not in m_per_post.surf_by_n.get(2, {})
    assert "reactionimage" in m_per_post.surf_by_n.get(1, {})

    m_manifest = comments.fit(train_rows, legacy_vocab)
    assert "reaction image" not in m_manifest.surf_by_n.get(2, {})
    assert "reactionimage" in m_manifest.surf_by_n.get(1, {})

    # Per-post CLI with build.py vocab must not match held-out "reaction image".
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_text(json.dumps(vj), encoding="utf-8")
    export_path = tmp_path / "comments.jsonl"
    export_lines = [
        {"id": "c1", "content_id": "P_HELD", "text": "great reaction image right here",
         "smiles": 10, "is_reply": False, "split": "test"},
        {"id": "r1", "content_id": "P_HELD", "text": "classic reaction image honestly",
         "smiles": 8, "is_reply": True, "split": "test"},
    ]
    export_path.write_text("\n".join(json.dumps(x) for x in export_lines) + "\n", encoding="utf-8")
    out_path = tmp_path / "out.jsonl"
    assert comments.main(["--comments-export", str(export_path), "--vocab", str(vocab_path),
                          "--out", str(out_path), "--topic-min-lift", "0"]) == 0
    out_rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines()]
    assert out_rows[0]["tags"] == []


def test_diacritic_folding_matches_ascii_surface():
    train_rows = [
        {"id": "ifunny:t0", "split": "train", "group": 0, "tags": [],
         "comments": [_cmt("Pokémon Emerald is still a classic"), _cmt("I played Pokémon yesterday night")]},
    ]
    model = comments.fit(train_rows, _vocab())
    rec = comments.extract_row(train_rows[0], model)
    assert [t["label"] for t in rec["tags"]] == ["pokemon"]
    assert rec["tags"][0]["evidence"] == [0, 1]


def test_longest_match_span_consumption_prevents_subtoken_echoes():
    vocab = {
        "format": "memeget-tag-vocab",
        "version": 1,
        "labels": [
            {"label": "spider-man", "category": "work", "surfaces": ["spider-man", "spider man"]},
            {"label": "spider", "category": "topic", "surfaces": ["spider"]},
            {"label": "harry potter", "category": "work", "surfaces": ["harry potter"]},
            {"label": "harry", "category": "topic", "surfaces": ["harry"]},
        ],
    }
    row = {
        "id": "ifunny:span1", "split": "test", "group": 1, "tags": [],
        "comments": [
            _cmt("Spider Man was the best superhero movie"),
            _cmt("classic spider-man swing scene right there"),
            _cmt("Harry Potter books were huge growing up"),
            _cmt("this looks like a Harry Potter spell"),
        ],
    }
    model = comments.fit([], vocab, topic_min_lift=0.0)
    rec = comments.extract_row(row, model)
    assert sorted(t["label"] for t in rec["tags"]) == ["harry potter", "spider-man"]


def test_ambiguous_1w_prose_rejected_while_multiword_and_unambiguous_match():
    vocab = {
        "format": "memeget-tag-vocab",
        "version": 1,
        "labels": [
            {"label": "peter griffin", "category": "character", "surfaces": ["peter griffin", "peter"]},
            {"label": "tails the fox", "category": "character", "surfaces": ["tails the fox", "tails"]},
            {"label": "hurt", "category": "work", "surfaces": ["hurt"]},
            {"label": "frank", "category": "person", "surfaces": ["frank"]},
            {"label": "the legend of zelda", "category": "work", "surfaces": ["the legend of zelda", "zelda", "botw"]},
        ],
    }
    model = comments.fit([], vocab)
    ambiguous_row = {
        "id": "ifunny:amb1", "split": "test", "group": 1, "tags": [],
        "comments": [
            _cmt("to be frank peter hurt his tails chasing the dog"),
            _cmt("frank said peter and tails really hurt themselves"),
        ],
    }
    assert comments.extract_row(ambiguous_row, model)["tags"] == []

    clear_row = {
        "id": "ifunny:amb2", "split": "test", "group": 2, "tags": [],
        "comments": [
            _cmt("Peter Griffin and Tails the Fox playing BotW together"),
            _cmt("love Peter Griffin plus Tails the Fox in Zelda"),
        ],
    }
    rec = comments.extract_row(clear_row, model)
    assert sorted(t["label"] for t in rec["tags"]) == [
        "peter griffin", "tails the fox", "the legend of zelda",
    ]


def test_identity_min_lift_filters_high_df_low_lift_but_keeps_high_lift_and_rare():
    vocab = {
        "format": "memeget-tag-vocab",
        "version": 1,
        "labels": [
            {"label": "noisy entity", "category": "work", "surfaces": ["noisy entity"]},
            {"label": "bursty entity", "category": "work", "surfaces": ["bursty entity"]},
            {"label": "rare entity", "category": "character", "surfaces": ["rare entity"]},
        ],
    }
    # 210 train rows (>= 50 gate):
    # - "noisy entity" appears in 1 comment on 30 train memes (df=30 >= 25, multi_df=0 -> lift=0.0 < 25.0) -> rejected
    # - "bursty entity" appears in 2 comments on 5 train memes (df=5, multi_df=5 -> lift=42.0 >= 25.0) -> kept
    # - "rare entity" appears on 10 train memes (df=10 < 25, multi_df=0 -> lift=0.0) -> kept because df < 25
    train_rows = []
    for i in range(30):
        train_rows.append({
            "id": f"ifunny:noisy{i}", "split": "train", "group": i, "tags": [],
            "comments": [_cmt(f"mentioning noisy entity once in meme {i}")],
        })
    for i in range(5):
        train_rows.append({
            "id": f"ifunny:burst{i}", "split": "train", "group": 100 + i, "tags": [],
            "comments": [
                _cmt(f"bursty entity shows up first in meme {i}"),
                _cmt(f"yeah bursty entity shows up again in meme {i}"),
            ],
        })
    for i in range(10):
        train_rows.append({
            "id": f"ifunny:rare{i}", "split": "train", "group": 200 + i, "tags": [],
            "comments": [_cmt(f"rare entity appears once in meme {i}")],
        })
    for i in range(165):
        train_rows.append({
            "id": f"ifunny:bg{i}", "split": "train", "group": 300 + i, "tags": [],
            "comments": [_cmt(f"ordinary background discussion number {i} here")],
        })

    model = comments.fit(train_rows, vocab, top_stop_n=0, max_2w_df=1.0, identity_min_lift=25.0)
    assert model.lift["noisy entity"] == 0.0
    assert model.lift["bursty entity"] >= 25.0
    assert model.lift["rare entity"] == 0.0

    test_row = {
        "id": "ifunny:eval1", "split": "test", "group": 999, "tags": [],
        "comments": [
            _cmt("noisy entity and bursty entity and rare entity first"),
            _cmt("noisy entity and bursty entity and rare entity second"),
        ],
    }
    rec = comments.extract_row(test_row, model)
    assert sorted(t["label"] for t in rec["tags"]) == ["bursty entity", "rare entity"]

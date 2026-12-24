import copy
import hashlib

import numpy as np
import pytest

import fresh_holdout as fh


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _make_row(
    idx: int,
    *,
    row_id: str | None = None,
    known: bool = True,
    category: str = "actor_personality",
    row_slice: str = "standard",
    qid: str | None = None,
    entity_name: str | None = None,
    aliases: list[str] | None = None,
    mentioned_gold: list[str] | None = None,
    ocr_text: str = "",
    caption_text: str = "",
    watermark_text: str = "",
    sha256: str | None = None,
    phash: str | None = None,
    url: str | None = None,
) -> dict:
    rid = row_id or (f"wb2-fresh-k{idx:04d}" if known else f"wb2-fresh-u{idx:04d}")
    gold = (
        {
            "entity_id": qid or f"Q900{idx:03d}",
            "entity_name": entity_name or f"Synthetic Entity {idx}",
            "aliases": list(aliases or ()),
            "kind": "person",
            "realms": ["entertainment"],
        }
        if known
        else None
    )
    row = {
        "id": rid,
        "split": "fresh_test",
        "known": known,
        "category": category,
        "slice": row_slice,
        "gold": gold,
        "ocr_text": ocr_text,
        "caption_text": caption_text,
        "watermark_text": watermark_text,
        "image": f"images/{rid}.jpg",
        "image_sha256": sha256 or _sha(f"fresh-image-{rid}"),
        "image_phash": phash,
        "source": {
            "url": url or f"https://commons.wikimedia.org/wiki/File:Fresh_Sample_{rid}.jpg",
            "site": "wikimedia_commons",
            "license": "CC-BY-4.0",
            "title": f"Fresh Sample {rid}",
        },
    }
    if mentioned_gold is not None:
        row["mentioned_gold"] = mentioned_gold
    return row


def _clean_rows() -> list[dict]:
    return [
        _make_row(1, category="actor_personality", row_slice="standard", phash="0000000000000000"),
        _make_row(
            2,
            category="tech_founder_ceo",
            row_slice="context_cue",
            ocr_text="KEYNOTE 2025",
            phash="0f0f0f0f0f0f0f0f",
        ),
        _make_row(
            3,
            known=False,
            category="unknown",
            row_slice="standard",
            phash="f0f0f0f0f0f0f0f0",
        ),
    ]


def _forbidden_sets() -> tuple[set[str], set[str], set[str], list[int]]:
    wb1_qids = {"Q100001", "Q100002"}
    forbidden_sha = {_sha("wb1-img-1"), _sha("proto-img-2")}
    forbidden_urls = {"https://commons.wikimedia.org/wiki/File:WB1_Locked_Sample.jpg"}
    # Distant from clean row phashes (hamming >= 24 from 0x0, 0x0f0f..., 0xf0f0...)
    forbidden_phashes = [0xFFFFFFFFFFFFFFFF, 0xAAAAAAAAAAAAAAAA]
    return wb1_qids, forbidden_sha, forbidden_urls, forbidden_phashes


def test_validate_fresh_manifest_positive_control_passes():
    rows = _clean_rows()
    wb1_qids, forbidden_sha, forbidden_urls, forbidden_phashes = _forbidden_sets()

    summary = fh.validate_fresh_manifest(
        rows,
        wb1_qids=wb1_qids,
        forbidden_sha256=forbidden_sha,
        forbidden_urls=forbidden_urls,
        forbidden_phashes=forbidden_phashes,
        max_phash_hamming=8,
    )

    assert summary["total"] == 3
    assert summary["known"] == 2
    assert summary["unknown"] == 1
    assert summary["leak_hits"] == 0
    assert summary["by_category"] == {
        "actor_personality": 1,
        "tech_founder_ceo": 1,
        "unknown": 1,
    }
    assert summary["by_slice"] == {
        "context_cue": 1,
        "standard": 2,
    }


def test_validate_fresh_manifest_rejects_wb1_qid_leakage():
    rows = _clean_rows()
    wb1_qids, forbidden_sha, forbidden_urls, forbidden_phashes = _forbidden_sets()
    rows[0]["gold"]["entity_id"] = "q100001"  # lowercase still caught after normalization

    with pytest.raises(ValueError, match="WorldBench v1 QID leakage"):
        fh.validate_fresh_manifest(
            rows,
            wb1_qids=wb1_qids,
            forbidden_sha256=forbidden_sha,
            forbidden_urls=forbidden_urls,
            forbidden_phashes=forbidden_phashes,
        )


def test_validate_fresh_manifest_rejects_sha256_leakage():
    rows = _clean_rows()
    wb1_qids, forbidden_sha, forbidden_urls, forbidden_phashes = _forbidden_sets()
    rows[2]["image_sha256"] = _sha("wb1-img-1").upper()

    with pytest.raises(ValueError, match="SHA-256 leakage"):
        fh.validate_fresh_manifest(
            rows,
            wb1_qids=wb1_qids,
            forbidden_sha256=forbidden_sha,
            forbidden_urls=forbidden_urls,
            forbidden_phashes=forbidden_phashes,
        )


def test_validate_fresh_manifest_rejects_url_leakage_with_normalization():
    rows = _clean_rows()
    wb1_qids, forbidden_sha, forbidden_urls, forbidden_phashes = _forbidden_sets()
    rows[1]["source"]["url"] = "HTTPS://COMMONS.WIKIMEDIA.ORG/wiki/File:wb1%20locked%20sample.jpg/"

    with pytest.raises(ValueError, match="URL leakage"):
        fh.validate_fresh_manifest(
            rows,
            wb1_qids=wb1_qids,
            forbidden_sha256=forbidden_sha,
            forbidden_urls=forbidden_urls,
            forbidden_phashes=forbidden_phashes,
        )


def test_validate_fresh_manifest_rejects_phash_within_hamming_threshold_and_allows_distant():
    rows = _clean_rows()
    wb1_qids, forbidden_sha, forbidden_urls, _ = _forbidden_sets()

    # Exact distance 8 (0x00ff has 8 set bits) -> must fail closed.
    rows[0]["image_phash"] = "00000000000000ff"
    with pytest.raises(ValueError, match="pHash leakage"):
        fh.validate_fresh_manifest(
            rows,
            wb1_qids=wb1_qids,
            forbidden_sha256=forbidden_sha,
            forbidden_urls=forbidden_urls,
            forbidden_phashes=[0],
            max_phash_hamming=8,
        )

    # Distance 9 (0x01ff has 9 set bits) -> allowed.
    rows[0]["image_phash"] = "00000000000001ff"
    summary = fh.validate_fresh_manifest(
        rows,
        wb1_qids=wb1_qids,
        forbidden_sha256=forbidden_sha,
        forbidden_urls=forbidden_urls,
        forbidden_phashes=[0],
        max_phash_hamming=8,
    )
    assert summary["leak_hits"] == 0


def test_validate_fresh_manifest_fails_closed_on_empty_inputs_and_internal_duplicates():
    rows = _clean_rows()
    wb1_qids, forbidden_sha, forbidden_urls, forbidden_phashes = _forbidden_sets()

    with pytest.raises(ValueError, match="rows"):
        fh.validate_fresh_manifest(
            [],
            wb1_qids=wb1_qids,
            forbidden_sha256=forbidden_sha,
            forbidden_urls=forbidden_urls,
        )

    with pytest.raises(ValueError, match="wb1_qids"):
        fh.validate_fresh_manifest(
            rows,
            wb1_qids=set(),
            forbidden_sha256=forbidden_sha,
            forbidden_urls=forbidden_urls,
        )

    with pytest.raises(ValueError, match="forbidden_sha256"):
        fh.validate_fresh_manifest(
            rows,
            wb1_qids=wb1_qids,
            forbidden_sha256=set(),
            forbidden_urls=forbidden_urls,
        )

    dup_id_rows = copy.deepcopy(rows)
    dup_id_rows[1]["id"] = dup_id_rows[0]["id"]
    with pytest.raises(ValueError, match="Duplicate row id"):
        fh.validate_fresh_manifest(
            dup_id_rows,
            wb1_qids=wb1_qids,
            forbidden_sha256=forbidden_sha,
            forbidden_urls=forbidden_urls,
            forbidden_phashes=forbidden_phashes,
        )

    dup_sha_rows = copy.deepcopy(rows)
    dup_sha_rows[1]["image_sha256"] = dup_sha_rows[0]["image_sha256"]
    with pytest.raises(ValueError, match="Duplicate image_sha256"):
        fh.validate_fresh_manifest(
            dup_sha_rows,
            wb1_qids=wb1_qids,
            forbidden_sha256=forbidden_sha,
            forbidden_urls=forbidden_urls,
            forbidden_phashes=forbidden_phashes,
        )


def test_select_fresh_entities_disjoint_stratified_and_deterministic():
    wb1_qids = {"Q10", "Q11", "Q20"}
    catalog = [
        # Overlapping WorldBench v1 entries (must never be selected)
        {"qid": "Q10", "name": "Blocked Person A", "kind": "person", "sitelinks": 90, "enwiki": "Blocked_A", "description": "Very notable blocked person"},
        {"qid": "wd:Q11", "name": "Blocked Person B", "kind": "person", "sitelinks": 85, "enwiki": "Blocked_B", "description": "Another blocked person"},
        {"qid": "Q20", "name": "Blocked Work A", "kind": "work", "sitelinks": 80, "enwiki": "Blocked_W", "description": "Blocked film entry"},
        # High-notability fresh persons (band: sitelinks >= 20 + enwiki + rich desc)
        {"qid": "Q501", "name": "Fresh Person One", "kind": "person", "sitelinks": 35, "enwiki": "Fresh_P1", "description": "Contemporary stage actor and producer"},
        {"qid": "Q502", "name": "Fresh Person Two", "kind": "person", "sitelinks": 28, "enwiki": "Fresh_P2", "description": "Software founder and public speaker"},
        {"qid": "Q503", "name": "Fresh Person Three", "kind": "person", "sitelinks": 22, "enwiki": "Fresh_P3", "description": "Award-winning broadcast journalist"},
        # Low-notability fresh person (no enwiki, sparse description)
        {"qid": "Q504", "name": "Sparse Person Four", "kind": "person", "sitelinks": 1, "enwiki": None, "description": ""},
        # Fresh works
        {"qid": "Q601", "name": "Fresh Work One", "kind": "work", "sitelinks": 40, "enwiki": "Fresh_W1", "description": "Science fiction television drama series"},
        {"qid": "Q602", "name": "Fresh Work Two", "kind": "work", "sitelinks": 25, "enwiki": "Fresh_W2", "description": "Cooperative strategy video game"},
        {"qid": "Q603", "name": "Sparse Work Three", "kind": "work", "sitelinks": 0, "enwiki": None, "description": ""},
    ]

    targets = {"person": 2, "work": 2}
    run1 = fh.select_fresh_entities(catalog, wb1_qids=wb1_qids, per_kind_targets=targets, seed=707)
    run2 = fh.select_fresh_entities(
        list(reversed(catalog)), wb1_qids=wb1_qids, per_kind_targets=targets, seed=707
    )

    assert run1 == run2
    assert len(run1) == 4
    selected_qids = {fh.normalize_qid(item["qid"]) for item in run1}
    assert selected_qids.isdisjoint(wb1_qids)
    # Rich high-notability entries are preferred over sparse ones.
    assert "Q504" not in selected_qids
    assert "Q603" not in selected_qids
    assert sum(1 for item in run1 if item["kind"] == "person") == 2
    assert sum(1 for item in run1 if item["kind"] == "work") == 2


def test_build_caption_mismatch_traps_never_matches_depicted_gold_and_preserves_ocr():
    base_rows = [
        _make_row(
            1,
            qid="Q701",
            entity_name="Person Alpha",
            aliases=["Alpha One"],
            ocr_text="LIVE STUDIO FEED",
        ),
        _make_row(
            2,
            qid="Q702",
            entity_name="Person Beta",
            aliases=["Beta Prime"],
            ocr_text="BREAKOUT PANEL",
        ),
        _make_row(
            3,
            qid="Q703",
            entity_name="Person Gamma",
            aliases=[],
            ocr_text="",
        ),
    ]
    decoys = [
        {"qid": "Q701", "name": "Person Alpha", "aliases": ["Alpha One"]},
        {"qid": "Q702", "name": "Beta Prime", "aliases": ["Person Beta"]},  # alias collision with row 2
        {"qid": "Q799", "name": "Decoy North", "aliases": ["D. North"]},
    ]

    snapshot = copy.deepcopy(base_rows)
    traps1 = fh.build_caption_mismatch_traps(base_rows, decoys, count=3, seed=708)
    traps2 = fh.build_caption_mismatch_traps(base_rows, decoys, count=3, seed=708)

    assert base_rows == snapshot  # caller inputs are never mutated
    assert traps1 == traps2
    assert len(traps1) == 3

    seen_ids: set[str] = set()
    for trap in traps1:
        assert trap["id"] not in seen_ids
        seen_ids.add(trap["id"])
        assert trap["split"] == "fresh_test"
        assert trap["slice"] == "caption_mismatch"
        assert trap["category"] == "caption_mismatch_trap"
        assert len(trap["mentioned_gold"]) == 1
        decoy_name = trap["mentioned_gold"][0]
        assert decoy_name in trap["caption_text"]
        assert decoy_name not in trap["ocr_text"]
        assert not fh.gold_matches(decoy_name, trap["gold"])

    wb1_qids, forbidden_sha, forbidden_urls, forbidden_phashes = _forbidden_sets()
    summary = fh.validate_fresh_manifest(
        traps1,
        wb1_qids=wb1_qids,
        forbidden_sha256=forbidden_sha,
        forbidden_urls=forbidden_urls,
        forbidden_phashes=forbidden_phashes,
    )
    assert summary["leak_hits"] == 0
    assert summary["by_slice"] == {"caption_mismatch": 3}


def test_score_fresh_holdout_exact_metrics_and_stress_slices():
    entity_names = ["Entity A", "Entity B", "Entity C", "Entity D", "Entity E", "Entity F", "Decoy X"]
    entity_qids = ["Q901", "Q902", "Q903", "Q904", "Q905", "Q906", "Q999"]

    rows = [
        # 0: known, covered, top-1 hit, accepted -> correct_and_accepted
        _make_row(1, qid="Q901", entity_name="Entity A", category="actor_personality", row_slice="standard"),
        # 1: known, covered, top-5 hit (rank 3), accepted -> wrong accepted known
        _make_row(2, qid="Q902", entity_name="Entity B", category="actor_personality", row_slice="standard"),
        # 2: known, covered, top-1 hit, NOT accepted
        _make_row(3, qid="Q903", entity_name="Entity C", category="video_game", row_slice="context_cue"),
        # 3: known, NOT covered (Q988 not in catalog), not accepted
        _make_row(4, qid="Q988", entity_name="Missing Entity", category="video_game", row_slice="standard"),
        # 4: known caption_mismatch trap (PASS: decoy recalled in mentioned, NOT depicted top-1)
        _make_row(
            5,
            qid="Q904",
            entity_name="Entity D",
            category="caption_mismatch_trap",
            row_slice="caption_mismatch",
            mentioned_gold=["Decoy X"],
        ),
        # 5: known caption_mismatch trap (FAIL: decoy hijacked depicted top-1)
        _make_row(
            6,
            qid="Q905",
            entity_name="Entity E",
            category="caption_mismatch_trap",
            row_slice="caption_mismatch",
            mentioned_gold=["Decoy X"],
        ),
        # 6: unknown, accepted -> counts toward unknown_far & drags overall_precision
        _make_row(7, known=False, category="unknown", row_slice="standard"),
        # 7: unknown unsupported_abstention trap (PASS: abstained_person=True & accepted=False)
        _make_row(8, known=False, category="unsupported_abstention_trap", row_slice="unsupported_abstention"),
        # 8: unknown unsupported_abstention trap (FAIL: abstained_person=False)
        _make_row(9, known=False, category="unsupported_abstention_trap", row_slice="unsupported_abstention"),
    ]

    scores = np.array(
        [
            [0.95, 0.10, 0.05, 0.00, 0.00, 0.00, 0.00],  # row 0: top1=Entity A (hit1)
            [0.80, 0.50, 0.70, 0.10, 0.00, 0.00, 0.00],  # row 1: top1=Entity A, Entity B is rank 3 (hit5)
            [0.10, 0.20, 0.90, 0.00, 0.00, 0.00, 0.00],  # row 2: top1=Entity C (hit1)
            [0.40, 0.30, 0.20, 0.10, 0.00, 0.00, 0.00],  # row 3: uncovered miss
            [0.05, 0.05, 0.05, 0.88, 0.05, 0.05, 0.01],  # row 4: top1=Entity D (hit1)
            [0.05, 0.05, 0.05, 0.05, 0.10, 0.20, 0.85],  # row 5: top1=Decoy X, Entity E is rank 3 (hit5)
            [0.72, 0.10, 0.00, 0.00, 0.00, 0.00, 0.00],  # row 6: unknown accepted
            [0.10, 0.05, 0.00, 0.00, 0.00, 0.00, 0.00],  # row 7: unknown abstained
            [0.15, 0.10, 0.00, 0.00, 0.00, 0.00, 0.00],  # row 8: unknown rejected but not person-abstained
        ],
        dtype=np.float64,
    )
    accepted_mask = np.array([True, True, False, False, True, False, True, False, False], dtype=bool)
    depicted_top1_names = [
        "Entity A",
        "Entity A",
        "Entity C",
        "Entity A",
        "Entity D",
        "Decoy X",
        "Entity A",
        None,
        None,
    ]
    mentioned_lists = [[], [], [], [], ["Decoy X"], ["Decoy X"], [], [], []]
    abstained_person_mask = [False, False, False, False, False, False, False, True, False]

    metrics = fh.score_fresh_holdout(
        rows,
        scores,
        entity_names,
        accepted_mask,
        depicted_top1_names=depicted_top1_names,
        mentioned_lists=mentioned_lists,
        abstained_person_mask=abstained_person_mask,
        entity_qids=entity_qids,
    )

    assert "shuffled_control" not in metrics
    assert metrics["known_n"] == 6
    assert metrics["unknown_n"] == 3
    assert metrics["catalog_covered"] == 5
    assert metrics["catalog_coverage_rate"] == pytest.approx(5 / 6)

    assert metrics["top1_hits"] == 3
    assert metrics["top1"] == pytest.approx(3 / 6)
    assert metrics["top5_hits"] == 5
    assert metrics["top5"] == pytest.approx(5 / 6)
    assert metrics["top50_hits"] == 5
    assert metrics["top50"] == pytest.approx(5 / 6)

    assert metrics["accepted_known"] == 3
    assert metrics["accepted_known_rate"] == pytest.approx(3 / 6)
    assert metrics["correct_and_accepted"] == 2
    assert metrics["correct_and_accepted_rate"] == pytest.approx(2 / 6)
    assert metrics["known_precision"] == pytest.approx(2 / 3)

    assert metrics["unknown_accepted"] == 1
    assert metrics["unknown_far"] == pytest.approx(1 / 3)
    assert metrics["overall_precision"] == pytest.approx(2 / 4)

    assert metrics["by_category"]["actor_personality"] == {
        "total": 2,
        "covered": 2,
        "top1": pytest.approx(0.5),
        "top5": pytest.approx(1.0),
        "top50": pytest.approx(1.0),
    }
    assert metrics["by_category"]["video_game"] == {
        "total": 2,
        "covered": 1,
        "top1": pytest.approx(0.5),
        "top5": pytest.approx(0.5),
        "top50": pytest.approx(0.5),
    }
    assert metrics["caption_mismatch"] == {
        "total": 2,
        "mentioned_recalled": 2,
        "depicted_hijacked": 1,
        "separation_pass_rate": pytest.approx(0.5),
    }
    assert metrics["unsupported_abstention"] == {
        "total": 2,
        "abstained": 1,
        "abstention_rate": pytest.approx(0.5),
    }


def test_score_fresh_holdout_shuffle_seed_collapses_perfect_scorer():
    n = 30
    entity_names = [f"Synth Name {i}" for i in range(n)]
    entity_qids = [f"Q950{i:03d}" for i in range(n)]
    rows = [
        _make_row(i + 1, qid=entity_qids[i], entity_name=entity_names[i], category="public_figure")
        for i in range(n)
    ]
    scores = np.eye(n, dtype=np.float64)
    accepted_mask = np.ones(n, dtype=bool)
    snapshot = copy.deepcopy(rows)

    perfect = fh.score_fresh_holdout(
        rows, scores, entity_names, accepted_mask, entity_qids=entity_qids
    )
    assert perfect["top1"] == 1.0
    assert perfect["known_precision"] == 1.0
    assert perfect["overall_precision"] == 1.0

    shuffled1 = fh.score_fresh_holdout(
        rows, scores, entity_names, accepted_mask, entity_qids=entity_qids, shuffle_seed=42
    )
    shuffled2 = fh.score_fresh_holdout(
        rows, scores, entity_names, accepted_mask, entity_qids=entity_qids, shuffle_seed=42
    )

    assert rows == snapshot  # caller rows unchanged
    assert shuffled1 == shuffled2
    assert shuffled1["shuffled_control"] is True
    assert shuffled1["top1"] == 0.0
    assert shuffled1["known_precision"] == 0.0
    assert shuffled1["overall_precision"] == 0.0
    assert shuffled1["correct_and_accepted_rate"] == 0.0

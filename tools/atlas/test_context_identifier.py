"""Unit tests for context-based entity and person identification (no face models)."""
from __future__ import annotations

import numpy as np

import context_identifier as ci


def _sample_catalog() -> list[dict]:
    return [
        {
            "id": "wikidata:Q1001",
            "name": "Elena Vance",
            "kind": "person",
            "aliases": ["Vance"],
            "realms": ["sports", "tennis"],
        },
        {
            "id": "wikidata:Q1002",
            "name": "Marcus Cole",
            "kind": "person",
            "aliases": [],
            "realms": ["comedy", "podcasts"],
        },
        {
            "id": "wikidata:Q1003",
            "name": "Jane Doe",
            "kind": "person",
            "aliases": [],
            "realms": ["business", "technology"],
        },
        {
            "id": "wikidata:Q1004",
            "name": "Sam Patel",
            "kind": "person",
            "aliases": [],
            "realms": ["television", "comedy"],
        },
        {
            "id": "wikidata:Q1005",
            "name": "Alex Rivera",
            "kind": "person",
            "aliases": [],
            "realms": ["television", "comedy"],
        },
        {
            "id": "wikidata:Q1006",
            "name": "Jordan Lee",
            "kind": "person",
            "aliases": [],
            "realms": ["television", "comedy"],
        },
        {
            "id": "wikidata:Q2001",
            "name": "Harbor Podcast",
            "kind": "work",
            "aliases": ["The Harbor Podcast"],
            "realms": ["podcasts", "comedy"],
        },
        {
            "id": "wikidata:Q2002",
            "name": "Night Desk Show",
            "kind": "work",
            "aliases": [],
            "realms": ["television", "satire"],
        },
        {
            "id": "wikidata:Q3001",
            "name": "HBO",
            "kind": "brand",
            "aliases": ["Home Box Office"],
            "realms": ["television", "entertainment"],
        },
        {
            "id": "wikidata:Q3002",
            "name": "Fox",
            "kind": "brand",
            "aliases": [],
            "realms": ["broadcast"],
        },
        {
            "id": "wikidata:Q3003",
            "name": "ESPN+",
            "kind": "brand",
            "aliases": ["ESPN Plus"],
            "realms": ["sports", "streaming"],
        },
        {
            "id": "wikidata:Q3004",
            "name": "ESPN",
            "kind": "brand",
            "aliases": [],
            "realms": ["sports", "broadcast"],
        },
        {
            "id": "wikidata:Q4001",
            "name": "Pointing Reaction",
            "kind": "format",
            "aliases": [],
            "realms": ["memes", "reaction"],
        },
        {
            "id": "wikidata:Q4002",
            "name": "Distracted Walk",
            "kind": "format",
            "aliases": [],
            "realms": ["memes"],
        },
    ]


def _sample_graph(entities: list[dict]) -> ci.ContextGraph:
    # Mix bare "Q..." and "wikidata:Q..." keys intentionally to verify QID normalization.
    return ci.ContextGraph.from_dict(
        {
            "work_to_people": {
                "Q2001": ["wikidata:Q1002"],  # Unique host: Harbor Podcast -> Marcus Cole
                "wikidata:Q2002": ["Q1004", "Q1005", "Q1006"],  # Multi-cast show (3 people)
            },
            "work_to_brands": {
                "Q2002": ["Q3001"],  # Night Desk Show -> HBO
            },
            "brand_to_people": {
                "wikidata:Q3001": ["Q1003"],  # HBO -> Jane Doe (brand link only)
            },
            "template_to_people": {
                "Q4001": ["Q1002"],  # Pointing Reaction -> Marcus Cole (single person)
            },
            "template_to_works": {
                "Q4001": ["Q2001"],
            },
            "person_to_brands": {
                "Q1003": ["wikidata:Q3001"],
            },
        },
        entities,
    )


def test_caption_mismatch_keeps_named_person_out_of_depicted_and_context_people():
    entities = _sample_catalog()
    graph = _sample_graph(entities)
    # Full visual score was hijacked by Impact caption text naming Elena Vance;
    # caption-masked visual score collapses Elena Vance while leaving another scene neutral.
    full = np.full(len(entities), 0.04, dtype=np.float32)
    full[0] = 0.37  # Elena Vance (caption hijack)
    full[1] = 0.24  # Marcus Cole (pictured background figure, no context cue)

    masked = np.full(len(entities), 0.04, dtype=np.float32)
    masked[0] = 0.03  # Collapses once caption strip is masked
    masked[1] = 0.25

    res = ci.identify_with_context(
        full,
        entities,
        enabled=True,
        masked_visual_scores=masked,
        ocr_text="",
        caption_text="Elena Vance? The tennis champion?",
        context_graph=graph,
        top_k=5,
    )

    mentioned = {m["name"]: m["source"] for m in res["mentioned_entities"]}
    depicted_names = [d["name"] for d in res["depicted_entities"]]

    assert mentioned["Elena Vance"] == "caption"
    assert "Elena Vance" not in depicted_names
    assert res["context_people"] == []
    assert res["abstained_person"] is True
    assert res["abstain_reason"] == "caption_mention_only"
    assert 0 in res["suppressed_from_depicted"]


def test_watermark_only_identifies_brand_and_realms_but_abstains_on_person():
    entities = _sample_catalog()
    graph = _sample_graph(entities)
    scores = np.full(len(entities), 0.05, dtype=np.float32)
    scores[8] = 0.22  # HBO brand visual score

    res = ci.identify_with_context(
        scores,
        entities,
        enabled=True,
        ocr_text="HBO",
        watermark_text="HBO",
        context_graph=graph,
        top_k=3,
    )

    watermark_hits = res["context_cues"]["watermarks"]
    assert [w["name"] for w in watermark_hits] == ["HBO"]
    assert watermark_hits[0]["source"] == "watermark"
    assert res["depicted_entities"][0]["name"] == "HBO"
    assert "television" in res["inferred_realms"]
    assert "entertainment" in res["inferred_realms"]
    assert res["context_people"] == []
    assert res["abstained_person"] is True
    assert res["abstain_reason"] == "watermark_without_person_cue"
    # Even though HBO is linked to Jane Doe in brand_to_people, watermark alone adds 0 to persons.
    assert float(res["adjusted_scores"][2]) == float(scores[2])


def test_multi_cast_work_identifies_show_and_realms_but_abstains_on_person():
    entities = _sample_catalog()
    graph = _sample_graph(entities)
    scores = np.full(len(entities), 0.05, dtype=np.float32)
    scores[7] = 0.36  # Night Desk Show (3 cast members in work_to_people)
    scores[6] = 0.14  # Harbor Podcast (runner-up work; margin 0.22 >= 0.02)

    res = ci.identify_with_context(
        scores,
        entities,
        enabled=True,
        context_graph=graph,
        top_k=3,
    )

    assert res["depicted_entities"][0]["name"] == "Night Desk Show"
    assert "television" in res["inferred_realms"]
    assert "satire" in res["inferred_realms"]
    assert res["context_people"] == []
    assert res["abstained_person"] is True
    assert res["abstain_reason"] == "ambiguous_multi_person_work"
    for cast_idx in (3, 4, 5):
        assert float(res["adjusted_scores"][cast_idx]) == float(scores[cast_idx])


def test_unique_host_show_identifies_host_via_work_unique_host():
    entities = _sample_catalog()
    graph = _sample_graph(entities)
    scores = np.full(len(entities), 0.04, dtype=np.float32)
    scores[6] = 0.34  # Harbor Podcast (unique host: Marcus Cole)
    scores[7] = 0.12  # Night Desk Show
    scores[1] = 0.18  # Marcus Cole baseline visual score

    res = ci.identify_with_context(
        scores,
        entities,
        enabled=True,
        ocr_text="Harbor Podcast",
        context_graph=graph,
        top_k=4,
    )

    assert res["abstained_person"] is False
    assert res["abstain_reason"] is None
    assert len(res["context_people"]) == 1
    host = res["context_people"][0]
    assert host["name"] == "Marcus Cole"
    assert "work_unique_host" in host["evidence_chain"]
    assert host["boost"] > 0.0
    assert float(res["adjusted_scores"][1]) > float(scores[1])
    assert "podcasts" in res["inferred_realms"]


def test_meme_template_graph_identifies_single_linked_person():
    entities = _sample_catalog()
    graph = _sample_graph(entities)
    scores = np.full(len(entities), 0.04, dtype=np.float32)
    scores[12] = 0.38  # Pointing Reaction template (links uniquely to Marcus Cole)
    scores[13] = 0.15  # Distracted Walk template (margin 0.23 >= 0.03)
    scores[1] = 0.16   # Marcus Cole

    res = ci.identify_with_context(
        scores,
        entities,
        enabled=True,
        context_graph=graph,
        top_k=4,
    )

    assert res["abstained_person"] is False
    assert res["abstain_reason"] is None
    assert len(res["context_people"]) == 1
    hit = res["context_people"][0]
    assert hit["name"] == "Marcus Cole"
    assert "template_graph" in hit["evidence_chain"]
    assert float(res["adjusted_scores"][1]) > float(scores[1])


def test_chyron_plus_brand_watermark_corroborates_person_and_isolates_caption_mention():
    entities = _sample_catalog()
    graph = _sample_graph(entities)
    full = np.full(len(entities), 0.05, dtype=np.float32)
    full[0] = 0.35  # Elena Vance hijacked by caption
    full[2] = 0.19  # Jane Doe
    full[8] = 0.18  # HBO

    masked = np.full(len(entities), 0.05, dtype=np.float32)
    masked[0] = 0.03  # Elena Vance collapses under masking
    masked[2] = 0.18  # Jane Doe survives
    masked[8] = 0.18  # HBO survives

    res = ci.identify_with_context(
        full,
        entities,
        enabled=True,
        masked_visual_scores=masked,
        ocr_text="JANE DOE | CEO\nHBO",
        caption_text="When Elena Vance walks into the room",
        watermark_text="HBO",
        context_graph=graph,
        top_k=5,
    )

    assert res["abstained_person"] is False
    assert res["abstain_reason"] is None

    cp_by_name = {cp["name"]: cp for cp in res["context_people"]}
    assert "Jane Doe" in cp_by_name
    assert "chyron_corroborated" in cp_by_name["Jane Doe"]["evidence_chain"]
    assert "Elena Vance" not in cp_by_name

    depicted_names = [d["name"] for d in res["depicted_entities"]]
    assert "Jane Doe" in depicted_names
    assert "Elena Vance" not in depicted_names

    mentioned_by_name = {m["name"]: m["source"] for m in res["mentioned_entities"]}
    assert mentioned_by_name["Elena Vance"] == "caption"
    assert "Jane Doe" in mentioned_by_name
    assert "business" in res["inferred_realms"]
    assert "television" in res["inferred_realms"]


def test_unknown_image_with_zero_context_cues_adds_zero_delta_to_every_person():
    entities = _sample_catalog()
    graph = _sample_graph(entities)
    scores = np.linspace(0.02, 0.14, len(entities), dtype=np.float32)

    res = ci.identify_with_context(
        scores,
        entities,
        enabled=True,
        context_graph=graph,
        top_k=5,
    )

    assert res["context_people"] == []
    assert res["abstained_person"] is True
    assert res["abstain_reason"] == "no_context_cues"
    assert res["inferred_realms"] == []
    for pos, ent in enumerate(entities):
        if ent["kind"] == "person":
            assert float(res["adjusted_scores"][pos]) == float(scores[pos])
    assert np.array_equal(res["adjusted_scores"], scores)


def test_ocr_person_plus_graph_disambiguates_multi_cast_show_via_ocr_credits():
    entities = _sample_catalog()
    graph = _sample_graph(entities)
    scores = np.full(len(entities), 0.04, dtype=np.float32)
    scores[7] = 0.33  # Night Desk Show (3 cast members)
    scores[4] = 0.14  # Alex Rivera

    res = ci.identify_with_context(
        scores,
        entities,
        enabled=True,
        ocr_text="HBO\nNight Desk Show\nAlex Rivera",
        context_graph=graph,
        top_k=4,
    )

    assert res["abstained_person"] is False
    cp_names = {cp["name"]: cp["evidence_chain"] for cp in res["context_people"]}
    assert "Alex Rivera" in cp_names
    assert "ocr_person_plus_graph" in cp_names["Alex Rivera"]
    assert "Sam Patel" not in cp_names
    assert "Jordan Lee" not in cp_names


def test_chyron_pattern_in_caption_text_is_never_treated_as_ocr_chyron():
    entities = _sample_catalog()
    graph = _sample_graph(entities)
    scores = np.full(len(entities), 0.06, dtype=np.float32)
    scores[2] = 0.21  # Jane Doe

    res = ci.identify_with_context(
        scores,
        entities,
        enabled=True,
        ocr_text="",
        caption_text="JANE DOE | CEO",
        context_graph=graph,
        top_k=3,
    )

    assert res["context_cues"]["chyron_people"] == []
    assert res["context_people"] == []
    assert res["abstained_person"] is True
    assert res["abstain_reason"] == "caption_mention_only"
    assert "Jane Doe" not in [d["name"] for d in res["depicted_entities"]]


def test_watermark_and_chyron_extractors_handle_edge_cases():
    entities = _sample_catalog()

    # Lowercase prose, short noun phrases, and ALL-CAPS Impact captions containing "fox"
    # must NOT trigger a Fox brand watermark.
    assert ci.extract_watermarks("the quick brown fox jumped", "", entities) == []
    assert ci.extract_watermarks("the fox", "", entities) == []
    assert ci.extract_watermarks("WHAT DOES THE FOX SAY", "", entities) == []

    # Uppercase standalone/modifier broadcast bug and plus-brand watermark match cleanly
    # without cross-matching ESPN and ESPN+.
    wm_hits = ci.extract_watermarks("LIVE\nFOX\nESPN+", "", entities)
    assert {w["name"] for w in wm_hits} == {"Fox", "ESPN+"}
    assert all(w["source"] == "ocr_watermark" for w in wm_hits)
    assert [w["name"] for w in ci.extract_watermarks("ESPN", "", entities)] == ["ESPN"]
    assert [w["name"] for w in ci.extract_watermarks("", "ESPN+", entities)] == ["ESPN+"]
    assert [w["name"] for w in ci.extract_watermarks("", "ESPN", entities)] == ["ESPN"]
    assert [w["name"] for w in ci.extract_watermarks("FOX LIVE", "", entities)] == ["Fox"]

    # Standalone multi-word name + role cue elsewhere in OCR triggers standalone_role_cue.
    chyron_hits = ci.extract_chyron_people("BREAKING INTERVIEW\nJane Doe\nFounder & CEO", entities)
    assert len(chyron_hits) == 1
    assert chyron_hits[0]["name"] == "Jane Doe"
    assert chyron_hits[0]["pattern"] == "standalone_role_cue"
    assert chyron_hits[0]["source"] == "ocr_chyron"

    # Credit patterns match cleanly.
    credit_hits = ci.extract_chyron_people(
        "HOST: Sam Patel\nGUEST: Alex Rivera\nSTARRING Jordan Lee", entities
    )
    patterns = {h["name"]: h["pattern"] for h in credit_hits}
    assert patterns == {
        "Sam Patel": "host_label",
        "Alex Rivera": "guest_label",
        "Jordan Lee": "starring_credit",
    }

    # Empty graph constructs cleanly and safely.
    empty = ci.ContextGraph.empty()
    assert empty.work_to_people == {}
    assert empty.person_to_brands == {}


def test_person_to_works_alone_never_invents_unique_host():
    entities = _sample_catalog()
    # Only person_to_works is populated for Night Desk Show (no work_to_people entry).
    # Chain B must NOT treat the single catalogued cast member as a unique host.
    graph = ci.ContextGraph.from_dict(
        {"person_to_works": {"Q1004": ["Q2002"]}},
        entities,
    )
    scores = np.full(len(entities), 0.04, dtype=np.float32)
    scores[7] = 0.36  # Night Desk Show
    scores[6] = 0.12  # Harbor Podcast

    res = ci.identify_with_context(
        scores,
        entities,
        enabled=True,
        context_graph=graph,
        top_k=3,
    )

    assert graph.work_to_people == {}
    assert res["context_people"] == []
    assert res["abstained_person"] is True
    assert float(res["adjusted_scores"][3]) == float(scores[3])


def test_large_catalog_repeated_queries_fast_and_exact_tiebreak():
    import time

    base = _sample_catalog()
    extra = [
        {"id": f"wikidata:Q9{i:04d}", "name": f"Filler Person {i}", "kind": "person", "aliases": [], "realms": ["media"]}
        for i in range(3000)
    ]
    entities = base + extra
    alias_idx = ci.build_alias_index(entities)
    graph = _sample_graph(entities)
    scores = np.full(len(entities), 0.05, dtype=np.float32)
    scores[2] = 0.25  # Jane Doe
    scores[10] = 0.25  # Equal tie with higher index
    scores[7] = 0.22  # Night Desk Show (brand HBO)

    # Warm one call to populate identity-keyed caches, then time 20 queries
    first = ci.identify_with_context(
        scores,
        entities,
        enabled=True,
        ocr_text="JANE DOE | HOST\nHBO",
        watermark_text="HBO",
        context_graph=graph,
        alias_index=alias_idx,
        top_k=5,
    )
    t0 = time.perf_counter()
    for _ in range(20):
        res = ci.identify_with_context(
            scores,
            entities,
            enabled=True,
            ocr_text="JANE DOE | HOST\nHBO",
            watermark_text="HBO",
            context_graph=graph,
            alias_index=alias_idx,
            top_k=5,
        )
    elapsed = time.perf_counter() - t0
    assert first["depicted_entities"][0]["name"] == "Jane Doe"
    assert res["depicted_entities"][0]["name"] == "Jane Doe"
    assert res["abstained_person"] is False
    # Exact tie-break on equal visual scores outside boosted entity
    plain_scores = np.full(len(entities), 0.10, dtype=np.float32)
    plain_scores[4] = 0.30
    plain_scores[20] = 0.30
    plain = ci.identify_with_context(
        plain_scores,
        entities,
        enabled=True,
        context_graph=graph,
        alias_index=alias_idx,
        top_k=2,
    )
    assert [d["index"] for d in plain["depicted_entities"]] == [4, 20]
    assert elapsed < 2.0, f"20 queries on 3010-entity catalog took {elapsed:.2f}s (expected < 2.0s)"


def test_identify_with_context_defaults_to_off_preserving_step6_baseline():
    assert ci.DEFAULT_CONTEXT_IDENTIFICATION_ENABLED is False

    entities = _sample_catalog()
    graph = _sample_graph(entities)
    scores = np.full(len(entities), 0.04, dtype=np.float32)
    scores[0] = 0.37  # Elena Vance (argmax)
    scores[1] = 0.24  # Marcus Cole

    masked = np.full(len(entities), 0.04, dtype=np.float32)
    masked[0] = 0.03
    masked[1] = 0.25

    res = ci.identify_with_context(
        scores,
        entities,
        masked_visual_scores=masked,
        caption_text="Elena Vance? The tennis champion?",
        ocr_text="JANE DOE | CEO\nHBO",
        watermark_text="HBO",
        context_graph=graph,
        top_k=5,
    )

    assert res["abstained_person"] is False
    assert res["abstain_reason"] == "disabled_default_off"
    assert res["mentioned_entities"] == []
    assert res["suppressed_from_depicted"] == []
    assert np.array_equal(res["adjusted_scores"], scores)
    assert res["depicted_entities"][0]["index"] == int(np.argmax(scores))
    assert res["depicted_entities"][0]["name"] == "Elena Vance"

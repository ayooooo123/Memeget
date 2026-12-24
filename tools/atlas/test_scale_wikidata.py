from wikidata import Entry
import scale_prototypes
import scale_wikidata as sw


def _entry(qid, name, kind, aliases=(), desc=""):
    return Entry(
        qid=qid,
        name=name,
        aliases=tuple(aliases),
        description=desc,
        kind=kind,
        year=None,
        based_on=(),
        kym_id=None,
        kym_slug=None,
        image=None,
        enwiki=None,
        license="CC0",
    )


def test_parse_entities_keeps_english_metadata_and_drops_missing():
    entities = {
        "Q1": {
            "labels": {"en": {"value": " Alpha "}},
            "descriptions": {"en": {"value": " An entity "}},
            "aliases": {"en": [{"value": "Alpha"}, {"value": "A1"}, {"value": "A1"}]},
        },
        "Q2": {"missing": ""},
        "Q3": {"labels": {}},
    }
    out = sw.parse_entities(entities, "person")
    assert len(out) == 1
    assert out[0].qid == "Q1"
    assert out[0].name == "Alpha"
    assert out[0].aliases == ("A1",)
    assert out[0].description == "An entity"
    assert out[0].license == "CC0"


def test_merge_entries_prefers_higher_priority_kind_and_more_aliases():
    merged = sw.merge_entries(
        [
            _entry("Q2", "Beta", "brand", aliases=("B",)),
            _entry("Q2", "Beta", "person", aliases=("B", "B2")),
            _entry("Q1", "Alpha", "work"),
            _entry("Q1", "Alpha", "format"),
        ]
    )
    assert [e.qid for e in merged] == ["Q1", "Q2"]
    q2 = next(e for e in merged if e.qid == "Q2")
    assert q2.kind == "person"
    assert q2.aliases == ("B", "B2")
    assert next(e for e in merged if e.qid == "Q1").kind == "work"


def test_normalize_work_kinds_uses_clean_class_map():
    fmt = _entry("Q3", "Sample Film", "format")
    other = _entry("Q4", "Sample Person", "format")
    out = sw.normalize_work_kinds([fmt, other], {"Q3": ["Q11424"], "Q4": ["Q5"]})
    assert [e.kind for e in out] == ["work", "format"]


def test_prompt_styles_are_kind_specific_and_ignore_missing_description():
    person = _entry("Q1", "Sample Person", "person")
    work = _entry("Q2", "Sample Work", "work")
    assert scale_prototypes.prompt_for(person, "simple") == "a photo of Sample Person"
    assert "fictional character" in scale_prototypes.prompt_for(_entry("Q3", "Hero", "character"), "kind")
    assert scale_prototypes.prompt_for(work, "kind") == "a poster or cover of Sample Work"


def test_description_prompt_uses_clean_wikidata_description_with_kind_fallback():
    described = _entry("Q1", "Sample Person", "person", desc="American actor (born 1970)")
    empty = _entry("Q2", "Sample Character", "character", desc="  ")
    assert scale_prototypes.prompt_for(described, "desc") == "Sample Person, American actor (born 1970)"
    assert scale_prototypes.prompt_for(empty, "desc") == "a photo of Sample Character, a fictional character"


def test_rank_qid_rows_orders_by_sitelinks_then_numeric_qid():
    rows = [("Q9", 5), ("Q100", 5), ("Q20", 5), ("Q2", 9), ("Q2", 10)]
    assert sw.rank_qid_rows(rows, 3) == ["Q2", "Q9", "Q20"]
    assert sw.rank_qid_rows(rows, 10) == ["Q2", "Q9", "Q20", "Q100"]


def test_pick_sitelinks_threshold_covers_cap():
    histogram = {2: 100, 5: 20, 10: 3}
    assert sw.pick_sitelinks_threshold(histogram, 23) == 5
    assert sw.pick_sitelinks_threshold(histogram, 24) == 2
    assert sw.pick_sitelinks_threshold({2: 2, 5: 1}, 5) == 2


def test_fetch_qids_uses_sitelinks_histogram_ranks_and_caches(tmp_path, monkeypatch):
    calls = []

    def fake_query(query, timeout=150.0):
        calls.append(query)
        if "GROUP BY ?links" in query:
            return {
                "results": {
                    "bindings": [
                        {"links": {"value": "10"}, "n": {"value": "1"}},
                        {"links": {"value": "5"}, "n": {"value": "2"}},
                        {"links": {"value": "2"}, "n": {"value": "5"}},
                    ]
                }
            }
        return {
            "results": {
                "bindings": [
                    {"item": {"value": "http://www.wikidata.org/entity/Q4"}, "links": {"value": "2"}},
                    {"item": {"value": "http://www.wikidata.org/entity/Q2"}, "links": {"value": "5"}},
                    {"item": {"value": "http://www.wikidata.org/entity/Q1"}, "links": {"value": "10"}},
                    {"item": {"value": "http://www.wikidata.org/entity/Q3"}, "links": {"value": "5"}},
                ]
            }
        }

    monkeypatch.setattr(sw, "_query_json", fake_query)
    selector = {"name": "sample", "kind": "person", "cap": 3, "where": "?item wdt:P31 wd:Q5 ."}
    qids = sw.fetch_qids(selector, tmp_path, 0)
    assert qids == ["Q1", "Q2", "Q3"]
    assert len(calls) == 2
    assert "wikibase:sitelinks" in calls[0] and "GROUP BY ?links" in calls[0]
    assert "FILTER(?links >= 5)" in calls[1]
    cached = sw.fetch_qids(selector, tmp_path, 0)
    assert cached == qids
    assert len(calls) == 2


def test_parse_entities_captures_enwiki_and_enrich_character_descriptions():
    entities = {
        "Q10": {
            "labels": {"en": {"value": "Gavin Belson"}},
            "descriptions": {"en": {"value": "fictional character"}},
            "aliases": {},
            "sitelinks": {"enwiki": {"title": "Gavin Belson"}},
        }
    }
    parsed = sw.parse_entities(entities, "character")
    assert parsed[0].enwiki == "Gavin Belson"
    enriched = sw.enrich_character_descriptions(parsed, {"Q10": ["Silicon Valley"]})
    assert enriched[0].description == "fictional character from Silicon Valley"
    # Idempotent when franchise is already present.
    assert sw.enrich_character_descriptions(enriched, {"Q10": ["Silicon Valley"]})[0].description == enriched[0].description


def test_cached_selector_without_threshold_fails_closed(tmp_path):
    (tmp_path / "qids-ranked-politicians.json").write_text(
        '{"selector":"politicians","threshold":null,"rows":10,"qids":["Q1"]}',
        encoding="utf-8",
    )
    selector = {"name": "politicians", "kind": "person", "cap": 10, "where": "?item wdt:P106 wd:Q82955 ."}
    import pytest
    with pytest.raises(RuntimeError, match="unsorted fallback disallowed"):
        sw.fetch_qids(selector, tmp_path, 0)


def test_scale_prototypes_ensemble_lowercase_and_reuse():
    import numpy as np
    import scale_prototypes as sp

    e1 = _entry("Q1", "Gavin Belson", kind="character", desc="fictional character from Silicon Valley")
    e2 = _entry("Q2", "Matt Ross", kind="person", desc="American actor")
    p_mc = sp.prompts_for(e1, "desc_ensemble", lowercase=False)
    p_sig = sp.prompts_for(e1, "desc_ensemble", lowercase=True)
    assert len(p_mc) == 2 and all("Silicon Valley" in p for p in p_mc)
    assert all(p == p.lower() for p in p_sig)

    calls = []

    class FakeSigLip:
        name = "siglip2_b16_256"
        dim = 4

        def embed_texts(self, texts):
            calls.append(list(texts))
            out = []
            for t in texts:
                v = np.array([len(t), sum(ord(c) for c in t) % 97, 1.0, 2.0], dtype=np.float32)
                out.append(v / np.linalg.norm(v))
            return np.stack(out)

    enc = FakeSigLip()
    vecs1, reused1 = sp.embed_entries([e1, e2], enc, style="desc_ensemble")
    assert reused1 == 0 and vecs1.shape == (2, 4)
    assert all(t == t.lower() for t in calls[0])
    # Exact key reuse skips e1, re-encodes modified e2.
    key1 = (e1.qid, "\x1f".join(sp.prompts_for(e1, "desc_ensemble", lowercase=True)))
    e2_new = _entry("Q2", "Matt Ross", kind="person", desc="American actor and director")
    vecs2, reused2 = sp.embed_entries([e1, e2_new], enc, style="desc_ensemble", reuse_by_key={key1: vecs1[0]})
    assert reused2 == 1
    assert np.allclose(vecs2[0], vecs1[0])
    assert len(calls) == 2 and len(calls[1]) == 2

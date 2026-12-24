import json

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


def test_living_selectors_present_without_p18_and_within_budget():
    by_name = {s["name"]: s for s in sw.SELECTORS}
    expected_living = {
        "living_actors_creators",
        "living_politicians",
        "living_tech_founders",
        "living_public_figures",
    }
    assert expected_living.issubset(by_name)
    living = [s for s in sw.SELECTORS if sw.is_living_selector(s)]
    assert {s["name"] for s in living} == expected_living
    for s in living:
        assert s["kind"] == "person"
        assert "?item wdt:P31 wd:Q5 ." in s["where"]
        assert "FILTER NOT EXISTS { ?item wdt:P570 ?died }" in s["where"]
        assert "P18" not in s["where"]
    total_cap = sum(int(s["cap"]) for s in sw.SELECTORS)
    assert 95_000 <= total_cap <= 135_000


def test_fetch_qids_narrows_sitelinks_threshold_on_timeout_never_unsorted(tmp_path, monkeypatch):
    import pytest

    calls = []

    def fake_query(query, timeout=150.0):
        calls.append(query)
        if "GROUP BY ?links" in query:
            if "FILTER(?links >= 2)" in query:
                raise TimeoutError("WDQS timeout at low floor")
            return {
                "results": {
                    "bindings": [
                        {"links": {"value": "12"}, "n": {"value": "2"}},
                        {"links": {"value": "6"}, "n": {"value": "4"}},
                    ]
                }
            }
        if "FILTER(?links >= 6)" in query:
            raise TimeoutError("WDQS timeout at tie bucket")
        return {
            "results": {
                "bindings": [
                    {"item": {"value": "http://www.wikidata.org/entity/Q10"}, "links": {"value": "12"}},
                    {"item": {"value": "http://www.wikidata.org/entity/Q2"}, "links": {"value": "15"}},
                ]
            }
        }

    monkeypatch.setattr(sw, "_query_json", fake_query)
    selector = {"name": "living_sample", "kind": "person", "cap": 3, "min_links": 2, "where": "?item wdt:P31 wd:Q5 ."}
    qids, links = sw.fetch_qids_with_links(selector, tmp_path, 0)
    assert qids == ["Q2", "Q10"]
    assert links == {"Q2": 15, "Q10": 12}
    assert any("FILTER(?links >= 4)" in c and "GROUP BY ?links" in c for c in calls)
    assert any("FILTER(?links >= 12)" in c and "GROUP BY ?links" not in c for c in calls)
    import json

    cached = json.loads((tmp_path / "qids-ranked-living_sample.json").read_text(encoding="utf-8"))
    assert cached["threshold"] == 12

    # Persistent timeout with no higher bucket fails closed (never unsorted fallback).
    monkeypatch.setattr(sw, "_query_json", lambda q, timeout=150.0: (_ for _ in ()).throw(TimeoutError("always")))
    with pytest.raises(TimeoutError):
        sw.fetch_qids_with_links(
            {"name": "always_timeout", "kind": "person", "cap": 3, "min_links": 2, "where": "?item wdt:P31 wd:Q5 ."},
            tmp_path,
            0,
            max_timeout_steps=2,
        )


def test_fetch_context_graph_filters_to_catalog_builds_inverses_and_caches(tmp_path):
    import io
    import json
    import urllib.parse

    calls = []

    def _binding(item, prop, target):
        return {
            "item": {"type": "uri", "value": f"http://www.wikidata.org/entity/{item}"},
            "prop": {"type": "uri", "value": f"http://www.wikidata.org/prop/direct/{prop}"},
            "target": {"type": "uri", "value": f"http://www.wikidata.org/entity/{target}"},
        }

    def fake_opener(req, timeout=60):
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(req.full_url).query)
        query = qs["query"][0]
        calls.append(query)
        if "wdt:P161" in query:
            bindings = [
                _binding("Q100", "P161", "Q1"),
                _binding("Q100", "P57", "Q2"),
                _binding("Q100", "P161", "Q999"),  # outside catalog -> dropped
                _binding("Q100", "P449", "Q200"),
                _binding("Q100", "P272", "Q888"),  # outside catalog -> dropped
            ]
        elif "wdt:P112" in query:
            bindings = [
                _binding("Q200", "P112", "Q2"),
                _binding("Q200", "P169", "Q1"),
                _binding("Q200", "P488", "Q777"),  # outside catalog -> dropped
            ]
        else:
            bindings = [
                _binding("Q300", "P180", "Q1"),
                _binding("Q300", "P180", "Q100"),  # work QID -> excluded from template_to_people
                _binding("Q300", "P170", "Q2"),
                _binding("Q300", "P1441", "Q100"),
                _binding("Q300", "P1441", "Q666"),  # outside catalog -> dropped
            ]
        payload = json.dumps({"results": {"bindings": bindings}}).encode("utf-8")
        return io.BytesIO(payload)

    cache_file = tmp_path / "context-graph.json"
    catalog = {"Q1", "Q2", "Q100", "Q200", "Q300"}
    graph = sw.fetch_context_graph(
        work_qids=["Q100"],
        brand_qids=["Q200"],
        format_qids=["Q300"],
        catalog_qids=catalog,
        cache_file=cache_file,
        sleep_s=0,
        opener=fake_opener,
    )
    assert len(calls) == 3
    assert graph == {
        "work_to_people": {"Q100": ["Q1", "Q2"]},
        "work_to_brands": {"Q100": ["Q200"]},
        "brand_to_people": {"Q200": ["Q1", "Q2"]},
        "template_to_people": {"Q300": ["Q1", "Q2"]},
        "template_to_works": {"Q300": ["Q100"]},
        "person_to_works": {"Q1": ["Q100"], "Q2": ["Q100"]},
        "person_to_brands": {"Q1": ["Q200"], "Q2": ["Q200"]},
    }

    # Second call uses cache_file and makes 0 HTTP requests.
    graph_cached = sw.fetch_context_graph(
        work_qids=["Q100"],
        brand_qids=["Q200"],
        format_qids=["Q300"],
        catalog_qids=catalog,
        cache_file=cache_file,
        sleep_s=0,
        opener=fake_opener,
    )
    assert graph_cached == graph
    assert len(calls) == 3


def test_fetch_enwiki_pageviews_people_ranks_humans_and_caches(tmp_path):
    calls = []

    def fake_getter(url, timeout=30.0):
        calls.append(url)
        if "metrics/pageviews/top" in url:
            if "/2025/01/" in url:
                return {
                    "items": [
                        {
                            "articles": [
                                {"article": "Main_Page", "views": 999999},
                                {"article": "Special:Search", "views": 500000},
                                {"article": "Alice_Creator", "views": 40000},
                                {"article": "Some_Film", "views": 35000},
                                {"article": "Bob_Founder", "views": 20000},
                            ]
                        }
                    ]
                }
            return {
                "items": [
                    {
                        "articles": [
                            {"article": "Bob_Founder", "views": 50000},
                            {"article": "Alice_Creator", "views": 10000},
                        ]
                    }
                ]
            }
        if "en.wikipedia.org" in url:
            return {
                "query": {
                    "pages": {
                        "1": {"title": "Bob Founder", "pageprops": {"wikibase_item": "Q20"}},
                        "2": {"title": "Alice Creator", "pageprops": {"wikibase_item": "Q10"}},
                        "3": {"title": "Some Film", "pageprops": {"wikibase_item": "Q30"}},
                    }
                }
            }
        return {
            "entities": {
                "Q20": {"claims": {"P31": [{"mainsnak": {"datavalue": {"value": {"id": "Q5"}}}}]}, "sitelinks": {"enwiki": {}, "dewiki": {}}},
                "Q10": {"claims": {"P31": [{"mainsnak": {"datavalue": {"value": {"id": "Q5"}}}}]}, "sitelinks": {"enwiki": {}}},
                "Q30": {"claims": {"P31": [{"mainsnak": {"datavalue": {"value": {"id": "Q11424"}}}}]}, "sitelinks": {"enwiki": {}}},
            }
        }

    qids, links = sw.fetch_enwiki_pageviews_people(
        tmp_path,
        cap=5,
        months=((2025, 1), (2025, 2)),
        sleep_s=0.0,
        getter=fake_getter,
    )
    # Bob_Founder has 70k total views > Alice_Creator 50k; Some_Film (not Q5) is excluded.
    assert qids == ["Q20", "Q10"]
    assert links == {"Q20": 2, "Q10": 1}
    first_calls = len(calls)
    # Second call hits disk cache with zero HTTP requests.
    qids2, links2 = sw.fetch_enwiki_pageviews_people(tmp_path, cap=1, months=((2025, 1), (2025, 2)), sleep_s=0.0, getter=fake_getter)
    assert qids2 == ["Q20"]
    assert links2 == {"Q20": 2}
    assert len(calls) == first_calls


def test_fetch_qids_with_links_trims_cached_qids_to_smaller_cap(tmp_path):
    cache_path = tmp_path / "qids-ranked-actors.json"
    cache_path.write_text(
        json.dumps(
            {
                "threshold": 5,
                "qids": ["Q1", "Q2", "Q3", "Q4"],
                "links": {"Q1": 50, "Q2": 40, "Q3": 30, "Q4": 20},
            }
        ),
        encoding="utf-8",
    )
    qids, links = sw.fetch_qids_with_links(
        {"name": "actors", "kind": "person", "cap": 2, "min_links": 2, "where": ""},
        tmp_path,
        0,
    )
    assert qids == ["Q1", "Q2"]
    assert links == {"Q1": 50, "Q2": 40}


def test_active_selectors_tv_streaming_brands_opt_in_and_generic_classes():
    import re

    assert sw.active_selectors() == sw.SELECTORS
    assert sw.active_selectors(include_tv_streaming_brands=False) == sw.SELECTORS

    with_tv = sw.active_selectors(include_tv_streaming_brands=True)
    assert with_tv[:-1] == sw.SELECTORS
    tv_sel = with_tv[-1]
    assert tv_sel["name"] == "tv_streaming_brands"
    assert tv_sel["kind"] == "brand"
    assert tv_sel["cap"] == 2000
    assert tv_sel["min_links"] >= 5

    where = tv_sel["where"]
    assert "?item wdt:P31 ?class ." in where
    for qid in (
        "wd:Q1254874",  # television network
        "wd:Q2001305",  # television channel
        "wd:Q59152282",  # video streaming service
        "wd:Q1762059",  # film production company
        "wd:Q561068",  # specialty channel
        "wd:Q5009242",  # cable channel
    ):
        assert qid in where

    # Ensure strictly generic P31 class QIDs with zero entity-name literals.
    assert re.fullmatch(
        r"\?item wdt:P31 \?class \. VALUES \?class \{ (?:wd:Q\d+ )+wd:Q\d+ \}",
        where,
    )


def test_tv_streaming_brands_merge_respects_higher_priority_kinds():
    brand_only = _entry("Q10", "Sample Network", "brand", aliases=("SN",))
    brand_vs_char = _entry("Q11", "Overlap Char", "brand", aliases=("OC", "OC2"))
    char_entry = _entry("Q11", "Overlap Char", "character")
    brand_vs_person = _entry("Q12", "Overlap Person", "brand", aliases=("OP", "OP2"))
    person_entry = _entry("Q12", "Overlap Person", "person")
    brand_vs_work = _entry("Q13", "Overlap Work", "brand", aliases=("OW", "OW2"))
    work_entry = _entry("Q13", "Overlap Work", "work")
    brand_vs_format = _entry("Q14", "Overlap Brand", "brand")
    format_entry = _entry("Q14", "Overlap Brand", "format", aliases=("OB", "OB2"))

    merged = sw.merge_entries(
        [
            brand_only,
            brand_vs_char,
            char_entry,
            brand_vs_person,
            person_entry,
            brand_vs_work,
            work_entry,
            brand_vs_format,
            format_entry,
        ]
    )
    by_qid = {e.qid: e for e in merged}
    assert by_qid["Q10"].kind == "brand"
    assert by_qid["Q11"].kind == "character"
    assert by_qid["Q12"].kind == "person"
    assert by_qid["Q13"].kind == "work"
    assert by_qid["Q14"].kind == "brand"


def test_active_selectors_real_meme_domains_opt_in_and_generic_classes():
    import re

    default_names = {s["name"] for s in sw.active_selectors()}
    assert "tv_streaming_brands" not in default_names
    expected_names = (
        "media_franchises_comics",
        "sports_teams_leagues",
        "software_consumer_brands",
    )
    for name in expected_names:
        assert name not in default_names

    assert sw.active_selectors(include_real_meme_domains=False) == sw.SELECTORS

    with_domains = sw.active_selectors(include_real_meme_domains=True)
    assert with_domains[:-3] == sw.SELECTORS
    added = with_domains[-3:]
    assert tuple(s["name"] for s in added) == expected_names

    expected_kinds = {
        "media_franchises_comics": "work",
        "sports_teams_leagues": "brand",
        "software_consumer_brands": "brand",
    }
    for sel in added:
        assert sel["kind"] == expected_kinds[sel["name"]]
        assert sel["cap"] > 0
        assert sel["min_links"] >= 3
        where = sel["where"]
        assert "?item wdt:P31 ?class ." in where
        assert "VALUES ?class {" in where
        assert re.fullmatch(
            r"\?item wdt:P31 \?class \. VALUES \?class \{ (?:wd:Q\d+ )+wd:Q\d+ \}",
            where,
        )

    assert "wd:Q43229" not in added[2]["where"]

    with_both = sw.active_selectors(
        include_tv_streaming_brands=True,
        include_real_meme_domains=True,
    )
    assert with_both == sw.SELECTORS + (sw.TV_STREAMING_BRAND_SELECTOR,) + sw.REAL_MEME_DOMAIN_SELECTORS

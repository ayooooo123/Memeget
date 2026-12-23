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

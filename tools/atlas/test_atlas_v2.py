import copy
import json

import pytest

import atlas_v2
from wikidata import Entry


def entry(qid, name, *, kind="format", description="", aliases=(), based_on=(), license="CC0"):
    return Entry(
        qid=qid,
        name=name,
        aliases=tuple(aliases),
        description=description,
        kind=kind,
        year=None,
        based_on=tuple(based_on),
        kym_id=None,
        kym_slug=None,
        image=None,
        enwiki=None,
        license=license,
    )


def test_realm_rules_are_valid_and_depth_bounded():
    rules = atlas_v2.load_realm_rules()
    assert "realm:internet-memes" in rules["realms"]
    built = atlas_v2.cards_v2([entry("Q1", "Doge", description="Internet meme")], rules)
    assert atlas_v2.validate_pack(built) == []


def test_cards_v2_builds_typed_relations_realms_and_provenance():
    entries = [
        entry("Q1", "Doge", description="Internet meme", aliases=("Shibe",)),
        entry("Q2", "Cheems", kind="character", description="Fictional dog character"),
        entry("Q3", "Based on Doge", kind="work", description="A film based on the meme", based_on=("Q1", "Q999")),
    ]
    out = atlas_v2.cards_v2(entries)
    assert out["format"] == atlas_v2.FORMAT
    assert out["version"] == 2
    assert [e["id"] for e in out["entities"]] == ["wikidata:Q3", "wikidata:Q2", "wikidata:Q1"]
    by_id = {e["id"]: e for e in out["entities"]}
    doge = by_id["wikidata:Q1"]
    assert "realm:internet-memes" in doge["realms"]
    assert {"source": "wikidata", "license": "CC0", "source_id": "Q1"} in doge["provenance"]
    assert any(p["source"] == "curated:realm-map-v2" for p in doge["provenance"])
    film = by_id["wikidata:Q3"]
    assert film["relations"] == [
        {"type": "based_on", "target": "wikidata:Q1", "target_name": "Doge"}
    ]
    assert "realm:internet-memes" not in out["realms"] or "parents" in out["realms"]["realm:internet-memes"]
    assert "realm:pop-culture" in out["realms"]
    assert atlas_v2.validate_pack(out) == []


def test_cards_v2_is_deterministic_across_input_order():
    entries = [
        entry("Q2", "Beta", description="a film"),
        entry("Q1", "Alpha", kind="character", description="a character"),
    ]
    assert atlas_v2.canonical_json(atlas_v2.cards_v2(entries)) == atlas_v2.canonical_json(
        atlas_v2.cards_v2(list(reversed(entries)))
    )


def test_cards_v2_resolves_conflicting_surface_names_deterministically():
    entries = [
        entry("Q2", "Karen", kind="character", description="fictional character"),
        entry("Q1", "Karen", kind="format", description="internet meme"),
        entry("Q3", "Karen", kind="format", description="same-kind sibling"),
    ]
    kept, dropped = atlas_v2.resolve_surface_conflicts(entries)
    assert [e.qid for e in kept] == ["Q1", "Q3"]
    assert dropped == [{"qid": "Q2", "name": "Karen", "kind": "character", "kept": "Q1"}]
    out = atlas_v2.cards_v2(entries)
    assert atlas_v2.validate_pack(out) == []
    assert len(out["entities"]) == 2


def test_extra_relations_and_realms_are_validated_and_capped():
    entries = [entry("Q1", "Alpha"), entry("Q2", "Beta", kind="work")]
    out = atlas_v2.cards_v2(
        entries,
        extra_relations={
            "Q1": [
                {"type": "in_work", "target": "wikidata:Q2", "target_name": "Beta"},
                {"type": "not_allowed", "target": "wikidata:Q2", "target_name": "Beta"},
                {"type": "genre", "target": "wikidata:Q404", "target_name": "Missing"},
            ]
        },
        extra_realms={"Q1": ["realm:film", "realm:television"]},
    )
    alpha = next(e for e in out["entities"] if e["id"] == "wikidata:Q1")
    assert alpha["relations"] == [{"type": "in_work", "target": "wikidata:Q2", "target_name": "Beta"}]
    assert "realm:film" in alpha["realms"]
    assert len(alpha["realms"]) <= atlas_v2.MAX_REALMS


def test_license_gate_fails_closed():
    out = atlas_v2.cards_v2([entry("Q1", "Alpha")])
    bad = copy.deepcopy(out)
    bad["entities"][0]["source"] = "tmdb"
    bad["entities"][0]["license"] = "TMDB API"
    errors = atlas_v2.validate_pack(bad)
    assert any("not shippable" in e or "forbidden" in e for e in errors)
    with pytest.raises(ValueError, match="validation failed"):
        atlas_v2.assert_shippable_pack(bad)
    # personal mode still cannot bypass intrinsic structural checks or forbidden sources
    bad_prov = copy.deepcopy(out)
    bad_prov["entities"][0]["provenance"].append({
        "source": "research:ifunny", "license": "research_local", "source_id": "x"
    })
    assert any("forbidden" in e for e in atlas_v2.validate_pack(bad_prov, personal=True))
    assert any("not shippable" in e for e in atlas_v2.validate_pack(bad_prov, personal=False))


def test_validator_rejects_dangling_edges_duplicate_surfaces_and_bad_depth():
    out = atlas_v2.cards_v2([entry("Q1", "Alpha"), entry("Q2", "Beta", kind="work")])
    bad = copy.deepcopy(out)
    bad["entities"][0]["relations"] = [
        {"type": "in_work", "target": "wikidata:Q404", "target_name": "Missing"}
    ]
    assert any("dangling relation target" in e for e in atlas_v2.validate_pack(bad))

    dup = copy.deepcopy(out)
    dup["entities"][1]["name"] = "Alpha"
    dup["entities"][1]["kind"] = "character"
    assert any("duplicate surface name" in e for e in atlas_v2.validate_pack(dup))

    bad["entities"][0]["relations"] = []
    bad["realms"]["realm:pop-culture"]["parents"] = ["realm:internet-memes"]
    assert any("exceeds depth" in e for e in atlas_v2.validate_pack(bad))


def test_upgrade_v1_preserves_cards_and_duplicate_surfaces():
    v1 = {
        "format": atlas_v2.FORMAT,
        "version": 1,
        "cards": [
            {"id": "Q1", "name": "Doge", "aliases": [], "kind": "format", "year": 2010, "summary": "Internet meme", "basedOn": [], "license": "CC0", "source": "wikidata"},
            {"id": "Q2", "name": "Doge", "aliases": [], "kind": "character", "year": None, "summary": "A dog", "basedOn": ["Doge"], "license": "CC0", "source": "wikidata"},
        ],
    }
    out = atlas_v2.cards_v2_from_v1(v1)
    assert len(out["entities"]) == len(v1["cards"])
    assert out["migration"] == {"from_version": 1, "source_cards": 2}
    assert atlas_v2.validate_pack(out) == []
    assert any(r["type"] == "based_on" and r["target"] == "wikidata:Q1" for r in out["entities"][1]["relations"])


def test_asset_matches_builder_rules():
    from pathlib import Path

    asset = Path(__file__).resolve().parents[2] / "native/app/src/main/assets/knowledge/meme_atlas_cards.json"
    if not asset.is_file():
        pytest.skip("built asset not present in this checkout")
    obj = json.loads(asset.read_text(encoding="utf-8"))
    assert obj.get("version") == 2
    assert isinstance(obj.get("entities"), list) and len(obj["entities"]) == 4464
    assert obj.get("migration") == {"from_version": 1, "source_cards": 4464}
    assert atlas_v2.validate_pack(obj) == []
    assert len(obj["realms"]) >= 20

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

import pack


def unit(seed: int, dim: int = pack.PACK_DIM) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def parse_like_app(text: str) -> list[dict]:
    """Mirror of TeachingPackIo.parseTeachingPack's acceptance checks."""
    root = json.loads(text)
    assert root.get("format") == "memeget-teaching-pack"
    assert root.get("model") == "mobileclip-s2" and root.get("dim") == 512
    out = []
    for item in root["exemplars"]:
        label = str(item.get("label", "")).strip()
        vec = item.get("vector")
        if not label or not isinstance(vec, list) or len(vec) != 512:
            continue
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in vec):
            continue
        out.append(item)
    assert out, "pack had no usable examples"
    return out


# select_exemplars


def test_select_skips_labels_below_n_min():
    vecs = np.stack([unit(i, 8) for i in range(10)])
    selected, skipped = pack.select_exemplars(vecs, {"small": [0, 1, 2, 3], "big": [4, 5, 6, 7, 8]}, n_min=5)
    assert skipped == {"small": 4}
    assert set(selected) == {"big"}
    assert sorted(selected["big"]) == [4, 5, 6, 7, 8]


def test_select_caps_at_k_max():
    vecs = np.stack([unit(i, 16) for i in range(30)])
    rows = list(range(3, 23))
    selected, _ = pack.select_exemplars(vecs, {"a": rows}, k_max=7, n_min=5)
    assert len(selected["a"]) == 7
    assert len(set(selected["a"])) == 7
    assert set(selected["a"]) <= set(rows)


def test_select_is_deterministic_and_order_independent():
    vecs = np.stack([unit(i, 16) for i in range(40)])
    label_rows = {"a": list(range(0, 20)), "b": list(range(20, 40))}
    first = pack.select_exemplars(vecs, label_rows, k_max=5)
    second = pack.select_exemplars(vecs, dict(reversed(list(label_rows.items()))), k_max=5)
    assert first == second


def test_select_prefers_spread_points_over_near_duplicates():
    rng = np.random.default_rng(0)
    eye = np.eye(8)
    cluster = [eye[0] + 0.01 * rng.standard_normal(8) for _ in range(5)]
    vecs = np.stack(cluster + [eye[1], eye[2]])
    selected, _ = pack.select_exemplars(vecs, {"a": list(range(7))}, k_max=3, n_min=5)
    picks = selected["a"]
    assert picks[0] in range(5)  # closest to the centroid sits in the dense cluster
    assert set(picks[1:]) == {5, 6}


def test_select_drops_exact_duplicates():
    vecs = np.stack([unit(1, 8)] * 6)
    selected, _ = pack.select_exemplars(vecs, {"dup": list(range(6))}, k_max=4, n_min=5)
    assert len(selected["dup"]) == 1


# teaching_pack


def test_teaching_pack_matches_app_schema():
    items = [
        ("  drake  ", "format", unit(1), ["hotline bling", " "]),
        ("wojak", "character", unit(2), []),
    ]
    out = pack.teaching_pack("x" * 80, items)
    assert set(out) == {"format", "model", "dim", "name", "exemplars"}
    assert out["format"] == "memeget-teaching-pack"
    assert out["model"] == "mobileclip-s2"
    assert out["dim"] == 512
    assert out["name"] == "x" * 60
    first = out["exemplars"][0]
    assert set(first) == {"label", "category", "vector", "positive", "associations"}
    assert first["label"] == "drake"
    assert first["category"] == "format"
    assert first["positive"] is True
    assert first["associations"] == ["hotline bling"]
    assert all(round(x, 6) == x for x in first["vector"])
    assert np.allclose(first["vector"], unit(1), atol=1e-6)

    parsed = parse_like_app(json.dumps(out))
    assert [p["label"] for p in parsed] == ["drake", "wojak"]


@pytest.mark.parametrize(
    "vector",
    [
        unit(3, 511),
        np.where(np.arange(512) == 0, np.nan, unit(3)),
        np.where(np.arange(512) == 0, np.inf, unit(3)),
        unit(3) * 2.0,
        np.zeros(512),
    ],
    ids=["511d", "nan", "inf", "norm2", "zero"],
)
def test_teaching_pack_rejects_bad_vectors(vector):
    with pytest.raises(ValueError):
        pack.teaching_pack("p", [("drake", "format", vector, [])])


def test_teaching_pack_rejects_empty_and_blank_label():
    with pytest.raises(ValueError):
        pack.teaching_pack("p", [])
    with pytest.raises(ValueError):
        pack.teaching_pack("p", [("  ", "format", unit(1), [])])


# cards


def entry(qid, name, based_on=(), **kw):
    fields = dict(aliases=(), description="", kind="format", year=None, license="CC0")
    fields.update(kw)
    return SimpleNamespace(qid=qid, name=name, based_on=tuple(based_on), **fields)


def test_cards_resolve_based_on_and_sort_by_name():
    entries = [
        entry("Q3", "gamma", based_on=["Q1", "Q99"], description="a gamma meme", year=2012, aliases=("g",)),
        entry("Q1", "beta", kind="character"),
        entry("Q2", "Alpha", based_on=["Q50"]),
    ]
    out = pack.cards(entries, name_by_qid={"Q50": "Some Film"})
    assert out["format"] == "memeget-atlas-cards"
    assert out["version"] == 1
    assert [c["name"] for c in out["cards"]] == ["Alpha", "beta", "gamma"]
    gamma = out["cards"][2]
    assert gamma == {
        "id": "Q3",
        "name": "gamma",
        "aliases": ["g"],
        "kind": "format",
        "year": 2012,
        "summary": "a gamma meme",
        "basedOn": ["beta", "Q99"],
        "license": "CC0",
        "source": "wikidata",
    }
    assert out["cards"][0]["basedOn"] == ["Some Film"]
    json.dumps(out)


# assert_shippable


def test_assert_shippable():
    ok = SimpleNamespace(source="wiki", license_tier="redistributable")
    local = [
        SimpleNamespace(source="kym", license_tier="research_local"),
        SimpleNamespace(source="basedmemes", license_tier="research_local"),
    ]
    pack.assert_shippable([ok], personal=False)
    pack.assert_shippable([ok, *local], personal=True)
    with pytest.raises(ValueError, match="basedmemes, kym"):
        pack.assert_shippable([ok, *local], personal=False)

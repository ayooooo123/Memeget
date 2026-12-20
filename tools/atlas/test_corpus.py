import json
import os
from pathlib import Path

import pytest

import corpus
import dataset
from labels import GENERIC_LABELS, label_counts, norm_label


def _touch(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\xff\xd8\xff\xd9")  # loaders only check existence


def _split(name: str) -> str:
    return "eval" if dataset.is_eval(name) else "train"


def _eval_names(prefix: str, n: int) -> list[str]:
    out, i = [], 0
    while len(out) < n:
        name = f"{prefix}{i}.jpg"
        if dataset.is_eval(name):
            out.append(name)
        i += 1
    return out


@pytest.fixture
def roots(tmp_path: Path) -> corpus.CorpusRoots:
    bm = tmp_path / "bm"
    bm.mkdir()
    _touch(bm / "images_only" / "a.webp")
    _touch(bm / "images" / "b.webp")
    _touch(bm / "images_only" / "c.webp")
    (bm / "dataset.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"image": "a.webp", "prefix": "p", "suffix": "Wojak, brainlet, meme"},
        {"image": "b.webp", "prefix": "p", "suffix": "#Drake_Hotline, "},
        {"image": "c.webp", "prefix": "p", "suffix": " , !!"},  # no labels -> dropped
        {"image": "missing.webp", "prefix": "p", "suffix": "x"},
    ]) + "\n\n")

    kym = tmp_path / "kym"
    _touch(kym / "images" / "Drake_Hotline_Bling.jpg")
    _touch(kym / "images" / "Distracted_Boyfriend__Original_Photo.jpg")
    (kym / "meme_dataset_kym.json").write_text(json.dumps([
        {"image": "u1", "tags": ["drake", "Funny"], "file": "images/Drake_Hotline_Bling.jpg"},
        {"image": "u2", "tags": ["stock photo"], "file": "images/Distracted_Boyfriend__Original_Photo.jpg"},
        {"image": "u3", "tags": ["x"], "file": "images/Gone_Meme.jpg"},
    ]))

    md = tmp_path / "md"
    _touch(md / "images_only" / "m1.jpg")
    (md / "collection.json").write_text(json.dumps([
        {"file": "m1.jpg", "tags": ["glasses", "portrait"], "ai_description": "Angry cartoon man"},
        {"file": "m2.jpg", "tags": ["x"], "ai_description": "missing"},
    ]))

    ifn = tmp_path / "if"
    _touch(ifn / "media" / "h1.jpg")
    _touch(ifn / "media" / "h2.jpg")
    (ifn / "media" / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"id": "A1", "media_path": "h1.jpg", "media_type": "picture", "split": "train",
         "tags": ["jakepaul", "ufc"], "title": "t1", "ocr": "some text"},
        {"id": "A2", "media_path": "h1.jpg", "media_type": "picture", "split": "test",
         "tags": ["ufc", "ededdneddy"], "title": "t2", "ocr": ""},
        {"id": "B1", "media_path": "h2.jpg", "media_type": "picture", "split": "validation",
         "tags": ["#Cats"], "title": "", "ocr": ""},
        {"id": "C1", "media_path": "gone.jpg", "media_type": "picture", "split": "train",
         "tags": ["x"], "title": "", "ocr": ""},
    ]) + "\n")
    return corpus.CorpusRoots(basedmemes=bm, kym=kym, memedepot=md, ifunny=ifn)


def _by_id(recs):
    return {r.id: r for r in recs}


def test_basedmemes(roots):
    recs = _by_id(corpus.load_all(roots, ["basedmemes"]))
    assert set(recs) == {"basedmemes:a.webp", "basedmemes:b.webp"}
    a, b = recs["basedmemes:a.webp"], recs["basedmemes:b.webp"]
    assert a.labels == ("wojak", "brainlet", "meme")  # generic kept; bench filters
    assert a.path == os.path.abspath(roots.basedmemes / "images_only" / "a.webp")
    assert b.path.endswith("images/b.webp") and Path(b.path).is_absolute()
    assert b.labels == ("drake hotline",)
    assert a.split == _split("a.webp") and b.split == _split("b.webp")
    assert a.license_tier == "research_local" and a.title == "" and a.ocr == ""


def test_kym_title_parsing_and_missing(roots):
    recs = _by_id(corpus.load_all(roots, ["kym"]))
    assert set(recs) == {"kym:Drake_Hotline_Bling.jpg", "kym:Distracted_Boyfriend__Original_Photo.jpg"}
    d = recs["kym:Drake_Hotline_Bling.jpg"]
    assert d.title == "Drake Hotline Bling"
    assert d.labels == ("drake hotline bling", "drake", "funny")
    db = recs["kym:Distracted_Boyfriend__Original_Photo.jpg"]
    assert db.title == "Distracted Boyfriend"
    assert db.labels == ("distracted boyfriend", "stock photo")
    assert db.split == _split("Distracted_Boyfriend__Original_Photo.jpg")


def test_memedepot(roots):
    (r,) = corpus.load_all(roots, ["memedepot"])
    assert r.id == "memedepot:m1.jpg"
    assert r.labels == ("glasses", "portrait")
    assert r.title == "Angry cartoon man"
    assert r.split == _split("m1.jpg")


def test_ifunny_merges_duplicate_media(roots):
    recs = _by_id(corpus.load_all(roots, ["ifunny"]))
    assert set(recs) == {"ifunny:A1", "ifunny:B1"}
    a = recs["ifunny:A1"]
    assert a.labels == ("jakepaul", "ufc", "ededdneddy")
    assert a.split == "train" and a.title == "t1" and a.ocr == "some text"
    assert recs["ifunny:B1"].split == "eval"
    assert recs["ifunny:B1"].labels == ("cats",)


def test_load_all_sorted_and_unknown(roots):
    recs = corpus.load_all(roots)
    assert [r.id for r in recs] == sorted(r.id for r in recs)
    assert {r.source for r in recs} == set(corpus.SOURCES)
    with pytest.raises(ValueError):
        corpus.load_all(roots, ["nope"])


def test_max_per_source_deterministic_eval_first(tmp_path):
    md = tmp_path / "md"
    evals = _eval_names("e", 2)
    trains = [f"t{i}.jpg" for i in range(40) if not dataset.is_eval(f"t{i}.jpg")][:10]
    rows = []
    for name in trains + evals:
        _touch(md / "images_only" / name)
        rows.append({"file": name, "tags": ["tag"], "ai_description": ""})
    (md / "collection.json").write_text(json.dumps(rows))
    roots = corpus.CorpusRoots(basedmemes=tmp_path, kym=tmp_path, memedepot=md, ifunny=tmp_path)

    first = corpus.load_all(roots, ["memedepot"], max_per_source=5)
    again = corpus.load_all(roots, ["memedepot"], max_per_source=5)
    assert first == again and len(first) == 5
    assert {f"memedepot:{n}" for n in evals} <= {r.id for r in first}
    assert sum(r.split == "eval" for r in first) == 2
    (one,) = corpus.load_all(roots, ["memedepot"], max_per_source=1)
    assert one.split == "eval"


def test_default_roots_env(monkeypatch, tmp_path):
    monkeypatch.setenv("ATLAS_IFUNNY", str(tmp_path))
    r = corpus.default_roots()
    assert r.ifunny == tmp_path
    assert r.kym.name == "kym_bundle"


@pytest.mark.parametrize("raw,want", [
    ("#JakePaul", "jakepaul"),
    ("  Drake_Hotline  Bling!! ", "drake hotline bling"),
    ("", ""),
    ("  ...  ", ""),
    ("#", ""),
    ("\uff26\uff35\uff2c\uff2c\uff37\uff29\uff24\uff34\uff28", "fullwidth"),
    ("Doge's", "doge's"),
])
def test_norm_label(raw, want):
    assert norm_label(raw) == want


def test_generic_and_counts(roots):
    assert {"meme", "funny", "dank memes", "relatable"} <= GENERIC_LABELS
    recs = corpus.load_all(roots, ["ifunny"])
    counts = label_counts(recs)
    assert counts["ufc"] == (1, 0)
    assert counts["cats"] == (0, 1)

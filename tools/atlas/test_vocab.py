import json
from dataclasses import dataclass

import vocab


@dataclass(frozen=True)
class E:
    name: str
    aliases: tuple[str, ...]
    kind: str


@dataclass(frozen=True)
class Rec:
    id: str
    source: str
    labels: tuple[str, ...]
    split: str = "train"


def test_exact_name_beats_alias_of_other_entry():
    v = vocab.build_vocab([E("Doge", ("Shiba",), "character"), E("Cheems", ("doge",), "character")])
    assert v.canonical["doge"] == "doge"
    assert v.canonical["shiba"] == "doge"
    assert v.canonical["cheems"] == "cheems"


def test_ambiguous_alias_dropped():
    v = vocab.build_vocab([E("Distracted Boyfriend", ("Jealous Girlfriend",), "format"),
                           E("Man Looking At Other Woman", ("jealous girlfriend",), "format")])
    assert "jealous girlfriend" not in v.canonical
    assert v.canonical["man looking at other woman"] == "man looking at other woman"


def test_generic_short_and_numeric_surfaces_dropped():
    v = vocab.build_vocab([E("Loss", ("Meme", "L", "2008", "1 000", "is this loss"), "format")])
    assert v.canonical == {"loss": "loss", "is this loss": "loss"}
    assert v.kind == {"loss": "format"}


def test_prompt_label_joins_entry_and_tv_maps_to_work():
    entries = [E("Pepe the Frog", ("Pepe",), "character")]
    prompts = [("PEPE", "character"), ("The Office", "tv"), ("Shrek", "movie"),
               ("happy", "emotion"), ("Drake Hotline Bling", "meme")]
    v = vocab.build_vocab(entries, prompts)
    assert v.canonical["pepe"] == "pepe the frog"
    assert "pepe" not in v.kind
    assert v.kind["the office"] == "work"
    assert v.kind["shrek"] == "work"
    assert v.kind["drake hotline bling"] == "format"
    assert "happy" not in v.canonical


def test_multiple_surfaces_share_one_canonical():
    v = vocab.build_vocab([E("Feels Guy", ("Wojak", "Feels Guy", "#feels_guy"), "character")])
    assert v.canonical == {"feels guy": "feels guy", "wojak": "feels guy"}


def test_map_records_drops_unmatched_and_dedupes():
    v = vocab.build_vocab([E("Feels Guy", ("Wojak",), "character"), E("Doge", (), "character")])
    recs = [Rec("a:1", "a", ("wojak", "pink", "feels guy", "doge")),
            Rec("a:2", "a", ("person", "face")),
            Rec("b:1", "b", ("doge",))]
    out = vocab.map_records(recs, v)
    assert [r.id for r in out] == ["a:1", "b:1"]
    assert out[0].labels == ("feels guy", "doge")
    assert out[0].split == "train"
    stats = vocab.vocab_stats(recs, out, v.kind)
    assert stats["kept_per_source"] == {"a": {"before": 2, "after": 1}, "b": {"before": 1, "after": 1}}
    assert stats["labels_per_kind"] == {"character": 2}


def test_filter_kinds_keeps_only_requested():
    v = vocab.build_vocab([E("Doge", ("Shiba",), "character"), E("Loss", (), "format")])
    f = vocab.filter_kinds(v, ["format"])
    assert f.canonical == {"loss": "loss"}
    assert f.kind == {"loss": "format"}


def test_load_prompt_labels(tmp_path):
    p = tmp_path / "prompts.json"
    p.write_text(json.dumps({"labels": [{"label": "Shrek", "category": "movie", "prompt": "x"}], "anchors": []}))
    assert vocab.load_prompt_labels(p) == [("Shrek", "movie")]

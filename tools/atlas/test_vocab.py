import json
from dataclasses import dataclass

import labels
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


def test_compact_hashtag_tags_match():
    v = vocab.build_vocab([E("Jake Paul", (), "person"), E("SpongeBob SquarePants", ("Sponge Bob",), "character"),
                           E("Doge", (), "character")])
    recs = [Rec("i:1", "ifunny", ("jakepaul", "spongebob")),
            Rec("i:2", "ifunny", ("doge",)),
            Rec("i:3", "ifunny", ("jake-paul",)),
            Rec("i:4", "ifunny", ("jakepauls",))]
    out = vocab.map_records(recs, v)
    assert [r.id for r in out] == ["i:1", "i:2", "i:3"]
    assert out[0].labels == ("jake paul", "spongebob squarepants")
    assert out[2].labels == ("jake paul",)
    assert "doge" not in v.compact  # shorter than the compact minimum; exact match still works


def test_compact_ambiguity_and_name_priority():
    v = vocab.build_vocab([E("Big Chungus", (), "character"), E("Bigchungus", (), "format"),
                           E("Trollface", ("Troll Face",), "character"), E("Coolface", ("trollface",), "character")])
    # two names share a compact form -> dropped, but each still matches exactly
    assert "bigchungus" not in v.compact
    assert vocab.match_label("big chungus", v) == "big chungus"
    # a name's compact form beats another entry's alias with the same compact form
    assert v.compact["trollface"] == "trollface"
    assert vocab.match_label("troll face", v) == "trollface"
    assert vocab.match_label("cool face", v) == "coolface"
    assert vocab.match_label("trollface", v) == "trollface"
    f = vocab.filter_kinds(v, ["format"])
    assert f.compact == {}


def test_norm_label_balanced_parens_and_typography():
    assert labels.norm_label("Chris (Simpsons artist)") == "chris (simpsons artist)"
    assert labels.norm_label("Chris (Simpsons artist)!!") == "chris (simpsons artist)"
    assert labels.norm_label("Chris (Simpsons artist))") == "chris (simpsons artist)"
    assert labels.norm_label("unmatched trailing)") == "unmatched trailing"
    assert labels.norm_label("(unmatched leading") == "unmatched leading"
    assert labels.norm_label("Let\u2019s Play") == "let's play"
    assert labels.norm_label("TYPE\u2010MOON") == "type-moon"
    assert labels.norm_label("A\u2013B\u2014C") == "a-b-c"
    assert labels.norm_label("\u201cquoted\u201d") == "quoted"


def test_ascii_fold_and_compact_form_diacritics():
    assert labels.ascii_fold("Pok\u00e9mon") == "Pokemon"
    assert labels.ascii_fold("Spurdo Sp\u00e4rde") == "Spurdo Sparde"
    assert vocab.compact_form("Pok\u00e9mon") == "pokemon"
    assert vocab.compact_form("Pok\u00e8mon") == "pokemon"
    assert vocab.compact_form("pokemon") == "pokemon"
    assert vocab.compact_form("Anim\u00e9") == "anime"
    assert vocab.compact_form("Beyonc\u00e9") == "beyonce"
    v = vocab.build_vocab([E("Pok\u00e9mon", (), "work")])
    assert vocab.match_label("pokemon", v) == "pok\u00e9mon"
    assert vocab.match_label("pok\u00e8mon", v) == "pok\u00e9mon"


def test_pure_emoji_canonical_dropped():
    v = vocab.build_vocab([
        E("\U0001fa91", ("Chair",), "other"),
        E("\U0001f351", ("Peach",), "other"),
    ])
    assert v.canonical == {}
    assert v.kind == {}
    assert "chair" not in v.canonical
    assert "peach" not in v.canonical


def test_ambiguous_aliases_blocked_and_legitimate_aliases_kept():
    v = vocab.build_vocab([
        E("Peter Griffin", ("Peter", "Peter Griffin"), "character"),
        E('Miles "Tails" Prower', ("Tails",), "character"),
        E("Anura", ("Frog",), "other"),
        E("Trump Always Chickens Out", ("Taco", "Tacos"), "other"),
        E("The Muppet Joker", ("Kermit",), "character"),
        E("Dream", ("Clay", "Dreams"), "person"),
        E("Frog", (), "other"),
        E("Pepe the Frog", ("Pepe",), "character"),
        E("Feels Guy", ("Wojak",), "character"),
        E("The Legend of Zelda", ("Zelda",), "work"),
        E("Squidward Tentacles", ("Squidward",), "character"),
        E("The Lord of the Rings", ("LOTR",), "work"),
    ])
    for blocked in ("peter", "tails", "taco", "tacos", "kermit", "clay", "dreams"):
        assert blocked not in v.canonical
    # Entries literally named an ambiguous word remain their own canonical, not hijacked
    assert v.canonical["frog"] == "frog"
    assert v.canonical["dream"] == "dream"
    # Legitimate aliases and full names still resolve
    assert v.canonical["peter griffin"] == "peter griffin"
    assert v.canonical["pepe"] == "pepe the frog"
    assert v.canonical["wojak"] == "feels guy"
    assert v.canonical["zelda"] == "the legend of zelda"
    assert v.canonical["squidward"] == "squidward tentacles"
    assert v.canonical["lotr"] == "the lord of the rings"


def test_short_compact_alias_dropped():
    v = vocab.build_vocab([E("Test Entry", ("A.B.", "a-b", "valid"), "other")], min_alias_len=3)
    assert "a.b" not in v.canonical
    assert "a-b" not in v.canonical
    assert v.canonical["valid"] == "test entry"

import email.message
import io
import json
import re
import urllib.error
import urllib.parse

import pytest

import wikidata
from wikidata import Entry

WD = "http://www.wikidata.org/entity/"


def uri(v):
    return {"type": "uri", "value": v}


def lit(v, lang=None):
    cell = {"type": "literal", "value": v}
    if lang:
        cell["xml:lang"] = lang
    return cell


def date(v):
    return {"type": "literal", "datatype": "http://www.w3.org/2001/XMLSchema#dateTime", "value": v}


def row(qid, **cells):
    return {"item": uri(WD + qid), **cells}


PAGE1 = [
    # Two rows for one item (two P571 values, two P18 values): must merge.
    row(
        "Q100",
        itemLabel=lit("Distracted boyfriend", "en"),
        description=lit("stock photo meme", "en"),
        aliases=lit("Man looking at other woman\x1fDistracted boyfriend\x1fGirlfriend meme", "en"),
        classes=lit(f"{WD}Q2927074"),
        inception=date("+2017-08-01T00:00:00Z"),
        published=date("2015-11-02T00:00:00Z"),
        basedOn=lit(f"{WD}Q7"),
        kymId=lit("1306"),
        kymSlug=lit("distracted-boyfriend"),
        image=uri("http://commons.wikimedia.org/wiki/Special:FilePath/Distracted%20boyfriend%20%28meme%29.jpg"),
        enwiki=uri("https://en.wikipedia.org/wiki/Distracted_boyfriend"),
    ),
    row(
        "Q100",
        itemLabel=lit("Distracted boyfriend", "en"),
        aliases=lit("Girlfriend meme\x1fJealous girlfriend", "en"),
        classes=lit(f"{WD}Q2927074 {WD}Q1555508"),
        inception=date("2016-01-01T00:00:00Z"),
        basedOn=lit(f"{WD}Q8"),
        image=uri("http://commons.wikimedia.org/wiki/Special:FilePath/Other.jpg"),
    ),
    # No English label: name falls back to the title-cased KYM slug.
    row("Q200", kymSlug=lit("this-is-fine"), classes=lit(f"{WD}Q1076486 {WD}Q2927074")),
    # BCE date via P577 only.
    row("Q300", itemLabel=lit("Julius Caesar", "en"), classes=lit(f"{WD}Q5 {WD}Q2927074"),
        published=date("-0044-03-15T00:00:00Z")),
]
PAGE2 = [
    row("Q400", itemLabel=lit("Pepe", "en"), classes=lit(f"{WD}Q15773347")),
    row("Q500", itemLabel=lit("Harlem Shake", "en"), classes=lit(f"{WD}Q1656682")),
    row("Q600", itemLabel=lit("Q600", "en"), classes=lit(f"{WD}Q2927074")),  # label == QID: skipped
    row("Q700", itemLabel=lit("Doge", "en"), classes=lit(f"{WD}Q146")),
    row("Q800", classes=lit(f"{WD}Q2927074")),  # neither label nor slug: skipped
]


class FakeOpener:
    """Serves pages by the OFFSET in the query; throttles the first request once."""

    def __init__(self, pages, page_size):
        self.pages = pages
        self.page_size = page_size
        self.calls = []

    def __call__(self, req, timeout=None):
        self.calls.append(req)
        assert req.get_header("User-agent", "").startswith("memeget-atlas/")
        params = urllib.parse.parse_qs(urllib.parse.urlsplit(req.full_url).query)
        assert params["format"] == ["json"]
        query = params["query"][0]
        assert f"LIMIT {self.page_size} " in query
        if len(self.calls) == 1:
            headers = email.message.Message()
            headers["Retry-After"] = "0"
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", headers, None)
        offset = int(re.search(r"OFFSET (\d+)", query).group(1))
        index = offset // self.page_size
        page = self.pages[index] if index < len(self.pages) else []
        return io.BytesIO(json.dumps({"results": {"bindings": page}}).encode())


def test_fetch_pages_retries_and_caches(tmp_path):
    cache = tmp_path / "sub" / "wd.json"
    opener = FakeOpener([PAGE1, PAGE2], page_size=4)
    rows = wikidata.fetch(cache, page_size=4, sleep_s=0, opener=opener)
    assert rows == PAGE1 + PAGE2
    assert len(opener.calls) == 4  # 429, page 1, page 2, empty page
    assert json.loads(cache.read_text()) == rows

    def boom(*a, **k):
        raise AssertionError("network used despite cache")

    assert wikidata.fetch(cache, page_size=4, sleep_s=0, opener=boom) == rows

    opener2 = FakeOpener([PAGE2], page_size=4)
    assert wikidata.fetch(cache, page_size=4, sleep_s=0, opener=opener2, force=True) == PAGE2
    assert json.loads(cache.read_text()) == PAGE2


def test_fetch_gives_up_after_max_retries(tmp_path):
    calls = []

    def throttled(req, timeout=None):
        calls.append(req)
        headers = email.message.Message()
        headers["Retry-After"] = "0"
        raise urllib.error.HTTPError(req.full_url, 503, "Unavailable", headers, None)

    with pytest.raises(urllib.error.HTTPError):
        wikidata.fetch(tmp_path / "wd.json", sleep_s=0, opener=throttled)
    assert len(calls) == wikidata.MAX_RETRIES + 1
    assert not (tmp_path / "wd.json").exists()


def by_qid(entries):
    return {e.qid: e for e in entries}


def test_parse_merges_duplicate_rows():
    e = by_qid(wikidata.parse(PAGE1 + PAGE2))["Q100"]
    assert e.name == "Distracted boyfriend"
    assert e.description == "stock photo meme"
    assert e.aliases == ("Man looking at other woman", "Girlfriend meme", "Jealous girlfriend")
    assert e.based_on == ("Q7", "Q8")
    assert e.year == 2016  # earliest P571 wins over the earlier P577
    assert e.kind == "format"
    assert e.kym_id == "1306"
    assert e.kym_slug == "distracted-boyfriend"
    assert e.image == "Distracted boyfriend (meme).jpg"
    assert e.enwiki == "Distracted boyfriend"
    assert e.license == "CC0"


def test_parse_names_years_kinds_and_skips():
    entries = wikidata.parse(PAGE1 + PAGE2)
    assert [e.qid for e in entries] == ["Q100", "Q200", "Q300", "Q400", "Q500", "Q700"]
    got = by_qid(entries)
    assert got["Q200"].name == "This Is Fine"
    assert got["Q200"].kind == "phrase"
    assert got["Q200"].year is None
    assert got["Q300"].year == -44
    assert got["Q300"].kind == "person"
    assert got["Q400"].kind == "character"
    assert got["Q500"].kind == "event"
    assert got["Q700"].kind == "other"
    assert got["Q700"].image is None and got["Q700"].enwiki is None and got["Q700"].kym_id is None


@pytest.mark.parametrize("value, year", [
    ("+2011-01-01T00:00:00Z", 2011),
    ("2011-01-01T00:00:00Z", 2011),
    ("-0044-03-15T00:00:00Z", -44),
    ("http://www.wikidata.org/.well-known/genid/abc", None),
    ("", None),
])
def test_parse_year(value, year):
    assert wikidata.parse_year(value) == year


def test_save_load_round_trip(tmp_path):
    entries = wikidata.parse(PAGE1 + PAGE2) + [
        Entry("Q9", "Ünïcode “meme”", (), "", "other", None, (), None, None, None, None),
    ]
    path = tmp_path / "out" / "entries.jsonl"
    wikidata.save_entries(entries, path)
    assert wikidata.load_entries(path) == entries

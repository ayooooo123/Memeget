"""Fetch meme-related Wikidata items (CC0) and normalise them into Atlas entries."""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

ENDPOINT = "https://query.wikidata.org/sparql"
USER_AGENT = "memeget-atlas/0.1 (https://github.com/ayooooo123/Memeget)"
ALIAS_SEP = "\x1f"  # unit separator; the query asks for it as "\u001F"
MAX_RETRIES = 5
MAX_RETRY_AFTER_S = 60.0

# One output row per (item, label, description, dates, KYM ids, image, article) combination;
# parse() merges the duplicates. The paging subquery keeps each request well under the 60 s
# server timeout. __LIMIT__ / __OFFSET__ are substituted by page_query().
QUERY = r"""
SELECT ?item ?itemLabel ?description
       (GROUP_CONCAT(DISTINCT ?alias; separator="\u001F") AS ?aliases)
       (GROUP_CONCAT(DISTINCT ?class; separator=" ") AS ?classes)
       ?inception ?published
       (GROUP_CONCAT(DISTINCT ?basedOnItem; separator=" ") AS ?basedOn)
       ?kymId ?kymSlug ?image ?enwiki
WHERE {
  {
    SELECT DISTINCT ?item WHERE {
      { ?item wdt:P6760 [] . }
      UNION { ?item wdt:P13484 [] . }
      UNION { ?item wdt:P31/wdt:P279* wd:Q2927074 . }
    }
    ORDER BY ?item
    LIMIT __LIMIT__ OFFSET __OFFSET__
  }
  OPTIONAL { ?item rdfs:label ?itemLabel . FILTER(LANG(?itemLabel) = "en") }
  OPTIONAL { ?item schema:description ?description . FILTER(LANG(?description) = "en") }
  OPTIONAL { ?item skos:altLabel ?alias . FILTER(LANG(?alias) = "en") }
  OPTIONAL { ?item wdt:P31 ?class . }
  OPTIONAL { ?item wdt:P571 ?inception . }
  OPTIONAL { ?item wdt:P577 ?published . }
  OPTIONAL { ?item wdt:P144 ?basedOnItem . }
  OPTIONAL { ?item wdt:P6760 ?kymId . }
  OPTIONAL { ?item wdt:P13484 ?kymSlug . }
  OPTIONAL { ?item wdt:P18 ?image . }
  OPTIONAL { ?enwiki schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> . }
}
GROUP BY ?item ?itemLabel ?description ?inception ?published ?kymId ?kymSlug ?image ?enwiki
"""

# P31 class QID -> entry kind. Covers the most frequent classes of the 2026-12 fetch; extend as gaps show up.
KIND_BY_CLASS: dict[str, str] = {
    "Q5": "person",          # human
    "Q95074": "character",   # fictional character
    "Q15632617": "character",  # fictional human
    "Q15773347": "character",  # film character
    "Q15773317": "character",  # television character
    "Q15711870": "character",  # animated character
    "Q1569167": "character",   # video game character
    "Q3658341": "character",   # literary character
    "Q1114461": "character",   # comics character
    "Q80447738": "character",  # anime character
    "Q2927074": "format",    # Internet meme
    "Q1030329": "format",    # viral video
    "Q1049294": "format",    # emoji
    "Q1190554": "event",     # occurrence
    "Q1656682": "event",     # event
    "Q1076486": "phrase",    # catchphrase
    "Q184439": "phrase",     # slogan
    "Q7889": "work",         # video game
    "Q7058673": "work",      # video game series
    "Q11424": "work",        # film
    "Q202866": "work",       # animated film
    "Q5398426": "work",      # television series
    "Q117467246": "work",    # animated television series
    "Q21191270": "work",     # television series episode
    "Q526877": "work",       # web series
    "Q21198342": "work",     # manga series
    "Q7725634": "work",      # literary work
    "Q196600": "work",       # media franchise
    "Q7366": "work",         # song
    "Q134556": "work",       # single
    "Q482994": "work",       # album
    "Q105543609": "work",    # musical work/composition
    "Q35127": "brand",       # website
    "Q4830453": "brand",     # business
    "Q891723": "brand",      # public company
    "Q43229": "brand",       # organization
}
# When an item has classes of several kinds, the most specific kind wins.
KIND_PRIORITY = ("person", "character", "event", "phrase", "format", "work", "brand")

_QID = re.compile(r"Q\d+$")
_YEAR = re.compile(r"^([+-]?)(\d+)-")
_FILEPATH = "Special:FilePath/"


@dataclass(frozen=True)
class Entry:
    qid: str
    name: str
    aliases: tuple[str, ...]
    description: str
    kind: str  # "format" | "person" | "character" | "event" | "phrase" | "work" | "brand" | "other"
    year: int | None  # from P571 inception, else P577 publication date
    based_on: tuple[str, ...]  # QIDs from P144
    kym_id: str | None  # P6760
    kym_slug: str | None  # P13484
    image: str | None  # P18 Commons file name
    enwiki: str | None  # English Wikipedia title
    license: str = "CC0"


def save_entries(entries, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")


def load_entries(path: Path) -> list[Entry]:
    out = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                row["aliases"] = tuple(row["aliases"])
                row["based_on"] = tuple(row["based_on"])
                out.append(Entry(**row))
    return out


def page_query(limit: int, offset: int) -> str:
    return QUERY.replace("__LIMIT__", str(int(limit))).replace("__OFFSET__", str(int(offset)))


def _retry_after(err: urllib.error.HTTPError, attempt: int) -> float:
    value = err.headers.get("Retry-After") if err.headers is not None else None
    try:
        wait = float(value)
    except (TypeError, ValueError):
        wait = 5.0 * (attempt + 1)  # missing or HTTP-date form: plain linear backoff
    return min(max(wait, 0.0), MAX_RETRY_AFTER_S)


def _get_page(url: str, user_agent: str, opener) -> list[dict]:
    req = urllib.request.Request(
        url, headers={"User-Agent": user_agent, "Accept": "application/sparql-results+json"}
    )
    for attempt in range(MAX_RETRIES + 1):
        try:
            with opener(req, timeout=90) as resp:
                return json.load(resp)["results"]["bindings"]
        except urllib.error.HTTPError as err:
            if err.code not in (429, 500, 502, 503, 504) or attempt == MAX_RETRIES:
                raise
            time.sleep(_retry_after(err, attempt))
    raise AssertionError("unreachable")


def fetch(
    cache: Path,
    endpoint: str = ENDPOINT,
    user_agent: str = USER_AGENT,
    page_size: int = 2000,
    force: bool = False,
    sleep_s: float = 1.0,
    opener=urllib.request.urlopen,
) -> list[dict]:
    """All SPARQL result bindings, paged; cached as one JSON list at `cache`."""
    cache = Path(cache)
    if cache.is_file() and not force:
        return json.loads(cache.read_text(encoding="utf-8"))
    bindings: list[dict] = []
    offset = 0
    while True:
        params = urllib.parse.urlencode({"query": page_query(page_size, offset), "format": "json"})
        page = _get_page(f"{endpoint}?{params}", user_agent, opener)
        if not page:
            break
        bindings.extend(page)
        offset += page_size
        time.sleep(sleep_s)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.name + ".tmp")
    tmp.write_text(json.dumps(bindings, ensure_ascii=False), encoding="utf-8")
    tmp.replace(cache)
    return bindings


def _val(row: dict, key: str) -> str:
    cell = row.get(key)
    return cell["value"] if cell else ""


def _qid(uri: str) -> str:
    tail = uri.rstrip("/").rsplit("/", 1)[-1]
    return tail if _QID.match(tail) else ""


def parse_year(value: str) -> int | None:
    """'+2011-01-01T00:00:00Z' -> 2011, '-0044-03-15T00:00:00Z' -> -44."""
    m = _YEAR.match(value.strip())
    if not m:
        return None
    year = int(m.group(2))
    return -year if m.group(1) == "-" else year


def commons_file(uri: str) -> str:
    _, sep, tail = uri.partition(_FILEPATH)
    return urllib.parse.unquote(tail if sep else uri.rsplit("/", 1)[-1])


def enwiki_title(url: str) -> str:
    return urllib.parse.unquote(url.split("/wiki/", 1)[-1]).replace("_", " ")


def slug_title(slug: str) -> str:
    words = re.split(r"[-_\s]+", slug.strip())
    return " ".join(w[:1].upper() + w[1:] for w in words if w)


def _add(seq: list[str], *values: str) -> None:
    for v in values:
        if v and v not in seq:
            seq.append(v)


def kind_of(classes) -> str:
    kinds = {KIND_BY_CLASS[c] for c in classes if c in KIND_BY_CLASS}
    return next((k for k in KIND_PRIORITY if k in kinds), "other")


def parse(bindings) -> list[Entry]:
    merged: dict[str, dict] = {}
    for row in bindings:
        qid = _qid(_val(row, "item"))
        if not qid:
            continue
        m = merged.setdefault(qid, {
            "label": "", "description": "", "aliases": [], "classes": [], "based_on": [],
            "inception": [], "published": [], "kym_id": [], "kym_slug": [], "image": [], "enwiki": [],
        })
        if not m["label"]:
            m["label"] = _val(row, "itemLabel").strip()
        if not m["description"]:
            m["description"] = _val(row, "description").strip()
        _add(m["aliases"], *(a.strip() for a in _val(row, "aliases").split(ALIAS_SEP)))
        _add(m["classes"], *(_qid(c) for c in _val(row, "classes").split()))
        _add(m["based_on"], *(_qid(b) for b in _val(row, "basedOn").split()))
        for key, src in (("inception", "inception"), ("published", "published")):
            year = parse_year(_val(row, src))
            if year is not None and year not in m[key]:
                m[key].append(year)
        _add(m["kym_id"], _val(row, "kymId").strip())
        _add(m["kym_slug"], _val(row, "kymSlug").strip())
        if _val(row, "image"):
            _add(m["image"], commons_file(_val(row, "image")))
        if _val(row, "enwiki"):
            _add(m["enwiki"], enwiki_title(_val(row, "enwiki")))

    entries = []
    for qid, m in merged.items():
        slug = m["kym_slug"][0] if m["kym_slug"] else None
        name = m["label"] or (slug_title(slug) if slug else "")
        if not name or name == qid:
            continue
        years = m["inception"] or m["published"]
        folded = name.casefold()
        entries.append(Entry(
            qid=qid,
            name=name,
            aliases=tuple(a for a in m["aliases"] if a.casefold() != folded),
            description=m["description"],
            kind=kind_of(m["classes"]),
            year=min(years) if years else None,
            based_on=tuple(m["based_on"]),
            kym_id=m["kym_id"][0] if m["kym_id"] else None,
            kym_slug=slug,
            image=m["image"][0] if m["image"] else None,
            enwiki=m["enwiki"][0] if m["enwiki"] else None,
        ))
    entries.sort(key=lambda e: int(e.qid[1:]))
    return entries


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, required=True, help="JSON cache of raw SPARQL bindings")
    ap.add_argument("--out", type=Path, required=True, help="entries JSONL")
    ap.add_argument("--force", action="store_true", help="refetch even when the cache exists")
    ap.add_argument("--page-size", type=int, default=500, help="items per SPARQL page")
    args = ap.parse_args(argv)
    entries = parse(fetch(args.cache, force=args.force, page_size=args.page_size))
    save_entries(entries, args.out)
    counts = Counter(e.kind for e in entries)
    for kind in sorted(counts):
        print(f"{kind}\t{counts[kind]}")
    print(f"total\t{len(entries)}")


if __name__ == "__main__":
    main()

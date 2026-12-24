#!/usr/bin/env python3
"""Fetch clean CC0 Wikidata entities for the scaled Atlas v2 catalog pack.

Two-phase fetch:
1. Per-domain SPARQL pages select notable items (at least 2 sitelinks) by class/occupation.
2. Wikidata wbgetentities batches fill English labels, descriptions and aliases.

Every row is Wikidata CC0 metadata. No Commons images, TMDB data or research corpora are
read. Pages and batches are cached on disk so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Iterable

from wikidata import ENDPOINT, KIND_BY_CLASS, MAX_RETRIES, USER_AGENT, Entry, _qid, save_entries

# Specific media/person kinds beat broad KYM-listed format matches when selectors overlap.
SCALE_KIND_PRIORITY = ("person", "character", "work", "brand", "event", "phrase", "format", "other")

QID_HISTOGRAM_TEMPLATE = """SELECT ?links (COUNT(DISTINCT ?item) AS ?n) WHERE {
%s
?item wikibase:sitelinks ?links .
FILTER(?links >= %d)
} GROUP BY ?links
"""

QID_TEMPLATE = """SELECT ?item ?links WHERE {
%s
?item wikibase:sitelinks ?links .
FILTER(?links >= %d)
}
"""

API = "https://www.wikidata.org/w/api.php"

# Deterministic selector order; caps keep each domain broad while holding the pack in the 35 MB budget.
# All-time person selectors keep P18 for broad historical coverage; living/modern person selectors filter
# out deceased items (P570) without requiring P18 so notable living figures without portraits stay ranked.
SELECTORS: tuple[dict, ...] = (
    {
        "name": "characters",
        "kind": "character",
        "cap": 26000,
        "min_links": 1,
        "where": "?item wdt:P31 ?class . VALUES ?class { wd:Q95074 wd:Q15632617 wd:Q15773347 wd:Q15773317 wd:Q15711870 wd:Q1569167 wd:Q1114461 wd:Q80447738 }",
    },
    {
        "name": "actors",
        "kind": "person",
        "cap": 24000,
        "min_links": 3,
        "where": "?item wdt:P106 ?occupation . VALUES ?occupation { wd:Q33999 wd:Q10800557 wd:Q245068 wd:Q2405480 wd:Q10798782 wd:Q2259451 wd:Q17125263 } ?item wdt:P18 ?img .",
    },
    {
        "name": "works",
        "kind": "work",
        "cap": 20000,
        "min_links": 2,
        "where": "?item wdt:P31 ?class . VALUES ?class { wd:Q11424 wd:Q202866 wd:Q5398426 wd:Q117467246 wd:Q526877 wd:Q7889 wd:Q7058673 wd:Q196600 wd:Q21198342 }",
    },
    {
        "name": "meme_formats",
        "kind": "format",
        "cap": 4500,
        "min_links": 1,
        "where": "{ ?item wdt:P6760 ?kym . } UNION { ?item wdt:P13484 ?slug . } UNION { ?item wdt:P31/wdt:P279* wd:Q2927074 . }",
    },
    {
        "name": "politicians",
        "kind": "person",
        "cap": 15000,
        "min_links": 8,
        "where": "?item wdt:P106 wd:Q82955 . ?item wdt:P18 ?img .",
    },
    {
        "name": "tech_people",
        "kind": "person",
        "cap": 14000,
        "min_links": 3,
        "where": "?item wdt:P106 ?occupation . VALUES ?occupation { wd:Q43845 wd:Q82594 wd:Q81096 wd:Q131524 } ?item wdt:P18 ?img .",
    },
    {
        "name": "brands",
        "kind": "brand",
        "cap": 5000,
        "min_links": 2,
        "where": "?item wdt:P31 ?class . VALUES ?class { wd:Q35127 wd:Q4830453 wd:Q891723 wd:Q43229 wd:Q167270 wd:Q431289 }",
    },
    {
        "name": "living_actors_creators",
        "kind": "person",
        "living": True,
        "cap": 5000,
        "min_links": 5,
        "where": "?item wdt:P106 ?occupation . VALUES ?occupation { wd:Q33999 wd:Q10800557 wd:Q10798782 wd:Q245068 wd:Q2405480 wd:Q2259451 wd:Q17125263 wd:Q947873 wd:Q2722764 wd:Q15980158 wd:Q63975776 wd:Q2526255 } ?item wdt:P31 wd:Q5 . FILTER NOT EXISTS { ?item wdt:P570 ?died }",
    },
    {
        "name": "living_politicians",
        "kind": "person",
        "living": True,
        "cap": 2500,
        "min_links": 8,
        "where": "?item wdt:P106 ?occupation . VALUES ?occupation { wd:Q82955 wd:Q372436 wd:Q193391 wd:Q83307 } ?item wdt:P31 wd:Q5 . FILTER NOT EXISTS { ?item wdt:P570 ?died }",
    },
    {
        "name": "living_tech_founders",
        "kind": "person",
        "living": True,
        "cap": 5000,
        "min_links": 2,
        "where": "?item wdt:P106 ?occupation . VALUES ?occupation { wd:Q43845 wd:Q82594 wd:Q81096 wd:Q131524 wd:Q484876 wd:Q557880 wd:Q5482740 wd:Q18388830 wd:Q3391743 } ?item wdt:P31 wd:Q5 . FILTER NOT EXISTS { ?item wdt:P570 ?died }",
    },
    {
        "name": "living_public_figures",
        "kind": "person",
        "living": True,
        "cap": 3000,
        "min_links": 10,
        "where": "?item wdt:P106 ?occupation . VALUES ?occupation { wd:Q177220 wd:Q639669 wd:Q2252262 wd:Q2066131 wd:Q1930187 wd:Q10873124 wd:Q11774202 wd:Q36180 wd:Q901 } ?item wdt:P31 wd:Q5 . FILTER NOT EXISTS { ?item wdt:P570 ?died }",
    },
)

# Opt-in generic Wikidata P31 classes for TV networks, channels, broadcasters, studios, and streaming services.
TV_STREAMING_BRAND_SELECTOR: dict = {
    "name": "tv_streaming_brands",
    "kind": "brand",
    "cap": 2000,
    "min_links": 5,
    "where": (
        "?item wdt:P31 ?class . "
        "VALUES ?class { wd:Q1254874 wd:Q1616075 wd:Q2001305 wd:Q561068 "
        "wd:Q5009242 wd:Q59152282 wd:Q1126006 wd:Q1762059 wd:Q92483361 }"
    ),
}


# Opt-in generic Wikidata P31 classes closing RealMeme-DEV domain gaps
# (media franchises/comics/games, sports teams/leagues/tournaments, software/OS/consoles/consumer brands).
REAL_MEME_DOMAIN_SELECTORS: tuple[dict, ...] = (
    {
        "name": "media_franchises_comics",
        "kind": "work",
        "cap": 4000,
        "min_links": 3,
        "where": (
            "?item wdt:P31 ?class . "
            "VALUES ?class { wd:Q196600 wd:Q24856 wd:Q7058673 wd:Q838795 "
            "wd:Q21198342 wd:Q1643932 wd:Q14406742 wd:Q13417250 }"
        ),
    },
    {
        "name": "sports_teams_leagues",
        "kind": "brand",
        "cap": 3000,
        "min_links": 5,
        "where": (
            "?item wdt:P31 ?class . "
            "VALUES ?class { wd:Q12973014 wd:Q847017 wd:Q623109 wd:Q13406554 "
            "wd:Q17156793 wd:Q476028 }"
        ),
    },
    {
        "name": "software_consumer_brands",
        "kind": "brand",
        "cap": 3000,
        "min_links": 4,
        "where": (
            "?item wdt:P31 ?class . "
            "VALUES ?class { wd:Q9135 wd:Q8076 wd:Q7397 wd:Q35127 "
            "wd:Q167270 wd:Q431289 wd:Q2184715 }"
        ),
    },
)


def active_selectors(
    *,
    include_tv_streaming_brands: bool = False,
    include_real_meme_domains: bool = False,
) -> tuple[dict, ...]:
    """Return active Wikidata selectors, optionally appending opt-in domain classes."""
    selectors = SELECTORS
    if include_tv_streaming_brands:
        selectors = selectors + (TV_STREAMING_BRAND_SELECTOR,)
    if include_real_meme_domains:
        selectors = selectors + REAL_MEME_DOMAIN_SELECTORS
    return selectors


PAGEVIEWS_API = "https://wikimedia.org/api/rest_v1/metrics/pageviews/top/en.wikipedia/all-access"
ENWIKI_API = "https://en.wikipedia.org/w/api.php"
PAGEVIEWS_MONTHS: tuple[tuple[int, int], ...] = tuple(
    (y, m) for y in (2023, 2024, 2025) for m in range(1, 13)
) + tuple((2026, m) for m in range(1, 12))
PAGEVIEWS_SKIP_PREFIXES: tuple[str, ...] = (
    "Special:",
    "Wikipedia:",
    "File:",
    "Portal:",
    "Category:",
    "Template:",
    "Help:",
    "Talk:",
    "Main_Page",
    "Deaths_in_",
    "List_of_",
)

WORK_PEOPLE_PROPS: tuple[str, ...] = ("P161", "P371", "P170", "P175", "P57")
WORK_BRAND_PROPS: tuple[str, ...] = ("P449", "P750", "P272")
BRAND_PEOPLE_PROPS: tuple[str, ...] = ("P112", "P169", "P488")
FORMAT_PEOPLE_PROPS: tuple[str, ...] = ("P180", "P170")
FORMAT_WORK_PROPS: tuple[str, ...] = ("P1441",)


def is_living_selector(selector: dict) -> bool:
    """Return True when a selector targets living/modern people."""
    if "living" in selector:
        return bool(selector["living"])
    where = str(selector.get("where") or "")
    return selector.get("kind") == "person" and "wdt:P570" in where and "FILTER NOT EXISTS" in where


def _qid_sort_key(qid: str) -> tuple[int, str]:
    return (int(qid[1:]), qid) if len(qid) > 1 and qid[0] == "Q" and qid[1:].isdigit() else (10**18, qid)


def _is_retryable_wdqs_error(err: BaseException) -> bool:
    if isinstance(err, (TimeoutError, OSError, http.client.HTTPException, json.JSONDecodeError)):
        return True
    if isinstance(err, urllib.error.HTTPError):
        return err.code in (429, 500, 502, 503, 504)
    return isinstance(err, urllib.error.URLError)


def _is_wdqs_timeout_error(err: BaseException) -> bool:
    if isinstance(err, (TimeoutError, json.JSONDecodeError)):
        return True
    if isinstance(err, urllib.error.HTTPError):
        return err.code in (500, 504)
    if isinstance(err, urllib.error.URLError):
        return isinstance(err.reason, TimeoutError)
    return False


def _next_sitelinks_floor(current: int) -> int:
    return max(current + 2, int(current * 1.5) + 1)


def _get_json(url: str, timeout: float = 45.0) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    for attempt in range(MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as err:
            if err.code not in (429, 500, 502, 503, 504) or attempt == MAX_RETRIES:
                raise
            time.sleep(min(2 ** attempt, 30))
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, json.JSONDecodeError):
            if attempt == MAX_RETRIES:
                raise
            time.sleep(min(2 ** attempt, 30))
    raise AssertionError("unreachable")


def _parse_qid_links(data: dict) -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    for row in data["results"]["bindings"]:
        qid = _qid((row.get("item") or {}).get("value", ""))
        if not qid:
            continue
        try:
            links = int((row.get("links") or {}).get("value", "0"))
        except (TypeError, ValueError):
            links = 0
        rows.append((qid, links))
    return rows


def pick_sitelinks_threshold(histogram: dict[int, int], cap: int) -> int:
    """Lowest sitelinks cutoff that still yields at least cap distinct items."""
    if not histogram:
        return 2
    if sum(histogram.values()) <= cap:
        return min(histogram)
    seen = 0
    for links in sorted(histogram, reverse=True):
        seen += histogram[links]
        if seen >= cap:
            return int(links)
    return min(histogram)


def rank_qid_rows(rows: Iterable[tuple[str, int]], cap: int) -> list[str]:
    """Deduplicate rows and return the cap most notable items, highest sitelinks first."""
    best: dict[str, int] = {}
    for qid, links in rows:
        if qid and links > best.get(qid, -1):
            best[qid] = links
    ranked = sorted(best.items(), key=lambda item: (-item[1], int(item[0][1:]) if item[0][1:].isdigit() else item[0]))
    return [qid for qid, _links in ranked[:cap]]


def _query_json(query: str, timeout: float = 150.0) -> dict:
    url = f"{ENDPOINT}?{urllib.parse.urlencode({'query': query, 'format': 'json'})}"
    return _get_json(url, timeout=timeout)


def fetch_qids(selector: dict, cache_dir: Path, sleep_s: float) -> list[str]:
    qids, _links = fetch_qids_with_links(selector, cache_dir, sleep_s)
    return qids


def fetch_qids_with_links(
    selector: dict,
    cache_dir: Path,
    sleep_s: float,
    *,
    max_timeout_steps: int = 5,
) -> tuple[list[str], dict[str, int]]:
    ranked_path = cache_dir / f"qids-ranked-{selector['name']}.json"
    if ranked_path.is_file():
        cached = json.loads(ranked_path.read_text(encoding="utf-8"))
        if cached.get("threshold") is None:
            raise RuntimeError(f"cached selector {selector['name']} lacks sitelinks threshold (unsorted fallback disallowed)")
        cap = int(selector["cap"])
        qids = [str(q) for q in cached["qids"]][:cap]
        raw_links = cached.get("links") or {}
        return qids, {str(k): int(raw_links[k]) for k in qids if k in raw_links}

    min_links = int(selector.get("min_links", 2))
    histogram_path = cache_dir / f"histogram-{selector['name']}.json"
    if histogram_path.is_file():
        histogram = {int(k): int(v) for k, v in json.loads(histogram_path.read_text(encoding="utf-8")).items()}
        effective_min = min(histogram) if histogram else min_links
    else:
        cur_min = min_links
        data = None
        for step in range(max_timeout_steps + 1):
            try:
                data = _query_json(QID_HISTOGRAM_TEMPLATE % (selector["where"], cur_min))
                break
            except Exception as err:
                if not _is_wdqs_timeout_error(err) or step == max_timeout_steps:
                    raise
                if sleep_s > 0:
                    time.sleep(min(max(sleep_s, 1.0) * (2 ** step), 30.0))
                cur_min = _next_sitelinks_floor(cur_min)
        assert data is not None
        effective_min = cur_min
        histogram = {}
        for row in data["results"]["bindings"]:
            links = int((row.get("links") or {}).get("value", "0"))
            count = int((row.get("n") or {}).get("value", "0"))
            histogram[links] = histogram.get(links, 0) + count
        histogram_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = histogram_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({str(k): v for k, v in sorted(histogram.items())}), encoding="utf-8")
        tmp.replace(histogram_path)
        if sleep_s > 0:
            time.sleep(sleep_s)

    threshold = pick_sitelinks_threshold(histogram, int(selector["cap"])) if histogram else effective_min
    data = None
    cur_threshold = threshold
    for step in range(max_timeout_steps + 1):
        try:
            data = _query_json(QID_TEMPLATE % (selector["where"], cur_threshold))
            break
        except Exception as err:
            if not _is_wdqs_timeout_error(err) or step == max_timeout_steps:
                raise
            higher = [k for k in sorted(histogram) if k > cur_threshold]
            if not higher:
                raise
            if sleep_s > 0:
                time.sleep(min(max(sleep_s, 1.0) * (2 ** step), 30.0))
            cur_threshold = higher[0]
    assert data is not None
    threshold = cur_threshold
    rows = _parse_qid_links(data)
    qids = rank_qid_rows(rows, int(selector["cap"]))
    best_links: dict[str, int] = {}
    for qid, links in rows:
        if qid and links > best_links.get(qid, -1):
            best_links[qid] = links
    kept_links = {q: best_links.get(q, threshold) for q in qids}
    payload = {
        "selector": selector["name"],
        "threshold": threshold,
        "rows": len(rows),
        "qids": qids,
        "links": kept_links,
    }
    ranked_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ranked_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(ranked_path)
    if sleep_s > 0:
        time.sleep(sleep_s)
    print(f"{selector['name']} threshold={threshold} rows={len(rows)} qids={len(qids)}", flush=True)
    return qids, kept_links


def fetch_meta_batch(batch: list[str], cache_dir: Path) -> dict:
    key = "-".join(batch)
    path = cache_dir / "meta" / f"{batch[0]}-{len(batch)}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    params = {
        "action": "wbgetentities",
        "format": "json",
        "formatversion": "2",
        "ids": "|".join(batch),
        "props": "labels|descriptions|aliases|sitelinks",
        "sitefilter": "enwiki",
        "languages": "en",
        "languagefallback": "1",
    }
    data = _get_json(f"{API}?{urllib.parse.urlencode(params)}")
    entities = data.get("entities")
    if not isinstance(entities, dict):
        raise RuntimeError(f"wbgetentities failed for {batch[0]} ({len(batch)} ids): {data.get('error')}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(entities, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return entities


def parse_entities(entities: dict, kind: str) -> list[Entry]:
    out: list[Entry] = []
    for qid, entity in entities.items():
        if not isinstance(entity, dict) or entity.get("missing"):
            continue
        label = ((entity.get("labels") or {}).get("en") or {}).get("value", "").strip()
        if not label or label == qid:
            continue
        desc = ((entity.get("descriptions") or {}).get("en") or {}).get("value", "").strip()
        aliases = [
            a.get("value", "").strip()
            for a in (entity.get("aliases") or {}).get("en") or []
            if isinstance(a, dict) and a.get("value", "").strip()
        ]
        folded = label.casefold()
        deduped = []
        for alias in aliases:
            if alias.casefold() != folded and alias not in deduped:
                deduped.append(alias)
        enwiki_title = ((entity.get("sitelinks") or {}).get("enwiki") or {}).get("title")
        enwiki = str(enwiki_title).strip() if isinstance(enwiki_title, str) and enwiki_title.strip() else None
        out.append(
            Entry(
                qid=qid,
                name=label,
                aliases=tuple(deduped),
                description=desc,
                kind=kind,
                year=None,
                based_on=(),
                kym_id=None,
                kym_slug=None,
                image=None,
                enwiki=enwiki,
                license="CC0",
            )
        )
    return out


def merge_entries(entries: Iterable[Entry]) -> list[Entry]:
    priority = {kind: i for i, kind in enumerate(SCALE_KIND_PRIORITY)}
    out: dict[str, Entry] = {}
    for e in entries:
        prev = out.get(e.qid)
        if prev is None:
            out[e.qid] = e
            continue
        if priority.get(e.kind, 99) < priority.get(prev.kind, 99):
            out[e.qid] = e
        elif e.kind == prev.kind and (len(e.aliases), len(e.description)) > (len(prev.aliases), len(prev.description)):
            out[e.qid] = e
    return sorted(out.values(), key=lambda e: int(e.qid[1:]))


def fetch_p31_classes(
    qids: list[str],
    cache_file: Path,
    sleep_s: float = 0.5,
    opener=urllib.request.urlopen,
) -> dict[str, list[str]]:
    """Fetch Wikidata P31 class IDs for qids, cached as JSON so reruns stay offline."""
    cache_file = Path(cache_file)
    if cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        cached = {}
    missing = [q for q in qids if q not in cached]
    for i in range(0, len(missing), 400):
        batch = missing[i : i + 400]
        values = " ".join("wd:" + q for q in batch)
        query = "SELECT ?item ?class WHERE { VALUES ?item { %s } ?item wdt:P31 ?class . }" % values
        url = ENDPOINT + "?" + urllib.parse.urlencode({"query": query, "format": "json"})
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        for attempt in range(MAX_RETRIES):
            try:
                with opener(req, timeout=60) as resp:
                    data = json.load(resp)
                break
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, json.JSONDecodeError):
                if attempt + 1 == MAX_RETRIES:
                    raise
                time.sleep(min(5.0 * (attempt + 1), 30.0))
        grouped: dict[str, set[str]] = {q: set() for q in batch}
        for row in data["results"]["bindings"]:
            item = row["item"]["value"].rsplit("/", 1)[-1]
            cls = row["class"]["value"].rsplit("/", 1)[-1]
            if item in grouped:
                grouped[item].add(cls)
        for q in batch:
            cached[q] = sorted(grouped[q])
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_name(cache_file.name + ".tmp")
        tmp.write_text(json.dumps(cached, sort_keys=True), encoding="utf-8")
        tmp.replace(cache_file)
        time.sleep(sleep_s)
    return cached


def normalize_work_kinds(entries: Iterable[Entry], classes: dict[str, list[str]]) -> list[Entry]:
    """Reclassify KYM-listed format items whose Wikidata P31 class is a work."""
    out: list[Entry] = []
    for e in entries:
        kind = "work" if e.kind == "format" and any(KIND_BY_CLASS.get(c) == "work" for c in classes.get(e.qid, ())) else e.kind
        out.append(replace(e, kind=kind) if kind != e.kind else e)
    return out


def fetch_character_works(
    qids: list[str],
    cache_file: Path,
    sleep_s: float = 0.4,
    opener=urllib.request.urlopen,
) -> dict[str, list[str]]:
    """Fetch P1441 (present in work) / P1080 (from narrative universe) English labels for characters."""
    cache_file = Path(cache_file)
    cached: dict[str, list[str]] = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.is_file() else {}
    missing = [q for q in qids if q not in cached]
    for i in range(0, len(missing), 300):
        batch = missing[i : i + 300]
        values = " ".join("wd:" + q for q in batch)
        query = (
            "SELECT ?item ?workLabel WHERE { VALUES ?item { %s } "
            "{ ?item wdt:P1441 ?work . } UNION { ?item wdt:P1080 ?work . } "
            "?work rdfs:label ?workLabel . FILTER(LANG(?workLabel) = 'en') }"
        ) % values
        url = ENDPOINT + "?" + urllib.parse.urlencode({"query": query, "format": "json"})
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        for attempt in range(MAX_RETRIES):
            try:
                with opener(req, timeout=60) as resp:
                    data = json.load(resp)
                break
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, json.JSONDecodeError):
                if attempt + 1 == MAX_RETRIES:
                    raise
                time.sleep(min(5.0 * (attempt + 1), 30.0))
        grouped: dict[str, list[str]] = {q: [] for q in batch}
        for row in data["results"]["bindings"]:
            item = row["item"]["value"].rsplit("/", 1)[-1]
            lbl = (row.get("workLabel") or {}).get("value", "").strip()
            if item in grouped and lbl and lbl not in grouped[item]:
                grouped[item].append(lbl)
        for q in batch:
            cached[q] = grouped[q][:3]
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_name(cache_file.name + ".tmp")
        tmp.write_text(json.dumps(cached, sort_keys=True, ensure_ascii=False), encoding="utf-8")
        tmp.replace(cache_file)
        time.sleep(sleep_s)
    return cached


def enrich_character_descriptions(entries: Iterable[Entry], works_by_qid: dict[str, list[str]]) -> list[Entry]:
    """Append franchise/work name when a character description is generic and omits it."""
    out: list[Entry] = []
    for e in entries:
        works = works_by_qid.get(e.qid) or []
        if e.kind == "character" and works:
            primary = works[0]
            desc = e.description.strip()
            if primary.casefold() not in desc.casefold() and primary.casefold() not in e.name.casefold():
                new_desc = f"{desc} from {primary}" if desc else f"fictional character from {primary}"
                e = replace(e, description=new_desc)
        out.append(e)
    return out


def _sparql_fetch_edges(
    batch: list[str],
    props: tuple[str, ...],
    sleep_s: float,
    opener,
) -> list[tuple[str, str, str]]:
    values = " ".join("wd:" + q for q in batch)
    prop_values = " ".join("wdt:" + p for p in props)
    query = (
        "SELECT ?item ?prop ?target WHERE { "
        f"VALUES ?item {{ {values} }} "
        f"VALUES ?prop {{ {prop_values} }} "
        "?item ?prop ?target . }"
    )
    url = ENDPOINT + "?" + urllib.parse.urlencode({"query": query, "format": "json"})
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    data = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            with opener(req, timeout=60) as resp:
                data = json.load(resp)
            break
        except Exception as err:
            if not _is_retryable_wdqs_error(err) or attempt == MAX_RETRIES:
                raise
            if sleep_s > 0:
                time.sleep(min(max(sleep_s, 1.0) * (2 ** attempt), 30.0))
    assert data is not None
    batch_set = set(batch)
    edges: list[tuple[str, str, str]] = []
    for row in data["results"]["bindings"]:
        item = _qid((row.get("item") or {}).get("value", ""))
        prop = str((row.get("prop") or {}).get("value", "")).rsplit("/", 1)[-1]
        target = _qid((row.get("target") or {}).get("value", ""))
        if item and target and item in batch_set:
            edges.append((item, prop, target))
    return edges


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def fetch_context_graph(
    work_qids: list[str],
    brand_qids: list[str],
    format_qids: list[str],
    catalog_qids: set[str],
    cache_file: Path,
    sleep_s: float = 0.4,
    opener=urllib.request.urlopen,
    *,
    people_qids: set[str] | None = None,
    batch_size: int = 200,
) -> dict[str, dict[str, list[str]]]:
    """Fetch CC0 Wikidata work/brand/template context edges, cached incrementally on disk."""
    cache_file = Path(cache_file)
    if cache_file.is_file():
        raw_cache = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        raw_cache = {}
    cache: dict[str, dict[str, list[str]]] = {
        "work_to_people": dict(raw_cache.get("work_to_people") or {}),
        "work_to_brands": dict(raw_cache.get("work_to_brands") or {}),
        "brand_to_people": dict(raw_cache.get("brand_to_people") or {}),
        "template_to_people": dict(raw_cache.get("template_to_people") or {}),
        "template_to_works": dict(raw_cache.get("template_to_works") or {}),
    }

    sorted_works = sorted(set(work_qids), key=_qid_sort_key)
    sorted_brands = sorted(set(brand_qids), key=_qid_sort_key)
    sorted_formats = sorted(set(format_qids), key=_qid_sort_key)
    dirty = not cache_file.is_file()

    missing_works = [q for q in sorted_works if q not in cache["work_to_people"] or q not in cache["work_to_brands"]]
    work_people_set = set(WORK_PEOPLE_PROPS)
    work_brand_set = set(WORK_BRAND_PROPS)
    for i in range(0, len(missing_works), batch_size):
        batch = missing_works[i : i + batch_size]
        edges = _sparql_fetch_edges(batch, WORK_PEOPLE_PROPS + WORK_BRAND_PROPS, sleep_s, opener)
        wp: dict[str, set[str]] = {q: set() for q in batch}
        wb: dict[str, set[str]] = {q: set() for q in batch}
        for item, prop, target in edges:
            if prop in work_people_set:
                wp[item].add(target)
            elif prop in work_brand_set:
                wb[item].add(target)
        for q in batch:
            cache["work_to_people"][q] = sorted(wp[q], key=_qid_sort_key)
            cache["work_to_brands"][q] = sorted(wb[q], key=_qid_sort_key)
        _write_json_atomic(cache_file, cache)
        dirty = False
        if sleep_s > 0:
            time.sleep(sleep_s)

    missing_brands = [q for q in sorted_brands if q not in cache["brand_to_people"]]
    brand_people_set = set(BRAND_PEOPLE_PROPS)
    for i in range(0, len(missing_brands), batch_size):
        batch = missing_brands[i : i + batch_size]
        edges = _sparql_fetch_edges(batch, BRAND_PEOPLE_PROPS, sleep_s, opener)
        bp: dict[str, set[str]] = {q: set() for q in batch}
        for item, prop, target in edges:
            if prop in brand_people_set:
                bp[item].add(target)
        for q in batch:
            cache["brand_to_people"][q] = sorted(bp[q], key=_qid_sort_key)
        _write_json_atomic(cache_file, cache)
        dirty = False
        if sleep_s > 0:
            time.sleep(sleep_s)

    missing_formats = [
        q for q in sorted_formats if q not in cache["template_to_people"] or q not in cache["template_to_works"]
    ]
    fmt_people_set = set(FORMAT_PEOPLE_PROPS)
    fmt_work_set = set(FORMAT_WORK_PROPS)
    for i in range(0, len(missing_formats), batch_size):
        batch = missing_formats[i : i + batch_size]
        edges = _sparql_fetch_edges(batch, FORMAT_PEOPLE_PROPS + FORMAT_WORK_PROPS, sleep_s, opener)
        tp: dict[str, set[str]] = {q: set() for q in batch}
        tw: dict[str, set[str]] = {q: set() for q in batch}
        for item, prop, target in edges:
            if prop in fmt_people_set:
                tp[item].add(target)
            elif prop in fmt_work_set:
                tw[item].add(target)
        for q in batch:
            cache["template_to_people"][q] = sorted(tp[q], key=_qid_sort_key)
            cache["template_to_works"][q] = sorted(tw[q], key=_qid_sort_key)
        _write_json_atomic(cache_file, cache)
        dirty = False
        if sleep_s > 0:
            time.sleep(sleep_s)

    if dirty:
        _write_json_atomic(cache_file, cache)

    catalog = set(catalog_qids)
    non_people = set(sorted_works) | set(sorted_brands) | set(sorted_formats)
    allowed_people = (catalog & set(people_qids)) if people_qids is not None else catalog
    allowed_template_people = (catalog & set(people_qids)) if people_qids is not None else (catalog - non_people)

    def _filter_map(source_qids: list[str], raw: dict[str, list[str]], allowed: set[str]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for src in source_qids:
            kept = sorted({t for t in raw.get(src, ()) if t in allowed}, key=_qid_sort_key)
            if kept:
                out[src] = kept
        return out

    work_to_people = _filter_map(sorted_works, cache["work_to_people"], allowed_people)
    work_to_brands = _filter_map(sorted_works, cache["work_to_brands"], catalog)
    brand_to_people = _filter_map(sorted_brands, cache["brand_to_people"], allowed_people)
    template_to_people = _filter_map(sorted_formats, cache["template_to_people"], allowed_template_people)
    template_to_works = _filter_map(sorted_formats, cache["template_to_works"], catalog)

    def _invert(adj: dict[str, list[str]]) -> dict[str, list[str]]:
        inv: dict[str, set[str]] = {}
        for src, targets in adj.items():
            for tgt in targets:
                inv.setdefault(tgt, set()).add(src)
        return {k: sorted(inv[k], key=_qid_sort_key) for k in sorted(inv, key=_qid_sort_key)}

    return {
        "work_to_people": work_to_people,
        "work_to_brands": work_to_brands,
        "brand_to_people": brand_to_people,
        "template_to_people": template_to_people,
        "template_to_works": template_to_works,
        "person_to_works": _invert(work_to_people),
        "person_to_brands": _invert(brand_to_people),
    }


def fetch_enwiki_pageviews_people(
    cache_dir: Path,
    *,
    cap: int = 3500,
    months: tuple[tuple[int, int], ...] = PAGEVIEWS_MONTHS,
    sleep_s: float = 0.1,
    getter=_get_json,
) -> tuple[list[str], dict[str, int]]:
    """Fetch top English Wikipedia pageview-ranked humans (P31=Q5) via Wikimedia CC0 Analytics API.

    Captures modern/living English-culture public figures, actors, creators, politicians, and
    tech founders with strong English readership even when they have few non-English sitelinks.
    Cached atomically on disk for reproducibility.
    """
    if cap <= 0:
        return [], {}
    cache_file = Path(cache_dir) / "qids-pageviews-enwiki_people.json"
    if cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        qids = [str(q) for q in cached.get("qids", [])][:cap]
        raw_links = cached.get("links") or {}
        links = {str(k): int(raw_links[k]) for k in qids if k in raw_links}
        if len(qids) >= cap or cached.get("exhausted"):
            return qids, links

    views_by_title: dict[str, int] = {}
    for year, month in months:
        url = f"{PAGEVIEWS_API}/{year:04d}/{month:02d}/all-days"
        try:
            data = getter(url, 30.0)
        except urllib.error.HTTPError as err:
            if err.code == 404:
                continue
            raise
        items = data.get("items") or []
        if not items:
            continue
        for row in items[0].get("articles") or []:
            title = str(row.get("article") or "").strip()
            if not title or any(title.startswith(pfx) for pfx in PAGEVIEWS_SKIP_PREFIXES):
                continue
            views_by_title[title] = views_by_title.get(title, 0) + int(row.get("views") or 0)
        if sleep_s > 0:
            time.sleep(sleep_s)

    ranked_titles = sorted(views_by_title.items(), key=lambda kv: (-kv[1], kv[0]))
    title_limit = min(len(ranked_titles), max(cap * 3, 6000))
    candidate_titles = [t for t, _ in ranked_titles[:title_limit]]

    # Resolve enwiki titles -> Wikidata QIDs preserving pageviews rank.
    title_to_qid: dict[str, str] = {}
    for i in range(0, len(candidate_titles), 50):
        batch = candidate_titles[i : i + 50]
        params = {
            "action": "query",
            "titles": "|".join(t.replace("_", " ") for t in batch),
            "prop": "pageprops",
            "ppprop": "wikibase_item",
            "redirects": "1",
            "format": "json",
        }
        data = getter(f"{ENWIKI_API}?{urllib.parse.urlencode(params)}", 30.0)
        qobj = data.get("query") or {}
        norm_map = {n["from"]: n["to"] for n in (qobj.get("normalized") or [])}
        redir_map = {r["from"]: r["to"] for r in (qobj.get("redirects") or [])}
        page_qid: dict[str, str] = {}
        for page in (qobj.get("pages") or {}).values():
            q = (page.get("pageprops") or {}).get("wikibase_item")
            t = page.get("title")
            if q and t and str(q).startswith("Q"):
                page_qid[str(t)] = str(q)
        for raw_t in batch:
            t = raw_t.replace("_", " ")
            t = norm_map.get(t, t)
            t = redir_map.get(t, t)
            if t in page_qid:
                title_to_qid[raw_t] = page_qid[t]
        if sleep_s > 0:
            time.sleep(sleep_s)

    ordered_qids: list[str] = []
    seen_q: set[str] = set()
    for t in candidate_titles:
        q = title_to_qid.get(t)
        if q and q not in seen_q:
            seen_q.add(q)
            ordered_qids.append(q)

    # Filter strictly to humans (P31=Q5) via Wikidata wbgetentities and capture sitelinks count.
    human_qids: list[str] = []
    human_links: dict[str, int] = {}
    for i in range(0, len(ordered_qids), 50):
        batch = ordered_qids[i : i + 50]
        params = {
            "action": "wbgetentities",
            "ids": "|".join(batch),
            "props": "claims|sitelinks",
            "format": "json",
        }
        data = getter(f"{API}?{urllib.parse.urlencode(params)}", 45.0)
        ents = data.get("entities") or {}
        for q in batch:
            ent = ents.get(q) or {}
            p31 = ent.get("claims", {}).get("P31") or []
            is_human = any(
                (c.get("mainsnak", {}).get("datavalue", {}).get("value") or {}).get("id") == "Q5"
                for c in p31
                if isinstance(c, dict)
            )
            if is_human:
                human_qids.append(q)
                human_links[q] = len(ent.get("sitelinks") or {})
        if sleep_s > 0:
            time.sleep(sleep_s)

    payload = {
        "source": "wikimedia-enwiki-pageviews-cc0",
        "months": [f"{y:04d}-{m:02d}" for y, m in months],
        "titles_ranked": len(ranked_titles),
        "qids": human_qids,
        "links": human_links,
        "exhausted": True,
    }
    _write_json_atomic(cache_file, payload)
    kept = human_qids[:cap]
    return kept, {q: human_links[q] for q in kept if q in human_links}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sitelinks-out", type=Path, default=None)
    ap.add_argument("--context-graph-out", type=Path, default=None)
    ap.add_argument("--enrich-character-works", action="store_true")
    ap.add_argument("--enwiki-pageviews-cap", type=int, default=3500)
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sleep", type=float, default=0.5)
    ap.add_argument("--selectors", default="")
    ap.add_argument("--include-tv-streaming-brands", action="store_true")
    ap.add_argument("--include-real-meme-domains", action="store_true")
    args = ap.parse_args(argv)
    available_selectors = active_selectors(
        include_tv_streaming_brands=args.include_tv_streaming_brands,
        include_real_meme_domains=args.include_real_meme_domains,
    )
    wanted = {s.strip() for s in args.selectors.split(",") if s.strip()}
    selected = [s for s in available_selectors if not wanted or s["name"] in wanted]
    if wanted and len(wanted) != len(selected):
        raise SystemExit(f"unknown selectors: {sorted(wanted - {s['name'] for s in selected})}")
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    qid_kind: dict[str, str] = {}
    qid_links: dict[str, int] = {}
    counts: dict[str, int] = {}
    for selector in selected:
        qids, links_map = fetch_qids_with_links(selector, args.cache_dir, args.sleep)
        counts[selector["name"]] = len(qids)
        for qid in qids:
            if links_map.get(qid, 0) > qid_links.get(qid, 0):
                qid_links[qid] = links_map.get(qid, 0)
            prev = qid_kind.get(qid)
            if prev is None:
                qid_kind[qid] = selector["kind"]
            else:
                # Keep the higher-priority kind when domains overlap.
                prio = {k: i for i, k in enumerate(SCALE_KIND_PRIORITY)}
                if prio.get(selector["kind"], 99) < prio.get(prev, 99):
                    qid_kind[qid] = selector["kind"]
        print(f"selector={selector['name']} qids={len(qids)}", flush=True)

    if args.enwiki_pageviews_cap > 0 and (not wanted or "enwiki_pageviews_people" in wanted):
        pv_qids, pv_links = fetch_enwiki_pageviews_people(
            args.cache_dir,
            cap=args.enwiki_pageviews_cap,
            sleep_s=min(args.sleep, 0.15),
        )
        counts["enwiki_pageviews_people"] = len(pv_qids)
        prio = {k: i for i, k in enumerate(SCALE_KIND_PRIORITY)}
        for qid in pv_qids:
            if pv_links.get(qid, 0) > qid_links.get(qid, 0):
                qid_links[qid] = pv_links.get(qid, 0)
            prev = qid_kind.get(qid)
            if prev is None or prio.get("person", 99) < prio.get(prev, 99):
                qid_kind[qid] = "person"
        print(f"selector=enwiki_pageviews_people qids={len(pv_qids)}", flush=True)

    ordered = sorted(qid_kind)
    batches = [ordered[i : i + args.batch_size] for i in range(0, len(ordered), args.batch_size)]
    entries: list[Entry] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_meta_batch, b, args.cache_dir): b for b in batches}
        done = 0
        for fut in as_completed(futures):
            batch = futures[fut]
            entities = fut.result()
            kinds: dict[str, str] = {}
            for qid in batch:
                kinds[qid] = qid_kind[qid]
            # parse per-kind so group selectors keep their intended kind
            for kind in sorted(set(kinds.values())):
                sub = {qid: entities[qid] for qid in batch if kinds[qid] == kind and qid in entities}
                entries.extend(parse_entities(sub, kind))
            done += 1
            if done % 20 == 0 or done == len(batches):
                print(f"meta batches {done}/{len(batches)}", flush=True)
    merged = merge_entries(entries)
    fmt_qids = sorted({e.qid for e in merged if e.kind == "format"}, key=lambda q: int(q[1:]))
    classes = fetch_p31_classes(fmt_qids, args.cache_dir / "p31-format-classes.json", args.sleep)
    merged = normalize_work_kinds(merged, classes)
    if args.enrich_character_works:
        char_qids = sorted({e.qid for e in merged if e.kind == "character"}, key=lambda q: int(q[1:]))
        works_map = fetch_character_works(char_qids, args.cache_dir / "character-works.json", args.sleep)
        merged = enrich_character_descriptions(merged, works_map)
    save_entries(merged, args.out)
    if args.sitelinks_out is not None:
        args.sitelinks_out.parent.mkdir(parents=True, exist_ok=True)
        args.sitelinks_out.write_text(json.dumps(qid_links, sort_keys=True), encoding="utf-8")
    if args.context_graph_out is not None:
        work_qids = sorted({e.qid for e in merged if e.kind == "work"}, key=_qid_sort_key)
        brand_qids = sorted({e.qid for e in merged if e.kind == "brand"}, key=_qid_sort_key)
        format_qids = sorted({e.qid for e in merged if e.kind == "format"}, key=_qid_sort_key)
        catalog_qids = {e.qid for e in merged}
        people_qids = {e.qid for e in merged if e.kind in ("person", "character")}
        graph = fetch_context_graph(
            work_qids,
            brand_qids,
            format_qids,
            catalog_qids,
            args.cache_dir / "context-graph.json",
            sleep_s=args.sleep,
            people_qids=people_qids,
        )
        _write_json_atomic(args.context_graph_out, graph)
    print(json.dumps({"selectors": counts, "qids": len(ordered), "entries": len(merged)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

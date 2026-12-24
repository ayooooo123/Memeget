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

# Deterministic selector order; caps keep each domain broad while holding the pack in budget.
# People selectors require a portrait (P18) so visual/face entities stay prioritized and SPARQL avoids timeouts.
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
        "min_links": 2,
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
        "min_links": 5,
        "where": "?item wdt:P106 wd:Q82955 . ?item wdt:P18 ?img .",
    },
    {
        "name": "tech_people",
        "kind": "person",
        "cap": 14000,
        "min_links": 2,
        "where": "?item wdt:P106 ?occupation . VALUES ?occupation { wd:Q43845 wd:Q82594 wd:Q81096 wd:Q131524 } ?item wdt:P18 ?img .",
    },
    {
        "name": "brands",
        "kind": "brand",
        "cap": 5000,
        "min_links": 2,
        "where": "?item wdt:P31 ?class . VALUES ?class { wd:Q35127 wd:Q4830453 wd:Q891723 wd:Q43229 wd:Q167270 wd:Q431289 }",
    },
)


def _get_json(url: str, timeout: float = 45.0) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    for attempt in range(MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as err:
            if err.code not in (429, 500, 502, 503, 504) or attempt == MAX_RETRIES:
                raise
            time.sleep(min(2 ** attempt, 20))
        except (urllib.error.URLError, TimeoutError):
            if attempt == MAX_RETRIES:
                raise
            time.sleep(min(2 ** attempt, 20))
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


def fetch_qids_with_links(selector: dict, cache_dir: Path, sleep_s: float) -> tuple[list[str], dict[str, int]]:
    ranked_path = cache_dir / f"qids-ranked-{selector['name']}.json"
    if ranked_path.is_file():
        cached = json.loads(ranked_path.read_text(encoding="utf-8"))
        if cached.get("threshold") is None:
            raise RuntimeError(f"cached selector {selector['name']} lacks sitelinks threshold (unsorted fallback disallowed)")
        qids = [str(q) for q in cached["qids"]]
        raw_links = cached.get("links") or {}
        return qids, {str(k): int(v) for k, v in raw_links.items()}

    min_links = int(selector.get("min_links", 2))
    histogram_path = cache_dir / f"histogram-{selector['name']}.json"
    if histogram_path.is_file():
        histogram = {int(k): int(v) for k, v in json.loads(histogram_path.read_text(encoding="utf-8")).items()}
    else:
        data = _query_json(QID_HISTOGRAM_TEMPLATE % (selector["where"], min_links))
        histogram: dict[int, int] = {}
        for row in data["results"]["bindings"]:
            links = int((row.get("links") or {}).get("value", "0"))
            count = int((row.get("n") or {}).get("value", "0"))
            histogram[links] = histogram.get(links, 0) + count
        histogram_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = histogram_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({str(k): v for k, v in sorted(histogram.items())}), encoding="utf-8")
        tmp.replace(histogram_path)
        time.sleep(sleep_s)

    threshold = pick_sitelinks_threshold(histogram, int(selector["cap"]))
    data = _query_json(QID_TEMPLATE % (selector["where"], threshold))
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
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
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
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sitelinks-out", type=Path, default=None)
    ap.add_argument("--enrich-character-works", action="store_true")
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sleep", type=float, default=0.5)
    ap.add_argument("--selectors", default="")
    args = ap.parse_args(argv)
    wanted = {s.strip() for s in args.selectors.split(",") if s.strip()}
    selected = [s for s in SELECTORS if not wanted or s["name"] in wanted]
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
    print(json.dumps({"selectors": counts, "qids": len(ordered), "entries": len(merged)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

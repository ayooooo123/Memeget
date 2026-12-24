#!/usr/bin/env python3
"""Fetch leak-safe, non-P18 Wikimedia Commons visual prototypes for Atlas entities.

The pipeline is deliberately generic: select catalog entities by kind and Wikidata
sitelinks count, fetch their Commons category (P373) images, exclude each entity's
P18 and English Wikipedia pageimage, reject non-CC/PD media, download small thumbnails
and run a fail-closed WorldBench leak check (URL, SHA-256 and DCT pHash hamming <= 8)
before writing a prototype manifest. A missing or malformed leak index aborts the run.

Heavy work runs on a build host. No images or leak-index rows are written into the repo.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from wikidata import USER_AGENT, Entry, load_entries

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
ENWIKI_API = "https://en.wikipedia.org/w/api.php"
SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"
MAX_PHASH_HAMMING = 8
MAX_PROTOTYPES_PER_ENTITY = 3
MAX_CANDIDATES_TO_DOWNLOAD = 6
THUMB_WIDTH = 384
DEFAULT_KINDS = ("person", "character", "format", "work")

_HTML_TAG = re.compile(r"<[^>]+>")
_DCT_MATRIX = None


def _get_json(url: str, timeout: float = 45.0, retries: int = 4) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as err:
            if err.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise
            wait = float(err.headers.get("Retry-After", "0") or 0) or min(2**attempt, 15)
            time.sleep(min(wait, 30.0))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            if attempt == retries:
                raise
            time.sleep(min(2**attempt, 15.0))
    raise AssertionError("unreachable")


def normalize_title(title: str) -> str:
    value = urllib.parse.unquote(str(title or "")).replace("_", " ").strip()
    if value.casefold().startswith("file:"):
        value = value[5:].strip()
    return " ".join(value.split()).casefold()


def normalize_url(url: str) -> str:
    parts = urllib.parse.urlsplit(str(url or "").strip())
    path = urllib.parse.unquote(parts.path).replace("_", " ").casefold()
    return f"{parts.scheme.casefold()}://{parts.netloc.casefold()}{path}".rstrip("/")


def _title_from_file_url(url: str) -> str:
    value = urllib.parse.unquote(str(url or ""))
    return normalize_title(value.rsplit("/", 1)[-1])


def load_leak_index(path: Path) -> dict:
    """Load the private WorldBench leak index; missing, empty or malformed data fails closed."""
    if not path or not path.is_file():
        raise ValueError("leak index is missing")
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("rows") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("leak index has no rows")
    urls: set[str] = set()
    titles: set[str] = set()
    shas: set[str] = set()
    phashes: list[tuple[int, str]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("malformed leak index row")
        url = row.get("url")
        sha = row.get("sha256")
        phash = row.get("phash")
        if not isinstance(url, str) or not url or not isinstance(sha, str) or len(sha) != 64 or not isinstance(phash, int):
            raise ValueError("leak index row lacks url/sha256/phash")
        urls.add(normalize_url(url))
        if row.get("title"):
            titles.add(normalize_title(row["title"]))
        shas.add(sha.casefold())
        phashes.append((phash, str(row.get("id", ""))))
    return {"urls": urls, "titles": titles, "shas": shas, "phashes": phashes, "row_count": len(rows)}


def _dct_matrix(n: int = 32):
    global _DCT_MATRIX
    if _DCT_MATRIX is None:
        import numpy as np

        k = np.arange(n, dtype=np.float32)[:, None]
        i = np.arange(n, dtype=np.float32)[None, :]
        mat = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(1.0 / (2.0 * n))
        mat[0, :] *= np.sqrt(2.0)
        _DCT_MATRIX = mat
    return _DCT_MATRIX


def phash_image(path: Path) -> int:
    """Exact 64-bit DCT pHash used by the WorldBench leak gate."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        arr = np.asarray(image, dtype=np.float32)
    mat = _dct_matrix(32)
    low = mat @ arr @ mat.T
    block = low[:8, :8].copy()
    vals = block.flatten()[1:]
    median = float(np.median(vals))
    bits = 0
    for idx, value in enumerate(block.flatten()):
        if idx == 0:
            continue
        if value > median:
            bits |= 1 << (idx - 1)
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def leak_reasons(description_url: str, title: str, sha256: str, phash: int | None, index: dict) -> list[str]:
    reasons: list[str] = []
    if normalize_url(description_url) in index["urls"]:
        reasons.append("url")
    if normalize_title(title) in index["titles"]:
        reasons.append("title")
    if sha256.casefold() in index["shas"]:
        reasons.append("sha256")
    if phash is not None and any(hamming(phash, known) <= MAX_PHASH_HAMMING for known, _id in index["phashes"]):
        reasons.append("phash")
    return reasons


_JUNK_FILENAME_TOKENS = frozenset(
    {
        "graffiti", "autograph", "signature", "map", "diagram", "chart", "logo", "emblem",
        "coat", "arms", "flag", "grave", "tomb", "cemetery", "memorial", "plaque", "stamp",
        "coin", "medal", "street", "road", "building", "house", "statue", "bust", "wax",
        "caricature", "bdsm", "whipped", "cosplay", "cosplayer", "fanart",
    }
)


def license_tier(short_name: str) -> str:
    """Classify a Commons LicenseShortName for shippability audit."""
    name = _HTML_TAG.sub("", str(short_name or "")).strip()
    folded = name.casefold()
    if not folded:
        return "disallowed"
    if "fair use" in folded or "gfdl" in folded or "noncommercial" in folded or "no derivative" in folded:
        return "disallowed"
    if re.search(r"\b(?:nc|nd)\b", folded):
        return "disallowed"
    if "public domain" in folded or folded.startswith("pd") or "no restrictions" in folded or "cc0" in folded or "cc-zero" in folded:
        return "pd_cc0"
    if folded.startswith("cc"):
        if re.search(r"(?:^|[\s\-_/])sa(?:$|[\s\-_/0-9.])", folded) or "share-alike" in folded or "sharealike" in folded:
            return "cc_by_sa"
        return "cc_by"
    return "disallowed"


def license_allowed(short_name: str, *, allow_share_alike: bool = True) -> bool:
    tier = license_tier(short_name)
    if tier in ("pd_cc0", "cc_by"):
        return True
    return bool(allow_share_alike and tier == "cc_by_sa")


def rank_commons_candidates(candidates: list[dict], entity_name: str, entity_kind: str) -> list[dict]:
    """Rank Commons candidates by filename relevance, avoiding unrelated graffiti/maps/signatures."""
    name_tokens = {
        tok for tok in re.findall(r"[a-z0-9]+", entity_name.casefold()) if len(tok) >= 3
    }
    tier_bonus = {"pd_cc0": 2, "cc_by": 1, "cc_by_sa": 0}

    def key(cand: dict) -> tuple:
        title = str(cand.get("title") or "").casefold()
        title_tokens = set(re.findall(r"[a-z0-9]+", title))
        junk_hits = len(title_tokens & _JUNK_FILENAME_TOKENS)
        if entity_kind == "person" and ({"poster", "cover", "logo", "book"} & title_tokens):
            junk_hits += 1
        name_hits = len(title_tokens & name_tokens) if name_tokens else 0
        tier = tier_bonus.get(license_tier(str(cand.get("license") or "")), -1)
        w = int(cand.get("width") or 0)
        h = int(cand.get("height") or 0)
        aspect_ok = 1 if (w > 0 and h > 0 and 0.45 <= (w / h) <= 2.2) else 0
        return (junk_hits, -name_hits, -aspect_ok, -tier)

    return sorted(candidates, key=key)


def _extmetadata(info: dict, key: str) -> str:
    value = ((info.get("extmetadata") or {}).get(key) or {}).get("value", "")
    return _HTML_TAG.sub("", str(value or "")).strip()


def _file_ext(title: str) -> str:
    suffix = Path(urllib.parse.unquote(title)).suffix.casefold()
    return {".jpeg": ".jpg"}.get(suffix, suffix)


def parse_commons_candidates(
    data: dict,
    excluded_titles: set[str],
    *,
    allow_share_alike: bool = True,
) -> tuple[list[dict], dict[str, int]]:
    """Parse categorymembers/search imageinfo into candidate records, recording filtered counts."""
    dropped: dict[str, int] = {}

    def drop(reason: str) -> None:
        dropped[reason] = dropped.get(reason, 0) + 1

    candidates: list[dict] = []
    pages = ((data.get("query") or {}).get("pages") or [])
    if isinstance(pages, dict):
        pages = list(pages.values())
    for page in pages:
        title = str(page.get("title") or "")
        infos = page.get("imageinfo") or []
        if not title or not infos:
            drop("missing_imageinfo")
            continue
        if normalize_title(title) in excluded_titles:
            drop("excluded_p18_pageimage")
            continue
        ext = _file_ext(title)
        if ext not in (".jpg", ".png", ".webp"):
            drop("unsupported_file_type")
            continue
        info = infos[0]
        license_name = _extmetadata(info, "LicenseShortName")
        if not license_allowed(license_name, allow_share_alike=allow_share_alike):
            drop("license_share_alike" if license_tier(license_name) == "cc_by_sa" else "license")
            continue
        thumb = str(info.get("thumburl") or info.get("url") or "")
        page_url = str(info.get("descriptionurl") or "")
        if not thumb or not page_url:
            drop("missing_url")
            continue
        candidates.append(
            {
                "title": title,
                "description_url": page_url,
                "thumb_url": thumb,
                "original_url": str(info.get("url") or ""),
                "license": license_name,
                "license_url": _extmetadata(info, "LicenseUrl"),
                "artist": _extmetadata(info, "Artist")[:500],
                "width": int(info.get("width") or 0),
                "height": int(info.get("height") or 0),
            }
        )
    return candidates, dropped


def _cache_json(path: Path, fetch) -> Any:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    payload = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return payload


def fetch_claims_for_batch(qids: list[str], cache_dir: Path) -> dict[str, dict]:
    key = hashlib.sha1(("|".join(qids)).encode("utf-8")).hexdigest()[:16]
    path = cache_dir / "claims" / f"{key}.json"

    def fetch() -> dict:
        values = " ".join(f"wd:{qid}" for qid in qids)
        query = f"""SELECT ?item ?cat ?links ?p18 ?article WHERE {{
VALUES ?item {{ {values} }}
OPTIONAL {{ ?item wdt:P373 ?cat }}
OPTIONAL {{ ?item wikibase:sitelinks ?links }}
OPTIONAL {{ ?item wdt:P18 ?p18 }}
OPTIONAL {{ ?article schema:about ?item; schema:isPartOf <https://en.wikipedia.org/> }}
}}"""
        url = f"{SPARQL_ENDPOINT}?{urllib.parse.urlencode({'query': query, 'format': 'json'})}"
        response = _get_json(url, timeout=90)
        out: dict[str, dict] = {qid: {"cat": None, "links": 0, "p18": None, "article": None} for qid in qids}
        for row in response["results"]["bindings"]:
            qid = str(row.get("item", {}).get("value", "")).rsplit("/", 1)[-1]
            if qid not in out:
                continue
            item = out[qid]
            if "cat" in row and row["cat"].get("value"):
                item["cat"] = str(row["cat"]["value"])
            if "links" in row and row["links"].get("value"):
                try:
                    item["links"] = int(row["links"]["value"])
                except ValueError:
                    pass
            if "p18" in row and row["p18"].get("value"):
                item["p18"] = _title_from_file_url(str(row["p18"]["value"]))
            if "article" in row and row["article"].get("value"):
                article_url = str(row["article"]["value"])
                item["article"] = urllib.parse.unquote(article_url.rsplit("/wiki/", 1)[-1]).replace("_", " ")
        return out

    return _cache_json(path, fetch)


def fetch_claims(qids: list[str], cache_dir: Path, batch_size: int = 300, workers: int = 2) -> dict[str, dict]:
    batches = [qids[i : i + batch_size] for i in range(0, len(qids), batch_size)]
    merged: dict[str, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(fetch_claims_for_batch, batch, cache_dir) for batch in batches]
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            merged.update(future.result())
            if done % 20 == 0 or done == len(batches):
                print(f"claims {done}/{len(batches)}", flush=True)
    return merged


def _selection_claims_for_batch(qids: list[str], cache_dir: Path) -> dict[str, dict]:
    key = hashlib.sha1(("|".join(qids)).encode("utf-8")).hexdigest()[:16]
    path = cache_dir / "selection-claims" / f"{key}.json"

    def fetch() -> dict:
        values = " ".join(f"wd:{qid}" for qid in qids)
        query = f"""SELECT ?item ?cat ?links WHERE {{
VALUES ?item {{ {values} }}
?item wdt:P373 ?cat .
OPTIONAL {{ ?item wikibase:sitelinks ?links }}
}}"""
        url = f"{SPARQL_ENDPOINT}?{urllib.parse.urlencode({'query': query, 'format': 'json'})}"
        response = _get_json(url, timeout=90)
        out: dict[str, dict] = {}
        for row in response["results"]["bindings"]:
            qid = str(row.get("item", {}).get("value", "")).rsplit("/", 1)[-1]
            if qid not in qids:
                continue
            item = out.setdefault(qid, {"cat": None, "links": 0})
            if row.get("cat", {}).get("value"):
                item["cat"] = str(row["cat"]["value"])
            if row.get("links", {}).get("value"):
                try:
                    item["links"] = int(row["links"]["value"])
                except ValueError:
                    pass
        return out

    return _cache_json(path, fetch)


def fetch_selection_claims(qids: list[str], cache_dir: Path, batch_size: int = 300, workers: int = 2) -> dict[str, dict]:
    batches = [qids[i : i + batch_size] for i in range(0, len(qids), batch_size)]
    merged: dict[str, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(_selection_claims_for_batch, batch, cache_dir) for batch in batches]
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            merged.update(future.result())
            if done % 20 == 0 or done == len(batches):
                print(f"selection-claims {done}/{len(batches)}", flush=True)
    return merged


def fetch_entity_links(qids: list[str], cache_dir: Path, batch_size: int = 250, workers: int = 2) -> dict[str, dict]:
    batches = [qids[i : i + batch_size] for i in range(0, len(qids), batch_size)]
    merged: dict[str, dict] = {}
    for batch in batches:
        key = hashlib.sha1(("|".join(batch)).encode("utf-8")).hexdigest()[:16]
        path = cache_dir / "entity-links" / f"{key}.json"

        def fetch(batch=batch) -> dict:
            values = " ".join(f"wd:{qid}" for qid in batch)
            query = f"""SELECT ?item ?p18 ?article WHERE {{
VALUES ?item {{ {values} }}
OPTIONAL {{ ?item wdt:P18 ?p18 }}
OPTIONAL {{ ?article schema:about ?item; schema:isPartOf <https://en.wikipedia.org/> }}
}}"""
            url = f"{SPARQL_ENDPOINT}?{urllib.parse.urlencode({'query': query, 'format': 'json'})}"
            response = _get_json(url, timeout=90)
            out: dict[str, dict] = {qid: {"p18": None, "article": None} for qid in batch}
            for row in response["results"]["bindings"]:
                qid = str(row.get("item", {}).get("value", "")).rsplit("/", 1)[-1]
                if qid not in out:
                    continue
                item = out[qid]
                if row.get("p18", {}).get("value"):
                    item["p18"] = _title_from_file_url(str(row["p18"]["value"]))
                if row.get("article", {}).get("value"):
                    article_url = str(row["article"]["value"])
                    item["article"] = urllib.parse.unquote(article_url.rsplit("/wiki/", 1)[-1]).replace("_", " ")
            return out

        merged.update(_cache_json(path, fetch))
    return merged


def _rank_key(entry: Entry, claims: dict) -> tuple:
    links = int(claims.get(entry.qid, {}).get("links") or 0)
    suffix = entry.qid[1:]
    qid_key = int(suffix) if suffix.isdigit() else entry.qid
    return (-links, entry.kind, qid_key)


def select_targets(
    entries: list[Entry],
    claims: dict[str, dict],
    kinds: set[str],
    include_no_category: int = 0,
    max_entities: int = 0,
    max_per_kind: int = 0,
) -> tuple[list[Entry], int, int]:
    candidates = [entry for entry in entries if entry.kind in kinds]
    with_category = [entry for entry in candidates if claims.get(entry.qid, {}).get("cat")]
    no_category = sorted(
        [entry for entry in candidates if not claims.get(entry.qid, {}).get("cat")],
        key=lambda entry: _rank_key(entry, claims),
    )
    targets = sorted(with_category + no_category[:include_no_category], key=lambda entry: _rank_key(entry, claims))
    if max_per_kind:
        counts: dict[str, int] = {}
        limited: list[Entry] = []
        for entry in targets:
            if counts.get(entry.kind, 0) < max_per_kind:
                limited.append(entry)
                counts[entry.kind] = counts.get(entry.kind, 0) + 1
        targets = limited
    if max_entities:
        targets = targets[:max_entities]
    return targets, len(with_category), len(no_category)


def fetch_enwiki_pageimages(titles: list[str], cache_dir: Path, batch_size: int = 50, workers: int = 4) -> dict[str, str]:
    unique = sorted({t for t in titles if t})
    batches = [unique[i : i + batch_size] for i in range(0, len(unique), batch_size)]
    merged: dict[str, str] = {}
    for batch in batches:
        key = hashlib.sha1(("|".join(batch)).encode("utf-8")).hexdigest()[:16]
        path = cache_dir / "enwiki-pageimages" / f"{key}.json"

        def fetch(batch=batch) -> dict[str, str]:
            params = {
                "action": "query",
                "prop": "pageimages",
                "piprop": "name",
                "titles": "|".join(batch),
                "redirects": "1",
                "format": "json",
                "formatversion": "2",
            }
            data = _get_json(f"{ENWIKI_API}?{urllib.parse.urlencode(params)}")
            query = data.get("query") or {}
            out: dict[str, str] = {}
            for page in query.get("pages") or []:
                title = str(page.get("title") or "")
                pageimage = page.get("pageimage")
                if title and pageimage:
                    out[title] = normalize_title(str(pageimage))
            for section in ("redirects", "normalized"):
                for row in query.get(section) or []:
                    src, dst = row.get("from"), row.get("to")
                    if src and dst and dst in out and src not in out:
                        out[src] = out[dst]
            return out

        merged.update(_cache_json(path, fetch))
    return merged


def _download(url: str, dest: Path, timeout: float = 45.0, retries: int = 3, max_bytes: int = 8_000_000) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = response.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise ValueError("image too large")
            if not (
                data.startswith(b"\xff\xd8\xff")
                or data.startswith(b"\x89PNG\r\n\x1a\n")
                or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")
            ):
                raise ValueError("not a supported image")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                tmp.write_bytes(data)
                tmp.replace(dest)
            return data
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as err:
            if attempt == retries:
                raise
            time.sleep(min(1.5 * (attempt + 1), 10.0))
    raise AssertionError("unreachable")


def _download_candidate_thumb(url: str, dest: Path) -> bytes:
    return _download(url, dest)


def _commons_query(params: dict) -> dict:
    query = {**params, "format": "json", "formatversion": "2"}
    return _get_json(f"{COMMONS_API}?{urllib.parse.urlencode(query)}", timeout=45)


def _category_candidates(
    category: str,
    excluded_titles: set[str],
    *,
    allow_share_alike: bool = True,
) -> tuple[list[dict], dict[str, int]]:
    data = _commons_query(
        {
            "action": "query",
            "generator": "categorymembers",
            "gcmtitle": f"Category:{category}",
            "gcmtype": "file",
            "gcmlimit": "30",
            "prop": "imageinfo",
            "iiprop": "url|extmetadata|size|sha1",
            "iiurlwidth": str(THUMB_WIDTH),
        }
    )
    return parse_commons_candidates(data, excluded_titles, allow_share_alike=allow_share_alike)


def _depicts_candidates(
    qid: str,
    excluded_titles: set[str],
    *,
    allow_share_alike: bool = True,
) -> tuple[list[dict], dict[str, int]]:
    data = _commons_query(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": f"haswbstatement:P180={qid}",
            "gsrnamespace": "6",
            "gsrlimit": "30",
            "prop": "imageinfo",
            "iiprop": "url|extmetadata|size|sha1",
            "iiurlwidth": str(THUMB_WIDTH),
        }
    )
    return parse_commons_candidates(data, excluded_titles, allow_share_alike=allow_share_alike)


def process_entity(
    entry: Entry,
    claims: dict,
    excluded_enwiki: set[str],
    leak_index: dict,
    out_dir: Path,
    cache_dir: Path,
    max_prototypes: int = MAX_PROTOTYPES_PER_ENTITY,
    allow_share_alike: bool = True,
) -> dict:
    """Fetch, download and leak-filter prototypes for one entity."""
    excluded_titles = set(excluded_enwiki)
    if claims.get("p18"):
        excluded_titles.add(normalize_title(str(claims["p18"])))
    dropped: dict[str, int] = {}

    def add_drops(new: dict[str, int]) -> None:
        for reason, count in new.items():
            dropped[reason] = dropped.get(reason, 0) + int(count)

    def _call_cat(cat: str) -> tuple[list[dict], dict[str, int]]:
        if allow_share_alike:
            return _category_candidates(cat, excluded_titles)
        return _category_candidates(cat, excluded_titles, allow_share_alike=False)

    def _call_depicts(qid: str) -> tuple[list[dict], dict[str, int]]:
        if allow_share_alike:
            return _depicts_candidates(qid, excluded_titles)
        return _depicts_candidates(qid, excluded_titles, allow_share_alike=False)

    sources: list[tuple[str, Any]] = []
    if claims.get("cat"):
        sources.append(("category", lambda: _call_cat(str(claims["cat"]))))
    else:
        sources.append(("depicts", lambda: _call_depicts(entry.qid)))
    candidates: list[dict] = []
    for source, fetch in sources:
        try:
            found, new_drops = fetch()
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            dropped["api_error"] = dropped.get("api_error", 0) + 1
            continue
        add_drops(new_drops)
        for candidate in found:
            candidate["source_kind"] = source
            candidates.append(candidate)
        if len(found) >= max_prototypes:
            break
    if not candidates and claims.get("cat"):
        try:
            found, new_drops = _call_depicts(entry.qid)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            dropped["api_error"] = dropped.get("api_error", 0) + 1
            found, new_drops = [], {}
        add_drops(new_drops)
        for candidate in found:
            candidate["source_kind"] = "depicts"
            candidates.append(candidate)
    candidates = rank_commons_candidates(candidates, entry.name, entry.kind)

    kept: list[dict] = []
    kept_phashes: list[int] = []
    download_attempts = 0
    for candidate in candidates:
        if len(kept) >= max_prototypes or download_attempts >= MAX_CANDIDATES_TO_DOWNLOAD:
            break
        pre_reasons = leak_reasons(candidate["description_url"], candidate["title"], "", None, leak_index)
        if pre_reasons:
            dropped["leak_" + pre_reasons[0]] = dropped.get("leak_" + pre_reasons[0], 0) + 1
            continue
        ext = _file_ext(candidate["title"])
        tmp_dest = out_dir / "tmp" / f"{hashlib.sha1((entry.qid + candidate['thumb_url']).encode()).hexdigest()}{ext}"
        download_attempts += 1
        try:
            data = _download_candidate_thumb(candidate["thumb_url"], tmp_dest)
        except Exception:  # noqa: BLE001 - each failed candidate is dropped and counted
            dropped["download_error"] = dropped.get("download_error", 0) + 1
            tmp_dest.unlink(missing_ok=True)
            continue
        sha = hashlib.sha256(data).hexdigest()
        reasons = leak_reasons(candidate["description_url"], candidate["title"], sha, None, leak_index)
        if reasons:
            dropped["leak_" + reasons[0]] = dropped.get("leak_" + reasons[0], 0) + 1
            tmp_dest.unlink(missing_ok=True)
            continue
        try:
            phash = phash_image(tmp_dest)
        except Exception:  # noqa: BLE001 - unreadable image cannot pass the gate
            dropped["unreadable"] = dropped.get("unreadable", 0) + 1
            tmp_dest.unlink(missing_ok=True)
            continue
        reasons = leak_reasons(candidate["description_url"], candidate["title"], sha, phash, leak_index)
        if reasons:
            dropped["leak_" + reasons[0]] = dropped.get("leak_" + reasons[0], 0) + 1
            tmp_dest.unlink(missing_ok=True)
            continue
        if any(hamming(phash, other) <= MAX_PHASH_HAMMING for other in kept_phashes):
            dropped["duplicate_phash"] = dropped.get("duplicate_phash", 0) + 1
            tmp_dest.unlink(missing_ok=True)
            continue
        final_path = out_dir / "images" / f"{sha}{ext}"
        final_path.parent.mkdir(parents=True, exist_ok=True)
        if final_path.exists():
            tmp_dest.unlink(missing_ok=True)
        else:
            tmp_dest.replace(final_path)
        kept_phashes.append(phash)
        kept.append(
            {
                "file": f"images/{sha}{ext}",
                "sha256": sha,
                "phash": phash,
                "source_kind": candidate["source_kind"],
                "title": candidate["title"],
                "description_url": candidate["description_url"],
                "thumb_url": candidate["thumb_url"],
                "license": candidate.get("license", ""),
                "license_url": candidate.get("license_url", ""),
                "artist": candidate.get("artist", ""),
                "width": candidate.get("width", 0),
                "height": candidate.get("height", 0),
            }
        )
    return {
        "qid": entry.qid,
        "name": entry.name,
        "kind": entry.kind,
        "category": claims.get("cat"),
        "prototypes": kept,
        "dropped": dropped,
    }


def run(args: argparse.Namespace) -> dict:
    out_dir: Path = args.out_dir
    cache_dir: Path = args.cache_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    leak_index = load_leak_index(args.leak_index)
    entries = load_entries(args.entries)
    kinds = {part.strip() for part in args.kinds.split(",") if part.strip()}
    candidates = [e for e in entries if e.kind in kinds]
    print(f"entries={len(entries)} kinds={len(candidates)}", flush=True)
    claims = fetch_selection_claims([e.qid for e in candidates], cache_dir, workers=args.claims_workers)
    targets, with_category_count, no_category_count = select_targets(
        entries, claims, kinds, args.include_no_category, args.max_entities, args.max_per_kind
    )
    target_links = fetch_entity_links([e.qid for e in targets], cache_dir, workers=args.claims_workers)
    for qid, item in target_links.items():
        claims.setdefault(qid, {}).update(item)
    kind_counts: dict[str, int] = {}
    for entry in targets:
        kind_counts[entry.kind] = kind_counts.get(entry.kind, 0) + 1
    print(
        f"targets={len(targets)} with_category={with_category_count} no_category={no_category_count} "
        f"target_kinds={kind_counts}",
        flush=True,
    )

    article_titles: dict[str, str] = {}
    titles: list[str] = []
    for entry in targets:
        article = claims.get(entry.qid, {}).get("article")
        if article:
            article_titles[entry.qid] = str(article)
            titles.append(str(article))
    existing_pageimages = fetch_enwiki_pageimages(titles, cache_dir, workers=args.workers)
    entity_enwiki: dict[str, set[str]] = {}
    for entry in targets:
        article = article_titles.get(entry.qid)
        name = existing_pageimages.get(article, "") if article else ""
        entity_enwiki[entry.qid] = {name} if name else set()

    partial_path = out_dir / "prototypes.partial.jsonl"
    resumed_by_qid: dict[str, dict] = {}
    if partial_path.is_file():
        for line in partial_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                    if rec.get("qid"):
                        resumed_by_qid[str(rec["qid"])] = rec
                except json.JSONDecodeError:
                    continue
    results: list[dict] = [resumed_by_qid[e.qid] for e in targets if e.qid in resumed_by_qid]
    pending = [e for e in targets if e.qid not in resumed_by_qid]
    if results:
        print(f"resumed {len(results)}/{len(targets)} from {partial_path.name}; pending={len(pending)}", flush=True)
    dropped_out = out_dir / "dropped.jsonl"
    with dropped_out.open("a", encoding="utf-8") as dropped_file, partial_path.open("a", encoding="utf-8") as partial_file, concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        allow_sa = not getattr(args, "exclude_share_alike", False)
        futures = {
            pool.submit(
                process_entity, entry, claims.get(entry.qid, {}), entity_enwiki.get(entry.qid, set()),
                leak_index, out_dir, cache_dir, args.max_prototypes, allow_sa,
            ): entry
            for entry in pending
        }
        done = len(results)
        for future in concurrent.futures.as_completed(futures):
            entry = futures[future]
            try:
                result = future.result()
            except Exception as err:  # noqa: BLE001 - record entity failure and keep other entities
                result = {"qid": entry.qid, "name": entry.name, "kind": entry.kind, "category": None, "prototypes": [], "dropped": {"entity_error": 1}}
                result["error"] = f"{type(err).__name__}: {err}"
            results.append(result)
            partial_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            partial_file.flush()
            for reason, count in result.get("dropped", {}).items():
                if count:
                    dropped_file.write(json.dumps({"qid": result["qid"], "name": result["name"], "reason": reason, "count": count}, ensure_ascii=False) + "\n")
            done += 1
            if done % 200 == 0 or done == len(targets):
                print(f"processed {done}/{len(targets)} kept_entities={sum(1 for r in results if r['prototypes'])}", flush=True)

    results.sort(key=lambda r: int(r["qid"][1:]) if r["qid"][1:].isdigit() else r["qid"])
    manifest_path = out_dir / "prototypes.jsonl"
    manifest_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")
    dropped_totals: dict[str, int] = {}
    licenses: dict[str, int] = {}
    license_tiers: dict[str, int] = {}
    kept_images = 0
    for result in results:
        for reason, count in result.get("dropped", {}).items():
            dropped_totals[reason] = dropped_totals.get(reason, 0) + int(count)
        for prototype in result.get("prototypes", []):
            kept_images += 1
            lic = str(prototype.get("license") or "")
            licenses[lic] = licenses.get(lic, 0) + 1
            tier = license_tier(lic)
            license_tiers[tier] = license_tiers.get(tier, 0) + 1
    report = {
        "entries": len(entries),
        "candidates_in_kinds": len(candidates),
        "with_p373": with_category_count,
        "no_p373": no_category_count,
        "targets": len(targets),
        "entities_with_prototypes": sum(1 for r in results if r.get("prototypes")),
        "kept_images": kept_images,
        "dropped_totals": dict(sorted(dropped_totals.items())),
        "licenses": dict(sorted(licenses.items())),
        "license_tiers": dict(sorted(license_tiers.items())),
        "allow_share_alike": allow_sa,
        "leak_index_rows": leak_index["row_count"],
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True), flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entries", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--leak-index", type=Path, required=True)
    parser.add_argument("--kinds", default=",".join(DEFAULT_KINDS))
    parser.add_argument("--max-entities", type=int, default=0)
    parser.add_argument("--max-per-kind", type=int, default=0)
    parser.add_argument("--include-no-category", type=int, default=0)
    parser.add_argument("--max-prototypes", type=int, default=MAX_PROTOTYPES_PER_ENTITY)
    parser.add_argument("--exclude-share-alike", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--claims-workers", type=int, default=2)
    args = parser.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

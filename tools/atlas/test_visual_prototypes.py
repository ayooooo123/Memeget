import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from wikidata import Entry
import visual_prototypes as vp


def _entry(qid: str, kind: str, name: str = "Sample") -> Entry:
    return Entry(
        qid=qid, name=name, aliases=(), description="", kind=kind, year=None,
        based_on=(), kym_id=None, kym_slug=None, image=None, enwiki=None, license="CC0",
    )


def _index_file(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "leak.json"
    path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    return path


def test_select_targets_ranks_by_sitelinks_and_caps_per_kind():
    entries = [
        _entry("Q4", "person"),
        _entry("Q2", "person"),
        _entry("Q3", "character"),
        _entry("Q1", "work"),
        _entry("Q5", "person"),
    ]
    claims = {
        "Q4": {"cat": "C4", "links": 5},
        "Q2": {"cat": "C2", "links": 20},
        "Q3": {"cat": None, "links": 100},
        "Q1": {"cat": "C1", "links": 30},
        "Q5": {"cat": None, "links": 50},
    }
    targets, with_cat, no_cat = vp.select_targets(entries, claims, {"person", "character", "work"}, include_no_category=1, max_per_kind=1)
    assert with_cat == 3 and no_cat == 2
    assert [e.qid for e in targets] == ["Q3", "Q1", "Q2"]
    targets, _, _ = vp.select_targets(entries, claims, {"person", "character", "work"}, include_no_category=0, max_entities=0)
    assert [e.qid for e in targets] == ["Q1", "Q2", "Q4"]


def test_normalize_title_url_and_license():
    assert vp.normalize_title("File:Betty_Burgess,_1935.jpg") == "betty burgess, 1935.jpg"
    assert vp.normalize_url("https://commons.wikimedia.org/wiki/File:Betty_Burgess,_1935.jpg/") == vp.normalize_url(
        "https://commons.wikimedia.org/wiki/File:Betty_Burgess,_1935.jpg"
    )
    assert vp.license_allowed("CC BY-SA 4.0")
    assert vp.license_allowed("CC0")
    assert vp.license_allowed("Public domain")
    assert not vp.license_allowed("GFDL")
    assert not vp.license_allowed("CC BY-NC 4.0")
    assert not vp.license_allowed("")


def test_leak_index_fails_closed(tmp_path):
    with pytest.raises(ValueError):
        vp.load_leak_index(tmp_path / "missing.json")
    empty = _index_file(tmp_path, [])
    with pytest.raises(ValueError):
        vp.load_leak_index(empty)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"rows": [{"url": "x"}]}), encoding="utf-8")
    with pytest.raises(ValueError):
        vp.load_leak_index(bad)


def test_leak_reasons_reports_url_title_sha_and_phash(tmp_path):
    sha = "a" * 64
    index = vp.load_leak_index(
        _index_file(
            tmp_path,
            [{"id": "b1", "url": "https://commons.wikimedia.org/wiki/File:Leak.jpg", "title": "File:Leak.jpg", "sha256": sha, "phash": 0}],
        )
    )
    assert vp.leak_reasons("https://commons.wikimedia.org/wiki/File:Leak.jpg", "File:Other.jpg", "", None, index) == ["url"]
    assert vp.leak_reasons("https://commons.wikimedia.org/wiki/File:Other.jpg", "File:Leak.jpg", "", None, index) == ["title"]
    assert vp.leak_reasons("https://commons.wikimedia.org/wiki/File:Other.jpg", "File:Other.jpg", sha, None, index) == ["sha256"]
    assert vp.leak_reasons("https://commons.wikimedia.org/wiki/File:Other.jpg", "File:Other.jpg", "", 1 << 4, index) == ["phash"]
    assert vp.leak_reasons("https://commons.wikimedia.org/wiki/File:Other.jpg", "File:Other.jpg", "", (1 << 62) - 1, index) == []


def test_phash_image_is_deterministic(tmp_path):
    path = tmp_path / "img.png"
    image = Image.new("L", (64, 64))
    pixels = image.load()
    for y in range(64):
        for x in range(64):
            pixels[x, y] = (x * 3 + y * 5 + (x * y) // 7) % 256
    image.save(path)
    first = vp.phash_image(path)
    second = vp.phash_image(path)
    assert first == second
    assert 0 <= first < (1 << 63)


def test_parse_commons_candidates_filters_license_exclusions_and_types():
    def page(title, **info):
        info.setdefault("extmetadata", {"LicenseShortName": {"value": "CC BY-SA 4.0"}})
        info.setdefault("thumburl", f"https://upload.example/{title}")
        info.setdefault("descriptionurl", f"https://commons.wikimedia.org/wiki/{title}")
        info.setdefault("url", f"https://upload.example/orig/{title}")
        info.setdefault("width", 100)
        info.setdefault("height", 80)
        return {"title": title, "imageinfo": [info]}

    data = {
        "query": {
            "pages": [
                page("File:Good.jpg", extmetadata={"LicenseShortName": {"value": "CC BY-SA 4.0"}, "Artist": {"value": "<a>Alice</a>"}}),
                page("File:P18.jpg"),
                page("File:NoLicense.jpg", extmetadata={"LicenseShortName": {"value": "GFDL"}}),
                page("File:Logo.svg"),
                {"title": "File:Missing.jpg"},
                page("File:NoThumb.jpg", thumburl="", url=""),
            ]
        }
    }
    candidates, dropped = vp.parse_commons_candidates(data, {vp.normalize_title("File:P18.jpg")})
    assert len(candidates) == 1
    assert candidates[0]["title"] == "File:Good.jpg"
    assert candidates[0]["artist"] == "Alice"
    assert candidates[0]["license"] == "CC BY-SA 4.0"
    assert dropped == {
        "excluded_p18_pageimage": 1,
        "license": 1,
        "unsupported_file_type": 1,
        "missing_imageinfo": 1,
        "missing_url": 1,
    }


def test_fetch_claims_for_batch_parses_and_caches(tmp_path, monkeypatch):
    calls = []

    def fake_get_json(url, timeout=45.0, retries=4):
        calls.append(url)
        assert "wdt%3AP373" in url or "wdt:P373" in url
        return {
            "results": {
                "bindings": [
                    {
                        "item": {"value": "http://www.wikidata.org/entity/Q1"},
                        "cat": {"value": "Sample Cat"},
                        "links": {"value": "12"},
                        "p18": {"value": "http://commons.wikimedia.org/wiki/Special:FilePath/Sample%20P18.jpg"},
                        "article": {"value": "https://en.wikipedia.org/wiki/Sample_Page"},
                    }
                ]
            }
        }

    monkeypatch.setattr(vp, "_get_json", fake_get_json)
    out = vp.fetch_claims_for_batch(["Q1", "Q2"], tmp_path)
    assert out["Q1"] == {"cat": "Sample Cat", "links": 12, "p18": "sample p18.jpg", "article": "Sample Page"}
    assert out["Q2"] == {"cat": None, "links": 0, "p18": None, "article": None}
    again = vp.fetch_claims_for_batch(["Q1", "Q2"], tmp_path)
    assert again == out
    assert len(calls) == 1


def test_fetch_enwiki_pageimages_follows_redirects(tmp_path, monkeypatch):
    def fake_get_json(url, timeout=45.0, retries=4):
        assert "en.wikipedia.org" in url
        return {
            "query": {
                "normalized": [{"from": "sample_page", "to": "Sample Page"}],
                "redirects": [{"from": "Sample Page", "to": "Target Page"}],
                "pages": [{"title": "Target Page", "pageimage": "Target Image.jpg"}],
            }
        }

    monkeypatch.setattr(vp, "_get_json", fake_get_json)
    out = vp.fetch_enwiki_pageimages(["sample_page"], tmp_path)
    assert out == {"Target Page": "target image.jpg", "Sample Page": "target image.jpg", "sample_page": "target image.jpg"}


def test_process_entity_applies_exclusions_and_leak_gate(tmp_path, monkeypatch):
    excluded_seen = {}

    def fake_category(category, excluded_titles):
        excluded_seen["titles"] = set(excluded_titles)
        return (
            [
                {"title": "File:UrlLeak.jpg", "description_url": "https://commons.wikimedia.org/wiki/File:UrlLeak.jpg", "thumb_url": "u1", "license": "CC0"},
                {"title": "File:ShaLeak.jpg", "description_url": "https://commons.wikimedia.org/wiki/File:ShaLeak.jpg", "thumb_url": "u2", "license": "CC0"},
                {"title": "File:PhashLeak.jpg", "description_url": "https://commons.wikimedia.org/wiki/File:PhashLeak.jpg", "thumb_url": "u3", "license": "CC0"},
                {"title": "File:Clean.jpg", "description_url": "https://commons.wikimedia.org/wiki/File:Clean.jpg", "thumb_url": "u4", "license": "CC0"},
            ],
            {},
        )

    monkeypatch.setattr(vp, "_category_candidates", fake_category)
    payloads = {
        "u1": b"\xff\xd8\xffone",
        "u2": b"\xff\xd8\xfftwo",
        "u3": b"\xff\xd8\xffthree",
        "u4": b"\xff\xd8\xfffour",
    }
    downloads = []

    def fake_download(url, dest, timeout=45.0, retries=3, max_bytes=8_000_000):
        downloads.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payloads[url])
        return payloads[url]

    monkeypatch.setattr(vp, "_download_candidate_thumb", fake_download)
    phashes = {payloads["u2"]: 1 << 20, payloads["u3"]: 1 << 5, payloads["u4"]: (1 << 62) - 1}
    monkeypatch.setattr(vp, "phash_image", lambda path: phashes[path.read_bytes()])
    leak_index = vp.load_leak_index(
        _index_file(
            tmp_path,
            [
                {"id": "wb-url", "url": "https://commons.wikimedia.org/wiki/File:UrlLeak.jpg", "title": "File:UrlLeak.jpg", "sha256": "b" * 64, "phash": 1 << 20},
                {"id": "wb-sha", "url": "https://commons.wikimedia.org/wiki/File:Other1.jpg", "title": "File:Other1.jpg", "sha256": hashlib.sha256(payloads["u2"]).hexdigest(), "phash": 1 << 20},
                {"id": "wb-phash", "url": "https://commons.wikimedia.org/wiki/File:Other2.jpg", "title": "File:Other2.jpg", "sha256": "c" * 64, "phash": 0},
            ],
        )
    )
    entry = Entry(
        qid="Q1", name="Sample", aliases=(), description="", kind="person", year=None,
        based_on=(), kym_id=None, kym_slug=None, image=None, enwiki=None, license="CC0",
    )
    result = vp.process_entity(
        entry,
        {"cat": "Sample Cat", "p18": "File:P18.jpg"},
        {vp.normalize_title("File:PageImage.jpg")},
        leak_index,
        tmp_path / "out",
        tmp_path / "cache",
    )
    assert vp.normalize_title("File:P18.jpg") in excluded_seen["titles"]
    assert vp.normalize_title("File:PageImage.jpg") in excluded_seen["titles"]
    assert downloads == ["u2", "u3", "u4"]
    assert [p["title"] for p in result["prototypes"]] == ["File:Clean.jpg"]
    assert result["dropped"] == {"leak_url": 1, "leak_sha256": 1, "leak_phash": 1}
    assert (tmp_path / "out" / result["prototypes"][0]["file"]).is_file()
    images_dir = tmp_path / "out" / "images"
    assert images_dir.exists() and len(list(images_dir.glob("*"))) == 1


def test_fetch_selection_claims_parses_and_caches(tmp_path, monkeypatch):
    calls = []

    def fake_get_json(url, timeout=45.0, retries=4):
        calls.append(url)
        return {
            "results": {
                "bindings": [
                    {
                        "item": {"value": "http://www.wikidata.org/entity/Q1"},
                        "cat": {"value": "Sample Cat"},
                        "links": {"value": "42"},
                    }
                ]
            }
        }

    monkeypatch.setattr(vp, "_get_json", fake_get_json)
    out = vp.fetch_selection_claims(["Q1", "Q2"], tmp_path)
    assert out == {"Q1": {"cat": "Sample Cat", "links": 42}}
    again = vp.fetch_selection_claims(["Q1", "Q2"], tmp_path)
    assert again == out
    assert len(calls) == 1


def test_fetch_entity_links_parses_and_caches(tmp_path, monkeypatch):
    calls = []

    def fake_get_json(url, timeout=45.0, retries=4):
        calls.append(url)
        return {
            "results": {
                "bindings": [
                    {
                        "item": {"value": "http://www.wikidata.org/entity/Q1"},
                        "p18": {"value": "http://commons.wikimedia.org/wiki/Special:FilePath/Sample%20P18.jpg"},
                        "article": {"value": "https://en.wikipedia.org/wiki/Sample_Page"},
                    }
                ]
            }
        }

    monkeypatch.setattr(vp, "_get_json", fake_get_json)
    out = vp.fetch_entity_links(["Q1", "Q2"], tmp_path, batch_size=10)
    assert out == {
        "Q1": {"p18": "sample p18.jpg", "article": "Sample Page"},
        "Q2": {"p18": None, "article": None},
    }
    again = vp.fetch_entity_links(["Q1", "Q2"], tmp_path, batch_size=10)
    assert again == out
    assert len(calls) == 1


def test_license_tier_and_exclude_share_alike_gate():
    assert vp.license_tier("Public domain") == "pd_cc0"
    assert vp.license_tier("CC0") == "pd_cc0"
    assert vp.license_tier("CC BY 4.0") == "cc_by"
    assert vp.license_tier("CC BY-SA 4.0") == "cc_by_sa"
    assert vp.license_tier("CC BY-NC 4.0") == "disallowed"
    assert vp.license_allowed("CC BY-SA 4.0", allow_share_alike=True) is True
    assert vp.license_allowed("CC BY-SA 4.0", allow_share_alike=False) is False
    assert vp.license_allowed("CC BY 4.0", allow_share_alike=False) is True
    assert vp.license_allowed("Public domain", allow_share_alike=False) is True


def test_rank_commons_candidates_demotes_graffiti_and_prefers_matching_portrait():
    cands = [
        {"title": "File:Grafitti Bloemstraat Utrecht.jpg", "license": "CC BY-SA 4.0", "width": 800, "height": 600},
        {"title": "File:Inspector Clouseau portrait.jpg", "license": "CC BY 4.0", "width": 600, "height": 800},
        {"title": "File:Random crowd photo.jpg", "license": "Public domain", "width": 800, "height": 600},
    ]
    ranked = vp.rank_commons_candidates(cands, "Inspector Clouseau", "character")
    assert ranked[0]["title"] == "File:Inspector Clouseau portrait.jpg"
    assert ranked[-1]["title"] == "File:Grafitti Bloemstraat Utrecht.jpg"

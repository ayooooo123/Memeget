"""Unified loader for the local research meme corpora (basedmemes, KYM, MemeDepot, iFunny).

Every source maps to `Record`s with normalized labels and a deterministic train/eval split.
Raw images stay local; nothing here is shippable (license_tier "research_local").
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

try:
    import dataset  # tools/finetune/dataset.py (stdlib only)
except ImportError:  # running as a script without conftest's sys.path setup
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "finetune"))
    import dataset

import labels as labels_mod

SOURCES = ("basedmemes", "kym", "memedepot", "ifunny")
LICENSE_TIER = "research_local"


@dataclass(frozen=True)
class Record:
    id: str
    source: str
    path: str
    labels: tuple[str, ...]
    title: str
    ocr: str
    split: str
    license_tier: str


@dataclass(frozen=True)
class CorpusRoots:
    basedmemes: Path
    kym: Path
    memedepot: Path
    ifunny: Path


def default_roots() -> CorpusRoots:
    archive = Path.home() / "projects" / "basedmemes_archive"

    def env(key: str, default: Path) -> Path:
        v = os.environ.get(key)
        return Path(v).expanduser() if v else default

    return CorpusRoots(
        basedmemes=env("ATLAS_BASEDMEMES", archive / "www.basedmemes.lol"),
        kym=env("ATLAS_KYM", archive / "kym_bundle"),
        memedepot=env("ATLAS_MEMEDEPOT", archive / "memedepot"),
        ifunny=env("ATLAS_IFUNNY", Path.home() / "projects" / "ifunny-corpus"),
    )


def _norm_labels(raw: Iterable[str]) -> tuple[str, ...]:
    out: dict[str, None] = {}
    for s in raw:
        n = labels_mod.norm_label(s)
        if n:
            out.setdefault(n, None)
    return tuple(out)


def _hash_split(name: str) -> str:
    return "eval" if dataset.is_eval(name) else "train"


def _listdir(d: Path) -> set[str]:
    try:
        return {e.name for e in os.scandir(d) if e.is_file()}
    except FileNotFoundError:
        return set()


def _jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _make(source: str, native_id: str, path: Path, raw_labels: Iterable[str],
          title: str, ocr: str, split: str) -> Record | None:
    labs = _norm_labels(raw_labels)
    if not labs:
        return None
    return Record(
        id=f"{source}:{native_id}", source=source, path=os.path.abspath(path), labels=labs,
        title=title or "", ocr=ocr or "", split=split, license_tier=LICENSE_TIER,
    )


def _load_basedmemes(root: Path) -> Iterator[Record]:
    dirs = [(root / sub, _listdir(root / sub)) for sub in dataset.IMAGE_SUBDIRS]
    merged: dict[str, list[str]] = {}
    for row in _jsonl(root / "dataset.jsonl"):
        name = row.get("image")
        if name:
            merged.setdefault(name, []).extend((row.get("suffix") or "").split(","))
    for name, tags in merged.items():
        d = next((d for d, names in dirs if name in names), None)
        if d is None:
            continue
        rec = _make("basedmemes", name, d / name, tags, "", "", _hash_split(name))
        if rec:
            yield rec


def kym_title(file: str) -> str:
    """'images/Some_Title__Sub_Part.jpg' -> 'Some Title' (double underscore starts a subtitle)."""
    stem = Path(file).stem
    return " ".join(stem.split("__", 1)[0].replace("_", " ").split())


def _load_kym(root: Path) -> Iterator[Record]:
    with open(root / "meme_dataset_kym.json", encoding="utf-8") as f:
        rows = json.load(f)
    seen: set[str] = set()
    for row in rows:
        file = row.get("file")
        if not file:
            continue
        base = os.path.basename(file)
        path = root / file
        if base in seen or not path.is_file():
            continue
        seen.add(base)
        title = kym_title(file)
        rec = _make("kym", base, path, [title, *(row.get("tags") or [])], title, "", _hash_split(base))
        if rec:
            yield rec


def _load_memedepot(root: Path) -> Iterator[Record]:
    img_dir = root / "images_only"
    names = _listdir(img_dir)
    with open(root / "collection.json", encoding="utf-8") as f:
        rows = json.load(f)
    seen: set[str] = set()
    for row in rows:
        file = row.get("file")
        if not file or file in seen or file not in names:
            continue
        seen.add(file)
        rec = _make("memedepot", file, img_dir / file, row.get("tags") or [],
                    row.get("ai_description") or "", "", _hash_split(file))
        if rec:
            yield rec


def _load_ifunny(root: Path) -> Iterator[Record]:
    media = root / "media"
    names = _listdir(media)
    first: dict[str, dict] = {}
    tags: dict[str, list[str]] = {}
    for row in _jsonl(media / "manifest.jsonl"):
        mp = row.get("media_path")
        if not mp or mp not in names:
            continue
        first.setdefault(mp, row)
        tags.setdefault(mp, []).extend(row.get("tags") or [])
    for mp, row in first.items():
        split = "train" if row.get("split") == "train" else "eval"
        rec = _make("ifunny", str(row["id"]), media / mp, tags[mp],
                    row.get("title") or "", row.get("ocr") or "", split)
        if rec:
            yield rec


_LOADERS: dict[str, Callable[[Path], Iterator[Record]]] = {
    "basedmemes": _load_basedmemes,
    "kym": _load_kym,
    "memedepot": _load_memedepot,
    "ifunny": _load_ifunny,
}


def _subset(records: list[Record], n: int) -> list[Record]:
    """Deterministic: order by sha1(id), eval rows before train rows, take n."""
    def key(r: Record) -> tuple[int, str]:
        return (0 if r.split == "eval" else 1, hashlib.sha1(r.id.encode("utf-8")).hexdigest())
    return sorted(records, key=key)[:n]


def load_all(roots: CorpusRoots, sources: Iterable[str] | None = None,
             max_per_source: int | None = None) -> list[Record]:
    names = list(SOURCES if sources is None else sources)
    unknown = [s for s in names if s not in _LOADERS]
    if unknown:
        raise ValueError(f"unknown corpus source(s): {unknown}")
    out: list[Record] = []
    for s in dict.fromkeys(names):
        recs = list(_LOADERS[s](Path(getattr(roots, s)).expanduser()))
        if max_per_source is not None:
            recs = _subset(recs, max_per_source)
        out.extend(recs)
    out.sort(key=lambda r: r.id)
    return out

"""Build app-importable artifacts: teaching packs (exemplar vectors) and knowledge cards.

The teaching pack JSON matches `TeachingPackIo.parseTeachingPack` in the native app; the cards JSON
follows the atlas contract. Core logic is numpy + stdlib; corpus/encoders/wikidata load lazily in the CLI.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

PACK_FORMAT = "memeget-teaching-pack"
PACK_MODEL = "mobileclip-s2"
PACK_DIM = 512
PACK_ENCODER = "mobileclip_s2"  # encoders.REGISTRY key whose vectors the app's pack model accepts
NAME_MAX = 60
NORM_TOL = 1e-3
DUPLICATE_EPS = 1e-6

CARDS_FORMAT = "memeget-atlas-cards"
CARDS_VERSION = 1
SHIPPABLE_TIER = "redistributable"


def select_exemplars(
    vectors: np.ndarray,
    label_rows: dict[str, list[int]],
    k_max: int = 16,
    n_min: int = 5,
) -> tuple[dict[str, list[int]], dict[str, int]]:
    """Pick up to `k_max` diverse rows per label by farthest-point sampling on cosine distance.

    Sampling starts from the row closest to the label centroid, then repeatedly adds the row whose
    nearest already-picked row is farthest away (ties: earliest row in the label's list). Exact
    duplicates of picked rows are never added. Labels with fewer than `n_min` distinct rows are
    returned in `skipped` (label -> distinct row count) instead of `selected` (label -> row indices
    in pick order).
    """
    if k_max < 1:
        raise ValueError("k_max must be >= 1")
    vecs = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    unit = vecs / np.where(norms > 0, norms, 1.0)

    selected: dict[str, list[int]] = {}
    skipped: dict[str, int] = {}
    for label in sorted(label_rows):
        rows = list(dict.fromkeys(label_rows[label]))
        if len(rows) < n_min:
            skipped[label] = len(rows)
            continue
        sub = unit[rows]
        centroid = sub.mean(axis=0)
        first = int(np.argmax(sub @ centroid))
        picked = [first]
        min_dist = 1.0 - sub @ sub[first]
        min_dist[first] = -np.inf
        while len(picked) < min(k_max, len(rows)):
            nxt = int(np.argmax(min_dist))
            if min_dist[nxt] <= DUPLICATE_EPS:
                break
            picked.append(nxt)
            min_dist = np.minimum(min_dist, 1.0 - sub @ sub[nxt])
            min_dist[picked] = -np.inf
        selected[label] = [rows[i] for i in picked]
    return selected, skipped


def _check_vector(label: str, vector: np.ndarray) -> np.ndarray:
    vec = np.asarray(vector, dtype=np.float64)
    if vec.shape != (PACK_DIM,):
        raise ValueError(f"{label!r}: vector shape {vec.shape}, expected ({PACK_DIM},)")
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{label!r}: vector has non-finite values")
    norm = float(np.linalg.norm(vec))
    if abs(norm - 1.0) > NORM_TOL:
        raise ValueError(f"{label!r}: vector norm {norm:.6f} is not 1 within {NORM_TOL}")
    return vec


def teaching_pack(name: str, items: Sequence[tuple[str, str, np.ndarray, list[str]]]) -> dict:
    """Pack JSON for `(label, category, vector, associations)` items; raises ValueError on bad input."""
    exemplars = []
    for label, category, vector, associations in items:
        label = label.strip()
        if not label:
            raise ValueError("exemplar label is blank")
        vec = _check_vector(label, vector)
        exemplars.append(
            {
                "label": label,
                "category": category,
                "vector": [round(float(x), 6) for x in vec],
                "positive": True,
                "associations": [a.strip() for a in associations if a.strip()],
            }
        )
    if not exemplars:
        raise ValueError("teaching pack has no exemplars")
    return {
        "format": PACK_FORMAT,
        "model": PACK_MODEL,
        "dim": PACK_DIM,
        "name": name.strip()[:NAME_MAX],
        "exemplars": exemplars,
    }


def cards(entries: Iterable, name_by_qid: dict[str, str] | None = None) -> dict:
    """Cards JSON from wikidata `Entry`-like objects, sorted by name (case-insensitive, then id).

    `basedOn` resolves QIDs to names from the same entry list (or `name_by_qid`), else keeps the QID.
    """
    entries = list(entries)
    names = dict(name_by_qid or {})
    names.update({e.qid: e.name for e in entries})
    out = [
        {
            "id": e.qid,
            "name": e.name,
            "aliases": list(e.aliases),
            "kind": e.kind,
            "year": e.year,
            "summary": e.description,
            "basedOn": [names.get(q, q) for q in e.based_on],
            "license": "CC0",
            "source": "wikidata",
        }
        for e in entries
    ]
    out.sort(key=lambda c: (c["name"].casefold(), c["id"]))
    return {"format": CARDS_FORMAT, "version": CARDS_VERSION, "cards": out}


def assert_shippable(records: Iterable, personal: bool) -> None:
    """Refuse non-redistributable corpus records unless the output is for personal use only."""
    if personal:
        return
    bad = sorted({r.source for r in records if r.license_tier != SHIPPABLE_TIER})
    if bad:
        raise ValueError(
            "sources are not redistributable (pass --personal for a local-only pack): " + ", ".join(bad)
        )


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False) + "\n", encoding="utf-8")


def _cmd_exemplars(args: argparse.Namespace) -> None:
    if args.encoder != PACK_ENCODER:
        raise SystemExit(f"--encoder must be {PACK_ENCODER} (the app's pack model is {PACK_MODEL})")
    categories: dict[str, str] = {}
    if args.categories:
        categories = json.loads(Path(args.categories).expanduser().read_text(encoding="utf-8"))

    import corpus
    import encoders
    import labels as labelmod

    sources = [s.strip() for s in args.sources.split(",") if s.strip()] if args.sources else None
    records = corpus.load_all(corpus.default_roots(), sources, args.max_per_source)
    try:
        assert_shippable(records, args.personal)
    except ValueError as err:
        raise SystemExit(str(err)) from None

    enc = encoders.get(args.encoder)
    if enc.name != PACK_ENCODER or enc.dim != PACK_DIM:
        raise SystemExit(f"encoder {enc.name} (dim {enc.dim}) does not match pack model {PACK_MODEL}/{PACK_DIM}")
    vecs, kept = encoders.cached_image_embeddings(enc, [r.path for r in records], Path(args.cache).expanduser())

    label_rows: dict[str, list[int]] = {}
    for row, rec_i in enumerate(kept):
        for label in records[rec_i].labels:
            if label not in labelmod.GENERIC_LABELS:
                label_rows.setdefault(label, []).append(row)

    selected, skipped = select_exemplars(vecs, label_rows, k_max=args.k_max, n_min=args.labels_min)
    items = [
        (label, categories.get(label, "format"), vecs[row], [])
        for label, rows in selected.items()
        for row in rows
    ]
    pack = teaching_pack(args.name, items)
    _write_json(Path(args.out), pack)
    print(
        f"wrote {len(items)} exemplars for {len(selected)} labels to {args.out}; "
        f"skipped {len(skipped)} labels with < {args.labels_min} images",
        file=sys.stderr,
    )


# Local list of QIDs (one per line, '#' comments) kept out of the shipped cards; lives outside the repository.
DEFAULT_EXCLUDE_FILE = Path.home() / ".config" / "memeget-atlas" / "card-exclude.txt"


def load_exclude_ids(path: Path) -> set[str]:
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        qid = line.split("#", 1)[0].strip()
        if qid:
            ids.add(qid)
    return ids


def _cmd_cards(args: argparse.Namespace) -> None:
    import wikidata

    if args.no_exclude:
        skip: set[str] = set()
    elif args.exclude_file.is_file():
        skip = load_exclude_ids(args.exclude_file)
    else:
        sys.exit(f"exclusion list {args.exclude_file} not found; create it or pass --no-exclude")
    entries = [e for e in wikidata.load_entries(Path(args.entries)) if e.qid not in skip]
    out = cards(entries)
    _write_json(Path(args.out), out)
    print(f"wrote {len(out['cards'])} cards to {args.out}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    ex = sub.add_parser("exemplars", help="build a teaching pack from corpus exemplars")
    ex.add_argument("--encoder", default=PACK_ENCODER)
    ex.add_argument("--sources", default="", help="comma-separated corpus sources (default: all)")
    ex.add_argument("--max-per-source", type=int, default=None)
    ex.add_argument("--cache", required=True, help="embedding cache directory")
    ex.add_argument("--labels-min", type=int, default=5, help="skip labels with fewer images")
    ex.add_argument("--k-max", type=int, default=16, help="max exemplars per label")
    ex.add_argument("--categories", default=None, help="JSON file mapping label -> category (default 'format')")
    ex.add_argument("--out", required=True)
    ex.add_argument("--name", required=True)
    ex.add_argument("--personal", action="store_true", help="allow research_local corpora (not shippable)")
    ex.set_defaults(func=_cmd_exemplars)

    cd = sub.add_parser("cards", help="build knowledge cards from wikidata entries")
    cd.add_argument("--entries", required=True, help="entries.jsonl from wikidata.save_entries")
    cd.add_argument("--out", required=True)
    cd.add_argument("--exclude-file", type=Path, default=DEFAULT_EXCLUDE_FILE,
                    help="local QID list to leave out (required unless --no-exclude)")
    cd.add_argument("--no-exclude", action="store_true", help="build without an exclusion list")
    cd.set_defaults(func=_cmd_cards)

    args = parser.parse_args(argv)
    finetune = str(Path(__file__).resolve().parent.parent / "finetune")
    if finetune not in sys.path:
        sys.path.append(finetune)
    args.func(args)


if __name__ == "__main__":
    main()

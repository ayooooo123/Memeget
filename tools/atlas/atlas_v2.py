"""Deterministic Atlas v2 card/schema builder, validator and license gate.

v1 `pack.cards` remains unchanged. This module upgrades existing Wikidata `Entry` rows to the
backward-compatible v2 graph shape:

- root `entities` array (the app also accepts v1 `cards`)
- typed `relations` from a verified allowlist
- direct `realms` plus a realm taxonomy with parent links and search terms
- per-entity provenance records
- fail-closed license validation for shippable packs

All mappings are deterministic. Unknown kinds and unmatched keyword rules drop realms rather
than inventing them. No wall-clock values are written into the built asset.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Iterable, Sequence

from wikidata import Entry, load_entries

FORMAT = "memeget-atlas-cards"
VERSION = 2
MAX_RELATIONS = 8
MAX_REALMS = 6
MAX_PARENT_DEPTH = 2
CURATED_SOURCE = "curated:realm-map-v2"
CURATED_LICENSE = "in-house"
WIKIDATA_SOURCE = "wikidata"
WIKIDATA_LICENSE = "CC0"

ALLOWED_RELATION_TYPES = frozenset(
    {
        "affiliated_with",
        "based_on",
        "cast_member",
        "creator",
        "field_of_work",
        "genre",
        "in_work",
        "industry",
        "occupation",
        "original_broadcaster",
        "parent_organization",
        "platform",
        "portrayed_by",
        "subclass_of",
    }
)
SHIPPABLE_PROVENANCE = {
    (WIKIDATA_SOURCE, WIKIDATA_LICENSE),
    (CURATED_SOURCE, CURATED_LICENSE),
}
FORBIDDEN_SOURCE_TOKENS = ("tmdb", "ifunny", "basedmemes", "memedepot", "knowyourmeme", "kym")
DEFAULT_RULES = Path(__file__).resolve().parent / "realm-rules.json"
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_QID = re.compile(r"^Q\d+$")
KIND_PRIORITY = {
    "format": 0,
    "character": 1,
    "work": 2,
    "person": 3,
    "brand": 4,
    "event": 5,
    "phrase": 6,
    "other": 7,
}


def _phrase_norm(text: str) -> str:
    return " ".join(_NON_ALNUM.sub(" ", str(text).lower()).split())


def load_realm_rules(path: Path = DEFAULT_RULES) -> dict:
    rules = json.loads(Path(path).read_text(encoding="utf-8"))
    if rules.get("schema") != "memeget-realm-rules-v1":
        raise ValueError(f"{path}: unsupported realm-rules schema {rules.get('schema')!r}")
    realms = rules.get("realms")
    if not isinstance(realms, dict) or not realms:
        raise ValueError(f"{path}: realm catalog is empty")
    for rid, realm in realms.items():
        if not isinstance(rid, str) or not rid.startswith("realm:"):
            raise ValueError(f"{path}: invalid realm id {rid!r}")
        if not isinstance(realm.get("name"), str) or not realm["name"].strip():
            raise ValueError(f"{path}: realm {rid} needs a name")
        if not isinstance(realm.get("parents", []), list):
            raise ValueError(f"{path}: realm {rid} parents must be a list")
        if not isinstance(realm.get("terms", []), list):
            raise ValueError(f"{path}: realm {rid} terms must be a list")
    for rid, realm in realms.items():
        for parent in realm.get("parents", []):
            if parent not in realms:
                raise ValueError(f"{path}: realm {rid} has unknown parent {parent}")
    for kid, realm_ids in (rules.get("kind_realms") or {}).items():
        for rid in realm_ids:
            if rid not in realms:
                raise ValueError(f"{path}: kind {kid} maps to unknown realm {rid}")
    for rule in rules.get("keyword_rules") or []:
        if rule.get("realm") not in realms:
            raise ValueError(f"{path}: keyword rule {rule.get('id')} maps to unknown realm")
        if not rule.get("phrases"):
            raise ValueError(f"{path}: keyword rule {rule.get('id')} has no phrases")
    return rules


def _match_rules(texts: Sequence[str], rules: Sequence[dict]) -> list[str]:
    joined = _phrase_norm(" \t ".join(t for t in texts if t))
    hits: list[str] = []
    for rule in rules:
        for phrase in rule["phrases"]:
            needle = _phrase_norm(phrase)
            if needle and re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", joined):
                if rule["realm"] not in hits:
                    hits.append(rule["realm"])
                break
    return hits


def realms_for_entry(entry: Entry, rules: dict) -> list[str]:
    """Direct realms from kind mapping plus reviewed keyword rules, capped deterministically."""
    out: list[str] = []
    for rid in (rules.get("kind_realms") or {}).get(entry.kind, []):
        if rid not in out:
            out.append(rid)
    texts = [entry.name, entry.description, *(entry.aliases or ())]
    for rid in _match_rules(texts, rules.get("keyword_rules") or []):
        if rid not in out:
            out.append(rid)
    return sorted(out)[:MAX_REALMS]


def resolve_surface_conflicts(entries: Sequence[Entry]) -> tuple[list[Entry], list[dict]]:
    """Drop shadowed duplicate primary names with conflicting kinds (never overwrite live data).

    Higher-value kinds win deterministically; same-kind duplicates remain distinct by QID.
    """
    by_surface: dict[str, list[Entry]] = {}
    for e in entries:
        key = _phrase_norm(e.name)
        if key:
            by_surface.setdefault(key, []).append(e)
    drop_ids: set[str] = set()
    dropped: list[dict] = []
    for key in sorted(by_surface):
        group = by_surface[key]
        kinds = {e.kind for e in group}
        if len(kinds) <= 1:
            continue
        winner = min(group, key=lambda e: (KIND_PRIORITY.get(e.kind, 99), e.qid))
        for e in group:
            if e is winner:
                continue
            # Only conflicting-kind rows are shadowed; keep same-kind siblings.
            if e.kind != winner.kind:
                drop_ids.add(e.qid)
                dropped.append({"qid": e.qid, "name": e.name, "kind": e.kind, "kept": winner.qid})
    kept = [e for e in entries if e.qid not in drop_ids]
    return kept, sorted(dropped, key=lambda d: (d["name"].casefold(), d["qid"]))


def _realm_provenance(rule_id: str) -> dict:
    return {
        "source": CURATED_SOURCE,
        "license": CURATED_LICENSE,
        "source_id": rule_id,
    }


def cards_v2(
    entries: Iterable[Entry],
    rules: dict | None = None,
    *,
    name_by_qid: dict[str, str] | None = None,
    extra_relations: dict[str, Sequence[dict]] | None = None,
    extra_realms: dict[str, Sequence[str]] | None = None,
    preserve_surfaces: bool = False,
    migration: dict | None = None,
) -> dict:
    """Build a deterministic v2 cards pack from Wikidata entries.

    Relations are kept only when their target resolves inside the pack (no dangling targets).
    `extra_relations` and `extra_realms` allow a future Wikidata-claims builder to supply
    verified edges without changing this schema.
    """
    rules = rules or load_realm_rules()
    if preserve_surfaces:
        entries = list(entries)
    else:
        entries, _dropped = resolve_surface_conflicts(list(entries))
    names = dict(name_by_qid or {})
    names.update({e.qid: e.name for e in entries})
    ids = {f"wikidata:{e.qid}" for e in entries if e.qid}
    extra_relations = extra_relations or {}
    extra_realms = extra_realms or {}
    entities: list[dict] = []
    used_realms: set[str] = set()
    for e in entries:
        eid = f"wikidata:{e.qid}" if e.qid else f"name:{_phrase_norm(e.name)}"
        relations: list[dict] = []
        seen_rel: set[tuple[str, str]] = set()

        def add_relation(rtype: str, target: str, target_name: str) -> None:
            if rtype not in ALLOWED_RELATION_TYPES or not target or not target_name:
                return
            if target not in ids or target == eid:
                return
            key = (rtype, target)
            if key in seen_rel:
                return
            seen_rel.add(key)
            relations.append({"type": rtype, "target": target, "target_name": target_name})

        for q in e.based_on:
            target = f"wikidata:{q}" if _QID.match(str(q)) else f"name:{_phrase_norm(q)}"
            label = names.get(q) or (q if not _QID.match(str(q)) else q)
            add_relation("based_on", target, label)
        for rel in extra_relations.get(e.qid, ()):
            add_relation(str(rel.get("type", "")), str(rel.get("target", "")), str(rel.get("target_name", "")))
        relations.sort(key=lambda r: (r["type"], r["target"]))
        relations = relations[:MAX_RELATIONS]

        realms = list(realms_for_entry(e, rules))
        for rid in extra_realms.get(e.qid, ()):
            if rid in rules["realms"] and rid not in realms:
                realms.append(rid)
        realms = sorted(dict.fromkeys(realms))[:MAX_REALMS]
        used_realms.update(realms)

        provenance = [{"source": WIKIDATA_SOURCE, "license": WIKIDATA_LICENSE, "source_id": e.qid}]
        if realms:
            provenance.append(_realm_provenance("realm-map-v2"))
        card = {
            "id": eid,
            "name": e.name,
            "aliases": list(e.aliases),
            "kind": e.kind,
            "year": e.year,
            "summary": e.description,
            "realms": realms,
            "relations": relations,
            "provenance": provenance,
            "license": e.license or WIKIDATA_LICENSE,
            "source": WIKIDATA_SOURCE,
            # v1 field kept for readers that still show basedOn names in cards.
            "basedOn": [names.get(q, q) for q in e.based_on],
        }
        entities.append(card)
    entities.sort(key=lambda c: (c["name"].casefold(), c["id"]))
    keep_realms = set(used_realms)
    # Include parent realms required for expansion, transitively.
    changed = True
    while changed:
        changed = False
        for rid in list(keep_realms):
            for parent in rules["realms"][rid].get("parents", []):
                if parent not in keep_realms:
                    keep_realms.add(parent)
                    changed = True
    out_realms: dict[str, dict] = {}
    for rid in sorted(keep_realms):
        r = rules["realms"][rid]
        out_realms[rid] = {
            "name": r["name"],
            "aliases": list(r.get("aliases") or []),
            "parents": list(r.get("parents") or []),
            "terms": list(r.get("terms") or []),
            "provenance": [_realm_provenance("realm-map-v2")],
        }
    out = {
        "format": FORMAT,
        "version": VERSION,
        "entities": entities,
        "realms": out_realms,
    }
    if migration:
        out["migration"] = dict(migration)
    return out


def cards_v2_from_v1(pack: dict, rules: dict | None = None) -> dict:
    """Upgrade an existing v1 cards pack in place, preserving every card and surface name."""
    cards = pack.get("cards")
    if not isinstance(cards, list) or not cards:
        raise ValueError("v1 cards pack has no cards")
    entries: list[Entry] = []
    raw_based_on: list[tuple[str, ...]] = []
    for card in cards:
        if not isinstance(card, dict):
            raise ValueError("v1 card must be an object")
        name = str(card.get("name") or "").strip()
        qid = str(card.get("id") or "").strip()
        if qid.startswith("wikidata:"):
            qid = qid.split(":", 1)[1]
        if not name or not qid:
            raise ValueError("v1 card needs name and id")
        based_on = tuple(str(x).strip() for x in (card.get("basedOn") or []) if str(x).strip())
        entries.append(
            Entry(
                qid=qid,
                name=name,
                aliases=tuple(str(a) for a in (card.get("aliases") or []) if str(a).strip()),
                description=str(card.get("summary") or ""),
                kind=str(card.get("kind") or "other"),
                year=card.get("year") if isinstance(card.get("year"), int) else None,
                based_on=(),
                kym_id=None,
                kym_slug=None,
                image=None,
                enwiki=None,
                license=str(card.get("license") or "CC0"),
            )
        )
        raw_based_on.append(based_on)
    surface: dict[str, str] = {}
    for entry in entries:
        surface.setdefault(_phrase_norm(entry.name), entry.qid)
        for alias in entry.aliases:
            surface.setdefault(_phrase_norm(alias), entry.qid)
    resolved: list[Entry] = []
    for entry, raw in zip(entries, raw_based_on):
        resolved.append(replace(entry, based_on=tuple(surface.get(_phrase_norm(v), v) for v in raw)))
    return cards_v2(
        resolved,
        rules,
        preserve_surfaces=True,
        migration={"from_version": 1, "source_cards": len(cards)},
    )


def _check_provenance(prov: object, where: str, errors: list[str]) -> None:
    if not isinstance(prov, list) or not prov:
        errors.append(f"{where}: provenance must be a non-empty list")
        return
    for item in prov:
        if not isinstance(item, dict):
            errors.append(f"{where}: provenance entry must be an object")
            continue
        if not item.get("source") or not item.get("license") or not item.get("source_id"):
            errors.append(f"{where}: provenance entry needs source, license and source_id")
        for token in FORBIDDEN_SOURCE_TOKENS:
            if token in str(item.get("source", "")).lower():
                errors.append(f"{where}: forbidden source {item.get('source')!r}")


def validate_pack(pack_obj: dict, *, personal: bool = False) -> list[str]:
    """Return validation errors; empty means valid. License checks are fail-closed."""
    errors: list[str] = []
    if pack_obj.get("format") != FORMAT:
        errors.append("bad format")
    if pack_obj.get("version") != VERSION:
        errors.append(f"bad version {pack_obj.get('version')!r}")
    entities = pack_obj.get("entities")
    realms = pack_obj.get("realms")
    if not isinstance(entities, list) or not entities:
        errors.append("entities must be a non-empty list")
        return errors
    if not isinstance(realms, dict):
        errors.append("realms must be an object")
        return errors
    # Realm taxonomy validation and depth/cycle checks.
    for rid, realm in realms.items():
        if not isinstance(realm, dict):
            errors.append(f"realm {rid}: must be an object")
            continue
        if not str(realm.get("name", "")).strip():
            errors.append(f"realm {rid}: missing name")
        parents = realm.get("parents", [])
        if not isinstance(parents, list):
            errors.append(f"realm {rid}: parents must be a list")
            continue
        for parent in parents:
            if parent not in realms:
                errors.append(f"realm {rid}: dangling parent {parent}")

        def depth(node: str, seen: tuple[str, ...]) -> int:
            if node in seen:
                return 999
            ps = realms.get(node, {}).get("parents", []) if isinstance(realms.get(node), dict) else []
            return 1 + max((depth(p, seen + (node,)) for p in ps), default=0) if ps else 0

        if depth(rid, ()) > MAX_PARENT_DEPTH:
            errors.append(f"realm {rid}: parent chain exceeds depth {MAX_PARENT_DEPTH} or cycles")
        _check_provenance(realm.get("provenance"), f"realm {rid}", errors)
    ids: set[str] = set()
    all_ids = {str(c.get("id")) for c in entities if isinstance(c, dict) and c.get("id")}
    names: dict[str, str] = {}
    aliases_by_name: dict[str, set[str]] = {}
    for card in entities:
        if not isinstance(card, dict):
            errors.append("entity must be an object")
            continue
        cid = str(card.get("id", "")).strip()
        name = str(card.get("name", "")).strip()
        where = f"entity {cid or name or '?'}"
        if not cid:
            errors.append(f"{where}: missing id")
        elif cid in ids:
            errors.append(f"{where}: duplicate id {cid}")
        ids.add(cid)
        if not name:
            errors.append(f"{where}: missing name")
        else:
            key = _phrase_norm(name)
            legacy = isinstance(pack_obj.get("migration"), dict) and pack_obj["migration"].get("from_version") == 1
            if key and key in names and names[key] != card.get("kind") and not legacy:
                errors.append(f"{where}: duplicate surface name {name!r} with conflicting kind")
            if key:
                names[key] = str(card.get("kind", ""))
                aliases_by_name.setdefault(key, set()).add(cid)
        if not str(card.get("kind", "")).strip():
            errors.append(f"{where}: missing kind")
        if not str(card.get("license", "")).strip():
            errors.append(f"{where}: missing license")
        if not str(card.get("source", "")).strip():
            errors.append(f"{where}: missing source")
        if not personal:
            source = str(card.get("source", ""))
            lic = str(card.get("license", ""))
            if (source, lic) not in SHIPPABLE_PROVENANCE:
                errors.append(f"{where}: source/license not shippable: {source}/{lic}")
            for token in FORBIDDEN_SOURCE_TOKENS:
                if token in source.lower() or token in lic.lower():
                    errors.append(f"{where}: forbidden source/license {source}/{lic}")
        _check_provenance(card.get("provenance"), where, errors)
        if not personal:
            for prov in card.get("provenance") or []:
                if not isinstance(prov, dict):
                    continue
                key = (str(prov.get("source", "")), str(prov.get("license", "")))
                if key not in SHIPPABLE_PROVENANCE:
                    errors.append(f"{where}: provenance not shippable: {key[0]}/{key[1]}")
        card_realms = card.get("realms", [])
        if not isinstance(card_realms, list) or len(card_realms) > MAX_REALMS:
            errors.append(f"{where}: realms must be a list of at most {MAX_REALMS}")
        else:
            for rid in card_realms:
                if rid not in realms:
                    errors.append(f"{where}: dangling realm {rid}")
        rels = card.get("relations", [])
        if not isinstance(rels, list) or len(rels) > MAX_RELATIONS:
            errors.append(f"{where}: relations must be a list of at most {MAX_RELATIONS}")
        else:
            seen: set[tuple[str, str]] = set()
            for rel in rels:
                if not isinstance(rel, dict):
                    errors.append(f"{where}: relation must be an object")
                    continue
                rtype = rel.get("type")
                target = rel.get("target")
                if rtype not in ALLOWED_RELATION_TYPES:
                    errors.append(f"{where}: relation type not allowed {rtype!r}")
                if target not in all_ids:
                    errors.append(f"{where}: dangling relation target {target!r}")
                if not str(rel.get("target_name", "")).strip():
                    errors.append(f"{where}: relation needs target_name")
                key = (str(rtype), str(target))
                if key in seen:
                    errors.append(f"{where}: duplicate relation {rtype}->{target}")
                seen.add(key)
        # Shared aliases are not identity surfaces (the app skips aliases owned by multiple cards).
    return sorted(set(errors))


def assert_shippable_pack(pack_obj: dict, *, personal: bool = False) -> None:
    errors = validate_pack(pack_obj, personal=personal)
    if errors:
        raise ValueError("Atlas v2 pack validation failed: " + "; ".join(errors[:12]))
    if not personal:
        for card in pack_obj["entities"]:
            if str(card.get("source", "")).lower() == WIKIDATA_SOURCE and str(card.get("license", "")) != WIKIDATA_LICENSE:
                raise ValueError(f"entity {card.get('id')}: wikidata card must be CC0")


def canonical_json(pack_obj: dict) -> str:
    return json.dumps(pack_obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    build = sub.add_parser("cards", help="build v2 cards from wikidata entries.jsonl")
    build.add_argument("--entries", required=True, type=Path)
    build.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    build.add_argument("--out", required=True, type=Path)
    build.add_argument("--personal", action="store_true", help="allow local-only sources (tests only)")
    upgrade = sub.add_parser("upgrade-v1", help="upgrade an existing v1 cards asset in place")
    upgrade.add_argument("--cards-v1", required=True, type=Path)
    upgrade.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    upgrade.add_argument("--out", required=True, type=Path)
    upgrade.add_argument("--personal", action="store_true", help="allow local-only sources (tests only)")
    chk = sub.add_parser("validate", help="validate a built v2 cards file")
    chk.add_argument("--cards", required=True, type=Path)
    chk.add_argument("--personal", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "cards":
        entries = load_entries(args.entries)
        rules = load_realm_rules(args.rules)
        kept, dropped = resolve_surface_conflicts(entries)
        out = cards_v2(kept, rules)
        assert_shippable_pack(out, personal=args.personal)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(canonical_json(out) + "\n", encoding="utf-8")
        print(json.dumps({"entities": len(out["entities"]), "realms": len(out["realms"]), "dropped_surface_conflicts": len(dropped), "bytes": args.out.stat().st_size}))
        return 0
    if args.cmd == "upgrade-v1":
        v1 = json.loads(args.cards_v1.read_text(encoding="utf-8"))
        rules = load_realm_rules(args.rules)
        out = cards_v2_from_v1(v1, rules)
        assert_shippable_pack(out, personal=args.personal)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(canonical_json(out) + "\n", encoding="utf-8")
        print(json.dumps({"entities": len(out["entities"]), "realms": len(out["realms"]), "bytes": args.out.stat().st_size}))
        return 0
    obj = json.loads(args.cards.read_text(encoding="utf-8"))
    assert_shippable_pack(obj, personal=args.personal)
    print(json.dumps({"entities": len(obj.get("entities", [])), "realms": len(obj.get("realms", {}))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

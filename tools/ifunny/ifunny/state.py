"""Page-state reader (see tests/fixtures for the shapes the site uses)."""

from __future__ import annotations

import json

MARKER = "window.__INITIAL_STATE__"


class StateNotFound(ValueError):
    """The page did not carry a usable `__INITIAL_STATE__` object."""


def _skip_ws(text: str, i: int) -> int:
    while i < len(text) and text[i] in " \t\r\n":
        i += 1
    return i


def _balanced_object(text: str, start: int) -> str:
    """Return the `{...}` slice that begins at `start`, honouring JSON strings."""
    depth = 0
    in_string = False
    escaped = False
    begin = None
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                begin = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and begin is not None:
                return text[begin : i + 1]
            if depth < 0:
                break
    raise StateNotFound("unbalanced object in __INITIAL_STATE__")


def _decode_js_string(text: str, start: int) -> str:
    """Decode one quoted JavaScript string literal that begins at `start`."""
    quote = text[start]
    out = []
    i = start + 1
    mapping = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "/": "/", "\\": "\\", '"': '"', "'": "'"}
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            nxt = text[i + 1 : i + 2]
            if nxt in mapping:
                out.append(mapping[nxt])
                i += 2
                continue
            if nxt == "u":
                try:
                    out.append(chr(int(text[i + 2 : i + 6], 16)))
                except ValueError as err:
                    raise StateNotFound(f"bad unicode escape: {err}") from err
                i += 6
                continue
            out.append(nxt)
            i += 2
            continue
        if ch == quote:
            return "".join(out)
        out.append(ch)
        i += 1
    raise StateNotFound("unterminated string in __INITIAL_STATE__")


def extract_initial_state(html: str) -> dict:
    """Return the page state object, or raise `StateNotFound`.

    Accepts a bare object literal after the marker, and `JSON.parse('<json>')`.
    Anything else is an error, never an empty dict: a silent empty state is how
    a collector rots without anybody noticing.
    """
    if not isinstance(html, str) or not html:
        raise StateNotFound("empty page")

    idx = html.find(MARKER)
    if idx < 0:
        raise StateNotFound("marker absent: the page is an error page or a login wall")

    eq = html.find("=", idx + len(MARKER))
    if eq < 0:
        raise StateNotFound("assignment not found after the marker")

    i = _skip_ws(html, eq + 1)
    if i >= len(html):
        raise StateNotFound("assignment has no value")

    if html.startswith("JSON.parse", i):
        open_paren = html.find("(", i)
        quote_at = _skip_ws(html, open_paren + 1)
        if quote_at >= len(html) or html[quote_at] not in "\"'":
            raise StateNotFound("JSON.parse argument is not a string literal")
        parsed = json.loads(_decode_js_string(html, quote_at))
        if not isinstance(parsed, dict):
            raise StateNotFound("state is not an object")
        return parsed

    if html[i] != "{":
        raise StateNotFound(f"unexpected value after the marker: {html[i : i + 12]!r}")

    try:
        parsed = json.loads(_balanced_object(html, i))
    except json.JSONDecodeError as err:
        raise StateNotFound(f"state is not valid JSON: {err}") from err
    if not isinstance(parsed, dict):
        raise StateNotFound("state is not an object")
    return parsed


def feed_items(state: dict) -> list[dict]:
    """The page's feed items, tolerating a missing or malformed feed."""
    feed = state.get("feed")
    if not isinstance(feed, dict):
        return []
    items = feed.get("items")
    if not isinstance(items, list):
        return []
    return [item for item in items if isinstance(item, dict) and item.get("id")]


def pagination(state: dict) -> dict:
    """The page's pagination block; an empty dict when the route has none."""
    feed = state.get("feed")
    if isinstance(feed, dict) and isinstance(feed.get("pagination"), dict):
        return feed["pagination"]
    return {}


def page_tags(state: dict) -> list[dict]:
    """The /memepedia tag index: `[{name, path, uses}, ...]`, flattened."""
    page = state.get("page")
    if not isinstance(page, dict):
        return []
    groups = page.get("tags")
    if not isinstance(groups, list):
        return []
    out: list[dict] = []
    for group in groups:
        if not isinstance(group, list):
            continue
        for entry in group:
            if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                out.append(entry)
    return out


def page_symbols(state: dict) -> list[str]:
    page = state.get("page")
    if isinstance(page, dict) and isinstance(page.get("symbols"), list):
        return [s for s in page["symbols"] if isinstance(s, str)]
    return []


def categories(state: dict) -> list[dict]:
    block = state.get("categories")
    if not isinstance(block, dict):
        return []
    items = block.get("items")
    if not isinstance(items, list):
        return []
    return [
        {"name": c.get("name"), "path": c.get("path")}
        for c in items
        if isinstance(c, dict) and isinstance(c.get("path"), str) and c.get("path")
    ]


def channels(state: dict) -> list[dict]:
    block = state.get("channels")
    if not isinstance(block, list):
        return []
    return [
        {"name": c.get("name"), "path": c.get("path")}
        for c in block
        if isinstance(c, dict) and isinstance(c.get("path"), str) and c.get("path")
    ]


def route_name(state: dict) -> str:
    route = state.get("route")
    if isinstance(route, dict) and isinstance(route.get("name"), str):
        return route["name"]
    return ""


def user_profile(state: dict) -> dict:
    user = state.get("user")
    if not isinstance(user, dict):
        return {}
    data = user.get("data")
    return data if isinstance(data, dict) else {}


def comments_block(state: dict) -> list[dict]:
    """Comments the page rendered itself. Empty means "not rendered", not "none"."""
    block = state.get("comments")
    if not isinstance(block, dict):
        return []
    items = block.get("items")
    if not isinstance(items, list):
        return []
    return [item for item in items if isinstance(item, dict)]

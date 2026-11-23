"""Polite HTTP transport for the iFunny collector. Standard library only.

Rules this module enforces, all measured against the live site:

* One identity. The client sends the user agent you give it and never swaps in
  a different one behind your back. The site answers 401 to a non-browser
  agent, so a browser-class string has to be supplied by the operator when the
  collector must talk to the live site.
* A 401 or a 403 ends the run. Exactly one request has been spent, no retry and
  no fallback identity, so nobody can mistake a denial for a successful crawl.
* robots.txt is obeyed for `User-agent: *`, including the `*` and `$` wildcards.
  A disallowed path is refused before a socket is opened.
* Pace is a token bucket with additive-increase / multiplicative-decrease. A
  429 or a 503 halves the rate and honours `Retry-After`; each clean answer
  walks the rate back toward the base rate.
* Conditional requests. A stored ETag or Last-Modified value turns a repeat
  page into a 304 with no body, which is the cheapest possible request.
* Optional identity rotation exists for the case the operator asks for it, and
  is off by default. See `README.md` for why it is off.
"""

from __future__ import annotations

import gzip
import hashlib
import http.client
import json
import os
import random
import re
import socket
import ssl
import threading
import time
import urllib.parse
import zlib
from dataclasses import dataclass, field

DEFAULT_USER_AGENT = "memeget-ifunny-collector/1.0 (+https://github.com/ayooooo123/Memeget)"
DEFAULT_BASE = "https://ifunny.co"

REDIRECTS = (301, 302, 303, 307, 308)


class TransportError(Exception):
    """Base class for every transport failure."""


class Unauthorized(TransportError):
    """The site answered 401 or 403. The run must stop."""


class RunStopped(TransportError):
    """The run has ended: an operator stop, or a fault that no retry can clear."""


class RobotsDisallowed(TransportError):
    """robots.txt forbids this path for `User-agent: *`."""


class NotFound(TransportError):
    """The site answered 404."""


class EmptyBody(TransportError):
    """The server answered a success status with no body at all."""


def parse_robots(text: str) -> list[tuple[bool, str]]:
    """Return `[(allow, pattern)]` for the `User-agent: *` group only."""
    rules: list[tuple[bool, str]] = []
    in_star = False
    saw_any_agent = False
    for raw in (text or "").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip().lower()
        value = value.strip()
        if key == "user-agent":
            saw_any_agent = True
            in_star = value == "*"
            continue
        if not saw_any_agent or not in_star:
            continue
        if key == "allow":
            rules.append((True, value))
        elif key == "disallow" and value:
            rules.append((False, value))
    return rules


def _robots_pattern_to_regex(pattern: str) -> str:
    out = []
    for ch in pattern:
        if ch == "*":
            out.append(".*")
        elif ch == "$":
            out.append("$")
        else:
            out.append(re.escape(ch))
    return "".join(out)


def robots_allows(rules: list[tuple[bool, str]], target: str) -> bool:
    """Longest matching rule wins; a tie goes to Allow. Empty rules allow all."""
    if not rules:
        return True
    if not target.startswith("/"):
        target = "/" + target
    best_len = -1
    verdict = True
    for allow, pattern in rules:
        body = pattern[:-1] if pattern.endswith("$") else pattern
        if not body.startswith("/"):
            body = "/" + body
        rx = _robots_pattern_to_regex(body)
        if pattern.endswith("$"):
            rx += "$"
        if re.match(rx, target):
            if len(body) > best_len:
                best_len = len(body)
                verdict = allow
            elif len(body) == best_len and allow:
                verdict = True
    return verdict


@dataclass
class Response:
    status: int
    url: str
    text: str
    cache_hit: bool
    fetched_at: float
    headers: dict = field(default_factory=dict)


@dataclass
class Stats:
    requests: int = 0
    bytes: int = 0
    cache_hits: int = 0
    retries: int = 0
    redirects: int = 0
    not_modified: int = 0
    seconds: float = 0.0
    statuses: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        out = {
            "requests": self.requests,
            "bytes": self.bytes,
            "cache_hits": self.cache_hits,
            "retries": self.retries,
            "redirects": self.redirects,
            "not_modified": self.not_modified,
            "seconds": round(self.seconds, 3),
            "statuses": {str(code): count for code, count in sorted(self.statuses.items())},
        }
        if self.seconds > 0:
            out["requests_per_second"] = round(self.requests / self.seconds, 3)
            out["bytes_per_second"] = round(self.bytes / self.seconds, 1)
        return out


class _Bucket:
    """A thread-safe token bucket that can also be told to slow down."""

    def __init__(self, rate: float, burst: float | None = None, rate_min: float = 0.0) -> None:
        self.base_rate = max(rate, 0.01)
        self.rate = self.base_rate
        self.rate_min = max(0.001, rate_min) if rate_min else max(0.001, self.base_rate / 16.0)
        self.capacity = max(burst if burst is not None else max(1.0, rate), 1.0)
        self.tokens = self.capacity
        self.updated = time.monotonic()
        self.lock = threading.Lock()

    def take(self) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
                self.updated = now
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
                wait = (1.0 - self.tokens) / self.rate
            time.sleep(min(wait, 5.0))

    def slow_down(self) -> None:
        with self.lock:
            self.rate = max(self.rate_min, self.rate * 0.5)

    def speed_up(self) -> None:
        with self.lock:
            self.rate = min(self.base_rate, self.rate * 1.05 + 0.01)

    def snapshot(self) -> dict:
        with self.lock:
            return {"base_rate": round(self.base_rate, 3), "rate": round(self.rate, 3)}


class HttpClient:
    """A small, keep-alive HTTP client with politeness built in."""

    def __init__(
        self,
        base: str = DEFAULT_BASE,
        user_agent: str = DEFAULT_USER_AGENT,
        requests_per_second: float = 1.0,
        rate_min: float = 0.0,
        workers: int = 4,
        cache_dir: str | None = None,
        timeout: float = 25.0,
        retries: int = 3,
        respect_robots: bool = True,
        extra_headers: dict[str, str] | None = None,
        user_agents: list[str] | None = None,
        rotate_seconds: tuple[float, float] = (180.0, 600.0),
        seed: int = 0,
        logger=None,
    ) -> None:
        self.base = base.rstrip("/")
        parsed = urllib.parse.urlsplit(self.base)
        self.scheme = parsed.scheme or "https"
        self.host = parsed.hostname or "ifunny.co"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.prefix = parsed.path.rstrip("/")
        self.user_agent = user_agent
        # An empty pool means one fixed identity for the whole run, which is the
        # default. A caller who asks for a pool gets one, and nothing else about
        # the client changes.
        self._pool_agents = [ua for ua in (user_agents or []) if ua.strip()]
        self._rotate_seconds = rotate_seconds
        self._rng = random.Random(seed)
        self._ua_deadline = time.monotonic() + self._next_rotation()
        self.workers = max(1, int(workers))
        self.timeout = timeout
        self.retries = max(0, int(retries))
        self.respect_robots = respect_robots
        self.headers = {
            "accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
            "accept-language": "en-US,en;q=0.9",
            "accept-encoding": "gzip, deflate",
            "connection": "keep-alive",
            "user-agent": self.user_agent,
        }
        if extra_headers:
            self.headers.update({k.lower(): v for k, v in extra_headers.items()})
        self.bucket = _Bucket(requests_per_second, rate_min=rate_min)
        self.stats = Stats()
        self.stopped_reason: str | None = None
        self._stop = threading.Event()
        self._pool_lock = threading.Lock()
        self._pool: dict[int, http.client.HTTPConnection] = {}
        self._cache_dir = cache_dir
        self._robots: list[tuple[bool, str]] | None = None
        self._robots_lock = threading.Lock()
        self._ctx = ssl.create_default_context() if self.scheme == "https" else None
        self._log = logger or (lambda _msg: None)

    # -- identity ---------------------------------------------------------

    def _next_rotation(self) -> float:
        low, high = self._rotate_seconds
        return self._rng.uniform(max(0.0, low), max(low, high))

    def _current_ua(self) -> str:
        """The identity this request carries.

        With no pool this is exactly the configured string, every time. With a
        pool it changes only when the rotation window expires.
        """
        if not self._pool_agents:
            return self.user_agent
        if time.monotonic() >= self._ua_deadline:
            self.user_agent = self._rng.choice(self._pool_agents)
            self._ua_deadline = time.monotonic() + self._next_rotation()
        return self.user_agent

    # -- connections ------------------------------------------------------

    def _connection(self) -> http.client.HTTPConnection:
        ident = threading.get_ident()
        with self._pool_lock:
            conn = self._pool.get(ident)
            if conn is None:
                if self._ctx is not None:
                    conn = http.client.HTTPSConnection(self.host, self.port, timeout=self.timeout, context=self._ctx)
                else:
                    conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
                self._pool[ident] = conn
            return conn

    def _drop_connection(self) -> None:
        ident = threading.get_ident()
        with self._pool_lock:
            conn = self._pool.pop(ident, None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def close(self) -> None:
        with self._pool_lock:
            conns = list(self._pool.values())
            self._pool.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass

    # -- cache ------------------------------------------------------------

    def _cache_paths(self, url: str) -> tuple[str, str]:
        assert self._cache_dir
        key = hashlib.sha1(url.encode("utf-8")).hexdigest()
        folder = os.path.join(self._cache_dir, "pages")
        os.makedirs(folder, exist_ok=True)
        return os.path.join(folder, key + ".body"), os.path.join(folder, key + ".meta.json")

    def _cache_read(self, url: str) -> tuple[str, dict] | None:
        if not self._cache_dir:
            return None
        body_path, meta_path = self._cache_paths(url)
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            with open(body_path, "r", encoding="utf-8") as fh:
                return fh.read(), meta
        except (OSError, ValueError):
            return None

    def _cache_write(self, url: str, text: str, headers: dict) -> None:
        if not self._cache_dir:
            return
        body_path, meta_path = self._cache_paths(url)
        meta = {
            "url": url,
            "etag": headers.get("etag", ""),
            "last_modified": headers.get("last-modified", ""),
            "fetched_at": time.time(),
        }
        try:
            tmp = body_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(text)
            os.replace(tmp, body_path)
            tmpm = meta_path + ".tmp"
            with open(tmpm, "w", encoding="utf-8") as fh:
                json.dump(meta, fh)
            os.replace(tmpm, meta_path)
        except OSError:
            pass

    # -- robots -----------------------------------------------------------

    def _robots_rules(self) -> list[tuple[bool, str]]:
        if not self.respect_robots:
            return []
        with self._robots_lock:
            if self._robots is not None:
                return self._robots
            try:
                resp, _headers = self._raw_get("/robots.txt", referer=None)
                if resp.status in (401, 403):
                    # The origin refuses this identity outright. Nothing else will
                    # succeed, so stop here rather than spend another request.
                    self._stop.set()
                    self.stopped_reason = f"{resp.status} on /robots.txt"
                    self._log(f"STOP: {resp.status} on /robots.txt")
                    raise Unauthorized(f"{resp.status} on /robots.txt")
                rules = parse_robots(resp.text) if resp.status == 200 else []
                self._log(f"robots: {len(rules)} rules for User-agent: *")
            except Unauthorized:
                raise
            except TransportError as err:
                # A missing robots file means "no rules", which is the RFC 9309 reading.
                self._log(f"robots unavailable ({err}); treating as unrestricted")
                rules = []
            self._robots = rules
            return rules

    # -- request path -----------------------------------------------------

    def _decode(self, body: bytes, encoding: str) -> str:
        enc = (encoding or "").lower()
        try:
            if "gzip" in enc:
                body = gzip.decompress(body)
            elif "deflate" in enc:
                try:
                    body = zlib.decompress(body)
                except zlib.error:
                    body = zlib.decompress(body, -zlib.MAX_WBITS)
        except (OSError, zlib.error):
            return body.decode("utf-8", errors="replace")
        return body.decode("utf-8", errors="replace")

    def _raw_get(self, path: str, referer: str | None, extra: dict[str, str] | None = None) -> tuple[Response, dict]:
        url = self.base + path
        headers = dict(self.headers)
        if referer:
            headers["referer"] = referer
        if extra:
            headers.update(extra)
        headers["user-agent"] = self._current_ua()
        conn = self._connection()
        started = time.monotonic()
        try:
            conn.request("GET", path, headers=headers)
            raw = conn.getresponse()
            body = raw.read()
            status = raw.status
            resp_headers = {k.lower(): v for k, v in raw.getheaders()}
        except (http.client.HTTPException, OSError, socket.timeout):
            self._drop_connection()
            raise
        elapsed = time.monotonic() - started
        self.bucket.speed_up()
        text = self._decode(body, resp_headers.get("content-encoding", ""))
        self.stats.requests += 1
        self.stats.bytes += len(body)
        self.stats.seconds += elapsed
        self.stats.statuses[status] = self.stats.statuses.get(status, 0) + 1
        return Response(status, url, text, False, time.time(), resp_headers), resp_headers

    def get(self, path: str, *, referer: str | None = None, allow_404: bool = False, extra_headers: dict[str, str] | None = None) -> Response:
        """Fetch one path. Raises on denial, robots refusal, or a hard error."""
        if self._stop.is_set():
            raise RunStopped(self.stopped_reason or "run stopped")
        if not path.startswith("/"):
            path = "/" + path
        rules = self._robots_rules()
        if not robots_allows(rules, path):
            raise RobotsDisallowed(f"robots.txt for User-agent: * forbids {path}")

        cached = self._cache_read(self.base + path) if self._cache_dir else None

        attempt = 0
        hop = 0
        target = path
        while True:
            self.bucket.take()
            extra = dict(extra_headers or {})
            if cached is not None:
                meta = cached[1]
                if meta.get("etag"):
                    extra.setdefault("if-none-match", meta["etag"])
                if meta.get("last_modified"):
                    extra.setdefault("if-modified-since", meta["last_modified"])
            try:
                resp, headers = self._raw_get(target, referer, extra)
            except (http.client.HTTPException, OSError, socket.timeout) as err:
                if attempt >= self.retries:
                    raise TransportError(f"{target}: {err}") from err
                attempt += 1
                self.stats.retries += 1
                time.sleep(min(8.0, 0.4 * (2**attempt)) * (0.75 + 0.5 * random.random()))
                continue

            status = resp.status
            if status == 304 and cached is not None:
                self.stats.not_modified += 1
                text, meta = cached
                return Response(200, resp.url, text, True, float(meta.get("fetched_at", 0.0)), headers)

            if status in (401, 403):
                self._stop.set()
                self.stopped_reason = f"{status} on {target}"
                self._log(f"STOP: {status} on {target}; identity {headers.get('user-agent', self.user_agent)!r}")
                raise Unauthorized(f"{status} {resp.text[:160].strip()}")

            if status in REDIRECTS:
                location = headers.get("location", "")
                hop += 1
                self.stats.redirects += 1
                if not location or hop > 2:
                    raise TransportError(f"{target}: unusable redirect {location!r}")
                target = urllib.parse.urlsplit(urllib.parse.urljoin(self.base + target, location)).path or "/"
                if target == "/" and self.prefix:
                    target = "/"
                if not robots_allows(rules, target):
                    raise RobotsDisallowed(f"robots.txt for User-agent: * forbids redirect target {target}")
                continue

            if status == 404:
                # A 404 here is not proof that the route ended. Measured on
                # 2026-11-22: /girls/page35 answered 404 once, then 200 with
                # items, and /girls/page999 answered 200 as well. The site drops
                # the odd request under load, so ask again before believing it.
                if allow_404:
                    return resp
                if attempt < 2:
                    attempt += 1
                    self.stats.retries += 1
                    time.sleep(0.6 * attempt * (0.75 + 0.5 * random.random()))
                    continue
                raise NotFound(f"404 {target}")

            if status in (429, 503) or status >= 500:
                retry_after = headers.get("retry-after", "")
                wait = 0.0
                if retry_after.strip().isdigit():
                    wait = float(retry_after.strip())
                if attempt >= self.retries:
                    raise TransportError(f"{target}: {status} after {attempt + 1} attempts")
                attempt += 1
                self.stats.retries += 1
                self.bucket.slow_down()
                if not wait:
                    wait = min(20.0, 1.0 * (2**attempt)) * (0.7 + 0.6 * random.random())
                self._log(f"{status} on {target}; backing off {wait:.1f}s at {self.bucket.snapshot()['rate']:.2f} req/s")
                time.sleep(wait)
                if self._cache_dir:
                    cached = self._cache_read(self.base + path)
                continue

            if status >= 400:
                raise TransportError(f"{target}: {status} {resp.text[:160].strip()}")

            if self._cache_dir:
                self._cache_write(self.base + path, resp.text, headers)
            return resp

    # -- convenience ------------------------------------------------------

    def get_json(self, path: str, **kwargs) -> dict:
        resp = self.get(path, **kwargs)
        if not resp.text.strip():
            raise EmptyBody(f"{path}: {resp.status} with an empty body")
        try:
            parsed = json.loads(resp.text)
        except ValueError as err:
            raise TransportError(f"{path}: body is not JSON") from err
        if not isinstance(parsed, dict):
            raise TransportError(f"{path}: JSON body is not an object")
        return parsed

    def stop(self, reason: str = "operator stop") -> None:
        if not self._stop.is_set():
            self._stop.set()
            self.stopped_reason = reason

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def stats_dict(self) -> dict:
        out = self.stats.as_dict()
        out["pacing"] = self.bucket.snapshot()
        out["stopped"] = self.stopped_reason or ""
        return out

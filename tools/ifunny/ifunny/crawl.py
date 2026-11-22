"""Route planner and crawl loop for the public iFunny website.

What the site exposes to an anonymous page request, measured on 2026-11-22:

| route                         | state block      | pagination                  |
|-------------------------------|------------------|-----------------------------|
| `/`, `/memes`, `/gaming`, ... | `feed.items`     | `?next=` on a tag/channel   |
| `/pageN`                      | `feed.items`     | numeric page in the path    |
| `/tags/<tag>`                 | `feed.items`     | `?next=<timestamp>` (ignored |
|                               |                  | by the server: every page is |
|                               |                  | the same head; see README)  |
| `/channels/<name>`            | `feed.items`     | `?next=<id>` (also ignored) |
| `/top-memes/<period>`         | `feed.items`     | none (one ranked page)      |
| `/memepedia`                  | `page.tags`      | none (top 524 tags)         |
| `/user/<nick>`                | `feed.items` +   | `?next=` ignored            |
|                               | `user.data`      |                             |

So the collector's honest strategy is: wide, not deep. Many distinct public
routes, one page each, plus the numeric `/pageN` ladder which really does move.
That matches "scrape fast without harming their infrastructure": no route is
hammered, and the total request count is bounded by the number of public routes.

Comments are not in the page for an anonymous request (`comments.items` is empty
even when the meme's `comments` counter is 3 or 540, and `/v1/content/<id>` is
404 without a token). They come from `comments` (authorized API) or `import`
(a saved export), never from the anonymous crawl.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import state as page_state
from .client import HttpClient, NotFound, RobotsDisallowed, RunStopped, TransportError, Unauthorized
from .records import meme_record, utc_now_iso
from .store import Store

# Categories the site itself lists on every page.
DEFAULT_CATEGORIES = [
    "animals-nature",
    "anime-manga",
    "art-creative",
    "cars",
    "celebrities",
    "gaming",
    "girls",
    "internet",
    "memes",
    "movies",
    "other",
    "politics",
    "science-tech",
    "sports",
    "tv-shows",
]

# Channels the site itself lists in the navigation.
DEFAULT_CHANNELS = [
    "animals",
    "certified-classics",
    "comic",
    "games",
    "ifunny-originals",
    "relevant-topics",
    "shuffle",
    "sports",
    "top-posts",
    "trending",
    "video",
    "wholesome-wednesday",
    "wtf",
]

TOP_MEMES_PERIODS = ["day", "week", "month", "year"]


@dataclass
class Route:
    """One public page to read, plus how it should be paged."""

    path: str
    kind: str  # "feed" | "tag-index" | "profile"
    label: str = ""
    max_pages: int = 1

    def page_paths(self) -> list[str]:
        if self.max_pages <= 1:
            return [self.path]
        # The numeric ladder is the only paging the server honours, and it hangs
        # off the route itself: /gaming/page50 moves, /page50 does not repeat
        # /gaming. Measured 2026-11-22: /memes/page1../memes/page999 all serve
        # fresh items, and /memes/page1000 is a 404.
        base = self.path.rstrip("/")
        return [self.path] + [f"{base}/page{n}" for n in range(2, self.max_pages + 1)]


@dataclass
class CrawlReport:
    routes_done: int = 0
    routes_failed: int = 0
    pages_failed: int = 0
    pages: int = 0
    items_seen: int = 0
    memes_new: int = 0
    memes_updated: int = 0
    memes_same: int = 0
    tags_indexed: int = 0
    stop_reason: str = ""
    started_at: str = field(default_factory=utc_now_iso)
    finished_at: str = ""
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "routes_done": self.routes_done,
            "routes_failed": self.routes_failed,
            "pages_failed": self.pages_failed,
            "pages": self.pages,
            "items_seen": self.items_seen,
            "memes_new": self.memes_new,
            "memes_updated": self.memes_updated,
            "memes_same": self.memes_same,
            "tags_indexed": self.tags_indexed,
            "stop_reason": self.stop_reason,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "errors": self.errors[:20],
        }


def plan_routes(
    *,
    categories: list[str] | None = None,
    channels: list[str] | None = None,
    tags: list[str] | None = None,
    users: list[str] | None = None,
    top_memes: bool = True,
    tag_index: bool = True,
    page_ladder: int = 0,
) -> list[Route]:
    """Build the route list. Defaults read every category and channel once.

    `page_ladder` is the depth every feed route reaches on its own path, so
    `--pages 999` reads `/gaming`, `/gaming/page2`, ... `/gaming/page999`.
    Depth belongs to the route because that is where the server honours it.
    """
    routes: list[Route] = []
    for category in DEFAULT_CATEGORIES if categories is None else categories:
        category = category.strip("/ ")
        if category:
            routes.append(Route(f"/{category}", "feed", category, max_pages=page_ladder))
    for channel in DEFAULT_CHANNELS if channels is None else channels:
        channel = channel.strip("/ ")
        if channel:
            routes.append(Route(f"/channels/{channel}", "feed", f"channel:{channel}", max_pages=page_ladder))
    if top_memes:
        routes.extend(Route(f"/top-memes/{period}", "feed", f"top:{period}") for period in TOP_MEMES_PERIODS)
    for tag in tags or []:
        tag = tag.strip("/ ")
        if tag:
            routes.append(Route(f"/tags/{tag}", "feed", f"tag:{tag}"))
    for user in users or []:
        user = user.strip("/ ")
        if user:
            routes.append(Route(f"/user/{user}", "profile", f"user:{user}", max_pages=page_ladder))
    if tag_index:
        routes.append(Route("/memepedia", "tag-index", "memepedia"))
    return routes


def _ingest_page(store: Store, html: str, route: Route, path: str, report: CrawlReport) -> None:
    """Store whatever this page holds. Content decides, not the route label.

    A saved page can come from anywhere, and `/memepedia` is the only route that
    carries the tag list, so reading `page.tags` when it is there is both simpler
    and correct for the offline import path too.
    """
    state = page_state.extract_initial_state(html)
    origin = {"route": page_state.route_name(state), "path": path, "label": route.label}
    collected = utc_now_iso()

    tags = page_state.page_tags(state)
    if tags:
        report.tags_indexed += store.record_tag_index(tags)
        store.record_source(path, origin["route"], len(tags), "")
        return

    items = page_state.feed_items(state)
    report.items_seen += len(items)
    for item in items:
        record = meme_record(item, origin=origin, collected_at=collected)
        if record is None:
            continue
        try:
            outcome = store.upsert_meme(record, source=route.label or path)
        except Exception as err:  # a single bad row must not end a crawl
            report.errors.append(f"{path} {record.get('id')}: {err}")
            continue
        if outcome == "new":
            report.memes_new += 1
        elif outcome == "updated":
            report.memes_updated += 1
        else:
            report.memes_same += 1
    store.record_source(path, origin["route"], len(items), page_state.pagination(state).get("next", ""))


def crawl(
    store: Store,
    client: HttpClient,
    routes: list[Route],
    *,
    delay: float = 0.0,
    log: Callable[[str], None] = lambda _m: None,
    on_page: Callable[[CrawlReport], None] | None = None,
    resume: bool = False,
) -> CrawlReport:
    """Read every planned route once. Stops the whole run on 401/403.

    Pages are fetched by `client.workers` threads and written by one thread, so
    SQLite sees a single writer and the rate limit stays global. `resume` skips
    any page already in `sources`, which is what makes a long crawl restartable
    without spending the same requests twice.
    """
    report = CrawlReport()
    plan: list[tuple[Route, str]] = []
    for route in routes:
        for path in route.page_paths():
            plan.append((route, path))
    if resume:
        seen = store.fetched_paths()
        before = len(plan)
        plan = [(r, p) for r, p in plan if p not in seen]
        log(f"crawl: {before - len(plan)} pages already read, {len(plan)} to go")


    def fetch(item: tuple[Route, str]):
        route, path = item
        try:
            resp = client.get(path, referer=client.base + "/")
            return route, path, resp.text, None
        except RobotsDisallowed as err:
            return route, path, None, ("skip", f"{path}: {err}")
        except NotFound:
            return route, path, None, ("route_failed", f"{path}: 404")
        except (Unauthorized, RunStopped) as err:
            return route, path, None, ("stop", f"{path}: {err}")
        except TransportError as err:
            return route, path, None, ("route_failed", f"{path}: {err}")

    failed_routes: set[str] = set()

    def write(result) -> None:
        route, path, html, problem = result
        if problem:
            kind, message = problem
            if len(report.errors) < 20:
                report.errors.append(message)
            if kind == "route_failed":
                report.pages_failed += 1
                failed_routes.add(route.path)
            elif kind == "stop":
                report.stop_reason = message
            return
        try:
            _ingest_page(store, html, route, path, report)
        except page_state.StateNotFound as err:
            if len(report.errors) < 20:
                report.errors.append(f"{path}: {err}")
            report.pages_failed += 1
            failed_routes.add(route.path)
            return
        report.pages += 1
        if on_page:
            on_page(report)

    try:
        with ThreadPoolExecutor(max_workers=max(1, client.workers)) as pool:
            # A bounded window keeps memory flat and lets a stop take effect
            # within a few pages instead of after the whole plan is queued.
            window = max(2, client.workers * 2)
            pending = []
            it = iter(plan)
            for item in it:
                pending.append(pool.submit(fetch, item))
                if len(pending) >= window:
                    break
            while pending:
                done = pending.pop(0)
                write(done.result())
                if client.stopped:
                    report.stop_reason = report.stop_reason or client.stopped_reason or "stopped"
                    break
                nxt = next(it, None)
                if nxt is not None:
                    pending.append(pool.submit(fetch, nxt))
                if delay > 0:
                    time.sleep(delay)
            report.routes_failed = len(failed_routes)
            if not client.stopped:
                # A route counts as done only if no page of it failed. Every
                # planned route was attempted whether or not a resume left it
                # with pages to fetch, so the denominator stays stable.
                touched = {r.path for r in routes}
                report.routes_done = len(touched - failed_routes)
    finally:
        report.finished_at = utc_now_iso()
        if client.stopped:
            report.stop_reason = report.stop_reason or client.stopped_reason or "stopped"
    return report


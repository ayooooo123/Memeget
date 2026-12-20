"""Command line entry point: `python -m ifunny <command> …`.

Every command prints one JSON object on stdout and exits 0 on success, so an
agent can parse the result without screen-scraping a log. Human-readable
progress goes to stderr and only when `--verbose` is set.

Commands
--------
  routes                    show the planned public routes and their counts
  crawl                     read public pages into the local store
  import-pages              read saved HTML pages into the local store
  import                    load an authorized comment export (JSON or JSONL)
  comments                  fetch comments with an authorized API token
  search                    full-text + filter query over the store
  tag                       tag vocabulary ranked by distinct memes
  creator                   one poster's corpus slice
  similar                   same media, shared tags, same creator
  comments-for              stored comments and their reaction labels
  overview                  what the store holds right now
  export                    JSONL, Parquet, or deterministic splits
  media                     download images/videos (off unless asked)
  s3-plan                   object keys and bytes for an S3 copy
  vacuum                    compact the SQLite file
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
from datetime import datetime, timezone

from . import (
    __version__,
    comments as comments_mod,
    corpus as corpus_mod,
    crawl as crawl_mod,
    dataset as dataset_mod,
    export as export_mod,
    media as media_mod,
    search as search_mod,
)
from .client import HttpClient, RobotsDisallowed, RunStopped, TransportError, Unauthorized
from .store import Store

DEFAULT_DB = os.path.expanduser("~/projects/ifunny-corpus/ifunny.sqlite3")
DEFAULT_CACHE = os.path.expanduser("~/projects/ifunny-corpus/cache")


def _log(verbose: bool):
    def emit(message: str) -> None:
        if verbose:
            stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
            print(f"[{stamp}] {message}", file=sys.stderr, flush=True)

    return emit


def _emit(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False))


def _upload(args, local_dir: str, prefix: str, log) -> dict:
    """Upload every file under `local_dir` to the exact keys of one plan.

    The plan names every object, and nothing outside it is written. `export`
    and `pull` both call this function, so their uploads cannot drift apart.
    Progress goes to `log`, which writes to stderr, so stdout holds only the
    JSON result.
    """
    plan = export_mod.plan_s3([local_dir], args.s3_bucket, prefix, root=local_dir)
    if args.s3_parallel:
        return export_mod.upload_s3_parallel(
            plan,
            profile=args.profile,
            region=args.region,
            dry_run=args.s3_dry_run,
            log=log,
        )
    return export_mod.upload_s3(plan, dry_run=args.s3_dry_run)


def _upload_failed(s3: dict | None) -> bool:
    """True when an upload ran and did not finish.

    A dry run did no transfer, so it cannot have failed one. Any other result
    that reports `uploaded: false` is a failure, whether or not it says why.
    """
    return bool(s3) and s3.get("reason") != "dry run" and not s3.get("uploaded")


def _rotate_window(raw: str) -> tuple[float, float]:
    """Read LOW or LOW,HIGH from the command line. Empty means the default."""
    if not raw.strip():
        return (180.0, 600.0)
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    values = [float(p) for p in parts]
    if len(values) == 1:
        return (values[0], values[0])
    if len(values) == 2:
        return (min(values), max(values))
    raise ValueError(f"--rotate-seconds wants LOW or LOW,HIGH, got {raw!r}")


def _client(args, log) -> HttpClient:
    return HttpClient(
        base=args.base,
        user_agent=args.user_agent,
        requests_per_second=args.rate,
        rate_min=getattr(args, "rate_min", 0.0),
        workers=args.workers,
        cache_dir=None if args.no_cache else args.cache_dir,
        timeout=args.timeout,
        retries=args.retries,
        respect_robots=True,
        extra_headers=_parse_headers(args.header),
        user_agents=[ua.strip() for ua in (getattr(args, "user_agents", "") or "").split("||") if ua.strip()],
        rotate_seconds=_rotate_window(getattr(args, "rotate_seconds", "") or ""),
        seed=args.seed,
        logger=log,
    )


def _parse_headers(values: list[str] | None) -> dict[str, str]:
    headers: dict[str, str] = {}
    for raw in values or []:
        if ":" not in raw:
            continue
        key, value = raw.split(":", 1)
        headers[key.strip()] = value.strip()
    return headers


def _store(args) -> Store:
    return Store(args.db)


def cmd_routes(args) -> int:
    routes = crawl_mod.plan_routes(
        categories=[] if args.no_categories else (None if not args.categories else args.categories.split(",")),
        channels=[] if args.no_channels else (None if not args.channels else args.channels.split(",")),
        tags=[t for t in (args.tags or "").split(",") if t],
        users=[u for u in (args.users or "").split(",") if u],
        top_memes=not args.no_top,
        tag_index=not args.no_tag_index,
        page_ladder=args.pages,
    )
    _emit(
        {
            "routes": [
                {"path": r.path, "kind": r.kind, "label": r.label, "paths": len(r.page_paths())} for r in routes
            ],
            "total_routes": len(routes),
            "total_requests": sum(len(r.page_paths()) for r in routes),
        }
    )
    return 0


def _crawl_comments(store: Store, args, log) -> dict:
    """Automatic comment grab after a clean crawl; never raises policy/throttle faults."""
    query = (
        "SELECT id FROM memes WHERE comment_count > 0"
        " AND NOT EXISTS (SELECT 1 FROM comments c WHERE c.content_id = memes.id)"
        " AND NOT EXISTS (SELECT 1 FROM comment_checks k WHERE k.content_id = memes.id)"
        " ORDER BY comment_count DESC"
    )
    params: list = []
    if int(args.comments_limit) > 0:
        query += " LIMIT ?"
        params.append(int(args.comments_limit))
    ids = [row["id"] for row in store._conn().execute(query, params).fetchall()]
    robots = "not read" if args.ignore_robots else "allowed"
    fetched = 0
    replies_fetched = 0
    stored = 0
    tried = 0
    settled = 0
    errors: list[str] = []

    def summary(robots_status: str, *more_errors: str, **extra) -> dict:
        return {
            "memes": len(ids),
            "tried": tried,
            "failed": len(errors),
            "comments_fetched": fetched,
            "replies_fetched": replies_fetched,
            "comments_new": stored,
            "settled": settled,
            "errors": errors[:20] + list(more_errors),
            "robots": robots_status,
            **extra,
        }

    if not ids:
        return summary(robots)

    cclient = HttpClient(
        base=args.comments_api_base,
        user_agent=comments_mod.APP_USER_AGENT,
        requests_per_second=args.rate,
        workers=1,
        timeout=args.timeout,
        retries=args.retries,
        respect_robots=not args.ignore_robots,
        extra_headers=comments_mod.app_headers(),
        logger=log,
    )
    try:
        for meme_id, items, error in comments_mod.fetch_comments(
            ids,
            cclient,
            source="app",
            limit=50,
            pages=1,
            top=20,
            sample=20,
            seed=args.seed,
            replies=True,
            reply_pages=0,
            log=log,
        ):
            tried += 1
            if error:
                errors.append(f"{meme_id}: {error}")
                if error.startswith("NotFound:"):
                    store.mark_comment_check(meme_id, "missing")
                    settled += 1
                continue
            fetched += len(items)
            replies_fetched += sum(1 for item in items if item.get("is_reply"))
            if not items:
                store.mark_comment_check(meme_id, "empty")
                settled += 1
                continue
            stored += comments_mod.store_comments(store, meme_id, items)
    except RobotsDisallowed as err:
        return summary(
            "blocked",
            f"robots: {err}",
            hint="pass --ignore-robots to override the rule, or --comments-api-base to change host",
        )
    except (comments_mod.CommentsUnavailable, Unauthorized) as err:
        return summary("unknown", str(err))
    except (OSError, http.client.HTTPException, TransportError) as err:
        return summary("unavailable", f"{type(err).__name__}: {err}")
    except RunStopped as err:
        return summary(robots, stopped=str(err))
    finally:
        cclient.close()
    return summary(robots)


def cmd_crawl(args) -> int:
    log = _log(args.verbose)
    store = _store(args)
    client = _client(args, log)
    routes = crawl_mod.plan_routes(
        categories=[] if args.no_categories else (None if not args.categories else args.categories.split(",")),
        channels=[] if args.no_channels else (None if not args.channels else args.channels.split(",")),
        tags=[t for t in (args.tags or "").split(",") if t],
        users=[u for u in (args.users or "").split(",") if u],
        top_memes=not args.no_top,
        tag_index=not args.no_tag_index,
        page_ladder=args.pages,
    )
    log(f"crawl: {len(routes)} routes, {sum(len(r.page_paths()) for r in routes)} requests planned")
    try:
        report = crawl_mod.crawl(store, client, routes, delay=args.delay, log=log, resume=args.resume)
    finally:
        client.close()
    comments_summary = None
    if not report.stop_reason and not args.no_comments:
        comments_summary = _crawl_comments(store, args, log)
    payload = {
        "report": report.as_dict(),
        "transport": client.stats_dict(),
        "store": search_mod.overview(store),
    }
    if comments_summary is not None:
        payload["comments"] = comments_summary
    _emit(payload)
    return 1 if report.stop_reason else 0


def cmd_import_pages(args) -> int:
    log = _log(args.verbose)
    store = _store(args)
    paths = list(args.paths)
    if not paths and os.path.isdir(args.dir):
        for name in sorted(os.listdir(args.dir)):
            if name.endswith((".html", ".htm")):
                paths.append(os.path.join(args.dir, name))
    report = crawl_mod.CrawlReport()
    route = crawl_mod.Route(path=args.label or "import", kind="feed", label=args.label or "import")
    for path in paths:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                html = fh.read()
        except OSError as err:
            report.errors.append(f"{path}: {err}")
            continue
        try:
            crawl_mod._ingest_page(store, html, route, os.path.basename(path), report)
        except Exception as err:
            report.errors.append(f"{path}: {err}")
            continue
        report.pages += 1
        log(f"imported {path}")
    report.finished_at = datetime.now(timezone.utc).isoformat()
    _emit({"report": report.as_dict(), "store": search_mod.overview(store)})
    return 0


def cmd_import(args) -> int:
    store = _store(args)
    result = comments_mod.import_export(store, args.path)
    _emit({"import": result, "store": search_mod.overview(store)})
    return 0 if not result["errors"] else 1


def _parse_id_args(args) -> list[str] | None:
    if not (args.ids or args.ids_file):
        return None
    raw = args.ids
    if args.ids_file:
        with open(args.ids_file, encoding="utf-8") as fh:
            raw = ",".join(item for item in (line.strip() for line in fh) if item)
    return [i for i in raw.split(",") if i]


def _cmd_comments_replies(args, store: Store, log) -> int:
    if args.source != "app":
        _emit({
            "mode": "replies",
            "parents": 0,
            "tried": 0,
            "failed": 0,
            "replies_fetched": 0,
            "comments_new": 0,
            "settled": 0,
            "errors": [
                f"--replies-only only supports --source app (got --source {args.source!r}); "
                "the v1 token route has no reply endpoint"
            ],
            "source": args.source,
            "robots": "not read",
        })
        return 2
    content_ids = _parse_id_args(args)
    parent_rows = store.pending_reply_parents(content_ids=content_ids, limit=int(args.limit))
    parents = [(row["content_id"], row["id"]) for row in parent_rows]
    client = HttpClient(
        base=args.api_base,
        user_agent=comments_mod.APP_USER_AGENT,
        requests_per_second=args.rate,
        rate_min=getattr(args, "rate_min", 0.0),
        workers=1,
        timeout=args.timeout,
        retries=args.retries,
        respect_robots=not args.ignore_robots,
        extra_headers=comments_mod.app_headers(),
        logger=log,
    )
    log(f"replies: {len(parents)} parent comments")
    replies_fetched = 0
    stored = 0
    tried = 0
    settled = 0
    errors: list[str] = []

    def result(robots: str, *more_errors: str, **extra) -> dict:
        return {
            "mode": "replies",
            "parents": len(parents),
            "tried": tried,
            "failed": len(errors),
            "replies_fetched": replies_fetched,
            "comments_new": stored,
            "settled": settled,
            "errors": errors[:20] + list(more_errors),
            "source": args.source,
            "robots": robots,
            **extra,
        }

    robots = "not read" if args.ignore_robots else "allowed"
    try:
        for content_id, comment_id, items, error, complete in comments_mod.fetch_replies(
            parents,
            client,
            limit=args.page_size,
            pages=args.reply_pages,
            log=log,
        ):
            tried += 1
            if items:
                replies_fetched += len(items)
                stored += comments_mod.store_comments(store, content_id, items)
            if error:
                errors.append(f"{content_id}/{comment_id}: {error}")
                if error.startswith("NotFound:"):
                    store.mark_reply_check(comment_id, "missing")
                    settled += 1
                continue
            if not complete:
                continue
            if not items:
                store.mark_reply_check(comment_id, "empty")
                settled += 1
                continue
            store.mark_reply_check(comment_id, "fetched")
    except RobotsDisallowed as err:
        _emit(result("blocked", f"robots: {err}",
                     hint="pass --ignore-robots to override the rule, or --api-base to change host"))
        return 1
    except comments_mod.CommentsUnavailable as err:
        _emit(result("unknown", str(err)))
        return 2
    except RunStopped as err:
        _emit(result(robots, stopped=str(err)))
        return 3
    finally:
        client.close()
    _emit(result(robots))
    return 0 if not errors else 1


def cmd_comments(args) -> int:
    log = _log(args.verbose)
    store = _store(args)
    if args.replies_only:
        return _cmd_comments_replies(args, store, log)
    ids = _parse_id_args(args)
    if ids is not None:
        if args.skip_done:
            done = {row[0] for row in store._conn().execute("SELECT DISTINCT content_id FROM comments")}
            done |= store.comment_checked_ids()
            ids = [i for i in ids if i not in done]
    else:
        # `--skip-done` makes a long run resumable: a memo that already has
        # comment rows, or one whose fetch ended with no rows, is left out, so
        # a restart continues where it stopped instead of spending its first
        # hours on the same top memes.
        query = "SELECT id FROM memes WHERE comment_count > 0"
        if args.skip_done:
            query += (
                " AND NOT EXISTS (SELECT 1 FROM comments c WHERE c.content_id = memes.id)"
                " AND NOT EXISTS (SELECT 1 FROM comment_checks k WHERE k.content_id = memes.id)"
            )
        query += " ORDER BY comment_count DESC LIMIT ?"
        rows = store._conn().execute(query, (max(1, int(args.limit)),)).fetchall()
        ids = [row["id"] for row in rows]
    client = HttpClient(
        base=args.api_base,
        user_agent=comments_mod.APP_USER_AGENT,
        requests_per_second=args.rate,
        rate_min=getattr(args, "rate_min", 0.0),
        workers=1,
        timeout=args.timeout,
        retries=args.retries,
        respect_robots=not args.ignore_robots,
        extra_headers=comments_mod.app_headers(),
        logger=log,
    )
    log(f"comments: {len(ids)} memes")
    fetched = 0
    replies_fetched = 0
    stored = 0
    tried = 0
    settled = 0
    errors: list[str] = []

    def result(robots: str, *more_errors: str, **extra) -> dict:
        # `failed` counts every meme that failed; `errors` lists only the first 20.
        return {
            "memes": len(ids),
            "tried": tried,
            "failed": len(errors),
            "comments_fetched": fetched,
            "replies_fetched": replies_fetched,
            "comments_new": stored,
            "settled": settled,
            "errors": errors[:20] + list(more_errors),
            "source": args.source,
            "robots": robots,
            **extra,
        }

    robots = "not read" if args.ignore_robots else "allowed"
    try:
        # One generator, streamed: a memo is stored as soon as it arrives, so an
        # interrupted run keeps everything that it already fetched.
        for meme_id, items, error in comments_mod.fetch_comments(
            ids,
            client,
            token=args.api_token,
            source=args.source,
            limit=args.page_size,
            pages=args.pages,
            top=args.top,
            sample=args.sample,
            seed=args.seed,
            replies=not args.no_replies,
            reply_pages=args.reply_pages,
            log=log,
        ):
            tried += 1
            if error:
                errors.append(f"{meme_id}: {error}")
                if error.startswith("NotFound:"):
                    # The content is gone; no retry can bring it back.
                    store.mark_comment_check(meme_id, "missing")
                    settled += 1
                continue
            fetched += len(items)
            replies_fetched += sum(1 for item in items if item.get("is_reply"))
            if not items:
                # The route served the page and it held no comments. A retry
                # would read the same empty page, so the id is settled.
                store.mark_comment_check(meme_id, "empty")
                settled += 1
                continue
            stored += comments_mod.store_comments(store, meme_id, items)
    except RobotsDisallowed as err:
        _emit(result("blocked", f"robots: {err}",
                     hint="pass --ignore-robots to override the rule, or --api-base to change host"))
        return 1
    except comments_mod.CommentsUnavailable as err:
        _emit(result("unknown", str(err)))
        return 2
    except RunStopped as err:
        _emit(result(robots, stopped=str(err)))
        return 3
    finally:
        client.close()
    _emit(result(robots))
    return 0 if not errors else 1


def cmd_search(args) -> int:
    store = _store(args)
    filters = search_mod.Filters(
        tags=[t for t in (args.match_tags or "").split(",") if t],
        creator=args.creator or "",
        media_type=args.type or "",
        min_smiles=args.min_smiles,
        min_comments=args.min_comments,
        created_after=args.after,
        created_before=args.before,
        featured_only=args.featured,
        limit=args.limit,
        offset=args.offset,
    )
    _emit(search_mod.search(store, args.query or "", filters))
    return 0


def cmd_tag(args) -> int:
    _emit(search_mod.tag_report(_store(args), limit=args.limit, min_memes=args.min_memes, index=args.index))
    return 0


def cmd_creator(args) -> int:
    _emit(search_mod.creator_report(_store(args), args.nick, limit=args.limit))
    return 0


def cmd_similar(args) -> int:
    _emit(search_mod.similar(_store(args), args.meme_id, limit=args.limit))
    return 0


def cmd_comments_for(args) -> int:
    store = _store(args)
    payload = search_mod.comments(store, args.meme_id)
    payload["reactions"] = comments_mod.reaction_summary(store, args.meme_id)
    _emit(payload)
    return 0


def cmd_overview(args) -> int:
    _emit({"version": __version__, "db": args.db, "store": search_mod.overview(_store(args))})
    return 0


def cmd_export(args) -> int:
    log = _log(args.verbose)
    store = _store(args)
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    result: dict = {"out_dir": out_dir}
    if args.format in ("jsonl", "all"):
        path = os.path.join(out_dir, f"{args.kind}.jsonl")
        result["jsonl"] = {"path": path, "records": export_mod.write_jsonl(store, path, kind=args.kind, since=args.since)}
    if args.format == "all":
        # The settled ids explain every meme that has comments but no rows.
        path = os.path.join(out_dir, "comment-checks.jsonl")
        result["comment_checks"] = {"path": path, "records": export_mod.write_jsonl(store, path, kind="comment-checks")}
    if args.format in ("parquet", "all"):
        path = os.path.join(out_dir, "memes.parquet")
        try:
            result["parquet"] = {"path": path, "records": export_mod.write_parquet(store, path)}
        except ImportError:
            result["parquet"] = {"error": "pyarrow not installed; pip install pyarrow"}
    if args.format in ("splits", "all"):
        result["splits"] = export_mod.write_splits(store, os.path.join(out_dir, "splits"))
    if args.format in ("recall", "all"):
        result["recall"] = dataset_mod.write_recall_pairs(
            store,
            os.path.join(out_dir, "recall-pairs.jsonl"),
            per_creator=args.per_creator,
            per_tag=args.per_tag,
        )
    if args.format in ("vocabulary", "all"):
        result["vocabulary"] = dataset_mod.write_vocabulary(store, os.path.join(out_dir, "vocabulary.json"))
    if args.s3_bucket:
        result["s3"] = _upload(args, out_dir, args.s3_prefix or "ifunny", log)
    _emit(result)
    return 1 if _upload_failed(result.get("s3")) else 0


def cmd_media(args) -> int:
    log = _log(args.verbose)
    store = _store(args)
    filled = 0
    if args.cache_dir:
        filled = media_mod.backfill_posters(store, args.cache_dir, log=log)
    client = _client(args, log)
    try:
        report = media_mod.download_media(
            store,
            client,
            args.out_dir,
            limit=args.limit,
            media_types=[t for t in args.types.split(",") if t],
            max_bytes=args.max_bytes,
            workers=args.workers,
            log=log,
        )
    finally:
        client.close()
    # The download loop sees copies of the records, so the paths it found must be
    # written to disk before they are lost. One manifest next to the pixels keeps
    # the corpus self-describing.
    manifest_path = os.path.join(args.out_dir, "manifest.jsonl")
    manifest_rows = media_mod.media_manifest(store, args.out_dir, manifest_path)
    _emit(
        {
            "media": report.as_dict(),
            "posters_filled": filled,
            "manifest": {"path": manifest_path, "rows": manifest_rows},
            "transport": client.stats_dict(),
        }
    )
    return 0


def cmd_s3_plan(args) -> int:
    files = [p for p in args.files.split(",") if p]
    plan = export_mod.plan_s3(files, args.bucket, args.prefix)
    # `commands` is what runs: one copy per planned file. `command` is the same
    # work as one shell line, for a person who wants to read or paste it.
    _emit({"plan": plan.as_dict(), "commands": plan.commands(), "command": plan.command()})
    return 0


def cmd_pull(args) -> int:
    """Collect distinct images from a licensed Hugging Face corpus."""
    log = _log(args.verbose)
    known = {"memelens": corpus_mod.MEMELENS}
    if args.corpus not in known:
        _emit({"error": "unknown corpus", "known": sorted(known)})
        return 2
    corpus = known[args.corpus]
    if args.license and args.license != corpus.license:
        # The manifest stamps the licence, so a wrong one would travel with the data.
        _emit({"error": "licence mismatch", "corpus": corpus.name, "license": corpus.license})
        return 2
    try:
        report = corpus_mod.pull(
            corpus,
            args.out_dir,
            want=args.want,
            max_bytes=args.max_bytes,
            shard_limit=args.shard_limit,
            log=log,
        )
    except RuntimeError as err:
        _emit({"error": str(err)})
        return 2
    result: dict = {"pull": report.as_dict(), "out_dir": args.out_dir}
    if args.s3_bucket:
        result["s3"] = _upload(args, args.out_dir, args.s3_prefix, log)
    _emit(result)
    if report.errors:
        return 1
    return 1 if _upload_failed(result.get("s3")) else 0


def cmd_vacuum(args) -> int:
    store = _store(args)
    before = os.path.getsize(args.db) if os.path.exists(args.db) else 0
    store.vacuum()
    after = os.path.getsize(args.db) if os.path.exists(args.db) else 0
    _emit({"db": args.db, "before_bytes": before, "after_bytes": after})
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ifunny", description="Collect and query an iFunny corpus.")
    parser.add_argument("--db", default=os.environ.get("IFUNNY_DB", DEFAULT_DB), help="SQLite database path")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--verbose", action="store_true", help="progress lines on stderr")
        p.add_argument("--seed", type=int, default=0, help="seed for any random choice, so a run repeats")

    def add_transport(p: argparse.ArgumentParser) -> None:
        p.add_argument("--base", default="https://ifunny.co", help="origin to read")
        p.add_argument(
            "--user-agents",
            default="",
            help="'||'-separated pool; empty keeps one fixed identity (the default)",
        )
        p.add_argument("--rotate-seconds", default="", help="LOW or LOW,HIGH seconds between identity changes")
        p.add_argument(
            "--user-agent",
            default="memeget-ifunny-collector/1.0 (+https://github.com/ayooooo123/Memeget)",
            help="the identity a request carries when no pool is set",
        )
        p.add_argument("--rate", type=float, default=1.0, help="base requests per second")
        p.add_argument("--rate-min", type=float, default=0.0, help="floor for backoff (default: base/16)")
        p.add_argument("--workers", type=int, default=4, help="worker threads for I/O")
        p.add_argument("--timeout", type=float, default=25.0, help="per-request timeout, seconds")
        p.add_argument("--retries", type=int, default=3, help="retries for 429/503")
        p.add_argument("--cache-dir", default=DEFAULT_CACHE)
        p.add_argument("--no-cache", action="store_true")
        p.add_argument("--header", action="append", help="extra header, 'Name: value'")

    def add_routes(p: argparse.ArgumentParser) -> None:
        p.add_argument("--categories", default="", help="comma list; empty means all site categories")
        p.add_argument("--channels", default="", help="comma list; empty means all site channels")
        p.add_argument("--no-categories", action="store_true", help="skip every category route")
        p.add_argument("--no-channels", action="store_true", help="skip every channel route")
        p.add_argument("--tags", default="", help="comma list of /tags/<tag> routes")
        p.add_argument("--users", default="", help="comma list of /user/<nick> routes")
        p.add_argument("--pages", type=int, default=0, help="also read /page1../pageN")
        p.add_argument("--no-top", action="store_true", help="skip the four /top-memes routes")
        p.add_argument("--no-tag-index", action="store_true", help="skip /memepedia")

    p_routes = sub.add_parser("routes", help="show the planned routes")
    add_common(p_routes)
    add_routes(p_routes)
    p_routes.set_defaults(func=cmd_routes)

    p_crawl = sub.add_parser("crawl", help="read public pages into the store")
    add_common(p_crawl)
    add_routes(p_crawl)
    add_transport(p_crawl)
    p_crawl.add_argument("--delay", type=float, default=0.0, help="extra sleep between pages")
    p_crawl.add_argument("--resume", action="store_true", help="skip pages already in the store")
    p_crawl.add_argument("--no-comments", action="store_true",
                         help="skip the automatic comment grab after a clean crawl")
    p_crawl.add_argument("--ignore-robots", action="store_true",
                         help="go past a Disallow rule of the comment host during automatic comment grab")
    p_crawl.add_argument("--comments-limit", type=int, default=0,
                         help="max pending memes to grab comments for after crawl (0 = all)")
    p_crawl.add_argument("--comments-api-base", default=comments_mod.DEFAULT_API_BASE,
                         help="origin for the automatic comment grab")
    p_crawl.set_defaults(func=cmd_crawl)

    p_pages = sub.add_parser("import-pages", help="read saved HTML pages into the store")
    add_common(p_pages)
    p_pages.add_argument("paths", nargs="*")
    p_pages.add_argument("--dir", default="")
    p_pages.add_argument("--label", default="")
    p_pages.set_defaults(func=cmd_import_pages)

    p_import = sub.add_parser("import", help="load an authorized comment export")
    add_common(p_import)
    p_import.add_argument("path")
    p_import.set_defaults(func=cmd_import)

    p_comments = sub.add_parser("comments", help="fetch comments: the app's route (no key) or a Bearer token")
    add_common(p_comments)
    add_transport(p_comments)
    p_comments.add_argument("--ids", default="", help="comma list; empty selects the most-commented memes")
    p_comments.add_argument("--ids-file", default="", help="one id per line; shards a run across processes")
    p_comments.add_argument("--limit", type=int, default=200,
                            help="max memes, or max parent comments with --replies-only (0 = all in replies-only mode)")
    p_comments.add_argument("--skip-done", action="store_true",
                            help="leave out memes that already have comment rows, so a run resumes")
    p_comments.add_argument("--page-size", type=int, default=50, help="10 to 50; 94 was the most one page returned")
    p_comments.add_argument("--pages", type=int, default=1, help="pages per meme, highest smiles first")
    p_comments.add_argument("--no-replies", action="store_true",
                            help="do not fetch reply threads for selected top-level comments")
    p_comments.add_argument("--reply-pages", type=int, default=0,
                            help="max reply pages per thread (0 = all pages)")
    p_comments.add_argument("--replies-only", action="store_true",
                            help="backfill reply threads for stored top-level comments not yet in reply_checks")
    p_comments.add_argument("--source", choices=["app", "token"], default="app",
                            help="app: the Android app's route, no key (its host says Disallow: /); token: Bearer")
    p_comments.add_argument("--top", type=int, default=20, help="keep this many most-smiled comments")
    p_comments.add_argument("--sample", type=int, default=20, help="plus this many random others")
    p_comments.add_argument("--api-token", default="", help="Bearer token for --source token")
    p_comments.add_argument("--api-base", default=comments_mod.DEFAULT_API_BASE)
    p_comments.add_argument("--ignore-robots", action="store_true",
                            help="go past a Disallow rule of the comment host (default: block)")
    p_comments.set_defaults(func=cmd_comments)

    p_search = sub.add_parser("search", help="query the local corpus")
    add_common(p_search)
    p_search.add_argument("query", nargs="?", default="")
    p_search.add_argument("--match-tags", default="", help="required tags, comma list")
    p_search.add_argument("--creator", default="")
    p_search.add_argument("--type", default="")
    p_search.add_argument("--min-smiles", type=int, default=0)
    p_search.add_argument("--min-comments", type=int, default=0)
    p_search.add_argument("--after", type=int, default=0)
    p_search.add_argument("--before", type=int, default=0)
    p_search.add_argument("--featured", action="store_true")
    p_search.add_argument("--limit", type=int, default=50)
    p_search.add_argument("--offset", type=int, default=0)
    p_search.set_defaults(func=cmd_search)

    p_tag = sub.add_parser("tag", help="tag vocabulary")
    add_common(p_tag)
    p_tag.add_argument("--limit", type=int, default=100)
    p_tag.add_argument("--min-memes", type=int, default=2)
    p_tag.add_argument("--index", action="store_true", help="read /memepedia's tag list instead of collected memes")
    p_tag.set_defaults(func=cmd_tag)

    p_creator = sub.add_parser("creator", help="one poster's slice")
    add_common(p_creator)
    p_creator.add_argument("nick")
    p_creator.add_argument("--limit", type=int, default=100)
    p_creator.set_defaults(func=cmd_creator)

    p_similar = sub.add_parser("similar", help="same media, tags, creator")
    add_common(p_similar)
    p_similar.add_argument("meme_id")
    p_similar.add_argument("--limit", type=int, default=25)
    p_similar.set_defaults(func=cmd_similar)

    p_for = sub.add_parser("comments-for", help="stored comments and reactions")
    add_common(p_for)
    p_for.add_argument("meme_id")
    p_for.set_defaults(func=cmd_comments_for)

    p_overview = sub.add_parser("overview", help="store summary")
    add_common(p_overview)
    p_overview.set_defaults(func=cmd_overview)

    p_export = sub.add_parser("export", help="write JSONL, Parquet, splits")
    add_common(p_export)
    p_export.add_argument(
        "--format", choices=["jsonl", "parquet", "splits", "recall", "vocabulary", "all"], default="all"
    )
    p_export.add_argument("--per-creator", type=int, default=0, help="cap memes per poster (0 = no cap)")
    p_export.add_argument("--per-tag", type=int, default=0, help="cap memes per tag (0 = no cap)")
    p_export.add_argument("--kind", choices=["memes", "comments", "tagging", "comment-checks"], default="memes")
    p_export.add_argument("--since", type=int, default=0)
    p_export.add_argument("--out-dir", default=os.path.expanduser("~/projects/ifunny-corpus/export"))
    p_export.add_argument("--s3-bucket", default="")
    p_export.add_argument("--s3-prefix", default="ifunny")
    p_export.add_argument("--s3-dry-run", action="store_true")
    p_export.add_argument("--s3-parallel", action="store_true", help="upload with the thread pool")
    p_export.add_argument("--profile", default="", help="AWS profile for the upload")
    p_export.add_argument("--region", default="", help="AWS region for the upload")

    p_export.set_defaults(func=cmd_export)

    p_media = sub.add_parser("media", help="download images/videos")
    add_common(p_media)
    add_transport(p_media)
    p_media.add_argument("--out-dir", default=os.path.expanduser("~/projects/ifunny-corpus/media"))
    p_media.add_argument("--limit", type=int, default=500)
    p_media.add_argument("--types", default="picture,gif")
    p_media.add_argument("--max-bytes", type=int, default=2_000_000_000)
    p_media.set_defaults(func=cmd_media)

    p_s3 = sub.add_parser("s3-plan", help="object keys and bytes for a copy")
    add_common(p_s3)
    p_s3.add_argument("--files", required=True, help="comma list of local files")
    p_s3.add_argument("--bucket", required=True)
    p_s3.add_argument("--prefix", default="ifunny")
    p_s3.set_defaults(func=cmd_s3_plan)

    p_pull = sub.add_parser("pull", help="collect images from a licensed HF corpus")
    add_common(p_pull)
    p_pull.add_argument("--corpus", default="memelens", help="known corpus name")
    p_pull.add_argument("--license", default="", help="assert the licence you expect; empty skips the check")
    p_pull.add_argument("--want", type=int, default=50_000, help="distinct images to collect")
    p_pull.add_argument("--max-bytes", type=int, default=5_000_000_000, help="bytes written to disk")
    p_pull.add_argument("--shard-limit", type=int, default=0, help="stop after N shards (0 = no limit)")
    p_pull.add_argument("--out-dir", default=os.path.expanduser("~/projects/ifunny-corpus/memelens"))
    p_pull.add_argument("--s3-bucket", default="", help="copy the result here after the pull")
    p_pull.add_argument("--s3-prefix", default="memelens")
    p_pull.add_argument("--s3-dry-run", action="store_true")
    p_pull.add_argument("--s3-parallel", action="store_true", help="upload with a bounded boto3 pool")
    p_pull.add_argument("--profile", default="", help="AWS profile for the upload")
    p_pull.add_argument("--region", default="", help="AWS region for the upload")
    p_pull.set_defaults(func=cmd_pull)

    p_vacuum = sub.add_parser("vacuum", help="compact the database")
    add_common(p_vacuum)
    p_vacuum.set_defaults(func=cmd_vacuum)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Unauthorized as err:
        _emit({"error": "unauthorized", "detail": str(err), "hint": "the site refused the identity; the run stopped after one request"})
        return 3
    except RunStopped as err:
        _emit({"error": "stopped", "detail": str(err)})
        return 3
    except TransportError as err:
        _emit({"error": type(err).__name__, "detail": str(err)})
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

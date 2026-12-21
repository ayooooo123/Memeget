# iFunny corpus collector

Developer tooling that turns the public iFunny website into a local, queryable
corpus: memes, their captions and OCR text, their tags, their posters, and — when
an authorized source is available — the comments and the reactions in them.

It is one utility other agents can call. Every command prints one JSON object on
stdout, so an agent never parses a log. Nothing here ships in an app and nothing
runs on a device.

```bash
cd tools/ifunny
python3 -m ifunny import-pages ~/saved/ifunny/*.html   # fill the store
python3 -m ifunny overview
python3 -m ifunny search "crying cat" --min-smiles 100
python3 -m ifunny export --format all --out-dir ~/projects/ifunny-corpus/export
```

The live-fetch route is documented under [Identity](#identity); it needs one
explicit choice from the operator, so it is never the first command.

Standard library only. `pyarrow` is optional and only used for Parquet.

## What the site actually gives an anonymous reader

Measured on 2026-11-22 with one ordinary `GET` and no login. Every public page
server-renders a `window.__INITIAL_STATE__` object. That object, not a private
API, is the source.

| route                        | what the state holds                | paging                         |
|------------------------------|-------------------------------------|--------------------------------|
| `/`, `/memes`, `/gaming`, …  | `feed.items` (8 items)              | none without a cursor          |
| `/pageN`                     | `feed.items` (10 items)             | the number in the path, real   |
| `/tags/<tag>`                | `feed.items` (6 items)              | `?next=` is ignored by the server |
| `/channels/<name>`           | `feed.items` (6–8 items)            | `?next=` is ignored by the server |
| `/top-memes/<day\|week\|…>`  | `feed.items` (33 items)             | none; one ranked page          |
| `/memepedia`                 | `page.tags` (524 tags with counts)  | none                           |
| `/user/<nick>`               | `user.data` + `feed.items`          | `?next=` is ignored by the server |

Two measured facts drive the whole design.

1. **Paging is wide, not deep.** `/page2` through `/pageN` really move, and
   `/page500` is a 404, so the ladder is finite. Every `?next=<cursor>` variant
   (`next`, `after`, `cursor`, `page`) returned the same head items, because the
   server ignores it. So the crawl reads many distinct routes, one page each,
   plus the numeric ladder. No single route is hammered.
2. **Comments are not in the page.** A post whose own counter says 3 comments —
   or 1,329 — renders `comments.items: []`, for a browser user agent and for
   Twitterbot and facebookexternalhit too. `ifunny.co/api/...` answers 404 for
   every comment route. `api.ifunny.mobi` is a different host and does serve
   them, to the app's own client identity; see below.

### Identity

`robots.txt` allows the public browse routes and disallows `/search/`, `/fun/`,
`/account/`, `/app/` and `?filter=`/`?commentId=` URLs. The client reads that file
once and refuses a disallowed path before opening a socket.

The default identity is truthful: `memeget-ifunny-collector/1.0 (+<repo URL>)`.
The site answers **401 to that agent**; measured twice, on the home page and on
`/tags/gaming`. So the site serves pages only to something it reads as a browser.

That leaves two supported ways to fill a store:

**1. Saved pages (the default path).** Fetch the pages in a browser you already
use, or from any source you are entitled to use, and import them:

```bash
python3 -m ifunny import-pages ~/saved/ifunny/*.html --label browsing
```

`import-pages` decides what a page is from its content, not from a filename:
a page with a tag list is a tag index, a page with feed items is a feed.

**2. A live crawl with an explicit browser-class string.** This is impersonation
of a browser by a script, so it is the operator's call, never a default:

```bash
python3 -m ifunny crawl --user-agent 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36' --pages 20
```

Every request in a run carries that same string unless the operator asks for a
pool:

```bash
python3 -m ifunny crawl --user-agents "$UA_A||$UA_B||$UA_C" --rotate-seconds 180,600
```

The pool is empty by default, so rotation never happens unless it is requested.
With a pool, the identity is re-picked at a random moment inside the window. It
is deliberately *not* a reaction to a denial: a `401` or `403` sets a stop flag
and the run ends after that one request — no retry, no second host, no swapping
agent to get past a refusal. A denial is a result, not a bug to work around.
`tests/test_client.py` proves this with a local server that answers 200 only to a
browser-like fingerprint: the default client gets 401, stops, and leaves the store
empty.

### Pace

One token bucket for the whole client, shared by all workers: 1 request per second
by default, with a burst of one. A `429` or `503` halves the rate, honours
`Retry-After`, and each clean answer walks the rate back up. The floor is a
sixteenth of the base rate (`--rate-min` overrides it). Pages are cached with
their `ETag`/`Last-Modified`, so a repeat run turns into `304 Not Modified` with no
body — the cheapest request that still proves nothing changed.

A `404` is not always final on this site: `/girls/page35` answered 404 once and
then 200 with items. The client asks twice more before it raises `NotFound`. In
the full crawl, 169 of 14,985 planned pages still answered 404 three times in a
row.

### Which route to read if tags are the target

Tags are the supervision signal, and they are not spread evenly. Measured on 27
items from three routes:

| route kind                | items | items carrying tags |
|---------------------------|-------|---------------------|
| `/pageN`                  | 10    | 1                   |
| `/` (home feed)           | 10    | 2                   |
| `/gaming` (a category)    | 7     | 7                   |

A category or channel feed tags its items; the generic ladder mostly does not.
So a tagging dataset comes from `--categories`, `--channels` and `--tags`, and
`--pages` is for volume of untagged items, useful for OCR and description work
but near-useless as a tag source.

Cost of a full public sweep, measured by route count: 15 categories + 13 channels
+ 4 top-memes periods + 1 tag index = **33 requests**, and `--pages 50` adds 50.
The 524-tag index answers which tags to crawl next; each tag costs one request.

## Comments and reactions

Comments have three sources: the app's route, a `Bearer` token, and a saved
export. Only the app route needs no key.

```bash
# 1. The app's route. No key and no account: it sends the identity that the
#    Android app ships in its own binary, and a fresh nonce for each run. The
#    default host says `Disallow: /`, so this plain run refuses and reads no page.
python3 -m ifunny comments --limit 200 --pages 3

# 2. The same route with the rule overridden. This is the run that fetches.
python3 -m ifunny comments --ignore-robots --limit 200 --pages 3 --top 20 --sample 20

# 3. A corpus-wide run. `--ids-file` takes one id per line, and `--skip-done`
#    leaves out every meme that already has rows or is settled with none
#    (`comment_checks`), also from an id list, so the same command resumes after
#    an interruption or a stop. Use one process at `--rate 2`: with four
#    processes at `--rate 10`, the host stopped serving comments after 8
#    minutes. `--pages 1` (the default) reads one page of 50, so the 20 sampled
#    comments come from comments 21 to 50.
python3 -m ifunny comments --ignore-robots --skip-done --ids-file todo.txt --rate 2 --pages 1

# 4. A saved export: JSON array, JSON object, or JSONL.
python3 -m ifunny import ~/exports/ifunny-comments.json

# 5. A Bearer token, for an operator who holds one.
IFUNNY_API_TOKEN=… python3 -m ifunny comments --source token
```

Measured on 2026-11-22: `/v4/content/<id>/comments?limit=50&next=<offset>` on
`api.ifunny.mobi` answers 200 with real comments for a post whose counter says
1,329. It returns 10 by default and 50 with `limit`, highest smiles first, and
`data.comments.paging.cursors.next` holds the next offset. The page size cap is
between 50 and 100: `limit=100` returned 94. `--pages 3` and `top 20 --sample 20`
therefore keep the 20 most-smiled comments plus 20 sampled from the next 130.

Three facts come with that host, and the command handles all of them:

- `api.ifunny.mobi/robots.txt` is `User-agent: *` / `Disallow: /`. `comments`
  builds the same `HttpClient` that the rest of the collector uses, with
  `respect_robots=True`, so the client reads that file and raises
  `RobotsDisallowed` for the comment path. The run ends with exit code 1, the
  JSON says `"robots": "blocked"` and a `hint` names `--ignore-robots`, and no
  comment page is read. `--ignore-robots` builds the client with
  `respect_robots=False`; the result then says `"robots": "not read"`, because
  the file is never fetched. The route exists, and the rule is enforced rather
  than described.
- The identity is the app's published credential pair, not a key of ours. Set
  `IFUNNY_APP_CLIENT_ID` and `IFUNNY_APP_CLIENT_SECRET` to replace it.
- The host can stop serving comments for a while: it then answers 200 with an
  empty body. Measured on 2026-11-23: after about 1,700 memes in 8 minutes from
  four processes, every comment request got 200 and no body, also for a meme that
  had returned comments 13 minutes before and also with a fresh nonce. The same
  processes got comments again about 5 minutes later, so a throttle is the likely
  cause; it is not proven. The client raises `EmptyBody`. One empty body blames
  one meme; 5 in a row (`EMPTY_BODIES_BEFORE_STOP`) stop the run, the result
  carries `stopped`, and the exit code is 3. The rows already stored are kept.

- A meme whose fetch ends with no rows is settled, not left in the queue: an
  empty page (200 with no comments) and a 404 after the client's retries are
  recorded in `comment_checks` as `empty` or `missing`. `--skip-done` leaves
  those ids out too, so a resume reaches zero instead of retrying them for
  ever. The error of a missing meme reads `NotFound: 404 …`.

The result counts the run: `memes` selected, `tried`, `failed` (every failed
meme; `errors` lists only the first 20), `comments_fetched` and `comments_new`.
Exit code 0 means no failed meme, 1 some failed memes or a robots refusal, 2 no
usable comment source, and 3 a stop (5 empty bodies in a row, 401 or 403).

`squeeze_comments` accepts the four plausible envelopes (`[…]`, `{data:[…]}`,
`{comments:[…]}`, `{data:{comments:[…]}}`), and the app route also reads
`{data:{comments:{items:[…],paging:{…}}}}`. A body with no known envelope raises
rather than writing zero rows.

Every comment is scored against the **14 reaction intents the phone already
ships** (`SocialReplyIntent`): agree, cope, cringe, W, L, shocked, smug, laughing,
crying, angry, confused, I'm done, hype, sus. The scorer is a small inspectable
lexicon in `reactions.py`. Each hit records the cue that matched, so a label can
be audited without re-running a model. No cue, no label: `labels: []` means "no
reaction found", never "neutral by default".

## Depth: use the page ladder under each route, not `/pageN` at the root

The route count is not the ceiling. Measured on 2026-11-22 with a browser user
agent:

| route                     | depth                          | items per page |
|---------------------------|--------------------------------|----------------|
| `/memes/page1..page999`   | 999 pages, `/page1000` is 404   | about 6        |
| `/<category>/pageN`       | same ladder, for every category | 3 to 9         |
| `/pageN` (origin)         | 404 past `/page100`            | 1 to 10        |
| `/tags/<tag>`             | head page only                 | 5 to 10        |
| `/channels/<name>`        | head page only                 | 5 to 10        |

`/memes` alone returned **1,666 distinct images** from 300 pages, and 98% of
them carried tags. So the honest source is wide *and* deep through the numeric
ladder under each route, and a crawl of every category at depth 999 is a real
corpus, not 537 images.

The full crawl of all 15 categories, page 1 to page 999, read 14,816 pages and
stored 59,603 memes, and 57,484 of them carry at least one tag.

Two measured facts bound it. `?next=<cursor>` does nothing anonymously: a tag
page returns the same ids on every fetch, and `/tags/<tag>/page2` is a 404. And
`feed.total` is a page counter, not an inventory — `/memes` says 153,734,057
while serving nine items.

No comment text is in an anonymous page, `api.ifunny.co` no longer resolves, and
`sitemap.xml.gz` answers 504. The app's API is the only route this collector
found that serves comment text without a key. Each meme keeps `top` (20) of the
most-smiled comments plus `sample` (20) from a repeatable random slice of the
rest.

## A licensed corpus, as a second source

`pull` takes a corpus that publishes its licence, for the cases where the live
site is not wanted:

```bash
python3 -m ifunny pull --corpus memelens --license cc-by-nc-4.0 --want 50000
```

QCRI MemeLens, CC BY-NC 4.0, 46 tasks, 9 languages. Measured: 29 GB across 170
Parquet shards. A pull of 50,000 images took 3.70 GB on disk, about 74 KB each.
Shards are read smallest first, which reaches a modest goal without downloading a
400 MB file for a 30-image task.

Three properties matter for a training set:

- **A row is not an image.** The same picture appears in several tasks. Every
  image is hashed and written once per hash, named by that hash, and a repeat is
  counted, never copied. A 2,445-row shard held 1 duplicate; a small sample of
  three shards held none, so the real rate is shard-dependent and only the hash
  can be trusted.
- **The suffix follows the bytes.** MemeLens keeps PNG, GIF and WebP files
  beside its JPEGs: 3,593 of the 50,000 pulled images are not JPEG. Each file
  gets `.jpg`, `.png`, `.gif` or `.webp` from its own signature, and `.bin` if
  none matches, so a decoder that trusts the suffix reads every file.
- **The run resumes.** `index.json` holds the hashes already collected, so a
  second run skips them and adds only new images. Same command, no duplicates.
- **The licence travels.** `corpus.json` and every manifest line carry the
  licence and `noncommercial: true`. A consumer of the bucket cannot mistake the
  set for one that may be used in a paid product.

Noncommercial is a real limit: CC BY-NC 4.0 permits research and forbids
commercial use. If the fine-tune is meant for the shipped app, the corpus choice
must change, not this flag.

A second limit is narrower and comes from one source inside the corpus. The
`Hateful_en_FHM` config holds Facebook's Hateful Memes images. That agreement
takes effect on first access, limits use to detecting manipulated media, caps
redistribution at 100 images, and in §6 forbids incorporating the set into any
other dataset. MemeLens publishes those files under its own CC BY-NC 4.0 name,
so the umbrella licence does not settle the question. `Corpus.exclude` drops
shard paths before any download, and `corpus.json` records the list, so the run
cannot take those images and a reader can see that it did not.

## What a caller can ask

| command        | question                                                            |
|----------------|---------------------------------------------------------------------|
| `overview`     | what is in the store, with type, creator and comment counts         |
| `search`       | full-text over title, description, caption, OCR and tags, plus filters |
| `tag`          | collected tags by distinct memes; `--index` reads the site's own list |
| `creator`      | one poster's memes with totals                                       |
| `similar`      | same media hash (exact), shared tags (Jaccard), same creator         |
| `comments-for` | stored comments, their cues, and a per-meme reaction distribution    |
| `export`       | JSONL, Parquet, deterministic splits, recall pairs, vocabulary       |
| `media`        | download the pixels, off unless asked                                |
| `s3-plan`      | object keys, byte total and one exact `aws s3 cp` per file           |
| `pull`         | images from a licensed corpus, hashed, deduped, resumable             |

Filters on `search`: required tags (all of them), creator, media type, minimum
smiles, minimum comments, created before/after, featured only, limit, offset. A
result set always reports `total`, so "no match" is never confused with "no data".

## The dataset shapes

`export --format all` writes:

- `memes.jsonl` — one record per meme, with `split` and `text_reactions`.
- `memes.parquet` — the same, columnar with zstd, for a training job.
- `splits/{train,validation,test}.jsonl` — a hash of the media hash decides the
  split (the meme id when a meme has no media). A rebuild never moves a meme,
  and all posts of one picture land in one split, so no media file is in train
  and also in an evaluation split.
- `recall-pairs.jsonl` — one row per query style per meme: `title`, `ocr`, and
  `blind` (the poster's own `description`, or the caption when there is one).
  A pair whose query would repeat its own target is dropped, so the model never
  learns to copy its input. Measured: `ocr` equals `title` on every live item,
  and `captionText` was empty on all 27 sampled items, so `title` and
  `blind` carry the set.
- `vocabulary.json` — the collected tags in the app's label-prompt shape, so a
  zero-shot label set can grow from data. No images, so it is redistributable.

`--per-creator N` and `--per-tag N` cap how much one prolific poster or one
viral format may contribute. Media dedupe is on by default: iFunny's CDN path
carries a content hash, so two posts of the same picture collapse to the
higher-smile one.

## Media

`media` downloads the file behind each of the highest-smile memes into one
folder, names it by the CDN hash, and writes `manifest.jsonl` next to the files.
Each manifest row carries the meme's `split`, from the same rule as `export`.

```bash
python3 -m ifunny media --types picture,text_pic,meme --limit 42000 --workers 12 --rate 14
python3 -m ifunny media --types poster --limit 11799 --workers 12 --rate 14
```

- `gif` and `text_gif` items are MP4 files on this site: all 959 such rows in
  the full crawl point at an `.mp4`. For a still-image set, use `picture`,
  `text_pic` and `meme`, plus `poster`.
- `poster` is the largest still of a video, `thumb.xl`. It is at most 640 px
  wide, and a smaller video gives a smaller still. Before it downloads, `media`
  fills a missing `poster` from the pages in the HTTP cache, with no request.
- The workers take the rows highest smiles first, so a byte ceiling or a CDN
  stop keeps the best files.
- Reposts carry one CDN hash, so several rows can point at one file. The first
  row in a run gets the file, and the report counts the other rows as `shared`.
- The download compares the bytes that it wrote with `Content-Length`. Python's
  `read(n)` returns an empty chunk when the server closes early, so without the
  check a cut-off file would pass for a whole one, and every later run would
  skip it.
- CDN requests wait for the same token bucket as page requests. A `401`, `403`
  or `429` from the CDN stops the run with `stopped_reason: "cdn blocked"`.

## Storage and cost

SQLite by default at `~/projects/ifunny-corpus/ifunny.sqlite3`, in WAL mode with
an FTS5 index. Idempotent on the meme id, so re-crawls update counts and add tags
without duplicating rows. The index is written by one statement per meme, and a
database written by an older release is repaired when it opens: the missing
source column is added, the search index is rebuilt from `memes` in one
transaction, and the old rows stay findable. Measured: 100,000 rows migrate in
0.55 s, a second open costs 0.001 s. A `sightings` table keeps one row per
(meme, source, time) so popularity over time is recoverable.

The upload runs one `aws s3 cp` per planned file, naming both the local path and
its key. It is deliberately not a recursive copy of the directory: a directory
holding one export and one private file would ship the private one, because a
recursive copy takes every sibling whether the plan listed it or not.
`export --s3-bucket … --s3-dry-run` prints the exact commands first, with object
keys, total bytes, and total gigabytes. A text-only export of a million memes is
a few hundred megabytes of JSONL and far less as Parquet, so the storage bill is
small; images and video are the part that costs, which is why `media` is off by
default, counts bytes per chunk against one shared ceiling, and never leaves a
partial file behind.

`--s3-parallel` sends the same plan through a bounded boto3 thread pool
instead, with `--profile` and `--region`. Measured: about 42 objects per second
for 50,003 objects. Each object gets the Content-Type of its file suffix, from a
fixed table, so a README is served as Markdown and a manifest as JSON lines.
Either way, a failed upload makes the command exit nonzero.
The pool refreshes short-lived credentials 5 minutes before they expire, and 2
minutes at the latest, not at botocore's 15 and 10: with a login that had 10.9
minutes left, the defaults made every request ask for new keys.

## Fast without being rude

- One connection per worker, kept alive; a broken connection is dropped and not
  reused.
- The page scan is linear in the page size and allocates one string per page.
- Concurrent workers (`--workers`) fetch pages and media, and one writer stores
  the pages. Every request still waits for the shared bucket. Measured: 246
  pages per minute with workers, against 58 with one.
- `crawl --resume` skips the pages that the store already holds, so a stopped
  crawl continues where it ended.
- Conditional requests make a re-crawl of unchanged pages nearly free.
- A single bad row is counted and skipped; it never ends a crawl.

## Tests

```bash
cd tools/ifunny
python3 -m unittest discover -s tests -p 'test_*.py'
```

232 tests. The client, corpus and media tests talk to a local server, so the
suite runs offline. The corpus tests build their own Parquet shard. The
page fixtures are four real pages with the poster renamed and personal fields
removed.

The suite covers: the state scanner (nested braces, escapes, `JSON.parse` form,
malformed input), record mapping and tag hygiene, merge semantics, the store and
its search, the reaction lexicon, the comment envelopes and the import paths, the
app route with its paging cursor and its empty page, the robots gate with and
without the override, the resume and shard selection of a comment run, its stop
on a run of empty bodies and its count of every failure, the
export shapes and split stability, dataset dedupe/caps, media ceiling
enforcement, the repair of an older database, the one-statement index write, an
S3 upload that copies only the files the plan lists, corpus pull with hash
naming, file suffixes that follow the image format, dedupe, resume and licence
stamping, the parallel crawl and its resume, the 404
retry, the video still, one writer per media file, the short-body check, the CDN
stop, the smile order under a byte ceiling, the upload's exit code, content types
and credential refresh windows, and the CLI end to end, including the denial
contract.

## Layout

| file            | role                                                        |
|-----------------|-------------------------------------------------------------|
| `state.py`      | read `__INITIAL_STATE__`; accessors for each block          |
| `client.py`     | polite HTTP: robots, pacing, retries, cache, stop-on-denial |
| `records.py`    | one feed item → `ifunny.meme/1`; tag hygiene; merges         |
| `store.py`      | SQLite schema, writes, reads, FTS                            |
| `crawl.py`      | route plan and the crawl loop                                |
| `search.py`     | the query surface other agents call                          |
| `reactions.py`  | the 14 reaction labels and their cues                        |
| `comments.py`   | app, token and saved-export comments; selection and scoring  |
| `export.py`     | JSONL, Parquet, splits, S3 plan                              |
| `dataset.py`    | dedupe, diversity caps, recall pairs, vocabulary             |
| `media.py`      | image and still download: byte ceiling, one writer per file, length check |
| `corpus.py`     | pull a licensed Hugging Face image corpus, hashed and deduped |
| `cli.py`        | the command line, one JSON object per call                   |

## Known limits

- Comment text is on a host whose robots.txt says `Disallow: /`, and the website
  itself gives no comment text to any agent. `comments` builds its client with
  `respect_robots=True`, so the run refuses with exit code 1 and
  `"robots": "blocked"` unless `--ignore-robots` is given; that override never
  fetches robots.txt, so the result says `"robots": "not read"`. A run against a
  host whose robots.txt allows the path says `"robots": "allowed"`.
- `--source app` and `--source token` differ only in the header they send, not in
  the host they reach. `--api-base` changes the host.
- The app route sends the Android app's published client identity. That pair is
  read from the public `ifunny` npm package (2.5.10) and is not a user account.
- Tag and channel feeds return a fixed head page for an anonymous reader, so
  breadth comes from route count, not from deep paging on one route.
- A meme's `risk` field is copied verbatim and not interpreted.
- `media` fetches from `img.getfn.io` directly; that host serves public images and
  has no robots file worth obeying for a public object.

# WorldBench v1

Private, anti-leakage world-knowledge evaluation harness for MemeGet Atlas v2. The harness
and synthetic unit tests live in this repo. Private evaluation items, raw images, labels and
split keys stay outside the repository (recommended under a private workspace, e.g.
`$HOME/projects/documents/.../worldbench/`) and are never uploaded.

## Frozen design

- 600 items: 300 known world-knowledge items and 300 open-set unknown items.
- Disjoint `dev` and `test` halves: 150 known + 150 unknown per half.
- Known category minimums per half: TV characters 30, film characters 18,
  actors/personalities 24, shows/films/franchises 18, video games 18, tech founders/CEOs 18,
  politics/public figures 15, meme formats/templates 9.
- 50-item actor-vs-character slice (25 dev / 25 test). Wrong-kind answers count as errors.
- Labels and image SHA-256 values are frozen before any candidate run; `rules.v1.json` is
  fixed before candidate runs.
- Freeze fails closed on count/category/slice errors, image/source/entity split overlap,
  missing work/license/annotation fields, a failed leak report, or a malformed rules file.

## Files

- `common.py` - schema constants, name normalization, Wilson intervals, bootstrap helpers.
- `freeze.py` - manifest validator and public-safe freeze receipt writer.
- `leak_gate.py` - fail-closed leakage gate (exact SHA, 64-bit perceptual hash hamming <= 8,
  embedding cosine >= 0.90, gold entity text in training tags/comments, source id collisions;
  optional catalog prototype source checks).
- `index_corpus.py` - builds exact-SHA and perceptual-hash indexes from a training manifest.
- `score.py` - metrics, dev-only `cov@p90` threshold calibration, shuffled-label control,
  paired bootstrap comparisons.
- `baseline.py` - stock MobileCLIP-S2 + `open_vocab_concepts.bin` ranking baseline.
- `rules.v1.json` - pre-registered primary metrics, thresholds, seed, bootstrap count.

## Manifest item shape

```json
{
  "id": "wb1-dev-k0001",
  "split": "dev",
  "known": true,
  "category": "tv_character",
  "actor_vs_character": false,
  "image": "images/dev/wb1-dev-k0001.jpg",
  "image_sha256": "<64 hex>",
  "source": {"url": "...", "site": "en.wikipedia.org", "title": "...", "license": "..."},
  "annotation": {"labeler": "wikidata_wikimedia_metadata_v1", "review": "metadata_rule_crosscheck_v1", "consensus": true},
  "gold": {
    "entity_id": "Q...",
    "entity_name": "...",
    "aliases": ["..."],
    "kind": "character",
    "work": {"id": "Q...", "name": "...", "aliases": ["..."]},
    "realms": ["television", "comedy"],
    "wrong_kind_alt": "Actor Name"
  }
}
```

Unknown items use `"known": false`, `"category": "unknown"`, `"gold": null`.

## Metrics and gates

- **Entity Top-1 / Top-5** over 300 known items (normalized alias match).
- **Franchise/Show Top-1** over known items with a gold work; items without a work are
  excluded from the denominator and the count is reported.
- **Realm Recall@5** over known items with at least two gold realms.
- **cov@p90**: calibrate a confidence threshold `tau` on dev known items only at
  precision >= 0.90; report the exact operating point; apply `tau` unchanged to test. Report
  test coverage, test precision and test unknown false-accept rate (with Wilson CI).
- **Actor-vs-character slice**: Top-1 and wrong-kind rate.
- **Controls**: stock-vs-stock A/A must tie exactly; shuffled-label control (seed 0) must
  fail entity Top-1; candidate-minus-stock paired bootstrap uses 2,000 resamples and seed 0;
  the no-loss rule is CI lower bound >= -0.01 on every primary metric.
- **Leak gate**: all checks must pass before freezing; the report holds counts, thresholds
  and failures only.

## Private run protocol

```bash
# 1. Build private manifest + images outside the repo.
# 2. Build training corpus SHA/pHash indexes on the corpus host.
python3 tools/worldbench/index_corpus.py \
  --train-manifest "$TRAIN_MANIFEST" \
  --out-sha "$PRIVATE/train-shas.tsv" \
  --out-phash "$PRIVATE/train-phash.tsv"

# 3. Stock baseline image vectors + open-vocab predictions (MobileCLIP-S2 host).
python3 tools/worldbench/baseline.py \
  --manifest "$PRIVATE/manifest.jsonl" --images-root "$PRIVATE" \
  --open-vocab native/app/src/main/assets/knowledge/open_vocab_concepts.bin \
  --cards native/app/src/main/assets/knowledge/meme_atlas_cards.json \
  --out-predictions "$PRIVATE/predictions.jsonl" \
  --out-embeddings "$PRIVATE/embeddings.npz" \
  --out-meta "$PRIVATE/run_meta.json"

# 4. Fail-closed leakage gate.
python3 tools/worldbench/leak_gate.py \
  --manifest "$PRIVATE/manifest.jsonl" --images-root "$PRIVATE" \
  --train-manifest "$TRAIN_MANIFEST" --train-shas "$PRIVATE/train-shas.tsv" \
  --train-phash "$PRIVATE/train-phash.tsv" \
  --train-embeddings "$TRAIN_EMBEDDINGS" --bench-embeddings "$PRIVATE/embeddings.npz" \
  --out "$PRIVATE/leak_report.json"

# 5. Freeze (fails unless leakage passed).
python3 tools/worldbench/freeze.py \
  --manifest "$PRIVATE/manifest.jsonl" --images-root "$PRIVATE" \
  --leak-report "$PRIVATE/leak_report.json" \
  --rules tools/worldbench/rules.v1.json --out "$PRIVATE/freeze_summary.json"

# 6. Dev-only iteration: calibrate tau on dev without reading test metrics.
python3 tools/worldbench/score.py \
  --manifest "$PRIVATE/manifest.jsonl" --predictions "$PRIVATE/predictions.jsonl" --split dev

# 7. Final frozen score once per round (test scored once with dev tau).
python3 tools/worldbench/score.py \
  --manifest "$PRIVATE/manifest.jsonl" --predictions "$PRIVATE/predictions.jsonl" --split all
```

## v1 limitations

- WorldBench v1 known items use public Wikipedia/Wikimedia metadata and images; it is a
  private open-world image benchmark, not a social-post screenshot collection.
- Labels are derived programmatically from public metadata and checked by two deterministic
  rule passes. Human two-annotator consensus was not run for v1 and is recorded honestly in
  the freeze receipt.
- Raw images, full labels, test keys and source URLs are never committed or uploaded.

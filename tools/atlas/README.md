# Meme Atlas tooling

Offline tools that measure meme identification and build the world meme knowledge cards the app ships.

## Design

1. **Name by example, not only by prompt.** Score each label as a blend of kNN over example images (best 3 cosines)
   and the zero-shot prompt cosine. Use the top-1 minus top-2 margin as the confidence for "known vs unknown".
2. **Knowledge cards.** Wikidata (CC0) entries for meme formats, people, characters, works and brands become
   `native/app/src/main/assets/knowledge/meme_atlas_cards.json`. The app attaches cards for trusted identity tags
   to the describer prompt as reference facts the model may ignore, and adds card names, aliases and year to search text.
3. **Galleries ship as teaching packs** (`pack.py exemplars`), the format `EntityRetrieve` already reads.
4. **Freshness** comes from data-only updates: refetch Wikidata, rebuild cards and packs; no model change.

## Usage

```sh
python3 tools/atlas/wikidata.py --cache ~/.cache/memeget-atlas/wikidata.json --out ~/.cache/memeget-atlas/entries.jsonl
# Reads the local exclusion list ~/.config/memeget-atlas/card-exclude.txt (outside the repo) and stops if it is missing.
python3 tools/atlas/pack.py cards --entries ~/.cache/memeget-atlas/entries.jsonl \
  --out native/app/src/main/assets/knowledge/meme_atlas_cards.json
python -m pytest -q tools/atlas
```

Run the bench on a build server, not on a laptop. It embeds tens of thousands of images. Copy the corpora there,
point the `ATLAS_*` variables at them, and run on CPU:

```sh
export ATLAS_THREADS=4 ATLAS_BASEDMEMES=/data/basedmemes_archive/www.basedmemes.lol \
  ATLAS_KYM=/data/basedmemes_archive/kym_bundle ATLAS_MEMEDEPOT=/data/basedmemes_archive/memedepot \
  ATLAS_IFUNNY=/data/ifunny-corpus
python tools/atlas/bench.py --vocab entries.jsonl --kinds format,character,person,work,brand \
  --sources basedmemes,kym,memedepot,ifunny --encoders mobileclip_s2,siglip2_b16_256 \
  --dedupe-cos 0.95 --cross-source --dump-sample 200 --cache /data/atlas-emb --out atlas-bench.json
```

The bench needs torch, open_clip, transformers, timm, numpy and pillow. Without the `ATLAS_*` variables the corpora
are looked up under `~/projects` (see `corpus.default_roots()`).

## Historical results (2026-12-18, laptop MPS run, before near-duplicate grouping)

These numbers come from exact-hash splits without near-duplicate grouping or a cross-source check, so treat them
as an upper bound. A new run with those controls replaces them.

118 identity labels (Wikidata names and aliases plus the app's prompt labels), 7,544 gallery images,
494 known and 51 unknown queries, sources basedmemes, KYM and memedepot. `auroc_m` and `cov@p90_m` use margin confidence.

| method | top1 | top5 | mrr | auroc_m | cov@p90_m |
|---|---|---|---|---|---|
| mobileclip_s2 zero-shot (today) | 0.524 | 0.690 | 0.609 | 0.738 | 0.259 |
| mobileclip_s2 kNN-3 | 0.575 | 0.745 | 0.655 | 0.591 | 0.164 |
| **mobileclip_s2 hybrid α=0.25** | **0.630** | **0.802** | **0.713** | **0.753** | **0.441** |
| siglip2_b16_256 hybrid α=0.5 | 0.613 | 0.798 | 0.705 | 0.723 | 0.472 |
| mobileclip2_s2 hybrid α=0.5 | 0.583 | 0.759 | 0.669 | 0.633 | 0.253 |
| dinov2_s kNN-3 | 0.484 | 0.660 | 0.576 | 0.560 | 0.014 |
| sscd kNN-3 | 0.462 | 0.607 | 0.542 | 0.585 | 0.255 |
| mobileclip_s2+siglip2 kNN-3 (raw mean) | 0.593 | 0.747 | 0.672 | 0.565 | 0.178 |

Findings: the hybrid on the shipping encoder gains 10.6 points top-1 over zero-shot, and coverage at 90 % precision
rises from 26 % to 44 %. No encoder swap or cross-encoder fusion beats it. The knn1 shuffled-label control is in the
JSON output (`shuffled_top1`).

## Licenses

| source | tier | use |
|---|---|---|
| Wikidata | CC0 | ships (cards) |
| Wikipedia / Commons | CC BY-SA / per file | ships with attribution |
| Know Your Meme, iFunny, basedmemes, memedepot | research_local | eval and personal packs only; `pack.assert_shippable` blocks them |

## Not checked

- Full-scale run (iFunny 50k, all sources) with near-duplicate grouping and the cross-source matrix: not run yet.
- The hybrid scorer is not ported to the app. The app merges candidate scores by maximum; port it only after an
  on-device A/B on the golden search set, because app galleries are the user's own labels, not 7.5k exemplars.
- Near-duplicate leakage: splits are exact-hash only, so reposts and re-encodes of one image can sit in both the
  gallery and the queries and favour kNN. Next run: group near-duplicates (cosine ≥ 0.95) before splitting and
  report a slice of queries with no gallery match ≥ 0.95.
- Tagger habits: gallery and queries come from the same taggers, and labels are incomplete. Next run: a cross-source
  matrix (gallery from one source, queries from another) and a hand-checked sample before quoting coverage figures.
- Pack vectors come from open_clip MobileCLIP-S2, not from the app's released encoder files; their match is not measured.
- `feature/local-popculture-id` holds earlier corpus and pack tooling (`tools/corpus/`); the two are not reconciled.
- 51 unknown queries is a small open-set sample; the AUROC figures are noisy.
- Wikidata class-to-kind mapping covers the most frequent classes; 1,778 entries remain kind `other`.

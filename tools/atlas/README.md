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
# v2 graph cards: typed relations, realms with parents/terms, provenance, fail-closed license gate.
python3 tools/atlas/atlas_v2.py cards --entries ~/.cache/memeget-atlas/entries.jsonl \
  --out native/app/src/main/assets/knowledge/meme_atlas_cards.json
python3 tools/atlas/atlas_v2.py upgrade-v1 --cards-v1 <v1-asset.json> \
  --out native/app/src/main/assets/knowledge/meme_atlas_cards.json
python3 tools/atlas/atlas_v2.py validate --cards native/app/src/main/assets/knowledge/meme_atlas_cards.json
python -m pytest -q tools/atlas
# v2 keeps v1 cards() unchanged; the app reader accepts both v1 `cards` and v2 `entities`.

# Scaled downloadable pack (50k-100k clean Wikidata CC0 entities, <=35 MB zip):
python3 tools/atlas/scale_wikidata.py --cache-dir ~/.cache/memeget-atlas/scale-cache \
  --out ~/.cache/memeget-atlas/scale-entries.jsonl
python3 tools/atlas/scale_prototypes.py --entries ~/.cache/memeget-atlas/scale-entries.jsonl \
  --prompt-style desc --out ~/.cache/memeget-atlas/scale-prototypes.npz
python3 tools/atlas/atlas_pack_v2.py --entries ~/.cache/memeget-atlas/scale-entries.jsonl \
  --vectors ~/.cache/memeget-atlas/scale-prototypes.npz --out ~/.cache/memeget-atlas/atlas-v2-pack.zip
# Open-set identity gate: calibrate score+margin thresholds on dev only; fail closed if no
# region reaches 0.90 known precision with <=0.10 unknown false accepts.
python3 tools/atlas/identity_gate.py --scores ~/.cache/memeget-atlas/dev-scores.npz \
  --manifest ~/.cache/memeget-atlas/worldbench-manifest.jsonl \
  --names ~/.cache/memeget-atlas/pack-names.json --out ~/.cache/memeget-atlas/identity-gate.json
```
The scaled pack is one deterministic zip: canonical `manifest.json`, gzip-9 v2 cards, 64-byte
binary signatures for every entity, int8 prototypes for the head 20k, 4-bit prototypes for the
next 30k and attribution. The builder fails closed if the pack exceeds 35,000,000 bytes or the
card text exceeds 8,000,000 bytes gzip. Prototype vectors are MobileCLIP-S2 text-space prompts
built only from Wikidata CC0 metadata; no raw images, TMDB metadata or research corpora are read.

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
| mobileclip_s2 zero-shot (prompt-only) | 0.524 | 0.690 | 0.609 | 0.738 | 0.259 |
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

## Results (2026-12-19, build server, CPU, all four sources)

332 identity labels, 20,074 gallery images, 1,864 known and 194 unknown queries. Near-duplicates (cosine ≥ 0.95)
are grouped before the split, so no group is in both gallery and queries.

| method | top1 | top5 | mrr | auroc_m | cov@p90_m |
|---|---|---|---|---|---|
| mobileclip_s2 zero-shot (prompt-only) | 0.326 | 0.501 | 0.412 | 0.623 | 0.067 |
| mobileclip_s2 kNN-3 | 0.515 | 0.698 | 0.603 | 0.588 | 0.076 |
| mobileclip_s2 hybrid α=0.5 | 0.525 | 0.741 | 0.624 | 0.627 | 0.218 |
| siglip2_b16_256 hybrid α=0.5 | 0.597 | 0.773 | 0.680 | 0.704 | 0.367 |

Near-duplicate grouping moved top-1 by about one point or less against exact-hash splits, so leakage was small. The
cross-source matrix (gallery from one source, queries from another) keeps the hybrid ahead of zero-shot on 10 of 12
source pairs for mobileclip_s2, but the best α there is 0.25, not 0.5: α is not stable across sources. With more
labels and iFunny queries, absolute scores are lower than in the laptop run.

Zero-shot here is an offline prompt-only baseline. The app's recognition also uses OCR, open-vocabulary candidates
and a pairwise verifier, which this bench does not run, so these numbers do not measure a gain over the app.

## Licenses

| source | tier | use |
|---|---|---|
| Wikidata | CC0 | ships (cards) |
| Wikipedia / Commons | CC BY-SA / per file | ships with attribution |
| Know Your Meme, iFunny, basedmemes, memedepot | research_local | eval and personal packs only; `pack.assert_shippable` blocks them |

## Not checked

- The hybrid scorer is not ported to the app. The app merges candidate scores by maximum; port it only after an
  on-device A/B on the golden search set, because app galleries are the user's own labels, not 7.5k exemplars.
- The 200 dumped sample predictions are not hand-checked yet.
- Labels are incomplete scraped tags; quote coverage figures only after the sample is hand-checked.
- Pack vectors come from open_clip MobileCLIP-S2, not from the app's released encoder files; their match is not measured.
- `feature/local-popculture-id` holds earlier corpus and pack tooling (`tools/corpus/`); the two are not reconciled.
- 51 unknown queries is a small open-set sample; the AUROC figures are noisy.
- Wikidata class-to-kind mapping covers the most frequent classes; 1,778 entries remain kind `other`.

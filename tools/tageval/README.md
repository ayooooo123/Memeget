# Tag eval

Question: **given one meme image, which tags does a tagger add, and how many are correct?**

The labels are silver: poster hashtags (iFunny) and scraped tags (basedmemes, KYM, memedepot), mapped to one
vocabulary. Silver labels are partial. A predicted tag that is missing from silver is "unverified", not wrong, so
the scorer leads with recall and ranking metrics. Precision against silver is agreement with source tags, not a
bound on true precision: source tags can be wrong as well as missing. True precision needs a `--gold` file whose
rows a person judged for every predicted tag.

## Pipeline

| step | script | output |
|---|---|---|
| dataset | `build.py` | `vocab.json`, `manifest.jsonl` (train/val/test, near-duplicate groups kept in one split) |
| comments | `comments.py` | `comment_intel.jsonl` (evidence-linked comment tag candidates and flags, per manifest image or per iFunny post via `--comments-export`) |
| features | `export_features.py` | `features.npz` (ids, L2-normalized fp16 vectors, split), `tags.json` (no paths) |
| baselines | `taggers.py {zeroshot,knn,hybrid,head}` | predictions JSONL |
| head | `train_head.py` (CPU) or `colab_train_head.py` (GPU) | `head.pt`, `head.json`, predictions |
| score | `score.py PRED` and `score.py compare A B` | recall@k, precision@k, mAP, per-category and per-source slices, bootstrap CI, label-shuffle control |

Each iFunny row carries `comments`: the post comments from `export/comments.jsonl`, joined over every post of the
same image, most-smiled first, at most 40, as `{text, smiles, reply}` without author names. Comments explain what
a meme means, so they are context for text-aware taggers and training. A tagger that reads them is not an
image-only tagger; report it separately. Comments are raw user text and can name people (some hold @handles), so
`tags.json` leaves them out; `export_features.py --comments-out` writes them to a separate local file.
`comments.py` sanitizes comments (strips URLs, emails, `@handles`, phones, repeated boilerplate, short reactions),
fits prose frequencies, train-observed source aliases, and within-meme burstiness on `train` rows only, and writes
evidence-linked candidates to a separate `comment_intel.jsonl` without mutating poster tags or emitting raw text unless
`--include-context` is passed. For direct per-post synthesis from a collector export (including replies), pass
`--comments-export export/comments.jsonl --vocab vocab.json --out post_intel.jsonl`.

Tag filters live in `tag_filters.json`: `meta` (feature-bait and site words) are removed from the label space;
`nsfw` tags stay but flag the row; `drop` removes junk.

## Run

Run on a build server, not a laptop: the feature step embeds every image. Point the `ATLAS_*` variables at the
corpora (see `tools/atlas/README.md`), then:

```sh
python tools/tageval/build.py --out data0 --entries entries.jsonl
python tools/tageval/export_features.py --manifest data0/manifest.jsonl --encoder mobileclip_s2 --cache emb --out data0/features.npz
python tools/tageval/build.py --out data --entries entries.jsonl --emb-cache emb --emb-encoder mobileclip_s2 --dedupe-cos 0.95
python tools/tageval/export_features.py --manifest data/manifest.jsonl --encoder mobileclip_s2 --cache emb \
  --out data/features.npz --tags-out data/tags.json
python tools/tageval/train_head.py --features data/features.npz --tags data/tags.json --vocab data/vocab.json \
  --out head-mlp --arch mlp --predict-split test --pred-out pred-head-mlp.jsonl
python tools/tageval/taggers.py hybrid --data data --encoder mobileclip_s2 --cache emb --split test --alpha 0.5 --out pred-hybrid.jsonl
python tools/tageval/score.py pred-head-mlp.jsonl --data data --split test
python tools/tageval/score.py compare pred-hybrid.jsonl pred-head-mlp.jsonl --data data --split test
```

The first pass embeds every image once; the second build reuses the cache to group near-duplicates.

## GPU training

`colab_train_head.py` holds the training code and imports nothing from the repo. Upload it with `features.npz`,
`tags.json` and `vocab.json` (vectors and tag lists only, no images or paths), then
`colab_train_head.py --dir D`. The features and tags derive from research-only corpora; get the data owner's
approval before any upload.

## Results (2026-12-20, build server, CPU, MobileCLIP-S2 features)

68,407 images (iFunny 48,277, basedmemes 11,264, KYM 6,464, memedepot 2,402), 7,237 tags, 59,836 near-duplicate
groups. Test split: 2,954 images, of which 2,868 have reference tags; recall and any-hit use those 2,868. mAP is
per tag: for each of the 418 tags with at least 5 test positives, how well the tagger ranks the images that carry
it. Silver labels only, so `prec@1` is agreement with source tags. 95% intervals resample near-duplicate groups.

| tagger | recall@1 | recall@5 (95% CI) | any tag right in top 5 | prec@1 (silver) | mAP (95% CI) |
|---|---|---|---|---|---|
| zero-shot, prompt only | 0.067 | 0.152 (0.141–0.162) | 0.349 | 0.176 | 0.112 (0.106–0.126) |
| kNN-3 | 0.151 | 0.335 (0.321–0.351) | 0.560 | 0.373 | 0.208 (0.197–0.225) |
| hybrid α=0.5 | 0.149 | 0.344 (0.330–0.359) | 0.598 | 0.373 | 0.224 (0.212–0.240) |
| linear head | 0.160 | 0.351 (0.337–0.365) | 0.597 | 0.395 | 0.258 (0.248–0.277) |
| MLP head | 0.160 | 0.346 (0.332–0.360) | 0.596 | 0.400 | 0.262 (0.252–0.281) |

Every tagger scores near 0 on the label-shuffle control. MLP head minus hybrid, paired: recall@5 +0.001
(−0.008 to 0.012), per-tag mAP +0.038 (0.027 to 0.055), so the head retrieves images per tag better. Per meme,
from the same saved predictions (a one-off computation, not yet in `score.py`): AP@5 0.271 → 0.287
(+0.016, 0.007 to 0.026) and nDCG@5 0.340 → 0.353 (+0.012, 0.003 to 0.023). The head orders a meme's tags only
slightly better than the hybrid.
MLP head recall@5 by category: character 0.64, work 0.42, topic 0.34, person 0.20, format 0.17, emotion 0.03.
By source: iFunny 0.37, basedmemes 0.31, memedepot 0.26, KYM 0.16. No tagger here reads the comments.

## Not checked

- Silver tags are noisy. There is no human gold set yet, so true precision is unmeasured.
- Poster usernames that appear as tags are not filtered.
- The head scores frozen MobileCLIP-S2 features. It is not ported to the app, and the app's own tagger is not run here.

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
| features | `export_features.py` | `features.npz` (ids, L2-normalized fp16 vectors, split), `tags.json` (no paths) |
| baselines | `taggers.py {zeroshot,knn,hybrid,head}` | predictions JSONL |
| head | `train_head.py` (CPU) or `colab_train_head.py` (GPU) | `head.pt`, `head.json`, predictions |
| score | `score.py PRED` and `score.py compare A B` | recall@k, precision@k, mAP, per-category and per-source slices, bootstrap CI, label-shuffle control |

Each iFunny row carries `comments`: the post comments from `export/comments.jsonl`, joined over every post of the
same image, most-smiled first, at most 40, as `{text, smiles, reply}` without author names. Comments explain what
a meme means, so they are context for text-aware taggers and training. A tagger that reads them is not an
image-only tagger; report it separately. Comments are raw user text and can name people (some hold @handles), so
`tags.json` leaves them out; `export_features.py --comments-out` writes them to a separate local file.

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

## Not checked

- Silver tags are noisy. There is no human gold set yet, so true precision is unmeasured.
- Poster usernames that appear as tags are not filtered.
- The head scores frozen MobileCLIP-S2 features. It is not ported to the app, and the app's own tagger is not run here.

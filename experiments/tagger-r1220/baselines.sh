#!/usr/bin/env bash
# Stock and non-trained baselines on the data_clean test split (inference only, cached image embeddings).
set -euo pipefail
B="${ATLAS_ROOT:-$HOME/atlas}"
export TMPDIR=$B/tmp HF_HOME=$B/cache/hf TORCH_HOME=$B/cache/torch XDG_CACHE_HOME=$B/cache ATLAS_THREADS=2
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
PY=$B/venv/bin/python
T=$B/repo/tools/tageval
D=$B/tageval/data_clean
O=$B/tageval/r1220
cd $B/repo
for m in zeroshot knn hybrid; do
  echo "== tagger $m ($(date +%H:%M:%S))"
  nice -n 19 $PY $T/taggers.py $m --data $D --encoder mobileclip_s2 --cache $B/cache/emb --split test --alpha 0.5 --k 100 \
    --out $O/pred-$m.jsonl
done
echo BASELINES_DONE

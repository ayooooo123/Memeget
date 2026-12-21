#!/usr/bin/env bash
# Score every prediction file on the held-out test split of data_clean (all labels and the generic subset),
# then paired comparisons against stock zero-shot. Usage: score.sh RUN_DIR SCORE_PY
set -euo pipefail
RUN=$1; SCORE=$2
D=$RUN/score-in; P=$RUN/out; O=$RUN/scores
mkdir -p "$O"
cp "$RUN/in/vocab.json" "$D/vocab.json"
for b in zeroshot knn hybrid; do cp "$D/pred-$b.jsonl" "$P/pred-$b.jsonl"; done
PREDS="zeroshot knn hybrid mlp-poster mlp-shuf mlp-call mlp-chigh linear-poster linear-call"
for p in $PREDS; do
  python3 "$SCORE" "$P/pred-$p.jsonl" --data "$D" --split test --out "$O/score-$p.json" > /dev/null
  python3 "$SCORE" "$P/pred-$p.jsonl" --data "$D" --vocab "$D/vocab-generic.json" --split test --out "$O/score-generic-$p.json" > /dev/null
  echo "scored $p"
done
for p in $PREDS; do
  [ "$p" = zeroshot ] && continue
  python3 "$SCORE" compare "$P/pred-zeroshot.jsonl" "$P/pred-$p.jsonl" --data "$D" --split test --out "$O/cmp-zeroshot-$p.json" > /dev/null
  python3 "$SCORE" compare "$P/pred-zeroshot.jsonl" "$P/pred-$p.jsonl" --data "$D" --vocab "$D/vocab-generic.json" --split test --out "$O/cmp-generic-zeroshot-$p.json" > /dev/null
done
for p in mlp-call mlp-chigh; do
  python3 "$SCORE" compare "$P/pred-mlp-poster.jsonl" "$P/pred-$p.jsonl" --data "$D" --split test --out "$O/cmp-mlp-poster-$p.json" > /dev/null
done
python3 "$SCORE" compare "$P/pred-linear-poster.jsonl" "$P/pred-linear-call.jsonl" --data "$D" --split test --out "$O/cmp-linear-poster-linear-call.json" > /dev/null
python3 "$SCORE" compare "$P/pred-hybrid.jsonl" "$P/pred-mlp-chigh.jsonl" --data "$D" --split test --out "$O/cmp-hybrid-mlp-chigh.json" > /dev/null
python3 "$SCORE" compare "$P/pred-hybrid.jsonl" "$P/pred-mlp-poster.jsonl" --data "$D" --split test --out "$O/cmp-hybrid-mlp-poster.json" > /dev/null
echo SCORES_DONE

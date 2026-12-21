#!/usr/bin/env bash
# Run one Colab job from a staging dir: upload every file named in STAGE/SHA256SUMS, require all of them
# to verify on the runtime, run JOB, download OUT, and always stop the runtime. Usage records go to RESULT.
# Usage: colab_job.sh SESSION GPU STAGE JOB_PY DONE_MARK REMOTE_OUT RESULT_DIR
#   GPU is a colab --gpu value (e.g. T4) or "none".
set -uo pipefail
S=$1; GPU=$2; STAGE=$3; JOB=$4; DONE=$5; OUT=$6; RES=$7
COLAB=~/.local/bin/colab
C() { local t=$1; shift; perl -e 'alarm shift; exec @ARGV' "$t" "$COLAB" "$@" </dev/null; }
mkdir -p "$RES"
C 40 usage > "$RES/usage-before.txt" 2>&1; cat "$RES/usage-before.txt"
if [ "$GPU" = none ]; then C 180 new -s "$S" 2>&1 | tail -n 1; else C 180 new -s "$S" --gpu "$GPU" 2>&1 | tail -n 1; fi
trap 'C 60 stop -s "$S" 2>&1 | tail -n 1; C 40 usage > "$RES/usage-after.txt" 2>&1; cat "$RES/usage-after.txt"' EXIT
for f in SHA256SUMS $(awk '{print $2}' "$STAGE/SHA256SUMS"); do
  ok=0
  for t in 1 2 3; do
    out=$(C 900 upload -s "$S" "$STAGE/$f" "/content/$f" 2>&1)
    if ! grep -q "failed" <<<"$out"; then ok=1; break; fi
    echo "upload $f try $t failed: ${out:0:160}"
  done
  [ $ok = 1 ] || { echo "ABORT: upload $f"; exit 1; }
done
check=$(echo 'import subprocess;r=subprocess.run("cd /content && sha256sum -c SHA256SUMS && (nvidia-smi --query-gpu=name --format=csv,noheader || true)",shell=True,capture_output=True,text=True);print(r.stdout);print("SHA_RC", r.returncode)' | perl -e 'alarm 60; exec @ARGV' "$COLAB" exec -s "$S" 2>&1)
echo "$check"
want=$(( $(wc -l < "$STAGE/SHA256SUMS") ))
[ "$(grep -c ': OK$' <<<"$check")" -eq "$want" ] && grep -q "SHA_RC 0" <<<"$check" || { echo "ABORT: checksum"; exit 1; }
perl -e 'alarm 3300; exec @ARGV' "$COLAB" exec -s "$S" -f "$JOB" --timeout 300 </dev/null > "$RES/job.log" 2>&1
grep -q "$DONE" "$RES/job.log" || { echo "ABORT: job"; tail -n 30 "$RES/job.log"; exit 1; }
LOCAL="$RES/$(basename "$OUT")"
rm -f "$LOCAL"
C 900 download -s "$S" "$OUT" "$LOCAL" 2>&1 | tail -n 1
case "$LOCAL" in
  *.tgz | *.tar.gz) tar -tzf "$LOCAL" > /dev/null || { echo "ABORT: download"; exit 1; } ;;
  *) [ -s "$LOCAL" ] || { echo "ABORT: download"; exit 1; } ;;
esac
ls -la "$LOCAL"

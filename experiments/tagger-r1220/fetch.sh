#!/usr/bin/env bash
# Copy files from a LAN host whose ssh streams break past ~1 MB: split remotely, fetch 900 KiB parts
# with retries, rejoin, and verify SHA-256 against the remote. Usage: fetch.sh HOST DEST REMOTE_FILE...
set -euo pipefail
HOST=$1; DEST=$2; shift 2
mkdir -p "$DEST"
STAGE=$(ssh "$HOST" 'mktemp -d')
trap 'ssh "$HOST" "rm -rf $STAGE"' EXIT
for f in "$@"; do
  b=$(basename "$f")
  ssh "$HOST" "cd $STAGE && split -b 900k -d -a 4 '$f' '$b.part.' && sha256sum '$f' | cut -d' ' -f1 > '$b.sha'"
  rm -f "$DEST/$b"
  for p in $(ssh "$HOST" "cd $STAGE && ls '$b'.part.*"); do
    ok=0
    for t in 1 2 3 4 5 6; do
      ssh "$HOST" "cat $STAGE/$p" > "$DEST/.$p" || true
      [ "$(stat -f %z "$DEST/.$p")" = "$(ssh "$HOST" "stat -c %s $STAGE/$p")" ] && ok=1 && break
    done
    [ $ok = 1 ] || { echo "FAIL $p"; exit 1; }
    cat "$DEST/.$p" >> "$DEST/$b"; rm "$DEST/.$p"
  done
  want=$(ssh "$HOST" "cat $STAGE/$b.sha")
  got=$(shasum -a 256 "$DEST/$b" | cut -d' ' -f1)
  [ "$want" = "$got" ] && echo "OK $b" || { echo "SHA MISMATCH $b"; exit 1; }
done

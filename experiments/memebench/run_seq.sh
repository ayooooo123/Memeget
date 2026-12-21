#!/usr/bin/env bash
# Run MemeBench arms one after another in one compiled host copy (parallel compiles ran out of memory).
# Usage (on the test host): run_seq.sh WORKDIR ARM...  ; fixture ~/memebench/fixtures/ARM.json -> ~/memebench/runs/ARM/
set -u
ROOT=~/memebench
export JAVA_HOME=$ROOT/tools/jdk17 ANDROID_HOME=$ROOT/tools/sdk
cd "$1/native" || exit 1
shift
for arm in "$@"; do
  mkdir -p "$ROOT/runs/$arm" app/build/memebench
  rm -rf app/build/memebench/out
  cp "$ROOT/fixtures/$arm.json" app/build/memebench/fixture.json
  start=$(date +%s)
  # --rerun forces only the test task: the fixture is not a declared Gradle input.
  ./gradlew :app:testDebugUnitTest --tests "com.memeget.nativeapp.data.MemeBenchTest.run" --rerun --no-daemon -q \
    > "$ROOT/runs/$arm/gradle.log" 2>&1
  rc=$?
  cp app/build/memebench/out/*.jsonl "$ROOT/runs/$arm/" 2>/dev/null
  echo "arm=$arm rc=$rc secs=$(( $(date +%s) - start ))" > "$ROOT/runs/$arm/status"
  cat "$ROOT/runs/$arm/status"
done

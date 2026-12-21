"""Train the round's tagger heads on a Colab GPU from derived files only (features, label-only tags, vocab).

Runs in /content with: colab_train_head.py, features.npz, vocab.json, tags-{poster,call,chigh,shuf}.json.
Writes /content/out/{head-ARCH-TAGS/, pred-ARCH-TAGS.jsonl, log-ARCH-TAGS.json} and /content/out.tgz.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/content")
import colab_train_head as cth  # noqa: E402

BASE = Path("/content")
OUT = BASE / "out"
RUNS = [("mlp", "poster"), ("mlp", "shuf"), ("mlp", "call"), ("mlp", "chigh"), ("linear", "poster"), ("linear", "call")]

OUT.mkdir(exist_ok=True)
for arch, tags in RUNS:
    name = f"{arch}-{tags}"
    t0 = time.time()
    summary = cth.run(cth.build_parser("cuda", colab=True).parse_args([
        "--dir", str(BASE), "--tags", str(BASE / f"tags-{tags}.json"), "--out", str(OUT / f"head-{name}"),
        "--arch", arch, "--device", "cuda", "--predict-split", "test", "--k", "100",
        "--pred-out", str(OUT / f"pred-{name}.jsonl"),
    ]))
    summary["seconds"] = round(time.time() - t0, 1)
    (OUT / f"log-{name}.json").write_text(json.dumps(summary, indent=1))
    print(name, json.dumps(summary), flush=True)
subprocess.run(["tar", "-C", str(BASE), "-czf", str(BASE / "out.tgz"), "out"], check=True)
print("ROUND_DONE", flush=True)

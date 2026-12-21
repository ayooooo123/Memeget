# Colab cell: MobileCLIP-S2 text vectors for every string the app's CuratedLabels.loadLabelVectors encodes
# (labels[].prompt and anchors[].text of label-prompts.json), so the search probe can run LocalKnowledge.classify.
# Writes /content/prompt-vecs.json. Aborts unless this runtime reproduces the stored meme vectors.
import json
import os
import subprocess
import sys
import time

import numpy as np

os.environ["ATLAS_DEVICE"] = "cuda"


def sh(cmd):
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True)
    start = time.time()
    while p.poll() is None:
        time.sleep(15)
        print(f"  ... {time.time() - start:.0f}s", flush=True)
    if p.returncode:
        raise SystemExit(f"step failed ({p.returncode}): {cmd}")


os.chdir("/content")
sh("pip -q install open_clip_torch==4.3.0 timm==1.0.32")
sh("mkdir -p repo/tools/atlas && cp encoders.py bench.py labels.py repo/tools/atlas/ && tar -xzf ident.tgz")
sys.path.insert(0, "/content/repo/tools/atlas")
import encoders  # noqa: E402

enc = encoders.get("mobileclip_s2")
meta = json.load(open("ident/ident.json"))
want = encoders.l2_normalize(np.load("ident/vecs.npy"))
got, kept = enc.embed_images([f"ident/raw/{os.path.basename(m['path'])}" for m in meta])
cos = (encoders.l2_normalize(np.asarray(got, dtype=np.float32)) * want[list(kept)]).sum(1)
print("IDENT", str(enc.device), len(kept), float(cos.min()), flush=True)
if len(kept) != len(meta) or cos.min() < 0.99:
    raise SystemExit("ABORT: this runtime's encoder does not reproduce the stored vectors")

src = json.load(open("label-prompts.json"))
texts = sorted({row["prompt"] for row in src["labels"]} | {row["text"] for row in src["anchors"]})
vecs = encoders.l2_normalize(np.asarray(enc.embed_texts(texts), dtype=np.float32))
json.dump({t: [round(float(x), 6) for x in v] for t, v in zip(texts, vecs)}, open("/content/prompt-vecs.json", "w"))
print("PROMPT_VECS_DONE", len(texts), flush=True)

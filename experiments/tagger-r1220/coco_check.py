# Colab cell: non-meme check. Tags the COCO val2017 photos with stock zero-shot and the trained heads,
# scores each on the COCO classes, and compares heads against stock. Aborts unless this runtime's
# MobileCLIP-S2 reproduces the stored meme vectors (cosine >= 0.99 on 8 held-out test memes).
import json
import os
import subprocess
import sys
import time

import numpy as np

os.environ["ATLAS_DEVICE"] = "cuda"
os.environ["ATLAS_THREADS"] = "2"


def sh(cmd):
    # `colab exec` drops the cell after 30 s without output, so print a heartbeat while a step runs.
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True)
    start = time.time()
    while p.poll() is None:
        time.sleep(15)
        print(f"  ... {time.time() - start:.0f}s", flush=True)
    if p.returncode:
        raise SystemExit(f"step failed ({p.returncode}): {cmd}")


os.chdir("/content")
import torch  # noqa: E402

if not torch.cuda.is_available():
    raise SystemExit("ABORT: no CUDA device")
sh("pip -q install open_clip_torch==4.3.0 timm==1.0.32")
sh("[ -d coco/val2017 ] || (mkdir -p coco && cd coco && wget -q http://images.cocodataset.org/zips/val2017.zip"
   " && wget -q http://images.cocodataset.org/annotations/annotations_trainval2017.zip && unzip -q val2017.zip"
   " && unzip -q annotations_trainval2017.zip annotations/instances_val2017.json)")
sh("mkdir -p repo/tools/tageval repo/tools/atlas repo/native/app/src/main/assets/knowledge res"
   " && cp taggers.py score.py colab_train_head.py repo/tools/tageval/ && cp encoders.py bench.py labels.py repo/tools/atlas/"
   " && cp label-prompts.json repo/native/app/src/main/assets/knowledge/ && tar -xzf heads.tgz && tar -xzf ident.tgz")

sys.path.insert(0, "/content/repo/tools/atlas")
import encoders  # noqa: E402

enc = encoders.get("mobileclip_s2")
meta = json.load(open("ident/ident.json"))
want = encoders.l2_normalize(np.load("ident/vecs.npy"))
got, kept = enc.embed_images([f"ident/raw/{os.path.basename(m['path'])}" for m in meta])
cos = (encoders.l2_normalize(np.asarray(got, dtype=np.float32)) * want[list(kept)]).sum(1)
ident = {"device": str(enc.device), "kept": len(kept), "cosine_min": float(cos.min()), "cosine_mean": float(cos.mean())}
json.dump(ident, open("res/ident.json", "w"))
print("IDENT", ident, flush=True)
if len(kept) != len(meta) or cos.min() < 0.99:
    raise SystemExit("ABORT: this runtime's encoder does not reproduce the stored vectors")
del enc

sh("python coco_prep.py coco/annotations/instances_val2017.json /content/coco/val2017 vocab.json cocodata"
   " && cp cocodata/coco-prep.json res/")
T = "python repo/tools/tageval/taggers.py"
S = "python repo/tools/tageval/score.py"
common = "--data cocodata --split test --k 100 --cache /content/cache"
sh(f"{T} zeroshot {common} --out res/pred-zeroshot.jsonl")
HEADS = ["mlp-poster", "mlp-chigh", "mlp-call", "linear-poster"]
for h in HEADS:
    sh(f"{T} head --head heads/head-{h} {common} --out res/pred-{h}.jsonl")
for p in ["zeroshot", *HEADS]:
    sh(f"{S} res/pred-{p}.jsonl --data cocodata --vocab cocodata/vocab-coco.json --split test --out res/score-{p}.json > /dev/null")
for h in HEADS:
    sh(f"{S} compare res/pred-zeroshot.jsonl res/pred-{h}.jsonl --data cocodata --vocab cocodata/vocab-coco.json"
       f" --split test --out res/cmp-zeroshot-{h}.json > /dev/null")
sh("tar -czf /content/coco-out.tgz res")
print("COCO_DONE", flush=True)

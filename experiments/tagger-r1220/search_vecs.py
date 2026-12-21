# Colab cell: MobileCLIP-S2 vectors for the search probe.
# Photos: the COCO val2017 photos with odd image ids that coco_prep.py keeps (the blend's coco-test half).
# Queries: one caption per photo, the one with the lowest annotation id. Writes /content/search-vecs.npz.
# Aborts unless this runtime reproduces the stored meme vectors.
import json
import os
import subprocess
import sys
import time

import numpy as np

os.environ["ATLAS_DEVICE"] = "cuda"
os.environ["ATLAS_THREADS"] = "2"


def sh(cmd):
    # `colab exec` drops the cell after a quiet spell, so print a heartbeat while a step runs.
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
   " && unzip -q annotations_trainval2017.zip annotations/instances_val2017.json annotations/captions_val2017.json)")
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

ids = [int(line) for line in open("photo_ids.txt") if line.strip()]
caps = json.load(open("coco/annotations/captions_val2017.json"))
first = {}
for a in sorted(caps["annotations"], key=lambda a: a["id"]):
    first.setdefault(a["image_id"], a["caption"].strip())
missing = [i for i in ids if i not in first]
if missing:
    raise SystemExit(f"ABORT: {len(missing)} photos have no caption")
files = {img["id"]: img["file_name"] for img in caps["images"]}
img_vecs, ikept = enc.embed_images([f"coco/val2017/{files[i]}" for i in ids], batch=64)
if len(ikept) != len(ids):
    raise SystemExit(f"ABORT: embedded {len(ikept)}/{len(ids)} photos")
texts = [first[i] for i in ids]
txt_vecs = enc.embed_texts(texts)
np.savez("/content/search-vecs.npz", ids=np.array(ids), image=encoders.l2_normalize(np.asarray(img_vecs, dtype=np.float32)),
         query=np.asarray(txt_vecs, dtype=np.float32), captions=np.array(texts))
print("SEARCH_VECS_DONE", len(ids), flush=True)

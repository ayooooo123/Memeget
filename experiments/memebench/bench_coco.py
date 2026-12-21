# Colab cell: MemeBench COCO photos. For every photo in photo_ids.txt: MobileCLIP-S2 image vector, width, height and
# the caption with the second-lowest annotation id (the r1220 probe used the lowest). Writes /content/bench-coco.npz.
# Aborts unless this runtime reproduces the stored meme vectors.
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
sh("[ -d coco/val2017 ] || (mkdir -p coco && cd coco && wget -q http://images.cocodataset.org/zips/val2017.zip"
   " && wget -q http://images.cocodataset.org/annotations/annotations_trainval2017.zip && unzip -q val2017.zip"
   " && unzip -q annotations_trainval2017.zip annotations/captions_val2017.json)")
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
by_img = {}
for a in sorted(caps["annotations"], key=lambda a: a["id"]):
    by_img.setdefault(a["image_id"], []).append(a["caption"].strip())
short = [i for i in ids if len(by_img.get(i, [])) < 2]
if short:
    raise SystemExit(f"ABORT: {len(short)} photos have fewer than 2 captions")
meta_img = {img["id"]: img for img in caps["images"]}
vecs, ikept = enc.embed_images([f"coco/val2017/{meta_img[i]['file_name']}" for i in ids], batch=64)
if len(ikept) != len(ids):
    raise SystemExit(f"ABORT: embedded {len(ikept)}/{len(ids)} photos")
np.savez("/content/bench-coco.npz", ids=np.array(ids), image=encoders.l2_normalize(np.asarray(vecs, dtype=np.float32)),
         w=np.array([meta_img[i]["width"] for i in ids]), h=np.array([meta_img[i]["height"] for i in ids]),
         caption=np.array([by_img[i][1] for i in ids]))
print("BENCH_COCO_DONE", len(ids), flush=True)

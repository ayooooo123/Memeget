"""Pick 8 test memes and their stored MobileCLIP-S2 vectors, to prove a new runtime embeds identically.

Usage: ident_pick.py RUN_DIR  -> RUN_DIR/coco-in/ident/{vecs.npy, ident.json}; prints remote image paths.
"""
import json
import os
import sys

import numpy as np

run = sys.argv[1]
rows = [json.loads(line) for line in open(f"{run}/score-in/manifest.jsonl", encoding="utf-8")]
z = np.load(f"{run}/in/features.npz")
idx = {str(i): k for k, i in enumerate(z["ids"])}
mat = z[next(f for f in z.files if f != "ids" and z[f].ndim == 2)]
pick = [r for r in rows if r["split"] == "test" and r.get("path") and r["id"] in idx][:400:50][:8]
out = f"{run}/coco-in/ident"
os.makedirs(out, exist_ok=True)
np.save(f"{out}/vecs.npy", np.stack([mat[idx[r["id"]]] for r in pick]).astype(np.float32))
meta = [{"id": r["id"], "file": f"{k}{os.path.splitext(r['path'])[1]}", "path": r["path"]} for k, r in enumerate(pick)]
json.dump(meta, open(f"{out}/ident.json", "w"), indent=1)
print(z.files, mat.shape, mat.dtype, file=sys.stderr)
print("\n".join(m["path"] for m in meta))

"""Assemble build/coco-probe/fixture.json for CocoSearchProbeTest.

Usage: probe_fixture.py SEARCH_VECS_NPZ BLEND_PRED_JSONL PROMPT_VECS_JSON OUT_JSON
Each photo gets its image vector and the blend's top 5 labels; each query its caption, text vector and expected photo;
textVecs holds the MobileCLIP-S2 vector of every label prompt and anchor the app's LocalKnowledge encodes.
"""
import json
import sys

import numpy as np

vecs_path, pred_path, prompt_path, out_path = sys.argv[1:5]
z = np.load(vecs_path)
preds = {}
for line in open(pred_path, encoding="utf-8"):
    row = json.loads(line)
    preds[row["id"].removeprefix("coco:")] = row["tags"][:5]
photos, queries = [], []
for i, pid in enumerate(z["ids"]):
    pid = str(int(pid))
    photos.append({"id": pid, "imageVec": [round(float(x), 6) for x in z["image"][i]], "blendTags": preds[pid]})
    queries.append({"expected": pid, "query": str(z["captions"][i]), "queryVec": [round(float(x), 6) for x in z["query"][i]]})
text_vecs = json.load(open(prompt_path, encoding="utf-8"))
with open(out_path, "w", encoding="utf-8") as f:
    json.dump({"photos": photos, "queries": queries, "textVecs": text_vecs}, f)
print(f"{len(photos)} photos, {len(queries)} queries, {len(text_vecs)} text vectors")

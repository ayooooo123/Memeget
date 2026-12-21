"""Build MemeBench inputs for one half (dev or test).

Halves: dev = meme val split + COCO even image ids; test = meme test split + COCO odd image ids.
Queries: caption queries (COCO caption #2 -> its photo) and tag queries (each gold meme tag with >= 10 positives in the
half -> all memes carrying it). Similar trials: memes in a near-duplicate group of >= 2 within the half.

  build_fixture.py queries  HALF DATA OUT/queries-in.json
  build_fixture.py fixture  HALF DATA QUERY_EMBED.json QUERY_VECS.npz OUT/fixture.json [--image-vecs CAND.npz]
                             [--tag-preds PRED.jsonl [--tag-policy merge|chips] [--tag-gate-min-p P]]

 DATA holds features.npz (stock S2 meme vectors), manifest.jsonl (split, group, gold tags), bench-coco.npz and
 prompt-vecs.json. --image-vecs replaces image vectors by id (ids like the fixture ids) for a candidate encoder; every
 fixture item must be present. Text vectors always stay MobileCLIP-S2. --tag-preds attaches candidate tag-head output
 (JSONL {"id", "tags": [[label, score[, category]], ...]}; every fixture item needs a row) under item "headTags";
 --tag-policy and --tag-gate-min-p are copied to the fixture root for MemeBenchTest.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

MEME_SPLIT = {"dev": "val", "test": "test"}
MIN_TAG_POS = 10


def half_rows(half, data):
    man = [json.loads(line) for line in open(data / "manifest.jsonl", encoding="utf-8")]
    memes = [r for r in man if r["split"] == MEME_SPLIT[half]]
    with np.load(data / "bench-coco.npz") as z:
        coco = {k: z[k] for k in z.files}  # NpzFile reloads a member on every access; load each once
    parity = 0 if half == "dev" else 1
    photos = [i for i in range(len(coco["ids"])) if int(coco["ids"][i]) % 2 == parity]
    return memes, coco, photos


def queries(half, data):
    memes, coco, photos = half_rows(half, data)
    qs = [{"qid": f"cap:{int(coco['ids'][i])}", "text": str(coco["caption"][i])} for i in photos]
    counts = collections.Counter(t for r in memes for t in r["tags"])
    qs += [{"qid": f"tag:{t}", "text": t} for t, c in sorted(counts.items()) if c >= MIN_TAG_POS]
    return {"half": half, "queries": qs}


def fixture(half, data, embed_path, vecs_path, cand_path, tag_preds_path=None, tag_policy=None, tag_gate_min_p=None):
    memes, coco, photos = half_rows(half, data)
    with np.load(data / "features.npz", allow_pickle=True) as z:
        feat_ids, feat_x = z["ids"], z["X"]
    row = {str(i): n for n, i in enumerate(feat_ids)}
    items = []
    for r in memes:
        items.append({"id": r["id"], "kind": "meme", "imageVec": feat_x[row[r["id"]]].astype(np.float32)})
    for i in photos:
        items.append({"id": f"coco:{int(coco['ids'][i])}", "kind": "photo", "w": int(coco["w"][i]), "h": int(coco["h"][i]),
                      "imageVec": coco["image"][i]})
    if cand_path:
        with np.load(cand_path, allow_pickle=True) as z:
            cand = {"ids": z["ids"], "image": z["image"]}
        crow = {str(i): n for n, i in enumerate(cand["ids"])}
        missing = [it["id"] for it in items if it["id"] not in crow]
        if missing:
            raise SystemExit(f"candidate lacks {len(missing)} fixture items, e.g. {missing[:3]}")
        for it in items:
            it["imageVec"] = cand["image"][crow[it["id"]]]
    for it in items:
        v = np.asarray(it["imageVec"], dtype=np.float32)
        v = v / np.linalg.norm(v)
        it["imageVec"] = [round(float(x), 6) for x in v]
    if tag_preds_path:
        preds = {}
        for line in open(tag_preds_path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                preds[r["id"]] = r["tags"]
        missing = [it["id"] for it in items if it["id"] not in preds]
        if missing:
            raise SystemExit(f"tag predictions lack {len(missing)} fixture items, e.g. {missing[:3]}")
        for it in items:
            it["headTags"] = preds[it["id"]]
    embed = json.load(open(embed_path, encoding="utf-8"))
    with np.load(vecs_path, allow_pickle=True) as z:
        qv = {"texts": z["texts"], "vecs": z["vecs"]}
    qrow = {str(t): n for n, t in enumerate(qv["texts"])}
    qs = []
    for q in queries(half, data)["queries"]:
        text = embed[q["qid"]]
        qs.append({"qid": q["qid"], "text": q["text"], "queryVec": [round(float(x), 6) for x in qv["vecs"][qrow[text]]]})
    groups = collections.Counter(r["group"] for r in memes)
    similar = [r["id"] for r in memes if groups[r["group"]] >= 2]
    text_vecs = json.load(open(data / "prompt-vecs.json", encoding="utf-8"))
    obj = {"half": half, "candidate": str(cand_path or tag_preds_path or "stock-s2"), "items": items, "queries": qs,
           "similarIds": similar, "textVecs": text_vecs}
    if tag_preds_path:
        obj["tagPolicy"] = tag_policy or "merge"
        if tag_gate_min_p is not None:
            obj["tagGateMinP"] = float(tag_gate_min_p)
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["queries", "fixture"])
    ap.add_argument("half", choices=["dev", "test"])
    ap.add_argument("data", type=Path)
    ap.add_argument("rest", nargs="+")
    ap.add_argument("--image-vecs")
    ap.add_argument("--tag-preds")
    ap.add_argument("--tag-policy", choices=["merge", "chips"], default="merge")
    ap.add_argument("--tag-gate-min-p", type=float)
    a = ap.parse_args()
    if a.mode == "queries":
        obj = queries(a.half, a.data)
        out = a.rest[0]
    else:
        obj = fixture(a.half, a.data, a.rest[0], a.rest[1], a.image_vecs,
                      tag_preds_path=a.tag_preds, tag_policy=a.tag_policy, tag_gate_min_p=a.tag_gate_min_p)
        out = a.rest[2]
    with open(out, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    print(a.mode, a.half, {k: len(v) for k, v in obj.items() if isinstance(v, (list, dict))})


if __name__ == "__main__":
    main()

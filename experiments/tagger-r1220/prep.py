"""Prepare the 2026-12-20 tagger round from data_clean (label-only files; no images, no comment text).

Writes into OUT:
- tags-poster.json   poster tags (copy of data_clean/tags.json)
- tags-call.json     poster tags + every comment_intel tag, train rows only
- tags-chigh.json    poster tags + comment_intel tags with confidence "high", train rows only
- tags-shuf.json     poster tags with train rows' tag lists permuted across train rows (val/test untouched)
- vocab-generic.json the vocab restricted to a fixed COCO-80 list (declared before any result)
- prep.json          counts and the split-leak check
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

COCO80 = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]
# Common surface forms of the same COCO classes.
ALIASES = ["plane", "bike", "motorbike", "sofa", "table", "phone", "television", "ball", "doughnut", "fridge",
           "kitten", "puppy"]


def dump(name: str, obj) -> None:
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


tags = json.loads((D / "tags.json").read_text(encoding="utf-8"))
ids, tag_lists, split = tags["ids"], tags["tags"], tags["split"]
pos = {i: n for n, i in enumerate(ids)}
vocab = json.loads((D / "vocab.json").read_text(encoding="utf-8"))
vocab_labels = {e["label"] for e in vocab["labels"]}

# Split-leak check: no near-duplicate group may span two splits.
group_splits: dict[str, set[str]] = defaultdict(set)
with (D / "manifest.jsonl").open(encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        group_splits[str(r["group"])].add(r["split"])
leaky = sum(1 for s in group_splits.values() if len(s) > 1)

dump("tags-poster.json", tags)

ci = [json.loads(line) for line in (D / "comment_intel.jsonl").open(encoding="utf-8")]
added = Counter()
for name, keep in (("tags-call.json", lambda t: True), ("tags-chigh.json", lambda t: t["confidence"] == "high")):
    new = [list(t) for t in tag_lists]
    for r in ci:
        n = pos.get(r["id"])
        if n is None or split[n] != "train":
            continue
        for t in r["tags"]:
            if keep(t) and t["label"] in vocab_labels and t["label"] not in new[n]:
                new[n].append(t["label"])
                added[name] += 1
    dump(name, {"ids": ids, "tags": new, "split": split})

rng = np.random.default_rng(0)
tr = [n for n, s in enumerate(split) if s == "train"]
perm = rng.permutation(len(tr))
shuf = [list(t) for t in tag_lists]
for a, b in zip(tr, perm):
    shuf[a] = list(tag_lists[tr[b]])
dump("tags-shuf.json", {"ids": ids, "tags": shuf, "split": split})

generic = set(COCO80 + ALIASES)
gv = dict(vocab)
gv["labels"] = [e for e in vocab["labels"] if e["label"] in generic]
dump("vocab-generic.json", gv)

test_pos = Counter(lab for tl, s in zip(tag_lists, split) if s == "test" for lab in tl)
report = {
    "rows": len(ids),
    "splits": Counter(split),
    "groups": len(group_splits),
    "groups_spanning_splits": leaky,
    "comment_tags_added": added,
    "generic_labels_in_vocab": sorted(e["label"] for e in gv["labels"]),
    "generic_labels_with_5plus_test_pos": sorted(l for l in (e["label"] for e in gv["labels"]) if test_pos[l] >= 5),
}
dump("prep.json", report)
print(json.dumps(report, indent=1, default=list))

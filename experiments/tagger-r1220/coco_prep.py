"""Build a non-meme check set from COCO val2017 photos in the tag-eval dataset layout.

Writes OUT/manifest.jsonl (one row per photo: id, path, split=test, group, tags), OUT/vocab.json (the
data_clean vocab, so every tagger ranks the same 5,990 labels) and OUT/vocab-coco.json (only the
labels a COCO class maps to; the score set). Tags are the COCO classes present in the photo, mapped to
vocab labels. The mapping is fixed here, before any score exists.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ANN, IMAGES, VOCAB, OUT = (Path(a) for a in sys.argv[1:5])
OUT.mkdir(parents=True, exist_ok=True)

# COCO class -> vocab surface forms to try, in order. The class name itself is always tried first.
ALIASES = {
    "airplane": ["plane"], "motorcycle": ["motorbike"], "couch": ["sofa"], "dining table": ["table"],
    "cell phone": ["phone"], "tv": ["television"], "sports ball": ["ball"], "donut": ["doughnut"],
    "refrigerator": ["fridge"], "bicycle": ["bike"],
}

vocab = json.loads(VOCAB.read_text(encoding="utf-8"))
labels = {e["label"] for e in vocab["labels"] if "meta" not in e.get("flags", ())}
coco = json.loads(ANN.read_text(encoding="utf-8"))
to_label = {}
for c in coco["categories"]:
    for name in [c["name"], *ALIASES.get(c["name"], [])]:
        if name in labels:
            to_label[c["id"]] = name
            break

present: dict[int, set[str]] = defaultdict(set)
for a in coco["annotations"]:
    if a["category_id"] in to_label:
        present[a["image_id"]].add(to_label[a["category_id"]])

rows = 0
pos = Counter()
with (OUT / "manifest.jsonl").open("w", encoding="utf-8") as f:
    for img in sorted(coco["images"], key=lambda i: i["id"]):
        tags = sorted(present.get(img["id"], ()))
        if not tags:
            continue
        pos.update(tags)
        f.write(json.dumps({"id": f"coco:{img['id']}", "source": "coco", "path": str(IMAGES / img["file_name"]),
                            "split": "test", "group": str(img["id"]), "tags": tags, "nsfw": False}) + "\n")
        rows += 1

(OUT / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
used = set(to_label.values())
sub = dict(vocab)
sub["labels"] = [e for e in vocab["labels"] if e["label"] in used]
(OUT / "vocab-coco.json").write_text(json.dumps(sub, ensure_ascii=False), encoding="utf-8")
report = {"photos": rows, "coco_classes_mapped": len(to_label), "labels": sorted(used),
          "unmapped": sorted(c["name"] for c in coco["categories"] if c["id"] not in to_label),
          "positives": dict(pos.most_common())}
(OUT / "coco-prep.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
print(json.dumps(report))

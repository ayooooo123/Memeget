"""Stage round-2 Colab inputs: image tars plus r2_lists.json.

  r2_stage.py CORPUS STAGE_DIR [--train N]

train: N random train-split iFunny memes (seed 0) from colab/memebench/round2/datamap.jsonl.
eval:  every meme in the MemeBench dev and test halves (val + test splits, all sources). COCO fixture photos are
       fetched on Colab from photo_ids.txt.
Tars hold files under data/; parts stay near --part-mb each (colab upload times out on ~400 MB files).
"""
import argparse
import json
import random
import tarfile
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", type=Path)
    ap.add_argument("stage", type=Path)
    ap.add_argument("--train", type=int, default=12000)
    ap.add_argument("--part-mb", type=int, default=95)
    a = ap.parse_args()
    part_bytes = a.part_mb * 1024 * 1024
    c = a.corpus
    a.stage.mkdir(parents=True, exist_ok=True)
    dm = [json.loads(line) for line in open(c / "colab/memebench/round2/datamap.jsonl", encoding="utf-8")]
    files = {r["id"]: c / r["file"] for r in dm}
    train = sorted(r["id"] for r in dm if r["split"] == "train")
    random.Random(0).shuffle(train)
    train = train[: a.train]
    man = [json.loads(line) for line in open(c / "colab/r1220/score-in/manifest.jsonl", encoding="utf-8")]
    evals = []
    for r in man:
        if r["split"] not in ("val", "test"):
            continue
        if r["source"] == "ifunny":
            evals.append(r["id"])
        else:
            files[r["id"]] = c / "colab/memebench/round2/phat-media" / r["path"][len("/tank/data/memeget-atlas/"):]
            evals.append(r["id"])
    missing = [i for i in train + evals if not files[i].is_file()]
    if missing:
        raise SystemExit(f"missing {len(missing)} files, e.g. {missing[:3]}")
    arc = {}
    part, size, tf = 0, 0, None
    for i in train + evals:
        f = files[i]
        name = f"data/{f.name}" if f.parent.name == "media" else f"data/x/{f.relative_to(c / 'colab/memebench/round2/phat-media')}"
        arc[i] = name
        if tf is None or size >= part_bytes:
            if tf:
                tf.close()
            part += 1
            size = 0
            tf = tarfile.open(a.stage / f"media-{part:02d}.tar", "w")
        tf.add(f, arcname=name)
        size += f.stat().st_size
    tf.close()
    json.dump({"train": [[i, arc[i]] for i in train], "eval": [[i, arc[i]] for i in evals]},
              open(a.stage / "r2_lists.json", "w"))
    print("train", len(train), "eval", len(evals), "parts", part)


if __name__ == "__main__":
    main()

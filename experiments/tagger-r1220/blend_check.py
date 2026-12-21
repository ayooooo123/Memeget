# Colab cell: calibrated blend of the mlp-poster head with stock MobileCLIP-S2 zero-shot.
#
# Rules fixed before any blend result existed:
#   score(a) = (1 - a) * z(head logit) + a * z(zero-shot cosine), z = per-label standardization with the
#   mean and SD over the meme *val* split. a in {0, 0.1, ..., 1}.
#   COCO val2017 photos split by image-id parity: even ids = coco-val (tuning), odd ids = coco-test (report).
#   Pick a: highest meme-val mAP among the a values whose coco-val mAP and recall@5 are >= stock zero-shot.
#   Pass: meme-test deltas vs stock have CI lower bound > 0; coco-test deltas vs stock have CI lower
#   bound >= -0.01 (non-inferiority margin), for both mAP and recall@5.
# Aborts unless this runtime reproduces the stored meme vectors.
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

os.environ["ATLAS_DEVICE"] = "cuda"
os.environ["ATLAS_THREADS"] = "2"
ALPHAS = [round(0.1 * i, 1) for i in range(11)]
HEAD = "heads/head-mlp-poster"
K = 100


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
   " && unzip -q annotations_trainval2017.zip annotations/instances_val2017.json)")
sh("mkdir -p repo/tools/tageval repo/tools/atlas repo/native/app/src/main/assets/knowledge res memedata"
   " && cp taggers.py score.py colab_train_head.py repo/tools/tageval/ && cp encoders.py bench.py labels.py repo/tools/atlas/"
   " && cp label-prompts.json repo/native/app/src/main/assets/knowledge/ && tar -xzf heads.tgz && tar -xzf ident.tgz"
   " && cp vocab.json manifest.jsonl memedata/")
sys.path[:0] = ["/content/repo/tools/atlas", "/content/repo/tools/tageval"]
import encoders  # noqa: E402
import taggers  # noqa: E402
from colab_train_head import load_head  # noqa: E402

enc = encoders.get("mobileclip_s2")
meta = json.load(open("ident/ident.json"))
want = encoders.l2_normalize(np.load("ident/vecs.npy"))
got, kept = enc.embed_images([f"ident/raw/{os.path.basename(m['path'])}" for m in meta])
cos = (encoders.l2_normalize(np.asarray(got, dtype=np.float32)) * want[list(kept)]).sum(1)
print("IDENT", str(enc.device), len(kept), float(cos.min()), flush=True)
if len(kept) != len(meta) or cos.min() < 0.99:
    raise SystemExit("ABORT: this runtime's encoder does not reproduce the stored vectors")

# COCO photos, split by image-id parity.
sh("python coco_prep.py coco/annotations/instances_val2017.json /content/coco/val2017 vocab.json cocodata")
coco = [json.loads(line) for line in open("cocodata/manifest.jsonl")]
for r in coco:
    r["split"] = "val" if int(r["group"]) % 2 == 0 else "test"
with open("cocodata/manifest.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in coco)
Xc, ckept = taggers._embed(enc, coco, [], Path("/content/cache"), 64)
if len(ckept) != len(coco):
    raise SystemExit(f"ABORT: embedded {len(ckept)}/{len(coco)} photos")

z = np.load("features.npz")
mids, msplit, X = z["ids"].astype(str), z["split"].astype(str), z["X"].astype(np.float32)
norms = {"meme": float(np.linalg.norm(X[:1000], axis=1).mean()), "coco": float(np.linalg.norm(Xc, axis=1).mean())}
print("NORMS", norms, flush=True)
if abs(norms["meme"] - norms["coco"]) > 0.01:
    raise SystemExit("ABORT: meme and photo vectors are not in the same form")

vocab = json.load(open("vocab.json"))
labels = taggers.candidate_labels(vocab)
prompt_map = taggers.load_prompt_map(Path("label-prompts.json"))
model, hmeta = load_head(Path(HEAD))
model = model.eval()
col = {n: j for j, n in enumerate(hmeta["labels"])}
missing = [lab for lab in labels if lab not in col]
if missing:
    raise SystemExit(f"ABORT: head lacks {len(missing)} vocab labels")
order = np.array([col[lab] for lab in labels])

sets = {
    "meme-val": (mids[msplit == "val"], X[msplit == "val"], "memedata", "val"),
    "meme-test": (mids[msplit == "test"], X[msplit == "test"], "memedata", "test"),
    "coco-val": (np.array([r["id"] for r in coco if r["split"] == "val"]), Xc[[r["split"] == "val" for r in coco]], "cocodata", "val"),
    "coco-test": (np.array([r["id"] for r in coco if r["split"] == "test"]), Xc[[r["split"] == "test" for r in coco]], "cocodata", "test"),
}
scores = {}
for name, (ids, Q, _, _) in sets.items():
    zs = taggers._text_scores(enc, Q, labels, prompt_map).astype(np.float32)
    with torch.no_grad():
        hl = model(torch.from_numpy(np.ascontiguousarray(Q))).numpy()[:, order].astype(np.float32)
    scores[name] = (zs, hl)
mu_z, sd_z = scores["meme-val"][0].mean(0), scores["meme-val"][0].std(0) + 1e-6
mu_h, sd_h = scores["meme-val"][1].mean(0), scores["meme-val"][1].std(0) + 1e-6


def write(name, tag, s):
    ids = sets[name][0]
    path = f"res/pred-{name}-{tag}.jsonl"
    taggers.write_predictions(taggers.predict_from_scores(s, labels, list(ids), K), Path(path))
    return path


def score(name, path, out):
    _, _, data, split = sets[name]
    vocab_arg = " --vocab cocodata/vocab-coco.json" if data == "cocodata" else ""
    sh(f"python repo/tools/tageval/score.py {path} --data {data}{vocab_arg} --split {split} --out {out} > /dev/null")
    m = json.load(open(out))["metrics"]
    return {"mAP": m["mAP"], "recall@5": m["recall@5"]}


def blend(name, a):
    zs, hl = scores[name]
    return (1 - a) * (hl - mu_h) / sd_h + a * (zs - mu_z) / sd_z


table = {}
for name in ("meme-val", "coco-val"):
    table[name] = {"stock": score(name, write(name, "stock", scores[name][0]), f"res/score-{name}-stock.json")}
    for a in ALPHAS:
        table[name][str(a)] = score(name, write(name, f"a{a}", blend(name, a)), f"res/score-{name}-a{a}.json")
ok = [a for a in ALPHAS if all(table["coco-val"][str(a)][m] >= table["coco-val"]["stock"][m] for m in ("mAP", "recall@5"))]
pick = max(ok, key=lambda a: table["meme-val"][str(a)]["mAP"]) if ok else None
result = {"rules": "see file header", "table": table, "eligible": ok, "alpha": pick}
print("PICK", pick, flush=True)

if pick is not None:
    cmp = {}
    for name in ("meme-test", "coco-test"):
        _, _, data, split = sets[name]
        vocab_arg = " --vocab cocodata/vocab-coco.json" if data == "cocodata" else ""
        a_path = write(name, "stock", scores[name][0])
        b_path = write(name, f"a{pick}", blend(name, pick))
        h_path = write(name, "head", scores[name][1])
        for tag, path in (("blend", b_path), ("head", h_path)):
            out = f"res/cmp-{name}-stock-{tag}.json"
            sh(f"python repo/tools/tageval/score.py compare {a_path} {path} --data {data}{vocab_arg} --split {split} --out {out} > /dev/null")
            cmp[f"{name} stock->{tag}"] = json.load(open(out))["metrics"]
        sh(f"python repo/tools/tageval/score.py {b_path} --data {data}{vocab_arg} --split {split} --out res/score-{name}-blend.json > /dev/null")
        cmp[f"{name} blend control"] = json.load(open(f"res/score-{name}-blend.json"))["control"]
    result["test"] = cmp
    meme = cmp["meme-test stock->blend"]
    coco_ = cmp["coco-test stock->blend"]
    result["pass"] = bool(all(meme[m]["ci95"][0] > 0 for m in ("mAP", "recall@5"))
                          and all(coco_[m]["ci95"][0] >= -0.01 for m in ("mAP", "recall@5")))
json.dump(result, open("res/blend.json", "w"), indent=1)
sh("cd /content && tar -czf blend-out.tgz res/blend.json $(ls res/score-*.json res/cmp-*.json res/pred-*-test-*.jsonl 2>/dev/null)")
print("BLEND_DONE", flush=True)

# Colab cell: round-2 student candidates for MemeBench. Writes /content/r2-out.tgz with r2-out.npz (ids, s2local, lin,
# dist), metrics.json and student.pt. Aborts unless this runtime reproduces the stored S2 vectors.
#   s2local: MobileCLIP-S2 on the files uploaded here (control for media-file differences vs the stock vectors)
#   lin:     MobileCLIP2-S0 image tower as is + ridge map into S2 image space
#   dist:    S0 image tower + linear head, fine-tuned to copy S2: cosine + weighted pairwise-cosine loss
import glob
import json
import math
import os
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np

os.environ["ATLAS_DEVICE"] = "cuda"
T0 = time.time()
TRAIN_SECONDS = 22 * 60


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
sh("mkdir -p repo/tools/atlas && cp encoders.py bench.py labels.py repo/tools/atlas/ && tar -xzf ident.tgz")
sh("for t in media-*.tar; do tar -xf $t && rm $t; done")
sh("[ -d coco/val2017 ] || (mkdir -p coco && cd coco && wget -q http://images.cocodataset.org/zips/val2017.zip && unzip -q val2017.zip && rm val2017.zip)")
sh("[ -d imagenette2 ] || (wget -q https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz && tar -xzf imagenette2.tgz && rm imagenette2.tgz)")
sys.path.insert(0, "/content/repo/tools/atlas")
import encoders  # noqa: E402
import open_clip  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms as TV  # noqa: E402
from torchvision.ops import roi_align  # noqa: E402

enc = encoders.get("mobileclip_s2")
meta = json.load(open("ident/ident.json"))
want = encoders.l2_normalize(np.load("ident/vecs.npy"))
ident_files = [f"ident/raw/{os.path.basename(m['path'])}" for m in meta]
got, kept = enc.embed_images(ident_files)
cos = (encoders.l2_normalize(np.asarray(got, dtype=np.float32)) * want[list(kept)]).sum(1)
print("IDENT", len(kept), float(cos.min()), flush=True)
if len(kept) != len(meta) or cos.min() < 0.99:
    raise SystemExit("ABORT: this runtime's encoder does not reproduce the stored vectors")

tags = [t for m, t in open_clip.list_pretrained() if m == "MobileCLIP2-S0"]
print("S0 tags", tags, flush=True)
s0, _, pre0 = open_clip.create_model_and_transforms("MobileCLIP2-S0", pretrained=tags[0])
pre2 = enc.preprocess
print("PRE2", pre2, "\nPRE0", pre0, flush=True)
if repr(pre0) != repr(pre2):
    raise SystemExit("ABORT: S0 and S2 preprocessing differ; shared-input distillation would be wrong")
pil_steps = [t for t in pre2.transforms if not isinstance(t, (TV.ToTensor, TV.Normalize)) and "ToTensor" not in type(t).__name__]
norm = [t for t in pre2.transforms if isinstance(t, TV.Normalize)]
MEAN = torch.tensor(norm[0].mean if norm else [0.0, 0.0, 0.0], device="cuda").view(1, 3, 1, 1)
STD = torch.tensor(norm[0].std if norm else [1.0, 1.0, 1.0], device="cuda").view(1, 3, 1, 1)


def load(path):
    try:
        im = Image.open(path)
        im.seek(0)
        im = im.convert("RGB")
        for t in pil_steps:
            im = t(im)
        a = np.asarray(im, dtype=np.uint8)
        return a if a.shape == (256, 256, 3) else None
    except Exception:
        return None


def cache(paths):
    """Decode into one preallocated uint8 array (no second full copy); returns (array, indices that decoded)."""
    out = np.zeros((len(paths), 256, 256, 3), dtype=np.uint8)
    ok = []
    with Pool(os.cpu_count()) as p:
        for i, a in enumerate(p.imap(load, paths, chunksize=64)):
            if a is not None:
                out[i] = a
                ok.append(i)
            if i % 5000 == 0:
                print(f"  decoded {i}/{len(paths)}", flush=True)
    return out, ok


def to_gpu(u8):
    x = torch.from_numpy(u8).cuda(non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    return (x - MEAN) / STD


teacher = enc.model.visual.half().eval() if hasattr(enc.model, "visual") else None


@torch.no_grad()
def embed(model, u8, half=True, bs=256):
    out = []
    for i in range(0, len(u8), bs):
        x = to_gpu(u8[i:i + bs])
        with torch.autocast("cuda", dtype=torch.float16, enabled=half):
            out.append(F.normalize(model(x).float(), dim=-1).cpu())
    return torch.cat(out).numpy()


# Pipeline check: the cached-uint8 path must match the encoder's own path on the ident images.
iu8, iok = cache(ident_files)
pc = (embed(teacher, iu8[iok]) * want[iok]).sum(1)
print("PIPE", len(iok), float(pc.min()), flush=True)
if len(iok) != len(meta) or pc.min() < 0.995:
    raise SystemExit("ABORT: cached preprocessing path does not reproduce the encoder")

lists = json.load(open("r2_lists.json"))
inet = sorted(glob.glob("imagenette2/train/*/*.JPEG"))
train_paths = [p for _, p in lists["train"]] + inet
tu8, tok = cache(train_paths)
print("TRAIN cached", len(tok), "of", len(train_paths), f"{time.time() - T0:.0f}s", flush=True)
if len(tok) != len(train_paths):
    tu8 = tu8[tok]  # one compaction copy only when some files failed
ids = [i for i, _ in lists["eval"]]
eval_paths = [p for _, p in lists["eval"]]
for pid in (int(x) for x in open("photo_ids.txt") if x.strip()):
    ids.append(f"coco:{pid}")
    eval_paths.append(f"coco/val2017/{pid:012d}.jpg")
eu8, eok = cache(eval_paths)
print("EVAL cached", len(eok), "of", len(eval_paths), flush=True)
if len(eok) != len(eval_paths):
    bad = [ids[i] for i in range(len(ids)) if i not in set(eok)][:5]
    raise SystemExit(f"ABORT: {len(eval_paths) - len(eok)} eval images failed to decode, e.g. {bad}")

Y = embed(teacher, tu8)
s2local = embed(teacher, eu8)
student = s0.visual.cuda().eval()
X0 = embed(student, tu8)
lam = 1.0
W = np.linalg.solve(X0.T @ X0 + lam * np.eye(X0.shape[1]), X0.T @ Y).astype(np.float32)
lin = embed(student, eu8) @ W
lin /= np.linalg.norm(lin, axis=1, keepdims=True)
metrics = {"ident_min": float(cos.min()), "pipe_min": float(pc.min()), "train_n": len(tok),
           "lin_train_cos": float(((X0 @ W) / np.linalg.norm(X0 @ W, axis=1, keepdims=True) * Y).sum(1).mean()),
           "lin_eval_cos": float((lin * s2local).sum(1).mean())}
print("LIN", metrics, flush=True)

head = torch.nn.Linear(X0.shape[1], 512, bias=False).cuda()
head.weight.data = torch.from_numpy(W.T.copy()).cuda()
student.train()
params = [{"params": student.parameters(), "lr": 1e-4}, {"params": head.parameters(), "lr": 1e-3}]
opt = torch.optim.AdamW(params, weight_decay=0.01)
scaler = torch.amp.GradScaler()
BS = 128
steps_per_epoch = len(tu8) // BS
BASE_LR = [1e-4, 1e-3]
rng = np.random.default_rng(0)
t_train = time.time()
step = 0
done = False
while not done:
    perm = rng.permutation(len(tu8))
    for b in range(steps_per_epoch):
        idx = np.sort(perm[b * BS:(b + 1) * BS])
        x = to_gpu(tu8[idx])
        # Random resized crop (scale 0.6-1, aspect 3/4-4/3), shared by teacher and student.
        s = torch.empty(BS).uniform_(0.6, 1.0)
        r = torch.exp(torch.empty(BS).uniform_(math.log(3 / 4), math.log(4 / 3)))
        w = (256 * torch.sqrt(s * r)).clamp(max=256)
        h = (256 * torch.sqrt(s / r)).clamp(max=256)
        x0 = torch.rand(BS) * (256 - w)
        y0 = torch.rand(BS) * (256 - h)
        boxes = torch.stack([torch.arange(BS).float(), x0, y0, x0 + w, y0 + h], 1).cuda()
        x = roi_align(x, boxes, output_size=256, aligned=True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            t = F.normalize(teacher(x.half()).float(), dim=-1)
        with torch.autocast("cuda", dtype=torch.float16):
            z = F.normalize(head(student(x).float()), dim=-1)
        loss_cos = (1 - (z * t).sum(1)).mean()
        St, Ss = t @ t.T, z @ z.T
        off = ~torch.eye(BS, dtype=torch.bool, device="cuda")
        wgt = (1 + 4 * (St >= 0.6).float()) * off
        loss_rel = (wgt * (Ss - St) ** 2).sum() / wgt.sum()
        loss = loss_cos + 10 * loss_rel
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        step += 1
        frac = (time.time() - t_train) / TRAIN_SECONDS
        f = min(1.0, frac / 0.03) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))  # warmup, then cosine to 0 by the time cap
        for g, base in zip(opt.param_groups, BASE_LR):
            g["lr"] = base * f
        if step % 50 == 0:
            print(f"step {step} ep {step / steps_per_epoch:.2f} cos {1 - loss_cos.item():.4f} rel {loss_rel.item():.5f} {time.time() - t_train:.0f}s", flush=True)
        if time.time() - t_train > TRAIN_SECONDS:
            done = True
            break
student.eval()
dist = embed(lambda x: head(student(x).float()), eu8)
metrics.update({"dist_steps": step, "dist_epochs": step / steps_per_epoch, "dist_eval_cos": float((dist * s2local).sum(1).mean()),
                "train_seconds": time.time() - t_train})
kind = np.array([i.startswith("coco:") for i in ids])
for name, v in (("lin", lin), ("dist", dist)):
    c = (v * s2local).sum(1)
    metrics[f"{name}_cos_memes"] = float(c[~kind].mean())
    metrics[f"{name}_cos_photos"] = float(c[kind].mean())
print("METRICS", json.dumps(metrics), flush=True)
np.savez("/content/r2-out.npz", ids=np.array(ids), s2local=s2local, lin=lin.astype(np.float32), dist=dist)
json.dump(metrics, open("/content/metrics.json", "w"))
torch.save({"student": student.state_dict(), "head": head.state_dict()}, "/content/student.pt")
sh("cd /content && tar czf r2-out.tgz r2-out.npz metrics.json student.pt")
print("R2_DONE", f"{time.time() - T0:.0f}s", flush=True)

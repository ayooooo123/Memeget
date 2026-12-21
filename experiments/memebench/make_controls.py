"""Control candidates for MemeBench calibration, in the candidate format (ids, image) that build_fixture --image-vecs reads.

  make_controls.py HALF DATA OUTDIR

stock.npz      stock S2 vectors (A/A control: must tie exactly)
shuffled.npz   stock vectors permuted across items (broken control: must fail)
noise98.npz    stock + isotropic noise, mean cosine to stock about 0.98 (sensitivity)
noise95.npz    same, about 0.95
"""
import sys
from pathlib import Path

import numpy as np

from build_fixture import half_rows


def main():
    half, data, outdir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    outdir.mkdir(parents=True, exist_ok=True)
    memes, coco, photos = half_rows(half, data)
    with np.load(data / "features.npz", allow_pickle=True) as z:
        feat_ids, feat_x = z["ids"], z["X"]
    row = {str(i): n for n, i in enumerate(feat_ids)}
    ids = [r["id"] for r in memes] + [f"coco:{int(coco['ids'][i])}" for i in photos]
    X = np.concatenate([feat_x[[row[r["id"]] for r in memes]], coco["image"][photos]]).astype(np.float32)
    rng = np.random.default_rng(0)
    np.savez(outdir / "stock.npz", ids=np.array(ids), image=X)
    np.savez(outdir / "shuffled.npz", ids=np.array(ids), image=X[rng.permutation(len(X))])
    for name, target in (("noise98", 0.98), ("noise95", 0.95)):
        # For unit x and noise n ~ N(0, s^2 I_d): cos(x, x+n) ~ 1/sqrt(1 + d s^2).
        s = np.sqrt((1 / target**2 - 1) / X.shape[1])
        Y = X + rng.normal(0, s, X.shape).astype(np.float32)
        Y /= np.linalg.norm(Y, axis=1, keepdims=True)
        print(name, "mean cos", float((X * Y).sum(1).mean()))
        np.savez(outdir / f"{name}.npz", ids=np.array(ids), image=Y)
    print(half, len(ids))


if __name__ == "__main__":
    main()

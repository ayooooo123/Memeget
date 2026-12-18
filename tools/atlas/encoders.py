"""Image/text encoders for Meme Atlas plus a resumable sqlite embedding cache.

Heavy deps (torch, open_clip, transformers, torchvision, PIL) are imported lazily inside
constructors/methods so importing this module stays cheap and torch-free.
Threads: ATLAS_THREADS (default 2). Device: CPU unless ATLAS_DEVICE is set.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import numpy as np

CACHE_HOME = Path.home() / ".cache" / "memeget-atlas"
SSCD_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"
# Pinned on first download (2026-12-18); upstream publishes no checksum, so this guards repeatability, not origin.
SSCD_SHA256 = "9f26bd4c848cc19b73d2ae92eea6e04886f61a7b764ceb7a13aeee62e6a6db56"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Encoder(Protocol):
    name: str
    dim: int
    has_text: bool

    def embed_images(self, paths: Sequence[str], batch: int = 32) -> tuple[np.ndarray, list[int]]: ...

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray: ...


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization to float32; all-zero rows stay zero."""
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return (x / n).astype(np.float32, copy=False)


def _torch_setup():
    import torch

    torch.set_num_threads(int(os.environ.get("ATLAS_THREADS", "2")))
    return torch, torch.device(os.environ.get("ATLAS_DEVICE", "cpu"))


def _decode_errors() -> tuple[type[BaseException], ...]:
    from PIL import Image

    return (OSError, ValueError, SyntaxError, Image.DecompressionBombError)


def _open_rgb(path: str):
    from PIL import Image

    with Image.open(path) as im:
        return im.convert("RGB")


class _TorchEncoder:
    """Shared batching/decoding loop; subclasses set name/dim/has_text and implement
    `_prep(img) -> tensor[C,H,W]` and `_encode(batch tensor) -> tensor[B,D]`."""

    name: str
    dim: int
    has_text: bool = False

    def __init__(self) -> None:
        self.torch, self.device = _torch_setup()

    def _prep(self, img: Any) -> Any:
        raise NotImplementedError

    def _encode(self, x: Any) -> Any:
        raise NotImplementedError

    def _flush(self, tensors: list, idx: list[int], out: dict[int, np.ndarray]) -> None:
        # Bucket by shape: most encoders crop to a fixed size, SSCD keeps aspect ratio.
        buckets: dict[tuple, list[int]] = {}
        for j, t in enumerate(tensors):
            buckets.setdefault(tuple(t.shape), []).append(j)
        for js in buckets.values():
            x = self.torch.stack([tensors[j] for j in js]).to(self.device)
            e = self._encode(x).float().cpu().numpy()
            if e.shape[1] != self.dim:
                raise ValueError(f"{self.name}: model returned dim {e.shape[1]}, expected {self.dim}")
            for j, row in zip(js, e):
                out[idx[j]] = row

    def embed_images(self, paths: Sequence[str], batch: int = 32) -> tuple[np.ndarray, list[int]]:
        errors = _decode_errors()
        out: dict[int, np.ndarray] = {}
        tensors: list = []
        idx: list[int] = []
        with self.torch.inference_mode():
            for i, p in enumerate(paths):
                try:
                    tensors.append(self._prep(_open_rgb(p)))
                except errors:
                    continue
                idx.append(i)
                if len(tensors) >= batch:
                    self._flush(tensors, idx, out)
                    tensors, idx = [], []
            if tensors:
                self._flush(tensors, idx, out)
        kept = sorted(out)
        if not kept:
            return np.zeros((0, self.dim), dtype=np.float32), []
        return l2_normalize(np.stack([out[i] for i in kept])), kept

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError(f"{self.name} has no text tower")


def _reparameterize(model: Any) -> Any:
    """Fold MobileOne-style reparameterizable branches for inference, if a helper exists."""
    fn = None
    try:
        import open_clip.model as ocm

        fn = getattr(ocm, "reparameterize_model", None)
    except ImportError:
        pass
    if fn is None:
        for mod in ("timm.utils", "timm.models"):
            try:
                fn = getattr(__import__(mod, fromlist=["reparameterize_model"]), "reparameterize_model", None)
            except ImportError:
                fn = None
            if fn is not None:
                break
    return fn(model) if fn is not None else model


class _OpenClipEncoder(_TorchEncoder):
    has_text = True
    model_name: str
    pretrained: str
    reparam: bool = False

    def __init__(self) -> None:
        super().__init__()
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(self.model_name, pretrained=self.pretrained)
        model.eval()
        if self.reparam:
            model = _reparameterize(model)
        self.model = model.to(self.device).eval()
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(self.model_name)

    def _prep(self, img: Any) -> Any:
        return self.preprocess(img)

    def _encode(self, x: Any) -> Any:
        return self.model.encode_image(x)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        chunks = []
        with self.torch.inference_mode():
            for i in range(0, len(texts), 256):
                toks = self.tokenizer(texts[i : i + 256]).to(self.device)
                chunks.append(self.model.encode_text(toks).float().cpu().numpy())
        return l2_normalize(np.concatenate(chunks))


class MobileClipS2(_OpenClipEncoder):
    # The app runs the ExecuTorch export of this model; open_clip is the reference
    # implementation used for relative comparisons between encoders here.
    name = "mobileclip_s2"
    dim = 512
    model_name = "MobileCLIP-S2"
    pretrained = "datacompdr"
    reparam = True


class MobileClip2S2(_OpenClipEncoder):
    # MobileCLIP2 (Aug 2025); requires open_clip_torch>=3.x.
    name = "mobileclip2_s2"
    dim = 512
    model_name = "MobileCLIP2-S2"
    pretrained = "dfndr2b"
    reparam = True


class Siglip2B16(_OpenClipEncoder):
    name = "siglip2_b16_256"
    dim = 768
    model_name = "ViT-B-16-SigLIP2-256"
    pretrained = "webli"


class DinoV2Small(_TorchEncoder):
    name = "dinov2_s"
    dim = 384
    hf_id = "facebook/dinov2-small"

    def __init__(self) -> None:
        super().__init__()
        from transformers import AutoImageProcessor, AutoModel

        self.processor = AutoImageProcessor.from_pretrained(self.hf_id)
        self.model = AutoModel.from_pretrained(self.hf_id).to(self.device).eval()

    def _prep(self, img: Any) -> Any:
        return self.processor(images=img, return_tensors="pt")["pixel_values"][0]

    def _encode(self, x: Any) -> Any:
        return self.model(pixel_values=x).last_hidden_state[:, 0]


def _sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download_once(url: str, dest: Path, sha256: str) -> Path:
    """Download `url` to `dest` once; refuse any file, cached or new, whose SHA-256 differs from `sha256`."""
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=dest.name, suffix=".part")
        os.close(fd)
        try:
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dest)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    got = _sha256(dest)
    if got != sha256:
        raise ValueError(f"{dest} has SHA-256 {got}, expected {sha256}; delete it and download again")
    return dest


class Sscd(_TorchEncoder):
    name = "sscd"
    dim = 512

    def __init__(self) -> None:
        super().__init__()
        from torchvision import transforms

        weights = _download_once(SSCD_URL, CACHE_HOME / "sscd_disc_mixup.torchscript.pt", SSCD_SHA256)
        self.model = self.torch.jit.load(str(weights), map_location=self.device).eval()
        # SSCD README "small_288": short side to 288, aspect ratio kept.
        self.transform = transforms.Compose(
            [
                transforms.Resize(288),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    def _prep(self, img: Any) -> Any:
        return self.transform(img)

    def _encode(self, x: Any) -> Any:
        return self.model(x)


REGISTRY: dict[str, Callable[[], Encoder]] = {
    "mobileclip_s2": MobileClipS2,
    "mobileclip2_s2": MobileClip2S2,
    "siglip2_b16_256": Siglip2B16,
    "dinov2_s": DinoV2Small,
    "sscd": Sscd,
}


def get(name: str) -> Encoder:
    try:
        factory = REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown encoder {name!r}; available: {', '.join(sorted(REGISTRY))}") from None
    return factory()


def _cache_key(path: str) -> str | None:
    ap = os.path.abspath(path)
    try:
        st = os.stat(ap)
    except OSError:
        return None
    return f"{ap}|{st.st_size}|{st.st_mtime_ns}"


def _decode_vec(blob: bytes | None, dim: int, key: str) -> np.ndarray | None:
    if blob is None:
        return None
    if len(blob) != dim * 4:
        raise ValueError(f"cached vector for {key!r} has {len(blob) // 4} floats, expected {dim}")
    return np.frombuffer(blob, dtype=np.float32)


def cached_image_embeddings(
    encoder: Encoder, paths: Sequence[str], cache_dir: Path, batch: int = 32
) -> tuple[np.ndarray, list[int]]:
    """Same contract as `embed_images`, backed by sqlite at cache_dir/<name>.sqlite.

    Rows are keyed by "abspath|size|mtime_ns"; a NULL vec records a failed decode.
    Only misses are embedded, committed per batch so an interrupted run resumes.
    Paths that cannot be stat'ed are skipped and not cached.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    keys = [_cache_key(p) for p in paths]
    found: dict[str, np.ndarray | None] = {}
    con = sqlite3.connect(cache_dir / f"{encoder.name}.sqlite")
    try:
        con.execute("CREATE TABLE IF NOT EXISTS emb(key TEXT PRIMARY KEY, vec BLOB)")
        uniq = list(dict.fromkeys(k for k in keys if k is not None))
        for i in range(0, len(uniq), 500):
            chunk = uniq[i : i + 500]
            q = f"SELECT key, vec FROM emb WHERE key IN ({','.join('?' * len(chunk))})"
            for key, blob in con.execute(q, chunk):
                found[key] = _decode_vec(blob, encoder.dim, key)

        misses = [k for k in uniq if k not in found]
        miss_paths = [k.rsplit("|", 2)[0] for k in misses]
        for i in range(0, len(misses), batch):
            mk, mp = misses[i : i + batch], miss_paths[i : i + batch]
            vecs, kept = encoder.embed_images(mp, batch=batch)
            vecs = np.asarray(vecs, dtype=np.float32)
            if len(kept) and vecs.shape[1] != encoder.dim:
                raise ValueError(f"{encoder.name}: got dim {vecs.shape[1]}, expected {encoder.dim}")
            got = {mk[j]: vecs[r] for r, j in enumerate(kept)}
            rows = []
            for k in mk:
                v = got.get(k)
                found[k] = v
                rows.append((k, None if v is None else np.ascontiguousarray(v, dtype=np.float32).tobytes()))
            con.executemany("INSERT OR REPLACE INTO emb(key, vec) VALUES (?, ?)", rows)
            con.commit()
    finally:
        con.close()

    kept_idx = [i for i, k in enumerate(keys) if k is not None and found.get(k) is not None]
    if not kept_idx:
        return np.zeros((0, encoder.dim), dtype=np.float32), []
    return np.stack([found[keys[i]] for i in kept_idx]).astype(np.float32, copy=False), kept_idx

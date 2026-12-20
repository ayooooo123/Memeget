import hashlib
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import encoders


class FakeEncoder:
    """Deterministic vectors from file bytes; files whose bytes start with b"BAD" are undecodable."""

    has_text = False

    def __init__(self, name: str = "fake", dim: int = 8) -> None:
        self.name = name
        self.dim = dim
        self.embedded: list[str] = []

    def embed_images(self, paths, batch=32):
        rows, kept = [], []
        for i, p in enumerate(paths):
            self.embedded.append(p)
            data = Path(p).read_bytes()
            if data.startswith(b"BAD"):
                continue
            seed = int.from_bytes(hashlib.sha1(data).digest()[:8], "little")
            rows.append(np.random.default_rng(seed).standard_normal(self.dim))
            kept.append(i)
        vecs = np.stack(rows) if rows else np.zeros((0, self.dim))
        return encoders.l2_normalize(vecs), kept

    def embed_texts(self, texts):
        raise NotImplementedError


@pytest.fixture
def files(tmp_path):
    paths = []
    for i, data in enumerate([b"alpha", b"BAD bytes", b"gamma", b"delta", b"epsilon"]):
        p = tmp_path / f"img{i}.bin"
        p.write_bytes(data)
        paths.append(str(p))
    return paths


def test_cache_hits_order_and_failures(tmp_path, files):
    cache = tmp_path / "cache"
    enc = FakeEncoder()
    vecs, kept = encoders.cached_image_embeddings(enc, files, cache, batch=2)
    assert kept == [0, 2, 3, 4]
    assert len(enc.embedded) == 5
    direct, direct_kept = FakeEncoder().embed_images(files)
    assert direct_kept == kept
    np.testing.assert_allclose(vecs, direct, rtol=1e-6)
    assert vecs.dtype == np.float32

    enc2 = FakeEncoder()
    vecs2, kept2 = encoders.cached_image_embeddings(enc2, files, cache, batch=2)
    assert enc2.embedded == []  # failures cached too
    assert kept2 == kept
    np.testing.assert_array_equal(vecs2, vecs)

    rev = list(reversed(files))
    vecs3, kept3 = encoders.cached_image_embeddings(enc2, rev, cache)
    assert kept3 == [0, 1, 2, 4]
    np.testing.assert_array_equal(vecs3, vecs[::-1])

    with sqlite3.connect(cache / "fake.sqlite") as con:
        nulls = con.execute("SELECT COUNT(*) FROM emb WHERE vec IS NULL").fetchone()[0]
    assert nulls == 1


def test_changed_mtime_reembeds(tmp_path, files):
    cache = tmp_path / "cache"
    encoders.cached_image_embeddings(FakeEncoder(), files, cache)
    st = os.stat(files[2])
    os.utime(files[2], ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    enc = FakeEncoder()
    _, kept = encoders.cached_image_embeddings(enc, files, cache)
    assert enc.embedded == [os.path.abspath(files[2])]
    assert kept == [0, 2, 3, 4]


def test_missing_file_skipped(tmp_path, files):
    enc = FakeEncoder()
    paths = files[:1] + [str(tmp_path / "nope.bin")] + files[2:3]
    vecs, kept = encoders.cached_image_embeddings(enc, paths, tmp_path / "cache")
    assert kept == [0, 2]
    assert vecs.shape == (2, 8)


def test_dim_mismatch_raises(tmp_path, files):
    cache = tmp_path / "cache"
    encoders.cached_image_embeddings(FakeEncoder(dim=8), files, cache)
    with pytest.raises(ValueError):
        encoders.cached_image_embeddings(FakeEncoder(dim=16), files, cache)


def test_empty_paths(tmp_path):
    vecs, kept = encoders.cached_image_embeddings(FakeEncoder(), [], tmp_path / "cache")
    assert vecs.shape == (0, 8) and kept == []


def test_get_unknown_lists_names():
    with pytest.raises(KeyError) as exc:
        encoders.get("nope")
    for name in encoders.REGISTRY:
        assert name in str(exc.value)


def test_registry_keys():
    assert set(encoders.REGISTRY) == {"mobileclip_s2", "mobileclip2_s2", "siglip2_b16_256", "dinov2_s", "sscd"}


def test_l2_normalize():
    x = np.array([[3.0, 4.0], [0.0, 0.0], [-1.0, 0.0]])
    y = encoders.l2_normalize(x)
    assert y.dtype == np.float32
    np.testing.assert_allclose(y, [[0.6, 0.8], [0.0, 0.0], [-1.0, 0.0]], rtol=1e-6)


def test_import_does_not_load_torch():
    code = "import sys, encoders; assert 'torch' not in sys.modules, 'torch imported'"
    env = dict(os.environ, PYTHONPATH=str(Path(encoders.__file__).parent))
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

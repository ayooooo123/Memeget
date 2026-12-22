import json

import numpy as np
from PIL import Image

import common
import index_corpus


def test_index_corpus_keeps_sha_for_unreadable_image(tmp_path):
    good = tmp_path / "good.png"
    bad = tmp_path / "bad.png"
    rng = np.random.default_rng(7)
    Image.fromarray(rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8), "RGB").save(good)
    bad.write_text("not an image", encoding="utf-8")
    manifest = tmp_path / "manifest.jsonl"
    common.dump_jsonl(
        manifest,
        [
            {"id": "good:1", "path": str(good)},
            {"id": "bad:1", "path": str(bad)},
        ],
    )
    out_sha = tmp_path / "sha.tsv"
    out_phash = tmp_path / "phash.tsv"
    rc = index_corpus.main([
        "--train-manifest", str(manifest),
        "--out-sha", str(out_sha),
        "--out-phash", str(out_phash),
        "--workers", "1",
    ])
    assert rc == 0
    sha_lines = [line for line in out_sha.read_text().splitlines() if line]
    phash_lines = [line for line in out_phash.read_text().splitlines() if line]
    assert len(sha_lines) == 2
    assert len(phash_lines) == 1
    sha_values = {line.split("\t")[0] for line in sha_lines}
    assert common.sha256_file(good) in sha_values
    assert common.sha256_file(bad) in sha_values
    assert phash_lines[0].endswith("\tgood:1")

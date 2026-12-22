import struct
from pathlib import Path

import numpy as np

import baseline


def test_rank_from_scores_orders_top5_and_maps_work():
    labels = ["Alpha", "Beta", "Gamma"]
    label_vecs = np.eye(3, dtype=np.float32)
    image_vecs = np.array([[0.1, 0.9, 0.2], [0.8, 0.1, 0.1]], dtype=np.float32)
    preds = baseline.rank_from_scores(
        ["a", "b"], labels, image_vecs, label_vecs, card_work_names={"alpha": "Alpha Work"}, k=2
    )
    assert preds[0]["top_entities"][0] == {"name": "Beta", "score": 0.9}
    assert preds[0]["top_entities"][1]["name"] == "Gamma"
    assert preds[0]["confidence"] == 0.9
    assert preds[0]["top_work"] is None
    assert preds[0]["top_realms"] == []
    assert preds[1]["top_entities"][0]["name"] == "Alpha"
    assert preds[1]["top_work"] == "Alpha Work"


def test_v2_card_index_expands_realms_and_populates_predictions(tmp_path):
    import json

    path = tmp_path / "cards.json"
    path.write_text(json.dumps({
        "format": "memeget-atlas-cards",
        "version": 2,
        "entities": [{
            "id": "wikidata:Q1", "name": "Gavin Belson", "aliases": ["Gav"],
            "kind": "character", "realms": ["realm:tech"],
        }],
        "realms": {
            "realm:tech": {"name": "Technology", "aliases": ["tech"], "parents": ["realm:science"]},
            "realm:science": {"name": "Science", "aliases": [], "parents": []},
        },
    }), encoding="utf-8")
    work_names, index = baseline.load_card_index(path)
    assert work_names == {}
    info = index["gav"]
    assert info["realm_words"][:2] == ["technology", "tech"]
    assert "science" in info["realm_words"]
    preds = baseline.rank_from_scores(
        ["x"], ["Gav"], np.ones((1, 1), dtype=np.float32), np.ones((1, 1), dtype=np.float32),
        card_work_names=work_names, k=1, card_index=index,
    )
    assert preds[0]["top_realms"][:2] == ["technology", "tech"]


def test_decode_open_vocab_roundtrip(tmp_path):
    path = Path(tmp_path) / "vocab.bin"
    labels = ["first label", "second"]
    cats = ["person", "format"]
    ents = [1, 0]
    means = [0.5, 0.25]
    stds = [0.2, 0.1]
    hyb = np.zeros((2, baseline.DIM), dtype=np.float32)
    hyb[0, :4] = [1, 0, 0, 0]
    hyb[1, :4] = [0, 1, 0, 0]
    stk = np.zeros((2, baseline.DIM), dtype=np.float32)
    stk[0, :4] = [0.1, 0.2, 0.3, 0.4]
    stk[1, :4] = [0.4, 0.3, 0.2, 0.1]
    chunks = [struct.pack(">III", baseline.MAGIC, 1, 2)]
    for i in range(2):
        lb = labels[i].encode("utf-8")
        cb = cats[i].encode("utf-8")
        chunks.append(struct.pack(">HHBff", len(lb), len(cb), ents[i], means[i], stds[i]))
        chunks.append(lb + cb)
        chunks.append(hyb[i].astype(">f2").tobytes())
        chunks.append(stk[i].astype(">f2").tobytes())
    path.write_bytes(b"".join(chunks))
    out = baseline.decode_open_vocab(path)
    assert out["labels"] == labels
    assert out["categories"] == cats
    assert out["entities"].tolist() == [True, False]
    assert np.allclose(out["means"], means)
    assert np.allclose(out["hybrid"], hyb, atol=1e-3)
    assert np.allclose(out["stock"], stk, atol=1e-3)

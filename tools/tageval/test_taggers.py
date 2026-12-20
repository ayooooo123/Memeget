import argparse
import json

import numpy as np
import pytest

from taggers import (candidate_labels, load_prompt_map, parse_root_map, predict_from_scores, prompt_for,
                     remap_path)

NEG = -np.inf


def test_predict_orders_by_score_and_caps_at_k():
    scores = np.array([[0.1, 0.9, 0.5, 0.7]], dtype=np.float32)
    rows = predict_from_scores(scores, ["a", "b", "c", "d"], ["src:1"], k=3)
    assert rows[0]["id"] == "src:1"
    assert [t[0] for t in rows[0]["tags"]] == ["b", "d", "c"]
    assert rows[0]["tags"][0][1] == pytest.approx(0.9)
    assert all(isinstance(t[1], float) for t in rows[0]["tags"])


def test_predict_abstains_on_non_finite():
    scores = np.array([[NEG, NEG, NEG], [NEG, 0.2, NEG], [np.nan, 0.3, 0.1]], dtype=np.float32)
    rows = predict_from_scores(scores, ["a", "b", "c"], ["s:1", "s:2", "s:3"], k=5)
    assert rows[0]["tags"] == []
    assert [t[0] for t in rows[1]["tags"]] == ["b"]
    assert [t[0] for t in rows[2]["tags"]] == ["b", "c"]


def test_predict_ties_break_by_label_index():
    scores = np.array([[0.5, 0.5, 0.9, 0.5]], dtype=np.float32)
    rows = predict_from_scores(scores, ["a", "b", "c", "d"], ["s:1"], k=2)
    assert [t[0] for t in rows[0]["tags"]] == ["c", "a"]


def test_predict_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        predict_from_scores(np.zeros((2, 3)), ["a", "b", "c"], ["s:1"], k=1)


def test_root_map_rewrites_whole_prefix_only():
    maps = [parse_root_map("/data/old/=/mnt/new"), parse_root_map("/data=/other")]
    assert remap_path("/data/old/x/1.jpg", maps) == "/mnt/new/x/1.jpg"
    assert remap_path("/data/older/1.jpg", maps) == "/other/older/1.jpg"
    assert remap_path("/elsewhere/1.jpg", maps) == "/elsewhere/1.jpg"
    with pytest.raises(argparse.ArgumentTypeError):
        parse_root_map("no-separator")


def test_prompt_uses_app_prompt_when_normalized_label_matches(tmp_path):
    path = tmp_path / "label-prompts.json"
    path.write_text(json.dumps({"labels": [
        {"label": "Sample Frog", "prompt": "a sample frog meme", "category": "character", "associations": []},
        {"label": "Empty", "prompt": "", "category": "topic", "associations": []},
    ], "anchors": []}))
    prompt_map = load_prompt_map(path)
    assert prompt_for("sample frog", prompt_map) == "a sample frog meme"
    assert prompt_for("#Sample_Frog", prompt_map) == "a sample frog meme"
    assert prompt_for("empty", prompt_map) == "a meme of empty"
    assert prompt_for("unknown thing", prompt_map) == "a meme of unknown thing"


def test_candidate_labels_skip_meta():
    vocab = {"labels": [{"label": "cat", "flags": []}, {"label": "featured", "flags": ["meta"]},
                        {"label": "dog"}]}
    assert candidate_labels(vocab) == ["cat", "dog"]


@pytest.mark.parametrize("arch,hidden", [("linear", None), ("mlp", 16)])
def test_head_scores_load_saved_heads(tmp_path, arch, hidden):
    torch = pytest.importorskip("torch")
    from colab_train_head import build_head, save_head
    from taggers import _head_scores

    torch.manual_seed(0)
    model = build_head(8, 3, arch, hidden or 0).eval()
    save_head(tmp_path, model, {"labels": ["a", "b", "c"], "encoder": "enc", "dim": 8, "arch": arch, "hidden": hidden})
    q = np.random.default_rng(0).standard_normal((4, 8)).astype(np.float32)
    scores, names = _head_scores(tmp_path, q, "enc")
    with torch.no_grad():
        want = torch.sigmoid(model(torch.from_numpy(q))).numpy()
    assert names == ["a", "b", "c"]
    np.testing.assert_allclose(scores, want, rtol=1e-6)
    with pytest.raises(SystemExit):
        _head_scores(tmp_path, q, "other")

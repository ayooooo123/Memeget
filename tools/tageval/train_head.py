"""Train a multi-label tag head on frozen image features (contract section 5); CPU by default.

    python train_head.py --features features.npz --tags manifest.jsonl --vocab OUT/vocab.json --out HEAD_DIR \
        [--arch linear|mlp] [--device cpu|cuda|mps|auto] [--predict-split test] [--k 10]

Writes HEAD_DIR/head.pt (state_dict), HEAD_DIR/head.json ({labels, encoder, dim, arch, hidden, metrics:{val_map,
epochs, best_epoch}}) and HEAD_DIR/predictions.jsonl (contract section 2) for --predict-split.
The training core lives in colab_train_head.py so the identical code runs as a single uploaded file on Colab.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from colab_train_head import (  # noqa: E402
    asl_loss,
    average_precision,
    build_head,
    label_matrix,
    load_features,
    load_head,
    load_tags,
    load_vocab_labels,
    macro_map,
    predict_rows,
    save_head,
    train,
    write_predictions,
)
from colab_train_head import main as _main  # noqa: E402

__all__ = [
    "asl_loss", "average_precision", "build_head", "label_matrix", "load_features", "load_head", "load_tags",
    "load_vocab_labels", "macro_map", "predict_rows", "save_head", "train", "write_predictions", "main",
]


def main(argv=None) -> int:
    return _main(argv, default_device="cpu", colab=False)


if __name__ == "__main__":
    sys.exit(main())

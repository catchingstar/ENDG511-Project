"""Evaluate baseline GhostNet and save confusion matrix + JSON summary.

Uses the same preprocessing as ``train_baseline.py`` (resize + ImageNet normalize).

Example (from ``wildfire_ee_focus``)::

    python plot_baseline_confusion.py
    python plot_baseline_confusion.py --split test --out artifacts/confusion_baseline.png
    python plot_baseline_confusion.py --split test --out-json artifacts/baseline_eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from data.data_loader import default_dataset_root, make_loaders
from models.ghostnet_ee import build_standard_ghostnet
from training.eval_loop import evaluate_classifier


def main() -> None:
    ap = argparse.ArgumentParser(description="Baseline confusion matrix PNG.")
    ap.add_argument(
        "--weights",
        type=Path,
        default=_PKG / "weights" / "base_model_further.pth",
        help="Checkpoint from train_baseline.py",
    )
    ap.add_argument("--data-root", type=Path, default=None, help="Dataset root (default: data_loader default).")
    ap.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="Validation split from train/val, or held-out test/ folder.",
    )
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--input-size", type=int, default=224)
    ap.add_argument(
        "--out",
        type=Path,
        default=_PKG / "artifacts" / "confusion_baseline_further.png",
        help="Output PNG path.",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=_PKG / "artifacts" / "baseline_eval.json",
        help="Output JSON summary (compatible with comparision_plots baseline loader).",
    )
    args = ap.parse_args()

    root = args.data_root.resolve() if args.data_root else default_dataset_root()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _train_loader, val_loader, test_loader = make_loaders(
        path=root,
        batch_size=int(args.batch_size),
        num_workers=0,
        input_size=int(args.input_size),
    )
    loader = val_loader if args.split == "val" else test_loader

    w = args.weights.resolve()
    if not w.is_file():
        raise FileNotFoundError(f"Missing weights: {w}")

    model = build_standard_ghostnet(num_classes=2, pretrained=False).to(device)
    model.load_state_dict(torch.load(w, map_location=device, weights_only=False))

    metrics = evaluate_classifier(model, loader, device)
    cm = np.array(metrics["confusion"], dtype=np.float64)
    # [[tn, fp], [fn, tp]]  rows=true (clear, fire), cols=pred (clear, fire)
    labels_true = ["True: Clear (0)", "True: Fire (1)"]
    labels_pred = ["Pred: Clear (0)", "Pred: Fire (1)"]

    args.out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels_pred, rotation=15, ha="right")
    ax.set_yticklabels(labels_true)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True label")

    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, int(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black", fontsize=14)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    title = (
        f"Baseline confusion  split={args.split}  acc={metrics['val_acc']:.4f}  "
        f"loss={metrics['val_loss']:.4f}  n={metrics['n_samples']}"
    )
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    plt.close(fig)

    summary = {
        "weights": str(w),
        "data_root": str(root),
        "model": "baseline_ghostnet",
        "splits": {
            args.split: {
                "baseline": metrics,
            }
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"data_root={root}")
    print(f"weights={w}")
    print(f"metrics: {metrics}")
    print(f"saved: {args.out.resolve()}")
    print(f"saved json: {args.out_json.resolve()}")


if __name__ == "__main__":
    main()

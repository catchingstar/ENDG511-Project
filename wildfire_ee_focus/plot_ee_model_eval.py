"""Evaluate and plot metrics for the early-exit model saved by ``train_early_exit.py``.

Runs three evaluations on val and/or test split(s), matching training preprocessing:

1. **Glance / EE only** — ``exit1(glance_backbone(x))`` (early-exit head alone).
2. **Final only** — deep path logits (same as :func:`training.eval_loop.evaluate_ee_parts_final_only`).
3. **Routed** — :func:`training.eval_loop.evaluate_ee_threshold` (early exit vs deep focus by ``ee_threshold``).

Writes:

- ``artifacts/ee_model_eval.png`` — confusion matrices + bar chart of accuracies / exit rate.
- ``artifacts/ee_model_eval.json`` — numeric summary.

Example::

    python plot_ee_model_eval.py
    python plot_ee_model_eval.py --weights weights/final_ee_model.pt --split test
    python plot_ee_model_eval.py --split both --tau 0.65
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from data.data_loader import default_dataset_root, make_loaders
from models.ghostnet_ee import build_active_ghost_net_parts, ee_parts_build_kwargs_from_config
from training.eval_loop import evaluate_ee_parts_final_only, evaluate_ee_threshold


def _load_ee_parts(weights: Path, device: torch.device) -> tuple[dict, dict[str, Any]]:
    ckpt = torch.load(weights, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected dict checkpoint, got {type(ckpt)}")
    cfg = ckpt.get("config") or {}
    parts = build_active_ghost_net_parts(
        num_classes=2,
        pretrained=True,
        **ee_parts_build_kwargs_from_config(cfg),
    )
    for name, module in parts.items():
        if isinstance(module, nn.Module) and name in ckpt and isinstance(ckpt[name], dict):
            module.load_state_dict(ckpt[name], strict=True)
        elif isinstance(module, nn.Module):
            module.to(device)
    for v in parts.values():
        if isinstance(v, nn.Module):
            v.to(device)
            v.eval()
    return parts, cfg


@torch.no_grad()
def evaluate_ee_glance_only(parts: dict, loader, device: torch.device) -> dict:
    """Binary metrics using only ``exit1`` after ``glance_backbone``."""
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    n = 0
    correct = 0
    total = 0
    tn = fp = fn = tp = 0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        feat = parts["glance_backbone"](imgs)
        logits = parts["exit1"](feat)
        loss = criterion(logits, labels)
        total_loss += float(loss.item()) * imgs.size(0)
        n += imgs.size(0)
        pred = torch.argmax(logits, dim=1)
        correct += int((pred == labels).sum().item())
        total += imgs.size(0)
        for p_i, t in zip(pred.tolist(), labels.tolist()):
            if t == 0 and p_i == 0:
                tn += 1
            elif t == 0 and p_i == 1:
                fp += 1
            elif t == 1 and p_i == 0:
                fn += 1
            else:
                tp += 1
    return {
        "val_loss": total_loss / max(n, 1),
        "val_acc": correct / max(total, 1),
        "confusion": [[tn, fp], [fn, tp]],
        "n_samples": total,
    }


def _plot_confusion(ax, cm: np.ndarray, title: str) -> None:
    im = ax.imshow(cm, interpolation="nearest", cmap="Greens", vmin=0)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Clear", "Pred Fire"], rotation=20, ha="right")
    ax.set_yticklabels(["True Clear", "True Fire"])
    for (i, j), v in np.ndenumerate(cm):
        ax.text(
            j,
            i,
            int(v),
            ha="center",
            va="center",
            color="white" if v > (cm.max() / 2 + 1e-6) else "black",
            fontsize=12,
        )
    ax.set_title(title, fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def main() -> None:
    ap = argparse.ArgumentParser(description="EE model eval + confusion plots (post train_early_exit).")
    ap.add_argument(
        "--weights",
        type=Path,
        default=_PKG / "weights" / "final_ee_model_deep_recovered_3.pt",
        help="Checkpoint written by train_early_exit.py",
    )
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--input-size", type=int, default=None)
    ap.add_argument(
        "--split",
        choices=("val", "test", "both"),
        default="both",
        help="Which split(s) to evaluate.",
    )
    ap.add_argument(
        "--tau",
        type=float,
        default=None,
        help="Override EE routing threshold (default: from checkpoint config).",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=_PKG / "artifacts" / "ee_model_eval_deep_recovered_3.json",
    )
    ap.add_argument(
        "--out-png",
        type=Path,
        default=_PKG / "artifacts" / "ee_model_eval_deep_recovered_3.png",
    )
    args = ap.parse_args()

    root = args.data_root.resolve() if args.data_root else default_dataset_root()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = args.weights.resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {weights}")

    parts, cfg = _load_ee_parts(weights, device)
    tau = float(args.tau) if args.tau is not None else float(cfg.get("ee_threshold", 0.7))
    input_size = int(args.input_size) if args.input_size is not None else int(cfg.get("input_size", 224))
    _train_loader, val_loader, test_loader = make_loaders(
        path=root,
        batch_size=int(args.batch_size),
        num_workers=0,
        input_size=input_size,
    )

    splits = ["val", "test"] if args.split == "both" else [args.split]
    summary: dict[str, Any] = {
        "weights": str(weights),
        "data_root": str(root),
        "tau": tau,
        "checkpoint_config": cfg,
        "splits": {},
    }

    n_split = len(splits)
    fig, axes = plt.subplots(n_split, 4, figsize=(14, 3.8 * n_split))
    if n_split == 1:
        axes = np.expand_dims(axes, axis=0)

    for si, split in enumerate(splits):
        loader = val_loader if split == "val" else test_loader
        m_glance = evaluate_ee_glance_only(parts, loader, device)
        m_final = evaluate_ee_parts_final_only(parts, loader, device)
        m_route = evaluate_ee_threshold(parts, loader, device, ee_threshold=tau)

        summary["splits"][split] = {
            "glance_only": m_glance,
            "final_only": m_final,
            "routed": m_route,
        }

        cm_g = np.array(m_glance["confusion"], dtype=float)
        cm_f = np.array(m_final["confusion"], dtype=float)
        cm_r = np.array(m_route["confusion"], dtype=float)

        row = axes[si]
        _plot_confusion(
            row[0],
            cm_g,
            f"{split} Glance (EE)\nacc={m_glance['val_acc']:.3f} loss={m_glance['val_loss']:.4f}",
        )
        _plot_confusion(
            row[1],
            cm_f,
            f"{split} Final (deep)\nacc={m_final['val_acc']:.3f} loss={m_final['val_loss']:.4f}",
        )
        _plot_confusion(
            row[2],
            cm_r,
            f"{split} Routed τ={tau:.2f}\nacc={m_route['val_acc']:.3f} exit={m_route['exit_rate']:.1%}",
        )

        ax_bar = row[3]
        names = ["Glance", "Final", "Routed"]
        accs = [m_glance["val_acc"], m_final["val_acc"], m_route["val_acc"]]
        bars = ax_bar.bar(names, accs, color=["#2ca02c", "#1f77b4", "#ff7f0e"])
        ax_bar.set_ylim(0, 1.05)
        ax_bar.set_ylabel("Accuracy")
        ax_bar.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
        for b, a in zip(bars, accs):
            ax_bar.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{a:.3f}", ha="center", fontsize=9)
        ax_bar.set_title(f"{split}: exit_rate={m_route['exit_rate']:.1%}  n={m_route['n_samples']}", fontsize=9)

    fig.suptitle(f"EE model eval  |  {weights.name}", fontsize=11, y=1.02)
    fig.tight_layout()
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Saved PNG: {args.out_png.resolve()}")
    print(f"Saved JSON: {args.out_json.resolve()}")


if __name__ == "__main__":
    main()

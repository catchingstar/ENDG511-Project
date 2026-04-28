"""Export top false positives/negatives for EE branch and deep/final path."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from data.data_loader import default_dataset_root, make_loaders
from models.ghostnet_ee import (
    build_active_ghost_net_parts,
    ee_parts_build_kwargs_from_config,
    forward_train_both_exits,
)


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
    for module in parts.values():
        if isinstance(module, nn.Module):
            module.to(device)
            module.eval()
    return parts, cfg


@torch.no_grad()
def _collect_errors(
    parts: dict,
    dataset,
    device: torch.device,
    *,
    crop_size: int,
) -> dict[str, list[dict[str, Any]]]:
    branch_fp: list[dict[str, Any]] = []
    branch_fn: list[dict[str, Any]] = []
    final_fp: list[dict[str, Any]] = []
    final_fn: list[dict[str, Any]] = []

    for i in range(len(dataset)):
        x, y = dataset[i]
        x = x.unsqueeze(0).to(device)
        y_true = int(y)
        path = str(dataset.paths[i])

        feat = parts["glance_backbone"](x)
        logits_branch = parts["exit1"](feat)
        p_branch = torch.softmax(logits_branch, dim=1).squeeze(0)
        pred_branch = int(torch.argmax(p_branch).item())
        p_branch_fire = float(p_branch[1].item())
        p_branch_clear = float(p_branch[0].item())

        _logits_ee, logits_final, _hm = forward_train_both_exits(
            parts, x, crop_size=crop_size, crop_mode="peak"
        )
        p_final = torch.softmax(logits_final, dim=1).squeeze(0)
        pred_final = int(torch.argmax(p_final).item())
        p_final_fire = float(p_final[1].item())
        p_final_clear = float(p_final[0].item())

        if y_true == 0 and pred_branch == 1:
            branch_fp.append(
                {
                    "index": i,
                    "path": path,
                    "true_label": y_true,
                    "pred_label": pred_branch,
                    "p_fire": p_branch_fire,
                    "p_clear": p_branch_clear,
                }
            )
        elif y_true == 1 and pred_branch == 0:
            branch_fn.append(
                {
                    "index": i,
                    "path": path,
                    "true_label": y_true,
                    "pred_label": pred_branch,
                    "p_fire": p_branch_fire,
                    "p_clear": p_branch_clear,
                }
            )

        if y_true == 0 and pred_final == 1:
            final_fp.append(
                {
                    "index": i,
                    "path": path,
                    "true_label": y_true,
                    "pred_label": pred_final,
                    "p_fire": p_final_fire,
                    "p_clear": p_final_clear,
                }
            )
        elif y_true == 1 and pred_final == 0:
            final_fn.append(
                {
                    "index": i,
                    "path": path,
                    "true_label": y_true,
                    "pred_label": pred_final,
                    "p_fire": p_final_fire,
                    "p_clear": p_final_clear,
                }
            )

    # Rank by confidence in the wrong class.
    branch_fp.sort(key=lambda d: d["p_fire"], reverse=True)
    branch_fn.sort(key=lambda d: d["p_clear"], reverse=True)
    final_fp.sort(key=lambda d: d["p_fire"], reverse=True)
    final_fn.sort(key=lambda d: d["p_clear"], reverse=True)

    return {
        "branch_false_positives": branch_fp,
        "branch_false_negatives": branch_fn,
        "final_false_positives": final_fp,
        "final_false_negatives": final_fn,
    }


def _top_k(errors: dict[str, list[dict[str, Any]]], k: int) -> dict[str, list[dict[str, Any]]]:
    return {name: rows[:k] for name, rows in errors.items()}


def _plot_grid(rows: list[dict[str, Any]], title: str, out_png: Path) -> None:
    n = len(rows)
    cols = 4
    r = max(1, math.ceil(n / cols))
    fig, axes = plt.subplots(r, cols, figsize=(4 * cols, 3.6 * r))
    if not isinstance(axes, (list, tuple)):
        axes = axes.flatten()  # numpy array
    else:
        axes = list(axes)
    axes = list(axes)

    for idx, ax in enumerate(axes):
        if idx >= n:
            ax.axis("off")
            continue
        row = rows[idx]
        with Image.open(row["path"]) as img:
            ax.imshow(img.convert("RGB"))
        ax.axis("off")
        ax.set_title(
            f"{Path(row['path']).name}\n"
            f"p_fire={row['p_fire']:.3f}  p_clear={row['p_clear']:.3f}",
            fontsize=8,
        )

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Export top false positives/negatives for branch and final paths."
    )
    ap.add_argument(
        "--weights",
        type=Path,
        default=_PKG / "weights" / "final_ee_model_deep_recovered_3.pt",
    )
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--input-size", type=int, default=None)
    ap.add_argument("--split", choices=("val", "test"), default="test")
    ap.add_argument("--crop-size", type=int, default=None)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument(
        "--out-json",
        type=Path,
        default=_PKG / "artifacts" / "top_errors_branch_final.json",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=_PKG / "artifacts" / "top_errors_branch_final",
    )
    args = ap.parse_args()

    root = args.data_root.resolve() if args.data_root else default_dataset_root()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = args.weights.resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {weights}")

    parts, cfg = _load_ee_parts(weights, device)
    input_size = int(args.input_size) if args.input_size is not None else int(cfg.get("input_size", 224))
    crop_size = int(args.crop_size) if args.crop_size is not None else int(cfg.get("crop_size", 96))
    _train_loader, val_loader, test_loader = make_loaders(
        path=root,
        batch_size=int(args.batch_size),
        num_workers=0,
        input_size=input_size,
    )
    loader = val_loader if args.split == "val" else test_loader
    ds = loader.dataset

    all_errors = _collect_errors(parts, ds, device, crop_size=crop_size)
    top = _top_k(all_errors, int(args.top_k))

    report = {
        "weights": str(weights),
        "data_root": str(root),
        "device": str(device),
        "split": args.split,
        "input_size": input_size,
        "crop_size": crop_size,
        "top_k": int(args.top_k),
        "totals": {k: len(v) for k, v in all_errors.items()},
        "top_errors": top,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _plot_grid(
        top["branch_false_positives"],
        f"Top {args.top_k} Branch False Positives ({args.split})",
        args.out_dir / "branch_false_positives.png",
    )
    _plot_grid(
        top["branch_false_negatives"],
        f"Top {args.top_k} Branch False Negatives ({args.split})",
        args.out_dir / "branch_false_negatives.png",
    )
    _plot_grid(
        top["final_false_positives"],
        f"Top {args.top_k} Final False Positives ({args.split})",
        args.out_dir / "final_false_positives.png",
    )
    _plot_grid(
        top["final_false_negatives"],
        f"Top {args.top_k} Final False Negatives ({args.split})",
        args.out_dir / "final_false_negatives.png",
    )

    print(json.dumps(report, indent=2))
    print(f"Saved JSON: {args.out_json.resolve()}")
    print(f"Saved image grids under: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()


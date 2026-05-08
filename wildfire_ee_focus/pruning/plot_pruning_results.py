"""Plot pruning sweep outputs: pareto, weight histogram, layer sparsity."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
import sys
from pathlib import Path

import torch
import torch.nn as nn

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from models.ghostnet_ee import build_active_ghost_net_parts, ee_parts_build_kwargs_from_config


def _load_summary(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _plot_pareto(rows: list[dict], out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    xs = [float(r.get("latency_ms", 0.0) or 0.0) for r in rows]
    ys = [float(r.get("top1_acc", 0.0) or 0.0) for r in rows]
    labels = [f"iter {int(r.get('iteration', -1))}" for r in rows]
    if not xs:
        return
    plt.figure(figsize=(7, 4.5))
    plt.scatter(xs, ys, s=80)
    for x, y, lb in zip(xs, ys, labels):
        plt.annotate(lb, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    plt.xlabel("Inference latency (ms)")
    plt.ylabel("Top-1 accuracy")
    plt.title("Pruning pareto frontier: accuracy vs latency")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "fig_pruning_pareto_acc_vs_latency.png", dpi=150)
    plt.close()


def _plot_layer_sparsity(last_row: dict, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    layer = last_row.get("layer_sparsity") or {}
    if not layer:
        return

    def block_label(layer_name: str) -> str:
        parts = layer_name.split(".")
        root = parts[0]
        if root == "ee_branch_backbone":
            ints = [p for p in parts[1:] if p.isdigit()]
            if len(ints) >= 2:
                return f"ee_b{ints[0]}_{ints[1]}"
            if len(ints) == 1:
                return f"ee_b{ints[0]}"
            return "ee_other"
        if root == "focus_backbone":
            ints = [p for p in parts[1:] if p.isdigit()]
            if len(ints) >= 3:
                return f"focus_s{ints[1]}_b{ints[2]}"
            if len(ints) >= 2:
                return f"focus_s{ints[0]}_b{ints[1]}"
            if len(ints) == 1:
                return f"focus_b{ints[0]}"
            return "focus_other"
        if root == "final_exit":
            return "final_exit"
        return root

    buckets: dict[str, list[float]] = defaultdict(list)
    for name, sp in layer.items():
        buckets[block_label(name)].append(float(sp) * 100.0)

    names = sorted(buckets.keys())
    vals = [sum(buckets[k]) / max(len(buckets[k]), 1) for k in names]
    plt.figure(figsize=(10, 4.8))
    plt.bar(range(len(names)), vals)
    plt.xticks(range(len(names)), names, rotation=35, ha="right")
    plt.ylabel("Zero weights (%)")
    plt.title("Block-wise sparsity (mean of layers in each block)")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "fig_pruning_layer_sparsity.png", dpi=150)
    plt.close()


def _iter_weight_tensors(parts: dict):
    for root in ("ee_branch_backbone", "focus_backbone", "final_exit"):
        m = parts.get(root)
        if not isinstance(m, nn.Module):
            continue
        for _name, sub_m in m.named_modules():
            if isinstance(sub_m, (nn.Conv2d, nn.Linear)):
                w = getattr(sub_m, "weight", None)
                if isinstance(w, torch.Tensor):
                    yield w.detach().float().view(-1).cpu()


def _load_parts_from_ckpt(path: Path) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = (ckpt.get("config") or {}) if isinstance(ckpt, dict) else {}
    parts = build_active_ghost_net_parts(
        num_classes=2,
        pretrained=True,
        **ee_parts_build_kwargs_from_config(cfg),
    )
    if isinstance(ckpt, dict):
        for name, module in parts.items():
            if isinstance(module, nn.Module) and name in ckpt:
                module.load_state_dict(ckpt[name], strict=True)
    return parts


def _plot_weight_histogram(before_ckpt: Path, after_ckpt: Path, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    before_parts = _load_parts_from_ckpt(before_ckpt)
    after_parts = _load_parts_from_ckpt(after_ckpt)
    before = torch.cat(list(_iter_weight_tensors(before_parts)))
    after = torch.cat(list(_iter_weight_tensors(after_parts)))
    plt.figure(figsize=(7, 4.5))
    bins = 120
    lo = float(min(before.min().item(), after.min().item()))
    hi = float(max(before.max().item(), after.max().item()))
    plt.hist(before.numpy(), bins=bins, alpha=0.45, range=(lo, hi), label="Before pruning")
    plt.hist(after.numpy(), bins=bins, alpha=0.45, range=(lo, hi), label="After pruning")
    plt.xlabel("Weight value")
    plt.ylabel("Count")
    plt.title("Weight distribution before vs after pruning")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fig_pruning_weight_hist_before_after.png", dpi=150)
    plt.close()


def main() -> None:
    default_summary = _PKG / "artifacts" / "pruning" / "default" / "summary.json"
    default_before_ckpt = _PKG / "weights" / "final_ee_model_further.pt"
    default_after_ckpt = _PKG / "weights" / "final_ee_model_pruned.pt"
    ap = argparse.ArgumentParser(description="Generate pruning diagnostics plots from summary and checkpoints.")
    ap.add_argument(
        "--summary",
        type=Path,
        default=default_summary,
        help=f"Path to summary.json from pruning sweep (default: {default_summary})",
    )
    ap.add_argument(
        "--before-checkpoint",
        type=Path,
        default=default_before_ckpt,
        help=f"Original unpruned checkpoint (default: {default_before_ckpt})",
    )
    ap.add_argument(
        "--after-checkpoint",
        type=Path,
        default=default_after_ckpt,
        help=f"Final pruned checkpoint (default: {default_after_ckpt})",
    )
    ap.add_argument("--out", type=Path, default=None, help="Output dir for figures")
    args = ap.parse_args()

    summary = _load_summary(args.summary)
    rows = summary.get("rows") or []
    if not rows:
        raise ValueError("No rows in summary.")

    out_dir = args.out if args.out is not None else args.summary.parent / "_figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    _plot_pareto(rows, out_dir)
    _plot_layer_sparsity(rows[-1], out_dir)
    _plot_weight_histogram(args.before_checkpoint, args.after_checkpoint, out_dir)
    print(f"[pruning] figures written to {out_dir}")


if __name__ == "__main__":
    main()

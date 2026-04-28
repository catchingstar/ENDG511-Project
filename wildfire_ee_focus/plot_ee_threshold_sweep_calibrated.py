"""Sweep calibrated EE threshold and plot routed behavior metrics.

Plots tau -> {exit_rate, routed_acc, routed_fire_recall} for calibrated checkpoints.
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
from models.ghostnet_ee import (
    build_active_ghost_net_parts,
    ee_parts_build_kwargs_from_config,
    gap_flatten_features,
)


def _load_parts_and_cal(weights: Path, device: torch.device) -> tuple[dict, dict[str, Any], dict[str, Any]]:
    ckpt = torch.load(weights, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected dict checkpoint, got {type(ckpt)}")
    cfg = ckpt.get("config") or {}
    cal = ckpt.get("calibration") or {}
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
    return parts, cfg, cal


@torch.no_grad()
def evaluate_routed_calibrated(
    parts: dict,
    loader,
    device: torch.device,
    *,
    tau: float,
    temp: float,
    pclear_shift: float,
) -> dict[str, float | int | list]:
    t = max(float(temp), 1e-4)
    shift = float(pclear_shift)
    tau = float(tau)
    correct = 0
    total = 0
    early_n = 0
    tn = fp = fn = tp = 0

    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        feat = parts["glance_backbone"](imgs)
        logits_ee = parts["exit1"](feat)
        probs = torch.softmax(logits_ee / t, dim=1)
        p_clear = torch.clamp(probs[:, 0] + shift, min=0.0, max=1.0)
        early_mask = p_clear >= tau
        early_n += int(early_mask.sum().item())

        pred = torch.empty_like(labels)
        if bool(early_mask.any()):
            pred[early_mask] = ((1.0 - p_clear[early_mask]) >= 0.5).long()
        if bool((~early_mask).any()):
            x_deep = imgs[~early_mask]
            feat_g = parts["glance_backbone"](x_deep)
            feat_f = parts["focus_backbone"](feat_g)
            logits_final = parts["final_exit"](gap_flatten_features(feat_f))
            pred[~early_mask] = torch.argmax(logits_final, dim=1)

        correct += int((pred == labels).sum().item())
        total += int(labels.numel())
        for p_i, tgt in zip(pred.tolist(), labels.tolist()):
            if tgt == 0 and p_i == 0:
                tn += 1
            elif tgt == 0 and p_i == 1:
                fp += 1
            elif tgt == 1 and p_i == 0:
                fn += 1
            else:
                tp += 1

    fire_recall = float(tp / max(tp + fn, 1))
    return {
        "threshold": tau,
        "val_acc": float(correct / max(total, 1)),
        "exit_rate": float(early_n / max(total, 1)),
        "fire_recall": fire_recall,
        "confusion": [[tn, fp], [fn, tp]],
        "n_samples": total,
    }


def _parse_thresholds(start: float, stop: float, step: float) -> list[float]:
    if step <= 0:
        raise ValueError("step must be > 0")
    n = int(np.floor((stop - start) / step + 1e-9)) + 1
    vals = [round(start + i * step, 6) for i in range(max(n, 0))]
    return [v for v in vals if 0.0 <= v <= 1.0]


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrated EE threshold sweep.")
    ap.add_argument("--weights", type=Path, default=_PKG / "weights" / "final_ee_model_deep_recovered.pt")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--split", choices=("val", "test"), default="test")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--input-size", type=int, default=None)
    ap.add_argument("--tau-start", type=float, default=0.30)
    ap.add_argument("--tau-stop", type=float, default=0.90)
    ap.add_argument("--tau-step", type=float, default=0.005, help="Use 0.005 or 0.01.")
    ap.add_argument("--temp", type=float, default=None)
    ap.add_argument("--pclear-shift", type=float, default=None)
    ap.add_argument("--out-json", type=Path, default=_PKG / "artifacts" / "ee_threshold_sweep_recovered.json")
    ap.add_argument("--out-png", type=Path, default=_PKG / "artifacts" / "ee_threshold_sweep_recovered.png")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = args.data_root.resolve() if args.data_root else default_dataset_root()
    weights = args.weights.resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Missing calibrated checkpoint: {weights}")

    parts, cfg, cal = _load_parts_and_cal(weights, device)
    rec = cal.get("recommended") if isinstance(cal, dict) else None
    rec = rec if isinstance(rec, dict) else {}
    temp = float(args.temp) if args.temp is not None else float(rec.get("temp", 1.0))
    shift_default = float(rec.get("shift", 0.0)) if bool(cal.get("recenter", False)) else 0.0
    pclear_shift = float(args.pclear_shift) if args.pclear_shift is not None else shift_default

    input_size = int(args.input_size) if args.input_size is not None else int(cfg.get("input_size", 224))
    _train_loader, val_loader, test_loader = make_loaders(
        path=root,
        batch_size=int(args.batch_size),
        num_workers=0,
        input_size=input_size,
    )
    loader = val_loader if args.split == "val" else test_loader
    thresholds = _parse_thresholds(float(args.tau_start), float(args.tau_stop), float(args.tau_step))
    if not thresholds:
        raise ValueError("No thresholds generated; check tau-start/stop/step")

    rows = [
        evaluate_routed_calibrated(
            parts, loader, device, tau=tau, temp=temp, pclear_shift=pclear_shift
        )
        for tau in thresholds
    ]

    xs = np.array([r["threshold"] for r in rows], dtype=np.float64)
    ys_exit = np.array([r["exit_rate"] for r in rows], dtype=np.float64)
    ys_acc = np.array([r["val_acc"] for r in rows], dtype=np.float64)
    ys_recall = np.array([r["fire_recall"] for r in rows], dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(xs, ys_exit, color="#ff7f0e", lw=2)
    axes[0].set_title("tau vs exit_rate")
    axes[0].set_xlabel("tau")
    axes[0].set_ylabel("exit_rate")
    axes[0].grid(alpha=0.3)

    axes[1].plot(xs, ys_acc, color="#1f77b4", lw=2)
    axes[1].set_title("tau vs routed_acc")
    axes[1].set_xlabel("tau")
    axes[1].set_ylabel("routed_acc")
    axes[1].grid(alpha=0.3)

    axes[2].plot(xs, ys_recall, color="#d62728", lw=2)
    axes[2].set_title("tau vs routed_fire_recall")
    axes[2].set_xlabel("tau")
    axes[2].set_ylabel("fire_recall")
    axes[2].grid(alpha=0.3)

    fig.suptitle(
        f"Calibrated EE threshold sweep ({args.split}) | temp={temp:.3f} shift={pclear_shift:+.4f}",
        fontsize=11,
    )
    fig.tight_layout()

    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    out = {
        "weights": str(weights),
        "data_root": str(root),
        "split": args.split,
        "temperature": temp,
        "pclear_shift": pclear_shift,
        "tau_start": float(args.tau_start),
        "tau_stop": float(args.tau_stop),
        "tau_step": float(args.tau_step),
        "checkpoint_config": cfg,
        "checkpoint_calibration": cal,
        "rows": rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    best_fire_recall = max(rows, key=lambda r: (r["fire_recall"], r["val_acc"]))
    best_acc = max(rows, key=lambda r: (r["val_acc"], r["fire_recall"]))
    print(json.dumps({"best_fire_recall": best_fire_recall, "best_acc": best_acc}, indent=2))
    print(f"Saved PNG: {args.out_png.resolve()}")
    print(f"Saved JSON: {args.out_json.resolve()}")


if __name__ == "__main__":
    main()


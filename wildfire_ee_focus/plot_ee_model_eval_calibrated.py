"""Evaluate calibrated EE checkpoint and plot val/test metrics.

This script is the calibration-aware counterpart of ``plot_ee_model_eval.py``.
It reads calibration metadata saved by ``ee_branch_calibration.py`` and applies:

- temperature scaling on early-exit logits,
- optional p(clear) shift (recentering),
- calibrated routing threshold ``tau``.

Outputs:
- ``artifacts/ee_model_eval_calibrated.json``
- ``artifacts/ee_model_eval_calibrated.png``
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
    calibrate_ee_logits,
    crop_coordinates_from_heatmap,
    ee_parts_build_kwargs_from_config,
    gap_flatten_features,
)
from training.eval_loop import evaluate_ee_parts_final_only


def _load_ee_parts_and_meta(
    weights: Path, device: torch.device
) -> tuple[dict, dict[str, Any], dict[str, Any]]:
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
    for v in parts.values():
        if isinstance(v, nn.Module):
            v.to(device)
            v.eval()
    return parts, cfg, cal


@torch.no_grad()
def evaluate_ee_glance_only_calibrated(
    parts: dict,
    loader,
    device: torch.device,
    *,
    ee_temperature: float,
    ee_clear_bias: float,
    pclear_shift: float,
) -> dict:
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    n = 0
    correct = 0
    total = 0
    tn = fp = fn = tp = 0

    t = max(float(ee_temperature), 1e-4)
    shift = float(pclear_shift)
    clear_bias = float(ee_clear_bias)

    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        feat = parts["glance_backbone"](imgs)
        logits = parts["exit1"](feat)
        logits_cal = calibrate_ee_logits(
            logits,
            temperature=t,
            clear_bias=clear_bias,
        )
        probs = torch.softmax(logits_cal, dim=1)
        p_clear = torch.clamp(probs[:, 0] + shift, min=0.0, max=1.0)
        p_fire = 1.0 - p_clear
        probs_adj = torch.stack([p_clear, p_fire], dim=1)

        loss = criterion(logits_cal, labels)
        total_loss += float(loss.item()) * imgs.size(0)
        n += imgs.size(0)

        pred = torch.argmax(probs_adj, dim=1)
        correct += int((pred == labels).sum().item())
        total += imgs.size(0)
        for p_i, tgt in zip(pred.tolist(), labels.tolist()):
            if tgt == 0 and p_i == 0:
                tn += 1
            elif tgt == 0 and p_i == 1:
                fp += 1
            elif tgt == 1 and p_i == 0:
                fn += 1
            else:
                tp += 1
    return {
        "val_loss": total_loss / max(n, 1),
        "val_acc": correct / max(total, 1),
        "confusion": [[tn, fp], [fn, tp]],
        "n_samples": total,
        "temperature": t,
        "clear_bias": clear_bias,
        "pclear_shift": shift,
    }


@torch.no_grad()
def evaluate_ee_threshold_calibrated(
    parts: dict,
    loader,
    device: torch.device,
    *,
    ee_threshold: float,
    ee_temperature: float,
    ee_clear_bias: float,
    pclear_shift: float,
) -> dict:
    """Calibration-aware routed eval matching run-time logic."""
    t = max(float(ee_temperature), 1e-4)
    clear_bias = float(ee_clear_bias)
    shift = float(pclear_shift)
    tau = float(ee_threshold)

    correct = 0
    total = 0
    early_n = 0
    tn = fp = fn = tp = 0

    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)

        for i in range(imgs.size(0)):
            x = imgs[i : i + 1]
            y = int(labels[i].item())
            feat_glance = parts["glance_backbone"](x)
            logits_ee = parts["exit1"](feat_glance)
            logits_ee_cal = calibrate_ee_logits(
                logits_ee,
                temperature=t,
                clear_bias=clear_bias,
            )
            probs_ee = torch.softmax(logits_ee_cal, dim=1)
            p_clear = float(torch.clamp(probs_ee[0, 0] + shift, min=0.0, max=1.0).item())

            if p_clear >= tau:
                early_n += 1
                pred_i = int((1.0 - p_clear) >= 0.5)
            else:
                heatmap = torch.sigmoid(parts["saliency_head"](feat_glance))
                y1, x1, y2, x2 = crop_coordinates_from_heatmap(heatmap, x.shape[2:])
                crop = x[:, :, y1:y2, x1:x2]
                feat_focus = parts["focus_backbone"](parts["glance_backbone"](crop))
                logits_final = parts["final_exit"](gap_flatten_features(feat_focus))
                pred_i = int(torch.argmax(logits_final, dim=1).item())

            correct += int(pred_i == y)
            total += 1
            if y == 0 and pred_i == 0:
                tn += 1
            elif y == 0 and pred_i == 1:
                fp += 1
            elif y == 1 and pred_i == 0:
                fn += 1
            else:
                tp += 1

    return {
        "val_acc": correct / max(total, 1),
        "exit_rate": early_n / max(total, 1),
        "confusion": [[tn, fp], [fn, tp]],
        "n_samples": total,
        "threshold": tau,
        "temperature": t,
        "clear_bias": clear_bias,
        "pclear_shift": shift,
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
    ap = argparse.ArgumentParser(description="Calibrated EE model eval + plots (val/test).")
    ap.add_argument(
        "--weights",
        type=Path,
        default=_PKG / "weights" / "final_ee_model_calibrated.pt",
        help="Calibrated checkpoint written by ee_branch_calibration.py",
    )
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--input-size", type=int, default=None)
    ap.add_argument(
        "--split",
        choices=("val", "test", "both"),
        default="both",
    )
    ap.add_argument(
        "--tau",
        type=float,
        default=None,
        help="Override calibrated routing threshold.",
    )
    ap.add_argument(
        "--temp",
        type=float,
        default=None,
        help="Override calibrated early-exit temperature.",
    )
    ap.add_argument(
        "--pclear-shift",
        type=float,
        default=None,
        help="Override calibrated p(clear) shift.",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=_PKG / "artifacts" / "ee_model_eval_calibrated.json",
    )
    ap.add_argument(
        "--out-png",
        type=Path,
        default=_PKG / "artifacts" / "ee_model_eval_calibrated.png",
    )
    args = ap.parse_args()

    root = args.data_root.resolve() if args.data_root else default_dataset_root()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = args.weights.resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Missing calibrated checkpoint: {weights}")

    parts, cfg, cal = _load_ee_parts_and_meta(weights, device)
    rec = cal.get("recommended") if isinstance(cal, dict) else None
    rec = rec if isinstance(rec, dict) else {}
    objective = str(
        rec.get(
            "selection_objective",
            cal.get("selection_objective", "unknown") if isinstance(cal, dict) else "unknown",
        )
    )
    selection_source = str(rec.get("selection_source", "unknown"))

    tau_default = float(cfg.get("ee_threshold", 0.7))
    temp_default = float(rec.get("temp", 1.0))
    clear_bias_default = float(cal.get("clear_bias", 0.0)) if isinstance(cal, dict) else 0.0
    shift_default = float(rec.get("shift", 0.0)) if bool(cal.get("recenter", False)) else 0.0

    tau = float(args.tau) if args.tau is not None else tau_default
    temp = float(args.temp) if args.temp is not None else temp_default
    clear_bias = clear_bias_default
    pclear_shift = float(args.pclear_shift) if args.pclear_shift is not None else shift_default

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
        "calibrated_settings": {
            "tau": tau,
            "temperature": temp,
            "clear_bias": clear_bias,
            "pclear_shift": pclear_shift,
            "selection_objective": objective,
            "selection_source": selection_source,
            "from_checkpoint_calibration": cal,
        },
        "checkpoint_config": cfg,
        "splits": {},
    }

    n_split = len(splits)
    fig, axes = plt.subplots(n_split, 4, figsize=(14, 3.8 * n_split))
    if n_split == 1:
        axes = np.expand_dims(axes, axis=0)

    for si, split in enumerate(splits):
        loader = val_loader if split == "val" else test_loader
        m_glance_cal = evaluate_ee_glance_only_calibrated(
            parts,
            loader,
            device,
            ee_temperature=temp,
            ee_clear_bias=clear_bias,
            pclear_shift=pclear_shift,
        )
        m_final = evaluate_ee_parts_final_only(parts, loader, device)
        m_route_cal = evaluate_ee_threshold_calibrated(
            parts,
            loader,
            device,
            ee_threshold=tau,
            ee_temperature=temp,
            ee_clear_bias=clear_bias,
            pclear_shift=pclear_shift,
        )

        summary["splits"][split] = {
            "glance_only_calibrated": m_glance_cal,
            "final_only": m_final,
            "routed_calibrated": m_route_cal,
        }

        cm_g = np.array(m_glance_cal["confusion"], dtype=float)
        cm_f = np.array(m_final["confusion"], dtype=float)
        cm_r = np.array(m_route_cal["confusion"], dtype=float)

        row = axes[si]
        _plot_confusion(
            row[0],
            cm_g,
            f"{split} Glance calibrated\nacc={m_glance_cal['val_acc']:.3f} loss={m_glance_cal['val_loss']:.4f}",
        )
        _plot_confusion(
            row[1],
            cm_f,
            f"{split} Final (deep)\nacc={m_final['val_acc']:.3f} loss={m_final['val_loss']:.4f}",
        )
        _plot_confusion(
            row[2],
            cm_r,
            f"{split} Routed calibrated\nacc={m_route_cal['val_acc']:.3f} exit={m_route_cal['exit_rate']:.1%}",
        )

        ax_bar = row[3]
        names = ["GlanceCal", "Final", "RoutedCal"]
        accs = [m_glance_cal["val_acc"], m_final["val_acc"], m_route_cal["val_acc"]]
        bars = ax_bar.bar(names, accs, color=["#2ca02c", "#1f77b4", "#ff7f0e"])
        ax_bar.set_ylim(0, 1.05)
        ax_bar.set_ylabel("Accuracy")
        ax_bar.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
        for b, a in zip(bars, accs):
            ax_bar.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{a:.3f}", ha="center", fontsize=9)
        ax_bar.set_title(
            f"{split}: tau={tau:.2f} temp={temp:.2f} shift={pclear_shift:+.3f} exit={m_route_cal['exit_rate']:.1%}",
            fontsize=8,
        )

    fig.suptitle(
        f"Calibrated EE eval  |  {weights.name}\n"
        f"objective={objective}  source={selection_source}  "
        f"tau={tau:.2f}  temp={temp:.2f}  clear_bias={clear_bias:+.2f}  shift={pclear_shift:+.3f}",
        fontsize=11,
        y=1.04,
    )
    fig.text(
        0.5,
        0.01,
        (
            f"Checkpoint calibration: clear_bias={float(cal.get('clear_bias', 0.0)):+.2f}, "
            f"recenter={bool(cal.get('recenter', False))}, "
            f"min_std={float(cal.get('min_std', 0.0)):.2f}, "
            f"min_spread={float(cal.get('min_spread', 0.0)):.2f}, "
            f"min_gap={float(cal.get('min_gap', 0.0)):.2f}"
        ),
        ha="center",
        fontsize=8,
    )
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

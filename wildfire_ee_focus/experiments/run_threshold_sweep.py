"""Ablation: choose EE threshold on validation, then report it once on test."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from data.data_loader import (
    default_dataset_root,
    make_loaders,
    make_subsampled_eval_loader,
)
from experiments.common import load_parts_checkpoint, run_dir, save_metrics
from models.ghostnet_ee import build_active_ghost_net_parts, move_parts_to_device
from training.eval_loop import evaluate_ee_threshold_with_latency


def main():
    ap = argparse.ArgumentParser(description="Select EE threshold on val, then evaluate once on test.")
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--checkpoint", type=str, default=None, help="model.pt from ablations")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.92, 0.95, 0.98, 0.99],
    )
    ap.add_argument(
        "--test-fraction",
        type=float,
        default=0.5,
        help="Fraction of test images to evaluate on (e.g., 0.5 for half).",
    )
    ap.add_argument(
        "--test-subset-seed",
        type=int,
        default=42,
        help="Random seed for deterministic test subset selection.",
    )
    args = ap.parse_args()

    root = Path(args.data_root) if args.data_root else default_dataset_root()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _train_loader, val_loader, test_loader = make_loaders(
        path=root,
        batch_size=args.batch_size,
        num_workers=0,
    )
    eval_test_loader, n_test_used = make_subsampled_eval_loader(
        test_loader, fraction=float(args.test_fraction), seed=int(args.test_subset_seed)
    )

    n_val_batches = len(val_loader)
    n_test_batches = len(test_loader)
    print(
        f"[threshold_sweep] data_root={root.resolve()}  device={device}  "
        f"val_batches={n_val_batches}  test_batches={n_test_batches}  thresholds={len(args.thresholds)}  "
        f"test_fraction={float(args.test_fraction):.3f}  "
        f"test_images_used={n_test_used}/{len(test_loader.dataset)}"
    )

    parts = build_active_ghost_net_parts(num_classes=2, pretrained=True, exit_after_inner_block=None)
    ckpt = Path(args.checkpoint) if args.checkpoint else run_dir("joint_vs_sequential", "joint") / "model.pt"
    if ckpt.is_file():
        print(f"[threshold_sweep] loading checkpoint {ckpt.resolve()}")
        load_parts_checkpoint(parts, ckpt)
    else:
        print(f"[threshold_sweep] no checkpoint at {ckpt}; using freshly initialized pretrained weights.")
    move_parts_to_device(parts, device)

    rows = []
    for i, t in enumerate(args.thresholds, start=1):
        print(f"[threshold_sweep] ({i}/{len(args.thresholds)}) evaluating val threshold={t} …")
        m = evaluate_ee_threshold_with_latency(parts, val_loader, device, ee_threshold=t)
        rows.append(m)
        print(
            f"  val_acc={m['val_acc']:.4f}  exit_rate={m['exit_rate']:.4f}  "
            f"latency_ms={m['mean_latency_ms']:.2f}  n={m['n_samples']}"
        )

    best = max(rows, key=lambda m: (float(m["val_acc"]), float(m["exit_rate"]), -float(m["threshold"])))
    print(
        "[threshold_sweep] selected threshold from val: "
        f"{best['threshold']} (val_acc={best['val_acc']:.4f}, exit_rate={best['exit_rate']:.4f})"
    )
    test_metrics = evaluate_ee_threshold_with_latency(
        parts,
        eval_test_loader,
        device,
        ee_threshold=float(best["threshold"]),
    )
    print(
        f"[threshold_sweep] test @ threshold={best['threshold']}: "
        f"acc={test_metrics['val_acc']:.4f}  exit_rate={test_metrics['exit_rate']:.4f}  "
        f"latency_ms={test_metrics['mean_latency_ms']:.2f}"
    )

    out = run_dir("threshold_sweep", "default")
    out_json = out / "sweep.json"
    save_metrics(
        out_json,
        {
            "selection_split": "val",
            "report_split": "test",
            "selection_rule": "max val_acc, then max exit_rate, then lower threshold",
            "thresholds": rows,
            "selected_threshold": float(best["threshold"]),
            "selected_val": best,
            "selected_test": test_metrics,
            "test_fraction": float(args.test_fraction),
            "test_subset_seed": int(args.test_subset_seed),
            "test_images_used": int(n_test_used),
            "test_images_total": int(len(test_loader.dataset)),
            "checkpoint": str(ckpt),
        },
    )
    print(f"[threshold_sweep] done → {out_json.resolve()}")


if __name__ == "__main__":
    main()

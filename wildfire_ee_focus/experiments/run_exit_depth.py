"""Ablation: early-exit placement (inner GhostNet block index) — train, save, metrics for Acc vs GFLOPs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from data.data_loader import default_dataset_root, make_loaders
from experiments.common import run_dir, save_metrics, save_parts_checkpoint
from experiments.ee_train import train_joint
from training.ee_hparams import DEFAULT_EE_LOSS_ALPHA, DEFAULT_SALIENCY_BETA
from models.ghostnet_ee import build_active_ghost_net_parts
from training.eval_loop import evaluate_ee_parts_final_only
from utils.profile_ee import estimate_train_path_gflops


def main():
    ap = argparse.ArgumentParser(description="Exit-depth ablation (gate after inner blocks 2/4/6).")
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--alpha", type=float, default=DEFAULT_EE_LOSS_ALPHA)
    ap.add_argument("--saliency-beta", type=float, default=DEFAULT_SALIENCY_BETA)
    ap.add_argument("--blocks", type=int, nargs="+", default=[2, 4, 6])
    args = ap.parse_args()

    root = Path(args.data_root) if args.data_root else default_dataset_root()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, _test_loader = make_loaders(
        path=root,
        batch_size=args.batch_size,
        num_workers=0,
    )

    n_train = len(train_loader.dataset)
    n_val = len(val_loader.dataset)
    print(
        f"[exit_depth] data_root={root.resolve()}  device={device}  "
        f"train_batches={len(train_loader)} (~{n_train} samples)  val_batches={len(val_loader)} (~{n_val} samples)"
    )
    print(
        f"[exit_depth] blocks={list(args.blocks)}  epochs={args.epochs}  "
        f"batch_size={args.batch_size}  lr={args.lr}  alpha={args.alpha}  saliency_beta={args.saliency_beta}"
    )

    summary = {"experiment": "exit_depth", "runs": {}}
    total_runs = len(args.blocks)
    for ri, k in enumerate(args.blocks, start=1):
        run_name = f"exit_after_inner_{k}"
        print(f"\n[exit_depth] ({ri}/{total_runs}) run={run_name}")
        out = run_dir("exit_depth", run_name)
        parts = build_active_ghost_net_parts(
            num_classes=2,
            pretrained=True,
            exit_after_inner_block=k,
        )
        train_joint(
            parts,
            train_loader,
            device,
            args.epochs,
            args.lr,
            args.alpha,
            saliency_beta=args.saliency_beta,
            label=run_name,
        )
        print(f"[exit_depth] validating {run_name} …")
        metrics = evaluate_ee_parts_final_only(parts, val_loader, device)
        gflops = estimate_train_path_gflops(parts)
        row = {
            "exit_after_inner_block": k,
            "val_loss": metrics["val_loss"],
            "val_acc": metrics["val_acc"],
            "gflops_train_path": gflops,
            "confusion": metrics["confusion"],
        }
        save_metrics(out / "metrics.json", row)
        save_parts_checkpoint(parts, out / "model.pt")
        summary["runs"][run_name] = row
        print(f"[exit_depth] {run_name} metrics:", row)

    sum_path = run_dir("exit_depth", "_summary") / "all_runs.json"
    save_metrics(sum_path, summary)
    print(f"\n[exit_depth] finished all {total_runs} run(s). Summary: {sum_path.resolve()}")


if __name__ == "__main__":
    main()

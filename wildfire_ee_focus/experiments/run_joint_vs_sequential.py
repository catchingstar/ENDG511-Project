"""Ablation: joint vs sequential EE training with matched budgets."""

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
from experiments.ee_train import train_joint, train_sequential
from models.ghostnet_ee import build_active_ghost_net_parts
from training.eval_loop import evaluate_ee_parts_final_only, evaluate_ee_threshold
from training.ee_hparams import DEFAULT_EE_LOSS_ALPHA, DEFAULT_SALIENCY_BETA


def main():
    ap = argparse.ArgumentParser(description="Joint vs sequential EE training.")
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--epochs-joint", type=int, default=None)
    ap.add_argument("--phase1-epochs", type=int, default=5)
    ap.add_argument("--phase2-epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-phase2", type=float, default=5e-4)
    ap.add_argument("--ee-threshold", type=float, default=0.7)
    ap.add_argument("--alpha", type=float, default=DEFAULT_EE_LOSS_ALPHA)
    ap.add_argument(
        "--saliency-beta",
        type=float,
        default=DEFAULT_SALIENCY_BETA,
        help="Saliency auxiliary weight β (best grid point: 0.2).",
    )
    args = ap.parse_args()

    root = Path(args.data_root) if args.data_root else default_dataset_root()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, _test_loader = make_loaders(
        path=root,
        batch_size=args.batch_size,
        num_workers=0,
    )
    joint_epochs = (
        int(args.epochs_joint)
        if args.epochs_joint is not None
        else int(args.phase1_epochs + args.phase2_epochs)
    )

    print(
        f"[joint_vs_sequential] data_root={root.resolve()}  device={device}  "
        f"joint_epochs={joint_epochs}  seq_phase1={args.phase1_epochs}  "
        f"seq_phase2={args.phase2_epochs}  ee_threshold={args.ee_threshold}"
    )

    # Same architecture for both (default full inner stack).
    print("\n[joint_vs_sequential] (1/2) Joint training …")
    parts_joint = build_active_ghost_net_parts(num_classes=2, pretrained=True, exit_after_inner_block=None)
    train_joint(
        parts_joint,
        train_loader,
        device,
        joint_epochs,
        args.lr,
        args.alpha,
        saliency_beta=args.saliency_beta,
        label="joint",
    )
    print("[joint_vs_sequential] validating joint model …")
    m_joint = evaluate_ee_parts_final_only(parts_joint, val_loader, device)
    m_joint_ee = evaluate_ee_threshold(parts_joint, val_loader, device, ee_threshold=args.ee_threshold)
    out_j = run_dir("joint_vs_sequential", "joint")
    save_metrics(
        out_j / "metrics.json",
        {
            **m_joint,
            "final_only": m_joint,
            "ee_routing": m_joint_ee,
            "ee_threshold": float(args.ee_threshold),
            "training_budget_epochs": int(joint_epochs),
        },
    )
    save_parts_checkpoint(parts_joint, out_j / "model.pt")
    print(f"[joint_vs_sequential] joint checkpoint → {out_j / 'model.pt'}")

    print("\n[joint_vs_sequential] (2/2) Sequential training …")
    parts_seq = build_active_ghost_net_parts(num_classes=2, pretrained=True, exit_after_inner_block=None)
    train_sequential(
        parts_seq,
        train_loader,
        device,
        phase1_epochs=args.phase1_epochs,
        phase2_epochs=args.phase2_epochs,
        lr1=args.lr,
        lr2=args.lr_phase2,
        alpha=args.alpha,
        saliency_beta=args.saliency_beta,
    )
    print("[joint_vs_sequential] validating sequential model …")
    m_seq = evaluate_ee_parts_final_only(parts_seq, val_loader, device)
    m_seq_ee = evaluate_ee_threshold(parts_seq, val_loader, device, ee_threshold=args.ee_threshold)
    out_s = run_dir("joint_vs_sequential", "sequential")
    save_metrics(
        out_s / "metrics.json",
        {
            **m_seq,
            "final_only": m_seq,
            "ee_routing": m_seq_ee,
            "ee_threshold": float(args.ee_threshold),
            "training_budget_epochs": int(args.phase1_epochs + args.phase2_epochs),
        },
    )
    save_parts_checkpoint(parts_seq, out_s / "model.pt")
    print(f"[joint_vs_sequential] sequential checkpoint → {out_s / 'model.pt'}")

    cmp_path = run_dir("joint_vs_sequential", "_summary") / "compare.json"
    save_metrics(
        cmp_path,
        {
            "settings": {
                "ee_threshold": float(args.ee_threshold),
                "joint_epochs": int(joint_epochs),
                "sequential_epochs_total": int(args.phase1_epochs + args.phase2_epochs),
            },
            "joint": {
                **m_joint,
                "final_only": m_joint,
                "ee_routing": m_joint_ee,
            },
            "sequential": {
                **m_seq,
                "final_only": m_seq,
                "ee_routing": m_seq_ee,
            },
        },
    )
    print("\n[joint_vs_sequential] confusion joint:   ", m_joint["confusion"])
    print("[joint_vs_sequential] confusion sequential:", m_seq["confusion"])
    print(
        "[joint_vs_sequential] EE routing acc "
        f"joint={m_joint_ee['val_acc']:.4f} sequential={m_seq_ee['val_acc']:.4f}"
    )
    print(f"[joint_vs_sequential] compare.json → {cmp_path.resolve()}")


if __name__ == "__main__":
    main()

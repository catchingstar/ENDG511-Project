"""Ablation: scratch vs transfer learning on baseline GhostNet."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from data.data_loader import (
    default_dataset_root,
    make_loaders,
    make_subsampled_eval_loader,
)
from experiments.common import run_dir, save_metrics
from models.ghostnet_ee import build_standard_ghostnet
from training.eval_loop import evaluate_classifier


def _freeze_backbone_train_head_only(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = False
    head = getattr(model, "classifier", None)
    if head is None and callable(getattr(model, "get_classifier", None)):
        head = model.get_classifier()
    if head is not None:
        for p in head.parameters():
            p.requires_grad = True


def train_one_epoch(model, loader, device, optimizer, criterion):
    model.train()
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward()
        optimizer.step()


def main():
    ap = argparse.ArgumentParser(description="Transfer learning comparison (baseline classifier).")
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--scratch-lr", type=float, default=1e-3)
    ap.add_argument("--tl-frozen-lr", type=float, default=1e-3)
    ap.add_argument("--tl-finetune-lr", type=float, default=1e-4)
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
    train_loader, val_loader, test_loader = make_loaders(
        path=root,
        batch_size=args.batch_size,
        num_workers=0,
    )
    eval_test_loader, n_test_used = make_subsampled_eval_loader(
        test_loader, fraction=float(args.test_fraction), seed=int(args.test_subset_seed)
    )
    criterion = nn.CrossEntropyLoss()

    print(
        f"[transfer_learning] data_root={root.resolve()}  device={device}  "
        f"epochs={args.epochs}  batch_size={args.batch_size}  "
        f"test_fraction={float(args.test_fraction):.3f}  "
        f"test_images_used={n_test_used}/{len(test_loader.dataset)}"
    )

    modes = [
        ("scratch", False, False, args.scratch_lr),
        ("tl_frozen", True, True, args.tl_frozen_lr),
        ("tl_finetune", True, False, args.tl_finetune_lr),
    ]

    for mi, (name, pretrained, freeze_backbone, lr) in enumerate(modes, start=1):
        print(f"\n[transfer_learning] ({mi}/{len(modes)}) mode={name}  pretrained={pretrained}  freeze_backbone={freeze_backbone}")
        out = run_dir("transfer_learning", name)
        model = build_standard_ghostnet(num_classes=2, pretrained=pretrained).to(device)
        if freeze_backbone:
            _freeze_backbone_train_head_only(model)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=lr)

        history = {"val_loss": [], "val_acc": [], "epochs": []}
        best = {
            "epoch": 0,
            "val_acc": float("-inf"),
            "val_loss": float("inf"),
        }
        best_state = None
        for ep in range(args.epochs):
            train_one_epoch(model, train_loader, device, optimizer, criterion)
            metrics = evaluate_classifier(model, val_loader, device, criterion=criterion)
            history["val_loss"].append(metrics["val_loss"])
            history["val_acc"].append(metrics["val_acc"])
            history["epochs"].append(ep + 1)
            if (
                float(metrics["val_acc"]) > float(best["val_acc"])
                or (
                    float(metrics["val_acc"]) == float(best["val_acc"])
                    and float(metrics["val_loss"]) < float(best["val_loss"])
                )
            ):
                best = {
                    "epoch": ep + 1,
                    "val_acc": float(metrics["val_acc"]),
                    "val_loss": float(metrics["val_loss"]),
                    "confusion": metrics["confusion"],
                    "n_samples": int(metrics["n_samples"]),
                }
                best_state = copy.deepcopy(model.state_dict())
            print(
                f"  [{name}] epoch {ep + 1}/{args.epochs}  val_loss={metrics['val_loss']:.4f}  val_acc={metrics['val_acc']:.4f}"
            )

        if best_state is not None:
            model.load_state_dict(best_state)
        test_metrics = evaluate_classifier(model, eval_test_loader, device, criterion=criterion)

        payload = {
            **history,
            "mode": name,
            "pretrained": bool(pretrained),
            "freeze_backbone": bool(freeze_backbone),
            "lr": float(lr),
            "test_fraction": float(args.test_fraction),
            "test_subset_seed": int(args.test_subset_seed),
            "test_images_used": int(n_test_used),
            "test_images_total": int(len(test_loader.dataset)),
            "best_val": best,
            "test": test_metrics,
        }
        save_metrics(out / "history.json", payload)
        torch.save(model.state_dict(), out / "model.pt")
        print(f"  [{name}] saved checkpoint → {out / 'model.pt'}")
        print(
            f"  [{name}] best_val_epoch={best['epoch']}  "
            f"best_val_acc={best['val_acc']:.4f}  test_acc={test_metrics['val_acc']:.4f}"
        )

    print("\n[transfer_learning] done. Artifacts under artifacts/ablations/transfer_learning/<mode>/")


if __name__ == "__main__":
    main()

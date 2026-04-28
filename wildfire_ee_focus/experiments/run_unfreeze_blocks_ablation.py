"""Ablation: baseline fine-tuning depth by unfreezing last N GhostNet blocks."""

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
    head = model.get_classifier() if hasattr(model, "get_classifier") else model.classifier
    head_ids = {id(p) for p in head.parameters()}
    for p in model.parameters():
        p.requires_grad = id(p) in head_ids


def _unfreeze_last_blocks(model: nn.Module, *, blocks_to_unfreeze: int) -> int:
    _freeze_backbone_train_head_only(model)
    if blocks_to_unfreeze <= 0:
        return 0
    blocks = getattr(model, "blocks", None)
    if not isinstance(blocks, nn.Sequential):
        raise AttributeError("Model does not expose `blocks` as nn.Sequential.")
    n = min(int(blocks_to_unfreeze), len(blocks))
    for block in list(blocks.children())[-n:]:
        for p in block.parameters():
            p.requires_grad = True
    return n


def _train_one_epoch(
    model: nn.Module,
    loader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> float:
    model.train()
    total = 0.0
    n = 0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward()
        optimizer.step()
        total += float(loss.item())
        n += 1
    return total / max(n, 1)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Sweep how many last backbone blocks are unfrozen during baseline phase-2 fine-tuning."
    )
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--epochs-head", type=int, default=2)
    ap.add_argument("--epochs-phase2", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--backbone-lr", type=float, default=5e-5)
    ap.add_argument("--input-size", type=int, default=224)
    ap.add_argument("--blocks", type=int, nargs="+", default=[0, 1, 2, 4, 6, 10])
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
        input_size=args.input_size,
    )
    eval_test_loader, n_test_used = make_subsampled_eval_loader(
        test_loader, fraction=float(args.test_fraction), seed=int(args.test_subset_seed)
    )
    criterion = nn.CrossEntropyLoss()

    total_blocks = len(build_standard_ghostnet(num_classes=2, pretrained=False).blocks)
    print(
        f"[unfreeze_blocks] data_root={root.resolve()}  device={device}  total_blocks={total_blocks}  "
        f"blocks_sweep={list(args.blocks)}  test_fraction={float(args.test_fraction):.3f}  "
        f"test_images_used={n_test_used}/{len(test_loader.dataset)}"
    )

    summary_runs = []
    for i, requested_blocks in enumerate(args.blocks, start=1):
        run_name = f"last_blocks_{int(requested_blocks)}"
        out = run_dir("unfreeze_blocks", run_name)
        print(
            f"\n[unfreeze_blocks] ({i}/{len(args.blocks)}) run={run_name}  "
            f"epochs_head={args.epochs_head}  epochs_phase2={args.epochs_phase2}"
        )

        model = build_standard_ghostnet(num_classes=2, pretrained=True).to(device)

        # Phase 1: head only
        _freeze_backbone_train_head_only(model)
        head_params = [p for p in model.parameters() if p.requires_grad]
        head_opt = torch.optim.Adam(head_params, lr=float(args.head_lr))
        for ep in range(int(args.epochs_head)):
            train_loss = _train_one_epoch(model, train_loader, device, head_opt, criterion)
            print(
                f"  [head-only] epoch {ep + 1}/{args.epochs_head}  train_loss={train_loss:.4f}"
            )

        # Phase 2: head + last N blocks
        unfrozen = _unfreeze_last_blocks(model, blocks_to_unfreeze=int(requested_blocks))
        head = model.get_classifier() if hasattr(model, "get_classifier") else model.classifier
        head_ids = {id(p) for p in head.parameters()}
        backbone_params = []
        head_params = []
        for p in model.parameters():
            if not p.requires_grad:
                continue
            (head_params if id(p) in head_ids else backbone_params).append(p)
        phase2_opt = torch.optim.Adam(
            [
                {"params": backbone_params, "lr": float(args.backbone_lr)},
                {"params": head_params, "lr": max(float(args.backbone_lr) * 2.0, 1e-5)},
            ]
        )

        best_state = None
        best_val = {"epoch": 0, "val_acc": float("-inf"), "val_loss": float("inf")}
        for ep in range(int(args.epochs_phase2)):
            train_loss = _train_one_epoch(model, train_loader, device, phase2_opt, criterion)
            val_metrics = evaluate_classifier(model, val_loader, device, criterion=criterion)
            print(
                f"  [last-{unfrozen}-blocks] epoch {ep + 1}/{args.epochs_phase2}  "
                f"train_loss={train_loss:.4f}  val_loss={val_metrics['val_loss']:.4f}  "
                f"val_acc={val_metrics['val_acc']:.4f}"
            )
            if (
                float(val_metrics["val_acc"]) > float(best_val["val_acc"])
                or (
                    float(val_metrics["val_acc"]) == float(best_val["val_acc"])
                    and float(val_metrics["val_loss"]) < float(best_val["val_loss"])
                )
            ):
                best_val = {
                    "epoch": ep + 1,
                    "val_acc": float(val_metrics["val_acc"]),
                    "val_loss": float(val_metrics["val_loss"]),
                    "confusion": val_metrics["confusion"],
                    "n_samples": int(val_metrics["n_samples"]),
                }
                best_state = copy.deepcopy(model.state_dict())

        if best_state is not None:
            model.load_state_dict(best_state)
        test_metrics = evaluate_classifier(model, eval_test_loader, device, criterion=criterion)

        payload = {
            "requested_unfrozen_blocks": int(requested_blocks),
            "actual_unfrozen_blocks": int(unfrozen),
            "total_backbone_blocks": int(total_blocks),
            "epochs_head": int(args.epochs_head),
            "epochs_phase2": int(args.epochs_phase2),
            "head_lr": float(args.head_lr),
            "backbone_lr": float(args.backbone_lr),
            "test_fraction": float(args.test_fraction),
            "test_subset_seed": int(args.test_subset_seed),
            "test_images_used": int(n_test_used),
            "test_images_total": int(len(test_loader.dataset)),
            "best_val": best_val,
            "test": test_metrics,
        }
        save_metrics(out / "metrics.json", payload)
        torch.save(model.state_dict(), out / "model.pt")
        print(
            f"  [unfreeze_blocks] best_val_acc={best_val['val_acc']:.4f}  "
            f"test_acc={test_metrics['val_acc']:.4f}  saved={out / 'model.pt'}"
        )
        summary_runs.append(payload)

    summary = {
        "experiment": "unfreeze_blocks",
        "runs": summary_runs,
    }
    summary_path = run_dir("unfreeze_blocks", "_summary") / "summary.json"
    save_metrics(summary_path, summary)
    print(f"\n[unfreeze_blocks] done. Summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()

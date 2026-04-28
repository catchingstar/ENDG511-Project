"""Ablation: compare EE branch depth via ee_extra_inner_blocks."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from data.data_loader import (
    default_dataset_root,
    make_loaders,
    make_subsampled_eval_loader,
)
from experiments.common import run_dir, save_metrics, save_parts_checkpoint
from models.ghostnet_ee import build_active_ghost_net_parts, forward_train_both_exits
from training.cost_functions import early_exit_loss
from training.eval_loop import evaluate_ee_parts_final_only, evaluate_ee_threshold_with_latency

INPUT_SIZE = 128
FOCUS_CROP_SIZE = 112
EXIT_AFTER_INNER_BLOCK = 4
EE_THRESHOLD = 0.5
PHASE1_EPOCHS = 8
PHASE2_EPOCHS = 12
BACKBONE_LR = 1e-4
BRANCH_LR = 1e-4
PHASE2_ALPHA = 0.4
PHASE2_FN_PENALTY = 15.0
SALIENCY_BETA = 0.35
PHASE2_SEPARATION_WEIGHT = 0.50
PHASE2_SEPARATION_MARGIN = 0.75
EXIT1_HEAD_TYPE = "dual_pool_mlp_no_norm"
EXIT1_HEAD_HIDDEN_DIM = 256


def _build_loader(data_root: Path, batch_size: int):
    train_loader, val_loader, test_loader = make_loaders(
        path=data_root,
        batch_size=batch_size,
        num_workers=0,
        input_size=INPUT_SIZE,
    )
    ds = train_loader.dataset
    labels = getattr(ds, "labels", None)
    if labels is None:
        return train_loader, val_loader, test_loader
    n0 = sum(1 for y in labels if int(y) == 0)
    n1 = sum(1 for y in labels if int(y) == 1)
    if n0 == 0 or n1 == 0:
        return train_loader, val_loader, test_loader
    w0 = 0.5 / float(n0)
    w1 = 0.5 / float(n1)
    sample_weights = torch.tensor(
        [w1 if int(y) == 1 else w0 for y in labels], dtype=torch.float32
    )
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
    balanced_loader = DataLoader(
        ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
    )
    return balanced_loader, val_loader, test_loader


def _set_requires_grad(parts: dict, *, backbone: bool, ee_sal: bool, final: bool) -> None:
    for p in parts["glance_backbone"].parameters():
        p.requires_grad = backbone
    for p in parts["focus_backbone"].parameters():
        p.requires_grad = backbone
    for p in parts["ee_branch_backbone"].parameters():
        p.requires_grad = ee_sal
    for p in parts["exit1"].parameters():
        p.requires_grad = ee_sal
    for p in parts["saliency_head"].parameters():
        p.requires_grad = ee_sal
    for p in parts["final_exit"].parameters():
        p.requires_grad = final


def _copy_module_state(parts: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for name, module in parts.items():
        if isinstance(module, nn.Module):
            out[name] = copy.deepcopy(module.state_dict())
    return out


def _load_module_state(parts: dict, state: dict[str, dict]) -> None:
    for name, module in parts.items():
        if isinstance(module, nn.Module) and name in state:
            module.load_state_dict(state[name], strict=True)


def _train_phase1(parts: dict, loader, device: torch.device, *, epochs: int) -> None:
    _set_requires_grad(parts, backbone=True, ee_sal=False, final=True)
    optimizer = torch.optim.Adam(
        list(parts["glance_backbone"].parameters())
        + list(parts["focus_backbone"].parameters())
        + list(parts["final_exit"].parameters()),
        lr=BACKBONE_LR,
    )
    for epoch in range(epochs):
        for m in parts.values():
            if isinstance(m, nn.Module):
                m.train()
        total = 0.0
        n = 0
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            _logits_ee, logits_final, _hm = forward_train_both_exits(
                parts, imgs, crop_size=FOCUS_CROP_SIZE, crop_mode="peak"
            )
            loss = nn.functional.cross_entropy(logits_final, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.item())
            n += 1
        print(f"[ee_extra] phase1 epoch {epoch + 1}/{epochs} train_loss={total / max(n, 1):.4f}")


def _train_phase2(parts: dict, loader, device: torch.device, *, epochs: int) -> None:
    _set_requires_grad(parts, backbone=False, ee_sal=True, final=False)
    optimizer = torch.optim.Adam(
        [
            {"params": list(parts["ee_branch_backbone"].parameters()), "lr": BRANCH_LR},
            {"params": list(parts["exit1"].parameters()), "lr": BRANCH_LR},
            {"params": list(parts["saliency_head"].parameters()), "lr": BRANCH_LR},
        ]
    )
    for epoch in range(epochs):
        for m in parts.values():
            if isinstance(m, nn.Module):
                m.train()
        total = 0.0
        n = 0
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            n0 = int((labels == 0).sum().item())
            n1 = int((labels == 1).sum().item())
            if n0 > 0 and n1 > 0:
                w0 = float(n1) / float(n0 + n1)
                w1 = float(n0) / float(n0 + n1)
            elif n0 > 0:
                w0, w1 = 1.0, 0.5
            elif n1 > 0:
                w0, w1 = 0.5, 1.0
            else:
                w0, w1 = 1.0, 1.0
            ee_class_w = torch.tensor([w0, w1], dtype=torch.float32, device=device)
            logits_ee, logits_final, hm = forward_train_both_exits(
                parts, imgs, crop_size=FOCUS_CROP_SIZE, crop_mode="peak"
            )
            loss = early_exit_loss(
                logits_ee,
                logits_final,
                labels,
                alpha=PHASE2_ALPHA,
                fn_penalty=PHASE2_FN_PENALTY,
                heatmap=hm,
                saliency_beta=SALIENCY_BETA,
                ee_class_weights=ee_class_w,
                separation_weight=PHASE2_SEPARATION_WEIGHT,
                separation_margin=PHASE2_SEPARATION_MARGIN,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.item())
            n += 1
        print(f"[ee_extra] phase2 epoch {epoch + 1}/{epochs} train_loss={total / max(n, 1):.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Ablation over ee_extra_inner_blocks (EE-only extra backbone blocks)."
    )
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--phase1-epochs", type=int, default=PHASE1_EPOCHS)
    ap.add_argument("--phase2-epochs", type=int, default=PHASE2_EPOCHS)
    ap.add_argument("--threshold", type=float, default=EE_THRESHOLD)
    ap.add_argument("--extra-blocks", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--test-fraction", type=float, default=1.0)
    ap.add_argument("--test-subset-seed", type=int, default=42)
    ap.add_argument(
        "--save-checkpoints",
        action="store_true",
        help="Save model.pt for each run (large).",
    )
    args = ap.parse_args()

    root = Path(args.data_root) if args.data_root else default_dataset_root()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader = _build_loader(root, batch_size=args.batch_size)
    eval_test_loader, n_test_used = make_subsampled_eval_loader(
        test_loader, fraction=float(args.test_fraction), seed=int(args.test_subset_seed)
    )

    print(
        f"[ee_extra] data_root={root.resolve()}  device={device}  "
        f"extra_blocks={list(args.extra_blocks)}  threshold={float(args.threshold):.3f}  "
        f"test_images_used={n_test_used}/{len(test_loader.dataset)}"
    )

    runs_out: list[dict] = []
    for i, extra_blocks in enumerate(args.extra_blocks, start=1):
        name = f"ee_extra_{int(extra_blocks)}"
        print(f"\n[ee_extra] ({i}/{len(args.extra_blocks)}) run={name}")
        parts = build_active_ghost_net_parts(
            num_classes=2,
            pretrained=True,
            exit_after_inner_block=EXIT_AFTER_INNER_BLOCK,
            exit_head_type=EXIT1_HEAD_TYPE,
            exit_head_hidden_dim=EXIT1_HEAD_HIDDEN_DIM,
            ee_extra_inner_blocks=int(extra_blocks),
        )
        for module in parts.values():
            if isinstance(module, nn.Module):
                module.to(device)

        _train_phase1(parts, train_loader, device, epochs=int(args.phase1_epochs))
        phase1_state = _copy_module_state(parts)
        _load_module_state(parts, phase1_state)
        _train_phase2(parts, train_loader, device, epochs=int(args.phase2_epochs))

        val_final = evaluate_ee_parts_final_only(parts, val_loader, device)
        val_routed = evaluate_ee_threshold_with_latency(
            parts, val_loader, device, ee_threshold=float(args.threshold)
        )
        test_final = evaluate_ee_parts_final_only(parts, eval_test_loader, device)
        test_routed = evaluate_ee_threshold_with_latency(
            parts, eval_test_loader, device, ee_threshold=float(args.threshold)
        )

        row = {
            "name": name,
            "ee_extra_inner_blocks": int(extra_blocks),
            "threshold": float(args.threshold),
            "phase1_epochs": int(args.phase1_epochs),
            "phase2_epochs": int(args.phase2_epochs),
            "val_final_only": val_final,
            "val_routed": val_routed,
            "test_final_only": test_final,
            "test_routed": test_routed,
            "test_fraction": float(args.test_fraction),
            "test_subset_seed": int(args.test_subset_seed),
            "test_images_used": int(n_test_used),
            "test_images_total": int(len(test_loader.dataset)),
        }
        out = run_dir("ee_extra_block", name)
        save_metrics(out / "metrics.json", row)
        if args.save_checkpoints:
            save_parts_checkpoint(parts, out / "model.pt")
        runs_out.append(row)
        print(
            f"[ee_extra] {name}: val_routed_acc={val_routed['val_acc']:.4f}  "
            f"val_exit_rate={val_routed['exit_rate']:.4f}  test_routed_acc={test_routed['val_acc']:.4f}"
        )

    summary = {
        "settings": {
            "data_root": str(root.resolve()),
            "batch_size": int(args.batch_size),
            "phase1_epochs": int(args.phase1_epochs),
            "phase2_epochs": int(args.phase2_epochs),
            "threshold": float(args.threshold),
            "extra_blocks": [int(x) for x in args.extra_blocks],
            "test_fraction": float(args.test_fraction),
            "test_subset_seed": int(args.test_subset_seed),
            "test_images_used": int(n_test_used),
            "test_images_total": int(len(test_loader.dataset)),
        },
        "runs": runs_out,
    }
    summary_path = run_dir("ee_extra_block", "_summary") / "summary.json"
    save_metrics(summary_path, summary)
    print(f"\n[ee_extra] wrote {summary_path.resolve()}")


if __name__ == "__main__":
    main()

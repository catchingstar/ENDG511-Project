"""Train the final production early-exit GhostNet (safety-first sequential setup)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.amp import GradScaler, autocast

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from data.data_loader import default_dataset_root, make_loaders
from models.ghostnet_ee import build_active_ghost_net_parts, forward_train_both_exits
from training.cost_functions import early_exit_loss

# Production model chosen from ablation experiments.
# Target profile:
#   sequential training, exit after inner block 4
#   alpha=0.3, saliency_beta=0.35, deployment tau=0.60

INPUT_SIZE = 128
FOCUS_CROP_SIZE = 112
EXIT_AFTER_INNER_BLOCK = 4
ALPHA = 0.3
PHASE2_ALPHA = 0.4
SALIENCY_BETA = 0.35
EE_THRESHOLD = 0.60
FN_PENALTY = 10.0
PHASE2_FN_PENALTY = 20.0
BACKBONE_LR = 1e-4
BRANCH_LR = 1e-4
PHASE1_EPOCHS = 8
PHASE2_EPOCHS = 15
PHASE2_GLANCE_ADAPTER_LR = 5e-5
PHASE2_DEEP_BRANCH_LR = 5e-7
PHASE2_SEPARATION_WEIGHT = 0.60
PHASE2_SEPARATION_MARGIN = 0.75
EXIT1_HEAD_TYPE = "dual_pool_mlp_no_norm"
EXIT1_HEAD_HIDDEN_DIM = 256
EE_EXTRA_INNER_BLOCKS = 1
DEFAULT_NUM_WORKERS = 4


# Trains baseline and early-exit model for wildfire detection.
# python .\wildfire_ee_focus\train_baseline.py && python .\wildfire_ee_focus\train_early_exit.py

def _build_loader(data_root: Path, batch_size: int, *, num_workers: int, pin_memory: bool):
    train_loader, _val_loader, _test_loader = make_loaders(
        path=data_root,
        batch_size=batch_size,
        num_workers=num_workers,
        input_size=INPUT_SIZE,
    )
    ds = train_loader.dataset
    labels = getattr(ds, "labels", None)
    if labels is None:
        return train_loader
    # Counter class imbalance in this dataset to prevent EE saturation.
    n0 = sum(1 for y in labels if int(y) == 0)
    n1 = sum(1 for y in labels if int(y) == 1)
    if n0 == 0 or n1 == 0:
        return train_loader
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
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=bool(num_workers > 0),
    )
    print(
        "[loader] balanced sampler enabled:",
        {"n_clear": int(n0), "n_fire": int(n1), "w_clear": w0, "w_fire": w1},
    )
    return balanced_loader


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


def _train_phase1(parts: dict, loader, device: torch.device, *, use_amp: bool, scaler: GradScaler) -> None:
    _set_requires_grad(parts, backbone=True, ee_sal=False, final=True)
    optimizer = torch.optim.Adam(
        list(parts["glance_backbone"].parameters())
        + list(parts["focus_backbone"].parameters())
        + list(parts["final_exit"].parameters()),
        lr=BACKBONE_LR,
    )
    for epoch in range(PHASE1_EPOCHS):
        for m in parts.values():
            if isinstance(m, nn.Module):
                m.train()
        total = 0.0
        n = 0
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=use_amp):
                _logits_ee, logits_final, _hm = forward_train_both_exits(
                    parts, imgs, crop_size=FOCUS_CROP_SIZE, crop_mode="peak"
                )
                loss = nn.functional.cross_entropy(logits_final, labels)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            total += float(loss.item())
            n += 1
        print(f"[phase1] epoch {epoch + 1}/{PHASE1_EPOCHS} train_loss={total / max(n, 1):.4f}")


def _train_phase2(parts: dict, loader, device: torch.device, *, use_amp: bool, scaler: GradScaler) -> None:
    # Keep the finetuned backbone/final head frozen; adapt only EE branch modules.
    _set_requires_grad(parts, backbone=False, ee_sal=True, final=False)
    optimizer = torch.optim.Adam(
        [
            {"params": list(parts["ee_branch_backbone"].parameters()), "lr": BRANCH_LR},
            {"params": list(parts["exit1"].parameters()), "lr": BRANCH_LR},
            {"params": list(parts["saliency_head"].parameters()), "lr": BRANCH_LR},
        ]
    )
    print(
        "[phase2] verify trainable flags:",
        {
            "exit1": any(p.requires_grad for p in parts["exit1"].parameters()),
            "saliency_head": any(p.requires_grad for p in parts["saliency_head"].parameters()),
            "ee_branch_backbone": any(
                p.requires_grad for p in parts["ee_branch_backbone"].parameters()
            ),
            "glance_backbone": any(p.requires_grad for p in parts["glance_backbone"].parameters()),
            "focus_backbone": any(p.requires_grad for p in parts["focus_backbone"].parameters()),
            "final_exit": any(p.requires_grad for p in parts["final_exit"].parameters()),
            "fn_penalty": PHASE2_FN_PENALTY,
            "phase2_alpha": PHASE2_ALPHA,
            "phase2_separation_weight": PHASE2_SEPARATION_WEIGHT,
            "phase2_separation_margin": PHASE2_SEPARATION_MARGIN,
        },
    )
    for epoch in range(PHASE2_EPOCHS):
        for m in parts.values():
            if isinstance(m, nn.Module):
                m.train()
        total = 0.0
        n = 0
        total_grad_exit1 = 0.0
        n_grad_exit1 = 0
        with torch.no_grad():
            pre_epoch_exit1 = torch.cat(
                [p.detach().flatten().cpu() for p in parts["exit1"].parameters()]
            )
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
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
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=use_amp):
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
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            grad_norm_sq = 0.0
            for p in parts["exit1"].parameters():
                if p.grad is not None:
                    g = float(p.grad.detach().norm().item())
                    grad_norm_sq += g * g
            total_grad_exit1 += grad_norm_sq**0.5
            n_grad_exit1 += 1
            if use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            total += float(loss.item())
            n += 1
        with torch.no_grad():
            post_epoch_exit1 = torch.cat(
                [p.detach().flatten().cpu() for p in parts["exit1"].parameters()]
            )
            delta_exit1 = float((post_epoch_exit1 - pre_epoch_exit1).norm().item())
        mean_grad_exit1 = total_grad_exit1 / max(n_grad_exit1, 1)
        print(
            f"[phase2] epoch {epoch + 1}/{PHASE2_EPOCHS} train_loss={total / max(n, 1):.4f} "
            f"exit1_grad={mean_grad_exit1:.6f} exit1_delta={delta_exit1:.6f}"
        )


def _main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    num_workers = DEFAULT_NUM_WORKERS if device.type == "cuda" else 0
    pin_memory = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    scaler = GradScaler("cuda", enabled=use_amp)
    data_root = default_dataset_root()
    train_loader = _build_loader(
        data_root, batch_size=8, num_workers=num_workers, pin_memory=pin_memory
    )
    parts = build_active_ghost_net_parts(
        num_classes=2,
        pretrained=True,
        exit_after_inner_block=EXIT_AFTER_INNER_BLOCK,
        exit_head_type=EXIT1_HEAD_TYPE,
        exit_head_hidden_dim=EXIT1_HEAD_HIDDEN_DIM,
        ee_extra_inner_blocks=EE_EXTRA_INNER_BLOCKS,
    )
    for m in parts.values():
        if isinstance(m, nn.Module):
            m.to(device)

    print("--- Final EE Model Training (Sequential, Safety-First) ---")
    print(
        "config:",
        {
            "input_size": INPUT_SIZE,
            "crop_size": FOCUS_CROP_SIZE,
            "exit_after_inner_block": EXIT_AFTER_INNER_BLOCK,
            "alpha": ALPHA,
            "phase2_alpha": PHASE2_ALPHA,
            "saliency_beta": SALIENCY_BETA,
            "ee_threshold": EE_THRESHOLD,
            "fn_penalty": FN_PENALTY,
            "phase2_fn_penalty": PHASE2_FN_PENALTY,
            "phase2_separation_weight": PHASE2_SEPARATION_WEIGHT,
            "phase2_separation_margin": PHASE2_SEPARATION_MARGIN,
            "backbone_lr": BACKBONE_LR,
            "branch_lr": BRANCH_LR,
            "phase2_glance_adapter_lr": PHASE2_GLANCE_ADAPTER_LR,
            "phase2_deep_branch_lr": PHASE2_DEEP_BRANCH_LR,
            "exit_head_type": EXIT1_HEAD_TYPE,
            "exit_head_hidden_dim": EXIT1_HEAD_HIDDEN_DIM,
            "ee_extra_inner_blocks": EE_EXTRA_INNER_BLOCKS,
            "amp": bool(use_amp),
            "num_workers": int(num_workers),
        },
    )
    _train_phase1(parts, train_loader, device, use_amp=use_amp, scaler=scaler)
    _train_phase2(parts, train_loader, device, use_amp=use_amp, scaler=scaler)

    wdir = _PKG / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    out_path = wdir / "final_ee_model.pt"
    ckpt = {name: module.state_dict() for name, module in parts.items() if isinstance(module, nn.Module)}
    ckpt["config"] = {
        "input_size": INPUT_SIZE,
        "crop_size": FOCUS_CROP_SIZE,
        "exit_after_inner_block": EXIT_AFTER_INNER_BLOCK,
        "ee_threshold": EE_THRESHOLD,
        "alpha": ALPHA,
        "phase2_alpha": PHASE2_ALPHA,
        "saliency_beta": SALIENCY_BETA,
        "fn_penalty": FN_PENALTY,
        "phase2_fn_penalty": PHASE2_FN_PENALTY,
        "phase2_separation_weight": PHASE2_SEPARATION_WEIGHT,
        "phase2_separation_margin": PHASE2_SEPARATION_MARGIN,
        "backbone_lr": BACKBONE_LR,
        "branch_lr": BRANCH_LR,
        "phase2_glance_adapter_lr": PHASE2_GLANCE_ADAPTER_LR,
        "phase2_deep_branch_lr": PHASE2_DEEP_BRANCH_LR,
        "exit_head_type": EXIT1_HEAD_TYPE,
        "exit_head_hidden_dim": EXIT1_HEAD_HIDDEN_DIM,
        "ee_extra_inner_blocks": EE_EXTRA_INNER_BLOCKS,
    }
    torch.save(ckpt, out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    _main()

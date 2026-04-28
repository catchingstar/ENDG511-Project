"""Training loops for ablation experiments (joint, sequential, final-only)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from models.ghostnet_ee import forward_train_both_exits, move_parts_to_device
from training.cost_functions import early_exit_loss
from training.ee_hparams import DEFAULT_SALIENCY_BETA
from training.trainer import build_optimizer, train_one_epoch


def set_requires_grad(parts: dict, *, backbone: bool, ee_sal: bool, final: bool) -> None:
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


def train_joint(
    parts: dict,
    train_loader,
    device: torch.device,
    epochs: int,
    lr: float,
    alpha: float,
    *,
    saliency_beta: float = DEFAULT_SALIENCY_BETA,
    label: str = "joint",
) -> None:
    move_parts_to_device(parts, device)
    set_requires_grad(parts, backbone=True, ee_sal=True, final=True)
    opt = build_optimizer(parts, lr=lr)
    print(f"[{label}] training {epochs} epoch(s) on {device} …")
    for ep in range(epochs):
        avg = train_one_epoch(
            parts, train_loader, opt, device, alpha=alpha, saliency_beta=saliency_beta
        )
        print(f"  [{label}] epoch {ep + 1}/{epochs}  train_loss={avg:.4f}")
    print(f"[{label}] training done.")


def train_sequential(
    parts: dict,
    train_loader,
    device: torch.device,
    phase1_epochs: int,
    phase2_epochs: int,
    lr1: float,
    lr2: float,
    alpha: float,
    saliency_beta: float = DEFAULT_SALIENCY_BETA,
) -> None:
    """Phase 1: backbone + final only. Phase 2: frozen backbone, train EE + saliency (+ final optional off)."""
    move_parts_to_device(parts, device)
    print(
        f"[sequential] phase 1: backbone+final only, {phase1_epochs} epoch(s) on {device} …"
    )
    opt1 = _optimizer_for(
        parts,
        include_glance=True,
        include_focus=True,
        include_final=True,
        include_ee=False,
        include_sal=False,
        lr=lr1,
    )
    for ep in range(phase1_epochs):
        avg = _train_final_ce_only(parts, train_loader, opt1, device)
        print(
            f"  [sequential] phase1 epoch {ep + 1}/{phase1_epochs}  train_loss={avg:.4f}"
        )

    set_requires_grad(parts, backbone=False, ee_sal=True, final=False)
    print(
        f"[sequential] phase 2: EE + saliency (backbone frozen), {phase2_epochs} epoch(s) …"
    )
    opt2 = _optimizer_for(
        parts,
        include_glance=False,
        include_focus=False,
        include_final=False,
        include_ee=True,
        include_sal=True,
        lr=lr2,
    )
    for ep in range(phase2_epochs):
        # Train EE + saliency; backbone and final head frozen — use exit-only CE weighting.
        avg = _train_ee_loss_only(
            parts, train_loader, opt2, device, alpha=1.0, saliency_beta=saliency_beta
        )
        print(
            f"  [sequential] phase2 epoch {ep + 1}/{phase2_epochs}  train_loss={avg:.4f}"
        )
    print("[sequential] training done.")


def _optimizer_for(
    parts: dict,
    *,
    include_glance: bool,
    include_focus: bool,
    include_final: bool,
    include_ee: bool,
    include_sal: bool,
    lr: float,
):
    params = []
    if include_glance:
        params += list(parts["glance_backbone"].parameters())
    if include_focus:
        params += list(parts["focus_backbone"].parameters())
    if include_final:
        params += list(parts["final_exit"].parameters())
    if include_ee:
        params += list(parts["ee_branch_backbone"].parameters())
        params += list(parts["exit1"].parameters())
    if include_sal:
        params += list(parts["saliency_head"].parameters())
    return torch.optim.Adam(params, lr=lr)


def _train_final_ce_only(parts, loader, optimizer, device) -> float:
    for p in parts.values():
        if isinstance(p, nn.Module):
            p.train()
    total = 0.0
    n_batches = 0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        _le, lf, _hm = forward_train_both_exits(parts, imgs)
        loss = F.cross_entropy(lf, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += float(loss.item())
        n_batches += 1
    return total / max(n_batches, 1)


def _train_ee_loss_only(
    parts,
    loader,
    optimizer,
    device,
    alpha: float,
    *,
    saliency_beta: float = DEFAULT_SALIENCY_BETA,
) -> float:
    for p in parts.values():
        if isinstance(p, nn.Module):
            p.train()
    total = 0.0
    n_batches = 0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        le, lf, hm = forward_train_both_exits(parts, imgs)
        loss = early_exit_loss(
            le, lf, labels, alpha=alpha, heatmap=hm, saliency_beta=saliency_beta
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += float(loss.item())
        n_batches += 1
    return total / max(n_batches, 1)

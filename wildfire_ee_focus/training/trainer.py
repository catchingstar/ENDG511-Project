"""Dual-loss training loop using functional model parts and loss."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from models.ghostnet_ee import (
    build_active_ghost_net_parts,
    forward_train_both_exits,
    move_parts_to_device,
)
from training.cost_functions import early_exit_loss
from training.ee_hparams import DEFAULT_EE_LOSS_ALPHA, DEFAULT_SALIENCY_BETA


def train_one_epoch(
    model_parts,
    loader,
    optimizer,
    device,
    alpha: float = DEFAULT_EE_LOSS_ALPHA,
    *,
    saliency_beta: float = DEFAULT_SALIENCY_BETA,
):
    """One pass over loader; trains both exits jointly."""
    for p in model_parts.values():
        if isinstance(p, nn.Module):
            p.train()

    total_loss = 0.0
    n_batches = 0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)

        logits_ee, logits_final, heatmap = forward_train_both_exits(model_parts, imgs)
        loss = early_exit_loss(
            logits_ee,
            logits_final,
            labels,
            alpha=alpha,
            heatmap=heatmap,
            saliency_beta=saliency_beta,
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def build_optimizer(model_parts, lr: float = 1e-4):
    params = []
    for m in model_parts.values():
        if isinstance(m, nn.Module):
            params += list(m.parameters())
    return torch.optim.Adam(params, lr=lr)


def train_from_loaders(
    train_loader,
    device: str | torch.device | None = None,
    epochs: int = 1,
    lr: float = 1e-4,
    num_classes: int = 2,
):
    """Convenience: build parts, train for `epochs`, return trained parts."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)
    parts = build_active_ghost_net_parts(num_classes=num_classes)
    move_parts_to_device(parts, device)
    opt = build_optimizer(parts, lr=lr)

    for _ in range(epochs):
        train_one_epoch(parts, train_loader, opt, device)

    return parts


def _main() -> None:
    from data.data_loader import default_dataset_root, make_loaders

    data_root = default_dataset_root()
    try:
        train_loader, _, _ = make_loaders(path=data_root, batch_size=4)
    except (FileNotFoundError, ValueError) as e:
        print("Skipping training demo:", e)
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parts = train_from_loaders(train_loader, device=device, epochs=1, lr=1e-4)
    print("Trained one epoch; parts keys:", list(parts.keys()))


if __name__ == "__main__":
    _main()

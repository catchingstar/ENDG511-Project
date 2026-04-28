"""Train a standard GhostNet classifier on DFire-style folder data."""

from __future__ import annotations

import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

import torch
from torch.amp import GradScaler, autocast

from data.data_loader import default_dataset_root, make_loaders
from models.ghostnet_ee import build_standard_ghostnet

# Production model designation from experiments (used by EE pipeline):
#   saliency_mode=activation, alpha=0.3, saliency_beta=0.35, threshold=0.7
#   expected AER ~40%, expected accuracy ~91.5%
PRODUCTION_ALPHA = 0.3
PRODUCTION_SALIENCY_BETA = 0.35
PRODUCTION_THRESHOLD = 0.7

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_NUM_WORKERS = 6


def _set_backbone_trainable(model: torch.nn.Module, trainable: bool) -> None:
    """Freeze/unfreeze backbone; classifier head always stays trainable when unfrozen."""
    head = model.get_classifier() if hasattr(model, "get_classifier") else model.classifier
    head_ids = {id(p) for p in head.parameters()}
    for p in model.parameters():
        if id(p) in head_ids:
            p.requires_grad = True
        else:
            p.requires_grad = trainable


def _set_backbone_last_blocks_trainable(
    model: torch.nn.Module, *, last_n_blocks: int
) -> int:
    """
    Freeze backbone except classifier + last ``last_n_blocks`` of ``model.blocks``.

    Returns the number of un-frozen backbone blocks.
    """
    _set_backbone_trainable(model, trainable=False)
    if last_n_blocks <= 0:
        return 0
    blocks = getattr(model, "blocks", None)
    if not isinstance(blocks, torch.nn.Sequential):
        raise AttributeError(
            "Model does not expose `blocks` as nn.Sequential; "
            "cannot selectively unfreeze last blocks."
        )
    n = min(int(last_n_blocks), len(blocks))
    for block in list(blocks.children())[-n:]:
        for p in block.parameters():
            p.requires_grad = True
    return n


def train_baseline(
    data_root: str | Path | None = None,
    epochs: int = 28,
    batch_size: int = 32,
    lr: float = 2e-5,
    input_size: int = 224,
    weights_dir: str | Path | None = None,
    *,
    pretrained: bool = True,
    head_epochs: int = 8,
    head_lr: float = 1e-3,
    backbone_lr: float | None = None,
    phase2_last_blocks: int = 4,
    num_workers: int | None = None,
):
    """
    Two-phase fine-tune: train classifier head on frozen backbone, then last blocks.
    ``build_standard_ghostnet(..., pretrained=True)`` loads ImageNet weights from timm
    when ``pretrained`` is True.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    workers = int(DEFAULT_NUM_WORKERS if num_workers is None and device.type == "cuda" else (num_workers or 0))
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
    root = Path(data_root) if data_root is not None else default_dataset_root()
    wdir = Path(weights_dir) if weights_dir is not None else _PKG / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    backbone_lr = float(backbone_lr) if backbone_lr is not None else float(lr)

    train_loader, _val_loader, _test_loader = make_loaders(
        path=root,
        batch_size=batch_size,
        num_workers=workers,
        input_size=input_size,
    )
    model = build_standard_ghostnet(num_classes=2, pretrained=pretrained).to(device)
    criterion = torch.nn.CrossEntropyLoss()

    print("--- Training Baseline GhostNet ---")
    print(
        f"pretrained={pretrained} (ImageNet via timm ghostnet_100)  "
        f"head_epochs={head_epochs}  head_lr={head_lr}  backbone_lr={backbone_lr}  "
        f"phase2_last_blocks={phase2_last_blocks}  amp={use_amp}  num_workers={workers}"
    )
    print(
        "Production target profile:",
        {
            "saliency_mode": "activation",
            "alpha": PRODUCTION_ALPHA,
            "saliency_beta": PRODUCTION_SALIENCY_BETA,
            "threshold": PRODUCTION_THRESHOLD,
        },
    )

    phase1 = min(int(head_epochs), int(epochs))
    phase2 = max(0, int(epochs) - phase1)

    # Phase 1: classifier only
    if phase1 > 0:
        _set_backbone_trainable(model, trainable=False)
        head_params = list(model.get_classifier().parameters())
        opt = torch.optim.Adam(head_params, lr=head_lr)
        for epoch in range(phase1):
            model.train()
            running = 0.0
            n_batches = 0
            for imgs, labels in train_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with autocast("cuda", enabled=use_amp):
                    loss = criterion(model(imgs), labels)
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    opt.step()
                running += float(loss.item())
                n_batches += 1
            avg = running / max(n_batches, 1)
            print(f"[head-only] Epoch {epoch + 1}/{phase1}  mean_loss={avg:.4f}")

    # Phase 2: fine-tune classifier + last backbone blocks with lower backbone LR
    if phase2 > 0:
        blocks_unfrozen = _set_backbone_last_blocks_trainable(
            model, last_n_blocks=int(phase2_last_blocks)
        )
        backbone_params, head_params = [], []
        head_ids = {id(p) for p in model.get_classifier().parameters()}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            (head_params if id(p) in head_ids else backbone_params).append(p)
        opt = torch.optim.Adam(
            [
                {"params": backbone_params, "lr": backbone_lr},
                {"params": head_params, "lr": max(backbone_lr * 2.0, 1e-5)},
            ]
        )
        for epoch in range(phase2):
            model.train()
            running = 0.0
            n_batches = 0
            for imgs, labels in train_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with autocast("cuda", enabled=use_amp):
                    loss = criterion(model(imgs), labels)
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    opt.step()
                running += float(loss.item())
                n_batches += 1
            avg = running / max(n_batches, 1)
            print(
                f"[last-{blocks_unfrozen}-blocks] Epoch {epoch + 1}/{phase2} "
                f"(total {phase1 + epoch + 1}/{epochs})  "
                f"mean_loss={avg:.4f}"
            )

    out_path = wdir / "base_model.pth"
    torch.save(model.state_dict(), out_path)
    print(f"Baseline saved to {out_path}")


if __name__ == "__main__":
    train_baseline()

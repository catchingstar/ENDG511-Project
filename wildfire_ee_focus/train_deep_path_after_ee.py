"""Retrain the deep path after EE training with the glance trunk and EE heads frozen.

Loads a checkpoint produced by ``train_early_exit`` (or compatible), keeps the same
forward (frozen ``glance_backbone`` + frozen saliency for crop selection), and
optimizes only ``focus_backbone`` and ``final_exit``. Frozen modules:
``glance_backbone``, ``exit1``, ``saliency_head``. Loss is plain cross-entropy on
``logits_final``.

Example::

    python wildfire_ee_focus/train_deep_path_after_ee.py \\
        --source-weights wildfire_ee_focus/weights/final_ee_model.pt \\
        --epochs 8 --lr 1e-4 --output-name final_ee_model_deep_recovered.pt
"""

from __future__ import annotations

import argparse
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
from models.ghostnet_ee import (
    build_active_ghost_net_parts,
    ee_parts_build_kwargs_from_config,
    forward_train_both_exits,
)

DEFAULT_LR = 5e-6
DEFAULT_EPOCHS = 15
DEFAULT_BATCH_SIZE = 32
DEFAULT_DEEP_PATH_LAST_BLOCKS = 6
DEFAULT_NUM_WORKERS = 4


def _build_loader(
    data_root: Path, batch_size: int, input_size: int, *, num_workers: int, pin_memory: bool
) -> DataLoader:
    train_loader, _v, _t = make_loaders(
        path=data_root,
        batch_size=batch_size,
        num_workers=num_workers,
        input_size=input_size,
    )
    ds = train_loader.dataset
    labels = getattr(ds, "labels", None)
    if labels is None:
        return train_loader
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
    return train_loader


def _load_parts(weights_path: Path, device: torch.device) -> tuple[dict, dict]:
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    cfg = (ckpt.get("config") or {}) if isinstance(ckpt, dict) else {}
    parts = build_active_ghost_net_parts(
        num_classes=2,
        pretrained=True,
        **ee_parts_build_kwargs_from_config(cfg),
    )
    for module in parts.values():
        if isinstance(module, nn.Module):
            module.to(device)
    if isinstance(ckpt, dict):
        for name, module in parts.items():
            if isinstance(module, nn.Module) and name in ckpt:
                module.load_state_dict(ckpt[name], strict=True)
    return parts, cfg


def _set_focus_backbone_last_blocks_trainable(parts: dict, *, last_n_blocks: int) -> int:
    focus_backbone = parts["focus_backbone"]
    for p in focus_backbone.parameters():
        p.requires_grad = False
    if last_n_blocks <= 0:
        return 0
    blocks = getattr(focus_backbone, "blocks", None)
    if not isinstance(blocks, nn.Sequential):
        # Fallback for non-standard layouts: keep deep-path training enabled.
        for p in focus_backbone.parameters():
            p.requires_grad = True
        return -1
    n = min(int(last_n_blocks), len(blocks))
    for block in list(blocks.children())[-n:]:
        for p in block.parameters():
            p.requires_grad = True
    return n


def _freeze_glance_and_ee_branch(parts: dict, *, deep_path_last_blocks: int) -> int:
    for p in parts["glance_backbone"].parameters():
        p.requires_grad = False
    for p in parts["exit1"].parameters():
        p.requires_grad = False
    for p in parts["saliency_head"].parameters():
        p.requires_grad = False
    blocks_unfrozen = _set_focus_backbone_last_blocks_trainable(
        parts, last_n_blocks=int(deep_path_last_blocks)
    )
    for p in parts["final_exit"].parameters():
        p.requires_grad = True
    return blocks_unfrozen


def _train_deep_path_only(
    parts: dict,
    loader: DataLoader,
    device: torch.device,
    *,
    epochs: int,
    lr: float,
    focus_crop_size: int,
    deep_path_blocks_unfrozen: int,
    use_amp: bool,
    scaler: GradScaler,
) -> None:
    trainable = [
        p
        for p in list(parts["focus_backbone"].parameters()) + list(parts["final_exit"].parameters())
        if p.requires_grad
    ]
    optimizer = torch.optim.Adam(trainable, lr=lr)

    parts["glance_backbone"].eval()
    parts["exit1"].eval()
    parts["saliency_head"].eval()

    print(
        "[deep-path recovery] trainable summary:",
        {
            "glance_backbone": any(p.requires_grad for p in parts["glance_backbone"].parameters()),
            "focus_backbone": any(p.requires_grad for p in parts["focus_backbone"].parameters()),
            "final_exit": any(p.requires_grad for p in parts["final_exit"].parameters()),
            "exit1": any(p.requires_grad for p in parts["exit1"].parameters()),
            "saliency_head": any(p.requires_grad for p in parts["saliency_head"].parameters()),
            "focus_backbone_unfrozen_last_blocks": int(deep_path_blocks_unfrozen),
        },
    )

    for epoch in range(epochs):
        parts["glance_backbone"].eval()
        parts["exit1"].eval()
        parts["saliency_head"].eval()
        if deep_path_blocks_unfrozen == -1:
            parts["focus_backbone"].train()
        else:
            parts["focus_backbone"].eval()
            blocks = getattr(parts["focus_backbone"], "blocks", None)
            if isinstance(blocks, nn.Sequential) and deep_path_blocks_unfrozen > 0:
                for block in list(blocks.children())[-deep_path_blocks_unfrozen:]:
                    block.train()
        parts["final_exit"].train()

        total = 0.0
        n = 0
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=use_amp):
                _logits_ee, logits_final, _hm = forward_train_both_exits(
                    parts, imgs, crop_size=focus_crop_size, crop_mode="peak"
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
        print(
            f"[deep-path recovery] epoch {epoch + 1}/{epochs} "
            f"train_loss={total / max(n, 1):.4f}"
        )


def train_deep_path_after_ee(
    *,
    data_root: str | Path | None = None,
    source_weights: str | Path | None = None,
    weights_dir: str | Path | None = None,
    output_name: str = "final_ee_model_deep_recovered.pt",
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    crop_size: int | None = None,
    deep_path_last_blocks: int = DEFAULT_DEEP_PATH_LAST_BLOCKS,
) -> Path:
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
    wdir = Path(weights_dir) if weights_dir is not None else _PKG / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    if source_weights is None:
        src = wdir / "final_ee_model.pt"
    else:
        src = Path(source_weights)
        # For relative names like "final_ee_model_further.pt", prefer weights dir.
        if not src.is_absolute():
            src_in_wdir = wdir / src
            if src_in_wdir.is_file() or not src.is_file():
                src = src_in_wdir
    if not src.is_file():
        raise FileNotFoundError(f"Missing EE checkpoint: {src}")

    parts, cfg = _load_parts(src, device)
    input_size = int(cfg.get("input_size", 128))
    focus_crop_size = int(
        crop_size if crop_size is not None else cfg.get("crop_size", 112)
    )

    root = Path(data_root) if data_root is not None else default_dataset_root()
    train_loader = _build_loader(
        root,
        batch_size=batch_size,
        input_size=input_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    blocks_unfrozen = _freeze_glance_and_ee_branch(
        parts, deep_path_last_blocks=int(deep_path_last_blocks)
    )

    print("--- Deep path recovery (glance + EE branch frozen) ---")
    print(
        {
            "source_weights": str(src.resolve()),
            "epochs": int(epochs),
            "lr": float(lr),
            "batch_size": int(batch_size),
            "input_size": int(input_size),
            "crop_size": int(focus_crop_size),
            "deep_path_last_blocks": int(deep_path_last_blocks),
            "amp": bool(use_amp),
            "num_workers": int(num_workers),
        }
    )

    _train_deep_path_only(
        parts,
        train_loader,
        device,
        epochs=int(epochs),
        lr=float(lr),
        focus_crop_size=focus_crop_size,
        deep_path_blocks_unfrozen=int(blocks_unfrozen),
        use_amp=use_amp,
        scaler=scaler,
    )

    out_path = Path(output_name)
    if not out_path.is_absolute():
        out_path = wdir / output_name

    ckpt = {
        name: module.state_dict()
        for name, module in parts.items()
        if isinstance(module, nn.Module)
    }
    out_cfg = dict(cfg)
    out_cfg.update(
        {
            "input_size": int(input_size),
            "crop_size": int(focus_crop_size),
            "deep_path_recovery_from": str(src),
            "deep_path_recovery_epochs": int(epochs),
            "deep_path_recovery_lr": float(lr),
            "deep_path_last_blocks": int(deep_path_last_blocks),
            "frozen_for_deep_path_recovery": (
                "glance_backbone",
                "exit1",
                "saliency_head",
            ),
        }
    )
    ckpt["config"] = out_cfg
    torch.save(ckpt, out_path)
    print(f"Saved {out_path}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Retrain focus_backbone + final_exit only; freeze glance_backbone and EE heads."
        )
    )
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument(
        "--source-weights",
        type=str,
        default="final_ee_model_deep_recovered.pt",
        help=(
            "EE checkpoint to load. Relative paths are resolved under --weights-dir "
            "(or package weights dir)."
        ),
    )
    ap.add_argument("--weights-dir", type=str, default=None)
    ap.add_argument(
        "--output-name",
        type=str,
        default="final_ee_model_deep_recovered_from_further.pt",
    )
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument(
        "--crop-size",
        type=int,
        default=None,
        help="Override focus crop size; default taken from checkpoint config.",
    )
    ap.add_argument(
        "--deep-path-last-blocks",
        type=int,
        default=DEFAULT_DEEP_PATH_LAST_BLOCKS,
        help="Unfreeze and train only the last N focus_backbone blocks (plus final_exit).",
    )
    args = ap.parse_args()

    train_deep_path_after_ee(
        data_root=args.data_root,
        source_weights=args.source_weights,
        weights_dir=args.weights_dir,
        output_name=args.output_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        crop_size=args.crop_size,
        deep_path_last_blocks=args.deep_path_last_blocks,
    )


if __name__ == "__main__":
    main()

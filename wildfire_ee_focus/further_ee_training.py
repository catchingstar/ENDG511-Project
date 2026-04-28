"""Continue training an existing early-exit GhostNet checkpoint for extra epochs."""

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
from training.cost_functions import early_exit_loss

DEFAULT_INPUT_SIZE = 128
DEFAULT_FOCUS_CROP_SIZE = 112
DEFAULT_SALIENCY_BETA = 0.35
DEFAULT_PHASE2_ALPHA = 0.4
DEFAULT_PHASE2_FN_PENALTY = 15.0
DEFAULT_BRANCH_LR = 1e-5
DEFAULT_GLANCE_ADAPTER_LR = 1e-5
DEFAULT_SEPARATION_WEIGHT = 0.50
DEFAULT_SEPARATION_MARGIN = 0.75
DEFAULT_NUM_WORKERS = 4


def _wait_for_save_confirmation(output_path: Path) -> None:
    print(f"Training complete. Ready to save checkpoint to: {output_path}")
    while True:
        reply = input("Type 'yes' to save the model: ").strip().lower()
        if reply == "yes":
            return
        print("Checkpoint not saved. Type exactly 'yes' when you want to save.")


def _build_loader(
    data_root: Path, batch_size: int, input_size: int, *, num_workers: int, pin_memory: bool
):
    train_loader, _val_loader, _test_loader = make_loaders(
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
    return balanced_loader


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


def _set_phase2_trainable(parts: dict) -> None:
    for p in parts["glance_backbone"].parameters():
        p.requires_grad = False
    for p in parts["focus_backbone"].parameters():
        p.requires_grad = False
    for p in parts["ee_branch_backbone"].parameters():
        p.requires_grad = True
    for p in parts["exit1"].parameters():
        p.requires_grad = True
    for p in parts["saliency_head"].parameters():
        p.requires_grad = True
    for p in parts["final_exit"].parameters():
        p.requires_grad = False


def _resolve_source_checkpoint(
    source_weights: str | Path | None,
    weights_dir: Path,
) -> Path:
    if source_weights is None:
        return weights_dir / "final_ee_model.pt"
    source_path = Path(source_weights)
    if source_path.is_absolute():
        return source_path
    candidates = (
        weights_dir / source_path,
        _PKG / source_path,
        source_path,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return weights_dir / source_path


def further_ee_training(
    data_root: str | Path | None = None,
    extra_epochs: int = 10,
    batch_size: int = 64,
    weights_dir: str | Path | None = None,
    *,
    source_weights: str | Path | None = None,
    output_name: str = "final_ee_model_further.pt",
    phase2_alpha: float | None = None,
    fn_penalty: float | None = None,
    branch_lr: float | None = None,
    glance_adapter_lr: float | None = None,
    saliency_beta: float | None = None,
    crop_size: int | None = None,
    separation_weight: float | None = None,
    separation_margin: float | None = None,
) -> Path:
    """Load the current EE checkpoint and continue phase-2 training."""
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
    source_path = _resolve_source_checkpoint(source_weights, wdir)
    output_path = Path(output_name)
    if not output_path.is_absolute():
        output_path = wdir / output_name
    if not source_path.is_file():
        raise FileNotFoundError(f"Missing EE checkpoint: {source_path}")

    parts, cfg = _load_parts(source_path, device)
    input_size = int(cfg.get("input_size", DEFAULT_INPUT_SIZE))
    focus_crop_size = int(crop_size if crop_size is not None else cfg.get("crop_size", DEFAULT_FOCUS_CROP_SIZE))
    phase2_alpha = float(
        cfg.get("phase2_alpha", DEFAULT_PHASE2_ALPHA) if phase2_alpha is None else phase2_alpha
    )
    fn_penalty = float(
        cfg.get("phase2_fn_penalty", DEFAULT_PHASE2_FN_PENALTY) if fn_penalty is None else fn_penalty
    )
    branch_lr = float(cfg.get("branch_lr", DEFAULT_BRANCH_LR) if branch_lr is None else branch_lr)
    saliency_beta = float(
        cfg.get("saliency_beta", DEFAULT_SALIENCY_BETA) if saliency_beta is None else saliency_beta
    )
    separation_weight = float(
        cfg.get("phase2_separation_weight", DEFAULT_SEPARATION_WEIGHT)
        if separation_weight is None
        else separation_weight
    )
    separation_margin = float(
        cfg.get("phase2_separation_margin", DEFAULT_SEPARATION_MARGIN)
        if separation_margin is None
        else separation_margin
    )
    glance_adapter_lr = float(
        DEFAULT_GLANCE_ADAPTER_LR if glance_adapter_lr is None else glance_adapter_lr
    )

    root = Path(data_root) if data_root is not None else default_dataset_root()
    train_loader = _build_loader(
        root,
        batch_size=batch_size,
        input_size=input_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    _set_phase2_trainable(parts)
    optimizer = torch.optim.Adam(
        [
            {"params": list(parts["ee_branch_backbone"].parameters()), "lr": branch_lr},
            {"params": list(parts["exit1"].parameters()), "lr": branch_lr},
            {"params": list(parts["saliency_head"].parameters()), "lr": branch_lr},
        ]
    )

    print("--- Further EE Model Training ---")
    print(
        {
            "source_weights": str(source_path.resolve()),
            "output_weights": str(output_path.resolve()),
            "extra_epochs": int(extra_epochs),
            "batch_size": int(batch_size),
            "input_size": int(input_size),
            "crop_size": int(focus_crop_size),
            "phase2_alpha": float(phase2_alpha),
            "phase2_fn_penalty": float(fn_penalty),
            "branch_lr": float(branch_lr),
            "glance_adapter_lr": float(glance_adapter_lr),
            "saliency_beta": float(saliency_beta),
            "phase2_separation_weight": float(separation_weight),
            "phase2_separation_margin": float(separation_margin),
            "amp": bool(use_amp),
            "num_workers": int(num_workers),
        }
    )

    for epoch in range(int(extra_epochs)):
        for module in parts.values():
            if isinstance(module, nn.Module):
                module.train()
        total = 0.0
        n = 0
        for imgs, labels in train_loader:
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
                    parts, imgs, crop_size=focus_crop_size, crop_mode="peak"
                )
                loss = early_exit_loss(
                    logits_ee,
                    logits_final,
                    labels,
                    alpha=phase2_alpha,
                    fn_penalty=fn_penalty,
                    heatmap=hm,
                    saliency_beta=saliency_beta,
                    ee_class_weights=ee_class_w,
                    separation_weight=separation_weight,
                    separation_margin=separation_margin,
                )
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            total += float(loss.item())
            n += 1
        print(f"[continue-ee] Epoch {epoch + 1}/{extra_epochs}  mean_loss={total / max(n, 1):.4f}")

    ckpt = {name: module.state_dict() for name, module in parts.items() if isinstance(module, nn.Module)}
    out_cfg = dict(cfg)
    out_cfg.update(
        {
            "input_size": int(input_size),
            "crop_size": int(focus_crop_size),
            "phase2_alpha": float(phase2_alpha),
            "saliency_beta": float(saliency_beta),
            "phase2_fn_penalty": float(fn_penalty),
            "branch_lr": float(branch_lr),
            "phase2_separation_weight": float(separation_weight),
            "phase2_separation_margin": float(separation_margin),
            "continued_from": str(source_path),
            "continue_epochs": int(extra_epochs),
        }
    )
    ckpt["config"] = out_cfg
    _wait_for_save_confirmation(output_path)
    torch.save(ckpt, output_path)
    print(f"Further-trained EE model saved to {output_path}")
    return output_path


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Load the current EE GhostNet checkpoint and continue phase-2 training for extra epochs."
    )
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--extra-epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--weights-dir", type=str, default=None)
    ap.add_argument("--source-weights", type=str, default="final_ee_model.pt")
    ap.add_argument("--output-name", type=str, default="final_ee_model_further.pt")
    ap.add_argument("--phase2-alpha", type=float, default=None)
    ap.add_argument("--fn-penalty", type=float, default=None)
    ap.add_argument("--branch-lr", type=float, default=None)
    ap.add_argument("--glance-adapter-lr", type=float, default=None)
    ap.add_argument("--saliency-beta", type=float, default=None)
    ap.add_argument("--crop-size", type=int, default=None)
    ap.add_argument("--separation-weight", type=float, default=None)
    ap.add_argument("--separation-margin", type=float, default=None)
    args = ap.parse_args()

    further_ee_training(
        data_root=args.data_root,
        extra_epochs=args.extra_epochs,
        batch_size=args.batch_size,
        weights_dir=args.weights_dir,
        source_weights=args.source_weights,
        output_name=args.output_name,
        phase2_alpha=args.phase2_alpha,
        fn_penalty=args.fn_penalty,
        branch_lr=args.branch_lr,
        glance_adapter_lr=args.glance_adapter_lr,
        saliency_beta=args.saliency_beta,
        crop_size=args.crop_size,
        separation_weight=args.separation_weight,
        separation_margin=args.separation_margin,
    )


if __name__ == "__main__":
    main()

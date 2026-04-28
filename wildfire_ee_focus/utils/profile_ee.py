"""GFLOPs (MACs/2) and peak VRAM helpers for early-exit GhostNet parts."""

from __future__ import annotations

import torch
from torch import nn


def _parts_to_train_wrapper(parts: dict) -> nn.Module:
    """Single module that mirrors ``forward_train_both_exits`` for profiling."""

    class _EETrainPath(nn.Module):
        def __init__(self, p: dict):
            super().__init__()
            self.glance_backbone = p["glance_backbone"]
            self.exit1 = p["exit1"]
            self.saliency_head = p["saliency_head"]
            self.focus_backbone = p["focus_backbone"]
            self.final_exit = p["final_exit"]

        def forward(self, x: torch.Tensor):
            from models.ghostnet_ee import (
                crop_coordinates_from_heatmap,
                gap_flatten_features,
            )

            feat_glance = self.glance_backbone(x)
            logits_ee = self.exit1(feat_glance)
            heatmap = torch.sigmoid(self.saliency_head(feat_glance))
            y1, x1, y2, x2 = crop_coordinates_from_heatmap(
                heatmap, x.shape[2:], crop_size=96
            )
            crop = x[:, :, y1:y2, x1:x2]
            feat_crop_glance = self.glance_backbone(crop)
            feat_focus = self.focus_backbone(feat_crop_glance)
            logits_final = self.final_exit(gap_flatten_features(feat_focus))
            return logits_ee, logits_final, heatmap

    return _EETrainPath(parts)


def estimate_glance_exit_inference_gflops(
    parts: dict,
    *,
    input_size: tuple[int, int, int, int] = (1, 3, 224, 224),
) -> float | None:
    """GFLOPs for glance backbone + early exit only (Stage 1)."""
    try:
        from fvcore.nn import FlopCountAnalysis
    except ImportError:
        return None

    class _G(nn.Module):
        def __init__(self, p: dict):
            super().__init__()
            self.glance_backbone = p["glance_backbone"]
            self.exit1 = p["exit1"]

        def forward(self, x: torch.Tensor):
            return self.exit1(self.glance_backbone(x))

    device = torch.device("cpu")
    w = _G(parts).to(device).eval()
    x = torch.zeros(*input_size, device=device)
    with torch.no_grad():
        total_macs = float(FlopCountAnalysis(w, x).total())
    return total_macs / 1e9


def estimate_deep_inference_path_gflops(
    parts: dict,
    *,
    input_size: tuple[int, int, int, int] = (1, 3, 224, 224),
    crop_size: int = 96,
) -> float | None:
    """GFLOPs for full deep path (glance + saliency + crop + glance(crop) + focus + final)."""
    try:
        from fvcore.nn import FlopCountAnalysis
    except ImportError:
        return None

    from models.ghostnet_ee import (
        crop_coordinates_from_heatmap,
        gap_flatten_features,
    )

    class _D(nn.Module):
        def __init__(self, p: dict):
            super().__init__()
            self.glance_backbone = p["glance_backbone"]
            self.saliency_head = p["saliency_head"]
            self.focus_backbone = p["focus_backbone"]
            self.final_exit = p["final_exit"]
            self.crop_size = crop_size

        def forward(self, x: torch.Tensor):
            feat_glance = self.glance_backbone(x)
            heatmap = torch.sigmoid(self.saliency_head(feat_glance))
            y1, x1, y2, x2 = crop_coordinates_from_heatmap(
                heatmap, x.shape[2:], crop_size=self.crop_size
            )
            crop = x[:, :, y1:y2, x1:x2]
            feat_crop = self.glance_backbone(crop)
            feat_focus = self.focus_backbone(feat_crop)
            return self.final_exit(gap_flatten_features(feat_focus))

    device = torch.device("cpu")
    w = _D(parts).to(device).eval()
    x = torch.zeros(*input_size, device=device)
    with torch.no_grad():
        total_macs = float(FlopCountAnalysis(w, x).total())
    return total_macs / 1e9


def estimate_train_path_gflops(
    parts: dict,
    *,
    input_size: tuple[int, int, int, int] = (1, 3, 224, 224),
) -> float | None:
    """
    Approximate GFLOPs for one training forward (early + crop + final path).
    Uses ``fvcore`` if installed; returns ``None`` otherwise.
    """
    try:
        from fvcore.nn import FlopCountAnalysis
    except ImportError:
        return None

    device = torch.device("cpu")
    w = _parts_to_train_wrapper(parts).to(device).eval()
    x = torch.zeros(*input_size, device=device)
    with torch.no_grad():
        total_macs = float(FlopCountAnalysis(w, x).total())
    return total_macs / 1e9


def peak_train_vram_mib(
    parts: dict,
    *,
    device: torch.device | None = None,
    batch_size: int = 4,
    input_size: tuple[int, int, int, int] = (4, 3, 224, 224),
) -> float | None:
    """Peak CUDA memory (MiB) for one train step (both exits). CPU returns None."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        return None

    from models.ghostnet_ee import forward_train_both_exits, move_parts_to_device
    from training.cost_functions import early_exit_loss
    from training.ee_hparams import DEFAULT_SALIENCY_BETA

    move_parts_to_device(parts, device)
    for p in parts.values():
        if isinstance(p, nn.Module):
            p.train()

    imgs = torch.zeros(*input_size, device=device)
    labels = torch.zeros(input_size[0], dtype=torch.long, device=device)
    params = [p for m in parts.values() if isinstance(m, nn.Module) for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=1e-4)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.empty_cache()
    logits_ee, logits_final, heatmap = forward_train_both_exits(parts, imgs)
    loss = early_exit_loss(
        logits_ee, logits_final, labels, heatmap=heatmap, saliency_beta=DEFAULT_SALIENCY_BETA
    )
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    peak = torch.cuda.max_memory_allocated(device) / (1024**2)
    return float(peak)


def weight_memory_mib(parts: dict) -> float:
    """Sum of parameter bytes / (1024^2) for all tensors in ``parts`` modules."""
    total = 0
    for v in parts.values():
        if isinstance(v, nn.Module):
            for t in v.parameters():
                total += t.numel() * t.element_size()
    return total / (1024**2)


def activation_memory_upper_bound_mib(
    parts: dict,
    *,
    batch_size: int = 1,
    input_size: tuple[int, int, int, int] = (1, 3, 224, 224),
) -> float | None:
    """
    Difference between peak allocated during forward-only and weight bytes (heuristic).
    Uses CUDA if available; else returns None.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        return None

    from models.ghostnet_ee import move_parts_to_device

    move_parts_to_device(parts, device)
    for p in parts.values():
        if isinstance(p, nn.Module):
            p.eval()
    w = _parts_to_train_wrapper(parts).to(device)
    x = torch.zeros(*input_size, device=device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        _ = w(x)
    peak = torch.cuda.max_memory_allocated(device)
    w_bytes = sum(
        p.numel() * p.element_size()
        for p in w.parameters()
    )
    act = max(0.0, peak - w_bytes)
    return act / (1024**2)


def peak_forward_vram_mib(
    module: nn.Module,
    input_tensor: torch.Tensor,
    *,
    device: torch.device | None = None,
) -> float | None:
    """Peak CUDA memory (MiB) for a single forward pass. CPU returns None."""
    device = device or input_tensor.device
    if device.type != "cuda":
        return None
    module = module.to(device).eval()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.empty_cache()
    with torch.no_grad():
        _ = module(input_tensor)
    return float(torch.cuda.max_memory_allocated(device) / (1024**2))


def peak_vram_baseline_classifier_mib(
    *,
    num_classes: int = 2,
    pretrained: bool = True,
    batch_size: int = 1,
    input_size: tuple[int, int, int, int] = (1, 3, 224, 224),
) -> float | None:
    """Peak forward VRAM for standard timm GhostNet classifier (MiB)."""
    from models.ghostnet_ee import build_standard_ghostnet

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        return None
    m = build_standard_ghostnet(num_classes=num_classes, pretrained=pretrained).to(device)
    x = torch.zeros(*input_size, device=device)
    return peak_forward_vram_mib(m, x, device=device)


def peak_vram_ee_inference_path_mib(
    parts: dict,
    *,
    early_only: bool,
    batch_size: int = 1,
    input_size: tuple[int, int, int, int] = (1, 3, 224, 224),
) -> float | None:
    """Peak forward VRAM for EE Stage 1 (``early_only=True``) or deep path (``False``)."""
    from models.ghostnet_ee import (
        crop_coordinates_from_heatmap,
        gap_flatten_features,
        move_parts_to_device,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        return None
    move_parts_to_device(parts, device)
    for p in parts.values():
        if isinstance(p, nn.Module):
            p.eval()
    x = torch.zeros(*input_size, device=device)

    class _Early(nn.Module):
        def __init__(self, p: dict):
            super().__init__()
            self.glance_backbone = p["glance_backbone"]
            self.exit1 = p["exit1"]

        def forward(self, x):
            return self.exit1(self.glance_backbone(x))

    class _Deep(nn.Module):
        def __init__(self, p: dict):
            super().__init__()
            self.glance_backbone = p["glance_backbone"]
            self.saliency_head = p["saliency_head"]
            self.focus_backbone = p["focus_backbone"]
            self.final_exit = p["final_exit"]

        def forward(self, x):
            feat_glance = self.glance_backbone(x)
            heatmap = torch.sigmoid(self.saliency_head(feat_glance))
            y1, x1, y2, x2 = crop_coordinates_from_heatmap(
                heatmap, x.shape[2:], crop_size=96
            )
            crop = x[:, :, y1:y2, x1:x2]
            feat_crop = self.glance_backbone(crop)
            feat_focus = self.focus_backbone(feat_crop)
            return self.final_exit(gap_flatten_features(feat_focus))

    if early_only:
        return peak_forward_vram_mib(_Early(parts), x, device=device)
    return peak_forward_vram_mib(_Deep(parts), x, device=device)

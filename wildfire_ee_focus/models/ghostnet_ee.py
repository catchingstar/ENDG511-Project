"""GhostNet early-exit + saliency: built from standard nn.Modules, forward via functions."""

from __future__ import annotations

import copy
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.ghostnet import ghostnet_100

DEFAULT_EXIT_HEAD_TYPE = "linear"


def gap_flatten_features(t: torch.Tensor) -> torch.Tensor:
    """Global average pool + flatten for 4D feature maps; pass through 2D."""
    if t.dim() == 4:
        return F.adaptive_avg_pool2d(t, 1).flatten(1)
    if t.dim() == 2:
        return t
    raise ValueError(f"Unexpected feature tensor shape {tuple(t.shape)}")


def calibrate_ee_logits(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    clear_bias: float = 0.0,
) -> torch.Tensor:
    """Apply inference-time Stage-1 sharpening without changing learned weights."""
    t = max(float(temperature), 1e-4)
    if float(clear_bias) == 0.0:
        return logits / t
    bias = torch.zeros_like(logits)
    bias[:, 0] = float(clear_bias)
    return (logits + bias) / t


class ConcatGlobalPool(nn.Module):
    """Concatenate global average and max pooled channel summaries."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = F.adaptive_avg_pool2d(x, 1).flatten(1)
        mx = F.adaptive_max_pool2d(x, 1).flatten(1)
        return torch.cat([avg, mx], dim=1)


def build_exit1_head(
    c_glance: int,
    num_classes: int,
    *,
    head_type: str = DEFAULT_EXIT_HEAD_TYPE,
    hidden_dim: int | None = None,
) -> nn.Module:
    head = str(head_type or DEFAULT_EXIT_HEAD_TYPE).strip().lower()
    if head == "linear":
        return nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(c_glance, num_classes),
        )
    if head == "dual_pool_mlp":
        in_dim = int(2 * c_glance)
        hid = int(hidden_dim) if hidden_dim is not None else max(64, int(c_glance))
        return nn.Sequential(
            ConcatGlobalPool(),
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hid),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(hid, num_classes),
        )
    if head == "dual_pool_mlp_no_norm":
        in_dim = int(2 * c_glance)
        hid = int(hidden_dim) if hidden_dim is not None else max(64, int(c_glance))
        return nn.Sequential(
            ConcatGlobalPool(),
            nn.Linear(in_dim, hid),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(hid, num_classes),
        )
    raise ValueError(f"Unsupported exit1 head_type={head_type!r}")


def ee_parts_build_kwargs_from_config(cfg: dict | None) -> dict:
    cfg = cfg or {}
    kwargs: dict[str, int | str | None] = {
        "exit_after_inner_block": cfg.get("exit_after_inner_block", 4),
        "exit_head_type": str(cfg.get("exit_head_type", DEFAULT_EXIT_HEAD_TYPE)),
        "ee_extra_inner_blocks": int(cfg.get("ee_extra_inner_blocks", 0) or 0),
    }
    if cfg.get("exit_head_hidden_dim") is not None:
        kwargs["exit_head_hidden_dim"] = int(cfg["exit_head_hidden_dim"])
    return kwargs


def build_standard_ghostnet(num_classes: int = 2, *, pretrained: bool = True):
    """Single-stream GhostNet for baseline training (timm, no custom subclass)."""
    return timm.create_model("ghostnet_100", pretrained=pretrained, num_classes=num_classes)


def build_active_ghost_net_parts(
    num_classes: int = 2,
    *,
    pretrained: bool = True,
    exit_after_inner_block: int | None = None,
    exit_head_type: str = DEFAULT_EXIT_HEAD_TYPE,
    exit_head_hidden_dim: int | None = None,
    ee_extra_inner_blocks: int = 0,
):
    """
    Return a dict of submodules (0: Neutral, 1: Fire/Smoke).

    ``exit_after_inner_block``: split GhostNet's inner stage stack (the large
    :class:`~torch.nn.Sequential` at child index 3). The early exit and saliency
    head attach after the first ``k`` inner blocks; the remaining inner blocks
    plus the original pooling/head tail form ``focus_backbone``. Use ``2, 4, 6``
    for ablations ("gate after block 2 / 4 / 6"). ``None`` preserves the original
    layout (full inner stack in ``glance_backbone``).
    """
    base = ghostnet_100(pretrained=pretrained)
    children = list(base.children())
    inner_seq = children[3]
    inner_modules = list(inner_seq.children())
    n_inner = len(inner_modules)

    if exit_after_inner_block is None:
        glance_backbone = nn.Sequential(*children[:4])
        focus_backbone = nn.Sequential(*children[4:-1])
    else:
        k = int(exit_after_inner_block)
        if not 1 <= k <= n_inner:
            raise ValueError(
                f"exit_after_inner_block must be in [1, {n_inner}], got {k}"
            )
        stem = nn.Sequential(children[0], children[1], children[2])
        glance_inner = nn.Sequential(*inner_modules[:k])
        rest_inner = (
            nn.Sequential(*inner_modules[k:]) if k < n_inner else nn.Identity()
        )
        glance_backbone = nn.Sequential(stem, glance_inner)
        focus_backbone = nn.Sequential(rest_inner, *children[4:-1])

    n_extra = max(0, int(ee_extra_inner_blocks))
    if n_extra > 0 and exit_after_inner_block is None:
        raise ValueError("ee_extra_inner_blocks requires exit_after_inner_block to be set.")
    ee_branch_backbone: nn.Module = nn.Identity()
    if n_extra > 0:
        if k + n_extra > n_inner:
            raise ValueError(
                f"ee_extra_inner_blocks={n_extra} exceeds available inner blocks after split "
                f"(k={k}, n_inner={n_inner})"
            )
        ee_branch_backbone = nn.Sequential(
            *[copy.deepcopy(m) for m in inner_modules[k : k + n_extra]]
        )

    with torch.no_grad():
        z = torch.zeros(1, 3, 224, 224)
        feat_glance = glance_backbone(z)
        feat_ee = ee_branch_backbone(feat_glance)
        c_ee = int(feat_ee.shape[1])
        feat_focus = focus_backbone(feat_glance)
        c_focus = int(gap_flatten_features(feat_focus).shape[1])

    exit1 = build_exit1_head(
        c_ee,
        num_classes,
        head_type=exit_head_type,
        hidden_dim=exit_head_hidden_dim,
    )
    saliency_head = nn.Conv2d(c_ee, 1, kernel_size=1)
    final_exit = nn.Linear(c_focus, num_classes)
    out = {
        "glance_backbone": glance_backbone,
        "ee_branch_backbone": ee_branch_backbone,
        "exit1": exit1,
        "saliency_head": saliency_head,
        "focus_backbone": focus_backbone,
        "final_exit": final_exit,
    }
    if exit_after_inner_block is not None:
        out["exit_after_inner_block"] = int(exit_after_inner_block)
        out["num_inner_blocks"] = n_inner
    out["exit_head_type"] = str(exit_head_type)
    if exit_head_hidden_dim is not None:
        out["exit_head_hidden_dim"] = int(exit_head_hidden_dim)
    out["ee_extra_inner_blocks"] = int(n_extra)
    return out


def crop_coordinates_from_heatmap(
    heatmap,
    img_size,
    crop_size: int = 96,
    *,
    mode: str = "peak",
):
    """
    Crop box in original image coordinates ``(y1, x1, y2, x2)``.

    ``mode``:
      - ``peak``: argmax on heatmap (legacy; non-differentiable w.r.t. heatmap selection).
      - ``center``: fixed center crop — use for debugging or when saliency is unreliable.

    Clamps to image bounds and preserves ``crop_size`` when possible.
    """
    H, W = int(img_size[0]), int(img_size[1])
    crop_size = int(min(crop_size, H, W))
    if crop_size < 1:
        return 0, 0, H, W

    if mode == "center":
        center_y, center_x = H // 2, W // 2
    else:
        hm = heatmap.detach().cpu().squeeze()
        idx = torch.argmax(hm)
        y, x = divmod(idx.item(), hm.shape[1])
        scale_y = H / hm.shape[0]
        scale_x = W / hm.shape[1]
        center_y = int(y * scale_y)
        center_x = int(x * scale_x)

    y1 = max(0, center_y - crop_size // 2)
    x1 = max(0, center_x - crop_size // 2)
    y2 = min(y1 + crop_size, H)
    x2 = min(x1 + crop_size, W)
    y1 = max(0, y2 - crop_size)
    x1 = max(0, x2 - crop_size)
    return y1, x1, y2, x2


def forward_inference(
    parts,
    x,
    ee_threshold: float = 0.9,
    *,
    crop_mode: str = "peak",
    ee_temperature: float = 1.0,
    ee_clear_bias: float = 0.0,
):
    """Inference path with optional early exit on neutral confidence."""
    feat_glance = parts["glance_backbone"](x)
    feat_ee = parts["ee_branch_backbone"](feat_glance)
    logits_ee = parts["exit1"](feat_ee)
    logits_ee_cal = calibrate_ee_logits(
        logits_ee,
        temperature=ee_temperature,
        clear_bias=ee_clear_bias,
    )
    probs = torch.softmax(logits_ee_cal, dim=1)
    if probs[0, 0] > ee_threshold:
        return logits_ee_cal, None, "Early Exit"

    heatmap = torch.sigmoid(parts["saliency_head"](feat_ee))
    # Drop full-res glance activations before the second backbone pass to reduce peak VRAM.
    del feat_ee
    del feat_glance
    y1, x1, y2, x2 = crop_coordinates_from_heatmap(
        heatmap, x.shape[2:], mode=crop_mode
    )
    crop = x[:, :, y1:y2, x1:x2]
    feat_focus = parts["focus_backbone"](parts["glance_backbone"](crop))
    logits_final = parts["final_exit"](gap_flatten_features(feat_focus))
    return logits_final, [x1, y1, x2, y2], "Deep Focus"


def forward_train_both_exits(parts, x, crop_size: int = 96, *, crop_mode: str = "peak"):
    """Training: always compute early and final logits (no shortcut).

    Returns ``(logits_ee, logits_final, heatmap)`` where ``heatmap`` is after sigmoid.
    The heatmap is used for a differentiable auxiliary loss; hard crop still uses
    ``mode`` for spatial selection (gradients to ``saliency_head`` come from the aux
    loss, not from the discrete crop).
    """
    feat_glance = parts["glance_backbone"](x)
    feat_ee = parts["ee_branch_backbone"](feat_glance)
    logits_ee = parts["exit1"](feat_ee)
    heatmap = torch.sigmoid(parts["saliency_head"](feat_ee))
    y1, x1, y2, x2 = crop_coordinates_from_heatmap(
        heatmap, x.shape[2:], crop_size, mode=crop_mode
    )
    crop = x[:, :, y1:y2, x1:x2]
    feat_crop_glance = parts["glance_backbone"](crop)
    feat_focus = parts["focus_backbone"](feat_crop_glance)
    logits_final = parts["final_exit"](gap_flatten_features(feat_focus))
    return logits_ee, logits_final, heatmap


def move_parts_to_device(parts, device):
    """Move only :class:`~torch.nn.Module` values; skip int/str metadata in ``parts``."""
    for k, v in parts.items():
        if isinstance(v, nn.Module):
            parts[k] = v.to(device)


def _main() -> None:
    device = torch.device("cpu")
    m = build_standard_ghostnet(num_classes=2).to(device).eval()

    x = torch.randn(1, 3, 224, 224, device=device)

    feature_shapes: list[tuple[str, tuple[int, ...] | list[tuple[int, ...]]]] = []
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    def _shape_of(out):
        if isinstance(out, torch.Tensor):
            return tuple(out.shape)
        if isinstance(out, (list, tuple)):
            return [tuple(t.shape) for t in out if isinstance(t, torch.Tensor)]
        return ()

    def _make_hook(name: str):
        def _hook(_module, _inp, out):
            shape = _shape_of(out)
            if shape:
                feature_shapes.append((name, shape))

        return _hook

    for layer_name, layer in m.named_modules():
        if layer_name:
            hooks.append(layer.register_forward_hook(_make_hook(layer_name)))

    with torch.no_grad():
        y = m(x)
    for h in hooks:
        h.remove()

    print("baseline logits shape:", tuple(y.shape))
    print("baseline feature sizes by layer:")
    for layer_name, shape in feature_shapes:
        print(f"  {layer_name}: {shape}")

    parts = build_active_ghost_net_parts(num_classes=2)
    move_parts_to_device(parts, device)
    parts["glance_backbone"].eval()
    parts["exit1"].eval()
    parts["saliency_head"].eval()
    parts["focus_backbone"].eval()
    parts["final_exit"].eval()
    with torch.no_grad():
        logits, bbox, mode = forward_inference(parts, x, ee_threshold=0.5)
    print("ee inference logits shape:", tuple(logits.shape), "mode:", mode, "bbox:", bbox)


if __name__ == "__main__":
    _main()

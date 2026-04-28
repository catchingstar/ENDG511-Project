"""Export EE checkpoints to ONNX (deployment-friendly static graph).

By default this exports the deep-path logits on full-frame input:
    x -> glance_backbone -> focus_backbone -> final_exit

Optional modes can export early-exit logits or both heads.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from models.ghostnet_ee import (
    build_active_ghost_net_parts,
    ee_parts_build_kwargs_from_config,
    gap_flatten_features,
)


class EEDeepFullFrameWrapper(nn.Module):
    """Static deep-path graph: no dynamic routing/cropping."""

    def __init__(self, parts: dict):
        super().__init__()
        self.glance_backbone = parts["glance_backbone"]
        self.focus_backbone = parts["focus_backbone"]
        self.final_exit = parts["final_exit"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.glance_backbone(x)
        deep = self.focus_backbone(feat)
        return self.final_exit(gap_flatten_features(deep))


class EEEarlyOnlyWrapper(nn.Module):
    """Static early-exit head graph."""

    def __init__(self, parts: dict):
        super().__init__()
        self.glance_backbone = parts["glance_backbone"]
        self.ee_branch_backbone = parts["ee_branch_backbone"]
        self.exit1 = parts["exit1"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.glance_backbone(x)
        ee_feat = self.ee_branch_backbone(feat)
        return self.exit1(ee_feat)


class EEBothHeadsWrapper(nn.Module):
    """Export both early-exit and deep logits from one static graph."""

    def __init__(self, parts: dict):
        super().__init__()
        self.glance_backbone = parts["glance_backbone"]
        self.ee_branch_backbone = parts["ee_branch_backbone"]
        self.exit1 = parts["exit1"]
        self.focus_backbone = parts["focus_backbone"]
        self.final_exit = parts["final_exit"]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.glance_backbone(x)
        ee_logits = self.exit1(self.ee_branch_backbone(feat))
        deep_logits = self.final_exit(gap_flatten_features(self.focus_backbone(feat)))
        return ee_logits, deep_logits


def _resolve_checkpoint(path_like: str | Path, weights_dir: Path) -> Path:
    p = Path(path_like)
    if p.is_absolute() and p.is_file():
        return p
    candidates = (weights_dir / p, _PKG / p, p)
    for c in candidates:
        if c.is_file():
            return c
    return weights_dir / p


def _load_parts(weights_path: Path, device: torch.device) -> tuple[dict, dict]:
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    cfg = (ckpt.get("config") or {}) if isinstance(ckpt, dict) else {}
    parts = build_active_ghost_net_parts(
        num_classes=2,
        pretrained=True,
        **ee_parts_build_kwargs_from_config(cfg),
    )
    for m in parts.values():
        if isinstance(m, nn.Module):
            m.to(device)
    if isinstance(ckpt, dict):
        for name, module in parts.items():
            if isinstance(module, nn.Module) and name in ckpt:
                module.load_state_dict(ckpt[name], strict=True)
    for m in parts.values():
        if isinstance(m, nn.Module):
            m.eval()
    return parts, cfg


def _build_wrapper(parts: dict, mode: str) -> tuple[nn.Module, list[str]]:
    if mode == "deep":
        return EEDeepFullFrameWrapper(parts), ["logits_deep"]
    if mode == "early":
        return EEEarlyOnlyWrapper(parts), ["logits_early"]
    if mode == "both":
        return EEBothHeadsWrapper(parts), ["logits_early", "logits_deep"]
    raise ValueError(f"Unsupported mode={mode!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export EE checkpoint to ONNX.")
    ap.add_argument("--weights", type=str, default="final_ee_model_pruned.pt")
    ap.add_argument("--weights-dir", type=str, default=None)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--mode", type=str, choices=["deep", "early", "both"], default="deep")
    ap.add_argument("--input-size", type=int, default=None, help="Override checkpoint input_size.")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--dynamic-batch", action="store_true", help="Export with dynamic batch dimension.")
    args = ap.parse_args()

    device = torch.device("cpu")
    wdir = Path(args.weights_dir) if args.weights_dir else (_PKG / "weights")
    ckpt_path = _resolve_checkpoint(args.weights, wdir)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    parts, cfg = _load_parts(ckpt_path, device)
    model, output_names = _build_wrapper(parts, args.mode)
    model.eval()

    input_size = int(args.input_size if args.input_size is not None else cfg.get("input_size", 128))
    dummy = torch.randn(1, 3, input_size, input_size, device=device)

    if args.output is None:
        stem = ckpt_path.stem
        out = _PKG / "weights" / f"{stem}_{args.mode}.onnx"
    else:
        out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)

    dynamic_axes = None
    if args.dynamic_batch:
        dynamic_axes = {"input": {0: "batch"}}
        for name in output_names:
            dynamic_axes[name] = {0: "batch"}

    torch.onnx.export(
        model,
        dummy,
        out,
        input_names=["input"],
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=int(args.opset),
        do_constant_folding=True,
    )
    print(
        "[onnx] exported",
        {
            "checkpoint": str(ckpt_path.resolve()),
            "output": str(out.resolve()),
            "mode": args.mode,
            "input_size": input_size,
            "opset": int(args.opset),
            "dynamic_batch": bool(args.dynamic_batch),
        },
    )


if __name__ == "__main__":
    main()

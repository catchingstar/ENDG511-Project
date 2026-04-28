"""Early-exit vs full-path inference using final production parts/checkpoint format."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
from torch import nn

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from models.ghostnet_ee import (
    build_active_ghost_net_parts,
    ee_parts_build_kwargs_from_config,
    forward_inference,
    move_parts_to_device,
)


def run_inference(
    image,
    parts: dict,
    threshold: float = 0.5,
    ee_temperature: float = 1.0,
    ee_clear_bias: float = 0.0,
):
    start = time.time()
    logits, _bbox, mode = forward_inference(
        parts,
        image,
        ee_threshold=threshold,
        crop_mode="peak",
        ee_temperature=ee_temperature,
        ee_clear_bias=ee_clear_bias,
    )
    mode_out = "Early Exit" if mode == "Early Exit" else "Deep Focus"
    return torch.argmax(logits, dim=1), mode_out, time.time() - start


def _main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w = _PKG / "weights" / "final_ee_model.pt"
    if not w.is_file():
        print(f"Missing {w}; run train_early_exit.py first.")
        return

    ckpt = torch.load(w, map_location=device, weights_only=False)
    cfg = ckpt.get("config") if isinstance(ckpt, dict) else None
    parts = build_active_ghost_net_parts(
        num_classes=2,
        pretrained=True,
        **ee_parts_build_kwargs_from_config(cfg),
    )
    move_parts_to_device(parts, device)
    if isinstance(ckpt, dict):
        for name, module in parts.items():
            if isinstance(module, nn.Module) and name in ckpt:
                module.load_state_dict(ckpt[name], strict=True)
    for module in parts.values():
        if isinstance(module, nn.Module):
            module.eval()

    x = torch.randn(1, 3, 224, 224, device=device)
    pred, mode, dt = run_inference(
        x,
        parts,
        threshold=0.5,
        ee_temperature=1.0,
        ee_clear_bias=0.0,
    )
    print("pred:", pred.item(), "mode:", mode, "latency_s:", round(dt, 4))


if __name__ == "__main__":
    _main()

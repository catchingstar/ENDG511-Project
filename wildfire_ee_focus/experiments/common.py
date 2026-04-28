"""Paths, checkpoint I/O, and JSON metrics for ablation runs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))


def artifacts_root() -> Path:
    return _PKG / "artifacts" / "ablations"


def run_dir(experiment: str, run_name: str) -> Path:
    d = artifacts_root() / experiment / run_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_metrics(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_metrics(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_parts_checkpoint(parts: dict, path: Path) -> None:
    """Save module state dicts; skips non-module metadata keys."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt: dict[str, Any] = {}
    for k, v in parts.items():
        if isinstance(v, nn.Module):
            ckpt[k] = v.state_dict()
        elif isinstance(v, (int, float, str, bool)):
            ckpt[k] = v
    torch.save(ckpt, path)


def load_parts_checkpoint(parts: dict, path: Path) -> None:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    for k, v in parts.items():
        if isinstance(v, nn.Module) and k in ckpt:
            v.load_state_dict(ckpt[k])

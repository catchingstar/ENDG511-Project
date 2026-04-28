"""Ablation: standard resize vs glance-only vs saliency-focus — accuracy by saliency-area bins."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from data.data_loader import default_dataset_root, make_loaders
from experiments.common import load_parts_checkpoint, run_dir, save_metrics
from models.ghostnet_ee import build_active_ghost_net_parts, move_parts_to_device
from training.eval_loop import evaluate_ee_parts_by_size_bin


def main():
    ap = argparse.ArgumentParser(description="Focus vs baseline paths (grouped by saliency proxy).")
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    root = Path(args.data_root) if args.data_root else default_dataset_root()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _train_loader, val_loader, _test_loader = make_loaders(
        path=root,
        batch_size=args.batch_size,
        num_workers=0,
    )

    print(
        f"[focus_ablation] data_root={root.resolve()}  device={device}  val_batches={len(val_loader)}"
    )

    parts = build_active_ghost_net_parts(num_classes=2, pretrained=True, exit_after_inner_block=None)
    ckpt = Path(args.checkpoint) if args.checkpoint else run_dir("joint_vs_sequential", "joint") / "model.pt"
    if ckpt.is_file():
        print(f"[focus_ablation] loading checkpoint {ckpt.resolve()}")
        load_parts_checkpoint(parts, ckpt)
    else:
        print(f"[focus_ablation] no checkpoint at {ckpt}; using pretrained init only.")
    move_parts_to_device(parts, device)

    modes = ("glance", "standard", "focus")
    out = {}
    for i, mode in enumerate(modes, start=1):
        print(f"[focus_ablation] ({i}/{len(modes)}) mode={mode} …")
        out[mode] = evaluate_ee_parts_by_size_bin(parts, val_loader, device, mode=mode)
        print(f"  result keys: {list(out[mode].keys())}")

    d = run_dir("focus_ablation", "default")
    out_json = d / "by_size_bins.json"
    save_metrics(out_json, out)
    print(f"[focus_ablation] done → {out_json.resolve()}")


if __name__ == "__main__":
    main()

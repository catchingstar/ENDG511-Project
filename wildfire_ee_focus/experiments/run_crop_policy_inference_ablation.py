"""Compare deep-path inference with saliency crop vs full-resize (no crop)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from data.data_loader import (
    default_dataset_root,
    make_loaders,
    make_subsampled_eval_loader,
)
from experiments.common import run_dir, save_metrics
from models.ghostnet_ee import (
    build_active_ghost_net_parts,
    ee_parts_build_kwargs_from_config,
    forward_train_both_exits,
    gap_flatten_features,
)


def _load_ee_parts(weights: Path, device: torch.device) -> tuple[dict, dict[str, Any]]:
    ckpt = torch.load(weights, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected dict checkpoint, got {type(ckpt)}")
    cfg = ckpt.get("config") or {}
    parts = build_active_ghost_net_parts(
        num_classes=2,
        pretrained=True,
        **ee_parts_build_kwargs_from_config(cfg),
    )
    for name, module in parts.items():
        if isinstance(module, nn.Module) and name in ckpt and isinstance(ckpt[name], dict):
            module.load_state_dict(ckpt[name], strict=True)
    for module in parts.values():
        if isinstance(module, nn.Module):
            module.to(device)
            module.eval()
    return parts, cfg


def _confusion_metrics(tn: int, fp: int, fn: int, tp: int) -> dict[str, float]:
    total = max(tn + fp + fn + tp, 1)
    acc = float((tn + tp) / total)
    recall_fire = float(tp / max(tp + fn, 1))
    precision_fire = float(tp / max(tp + fp, 1))
    return {
        "acc": acc,
        "fire_recall": recall_fire,
        "fire_precision": precision_fire,
    }


@torch.no_grad()
def _evaluate_deep_policy(
    parts: dict,
    loader,
    device: torch.device,
    *,
    policy: str,
    crop_size: int,
    crop_mode: str,
) -> dict[str, Any]:
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    n = 0
    tn = fp = fn = tp = 0

    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)

        if policy == "crop":
            _logits_ee, logits_final, _hm = forward_train_both_exits(
                parts, imgs, crop_size=crop_size, crop_mode=crop_mode
            )
        elif policy == "full":
            feat = parts["glance_backbone"](imgs)
            feat_focus = parts["focus_backbone"](feat)
            logits_final = parts["final_exit"](gap_flatten_features(feat_focus))
        else:
            raise ValueError(f"Unknown policy={policy}")

        loss = criterion(logits_final, labels)
        total_loss += float(loss.item()) * imgs.size(0)
        n += imgs.size(0)
        pred = torch.argmax(logits_final, dim=1)

        for p_i, t in zip(pred.tolist(), labels.tolist()):
            if t == 0 and p_i == 0:
                tn += 1
            elif t == 0 and p_i == 1:
                fp += 1
            elif t == 1 and p_i == 0:
                fn += 1
            else:
                tp += 1

    out = {
        "policy": policy,
        "val_loss": float(total_loss / max(n, 1)),
        "confusion": [[tn, fp], [fn, tp]],
        "n_samples": int(n),
    }
    out.update(_confusion_metrics(tn, fp, fn, tp))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Ablation: compare deep-path inference with saliency crop vs full-resize no-crop."
    )
    ap.add_argument(
        "--weights",
        type=Path,
        default=_PKG / "weights" / "final_ee_model_further_deep_recovered.pt",
    )
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--input-size", type=int, default=None)
    ap.add_argument("--split", choices=("val", "test", "both"), default="both")
    ap.add_argument("--crop-size", type=int, default=None)
    ap.add_argument("--crop-mode", choices=("peak", "center"), default="peak")
    ap.add_argument("--run-name", type=str, default="default")
    ap.add_argument(
        "--test-fraction",
        type=float,
        default=0.5,
        help="Fraction of test images to evaluate on when split includes test.",
    )
    ap.add_argument(
        "--test-subset-seed",
        type=int,
        default=42,
        help="Random seed for deterministic test subset selection.",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = args.weights.resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {weights}")
    root = args.data_root.resolve() if args.data_root else default_dataset_root()

    parts, cfg = _load_ee_parts(weights, device)
    input_size = int(args.input_size) if args.input_size is not None else int(cfg.get("input_size", 224))
    crop_size = int(args.crop_size) if args.crop_size is not None else int(cfg.get("crop_size", 96))

    _train_loader, val_loader, test_loader = make_loaders(
        path=root,
        batch_size=int(args.batch_size),
        num_workers=0,
        input_size=input_size,
    )
    eval_test_loader, n_test_used = make_subsampled_eval_loader(
        test_loader, fraction=float(args.test_fraction), seed=int(args.test_subset_seed)
    )
    splits = ["val", "test"] if args.split == "both" else [args.split]

    report: dict[str, Any] = {
        "_meta": {
            "weights": str(weights),
            "data_root": str(root),
            "device": str(device),
            "input_size": input_size,
            "crop_size": crop_size,
            "crop_mode": args.crop_mode,
            "split": args.split,
            "batch_size": int(args.batch_size),
            "test_fraction": float(args.test_fraction),
            "test_subset_seed": int(args.test_subset_seed),
            "test_images_used": int(n_test_used),
            "test_images_total": int(len(test_loader.dataset)),
        },
        "results": {},
    }

    for split in splits:
        loader = val_loader if split == "val" else eval_test_loader
        crop_metrics = _evaluate_deep_policy(
            parts,
            loader,
            device,
            policy="crop",
            crop_size=crop_size,
            crop_mode=args.crop_mode,
        )
        full_metrics = _evaluate_deep_policy(
            parts,
            loader,
            device,
            policy="full",
            crop_size=crop_size,
            crop_mode=args.crop_mode,
        )
        report["results"][split] = {
            "crop_policy": crop_metrics,
            "full_resize_policy": full_metrics,
            "delta_crop_minus_full": {
                "acc": float(crop_metrics["acc"] - full_metrics["acc"]),
                "fire_recall": float(crop_metrics["fire_recall"] - full_metrics["fire_recall"]),
                "fire_precision": float(crop_metrics["fire_precision"] - full_metrics["fire_precision"]),
                "val_loss": float(crop_metrics["val_loss"] - full_metrics["val_loss"]),
            },
        }

    out_dir = run_dir("crop_policy_inference", args.run_name)
    out_json = out_dir / "metrics.json"
    save_metrics(out_json, report)
    print(f"Saved: {out_json.resolve()}")
    print(report)


if __name__ == "__main__":
    main()


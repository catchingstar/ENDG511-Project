"""Iterative structured pruning sweep for early-exit GhostNet checkpoints.

Outputs:
- artifacts/pruning/<run-name>/summary.json
- artifacts/pruning/<run-name>/metrics.csv
- artifacts/pruning/<run-name>/iter_XX_model.pt
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader, WeightedRandomSampler

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from data.data_loader import default_dataset_root, make_loaders, make_subsampled_eval_loader
from models.ghostnet_ee import (
    build_active_ghost_net_parts,
    ee_parts_build_kwargs_from_config,
    forward_train_both_exits,
)
from training.cost_functions import early_exit_loss
from training.eval_loop import evaluate_ee_threshold_with_latency


def _artifacts_root() -> Path:
    return _PKG / "artifacts" / "pruning"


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
        for k, m in parts.items():
            if isinstance(m, nn.Module) and k in ckpt:
                m.load_state_dict(ckpt[k], strict=True)
    return parts, cfg


def _build_balanced_train_loader(
    data_root: Path,
    *,
    batch_size: int,
    input_size: int,
    num_workers: int = 0,
) -> DataLoader:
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
    sample_weights = torch.tensor([w1 if int(y) == 1 else w0 for y in labels], dtype=torch.float32)
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    return DataLoader(
        ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=False,
    )


def _iter_named_prunable_modules(parts: dict):
    selected_roots = ("ee_branch_backbone", "focus_backbone", "final_exit")
    for root_name in selected_roots:
        root = parts.get(root_name)
        if not isinstance(root, nn.Module):
            continue
        for sub_name, sub_module in root.named_modules():
            if isinstance(sub_module, (nn.Conv2d, nn.Linear)):
                full_name = f"{root_name}.{sub_name}" if sub_name else root_name
                yield full_name, sub_module


def _apply_structured_pruning(parts: dict, amount: float) -> list[str]:
    touched: list[str] = []
    for name, module in _iter_named_prunable_modules(parts):
        if isinstance(module, nn.Conv2d):
            prune.ln_structured(module, name="weight", amount=float(amount), n=2, dim=0)
            touched.append(name)
        elif isinstance(module, nn.Linear):
            # Structured row pruning over output neurons.
            prune.ln_structured(module, name="weight", amount=float(amount), n=2, dim=0)
            touched.append(name)
    return touched


def _tensor_sparsity(t: torch.Tensor) -> float:
    total = int(t.numel())
    if total == 0:
        return 0.0
    zeros = int((t == 0).sum().item())
    return float(zeros) / float(total)


def _collect_layer_sparsity(parts: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, module in _iter_named_prunable_modules(parts):
        w = getattr(module, "weight", None)
        if isinstance(w, torch.Tensor):
            out[name] = _tensor_sparsity(w.detach())
    return out


def _global_sparsity(parts: dict) -> float:
    total = 0
    zeros = 0
    for _, module in _iter_named_prunable_modules(parts):
        w = getattr(module, "weight", None)
        if isinstance(w, torch.Tensor):
            total += int(w.numel())
            zeros += int((w == 0).sum().item())
    return float(zeros) / float(max(total, 1))


def _materialize_pruning_inplace(module: nn.Module) -> None:
    """Convert pruning reparameterization (weight_orig/mask) into plain weights."""
    for _name, sub_module in module.named_modules():
        for param_name in ("weight", "bias"):
            if hasattr(sub_module, f"{param_name}_orig"):
                prune.remove(sub_module, param_name)


def _build_export_checkpoint(parts: dict, cfg: dict, *, pruning_meta: dict | None = None) -> dict:
    ckpt: dict = {}
    for name, module in parts.items():
        if not isinstance(module, nn.Module):
            continue
        module_copy = copy.deepcopy(module).cpu()
        _materialize_pruning_inplace(module_copy)
        ckpt[name] = module_copy.state_dict()
    cfg_out = dict(cfg)
    if pruning_meta:
        cfg_out["pruning"] = dict(pruning_meta)
    ckpt["config"] = cfg_out
    return ckpt


def _state_dict_size_mb(parts: dict, cfg: dict) -> float:
    ckpt = _build_export_checkpoint(parts, cfg)
    # Windows can fail when re-opening a still-open NamedTemporaryFile.
    with TemporaryDirectory() as td:
        p = Path(td) / "model_size_probe.pt"
        torch.save(ckpt, p)
        size_bytes = p.stat().st_size
    return float(size_bytes) / (1024.0 * 1024.0)


def _fine_tune_after_prune(
    parts: dict,
    train_loader: DataLoader,
    device: torch.device,
    *,
    epochs: int,
    crop_size: int,
    alpha: float,
    fn_penalty: float,
    saliency_beta: float,
    separation_weight: float,
    separation_margin: float,
    lr: float,
) -> None:
    for p in parts["glance_backbone"].parameters():
        p.requires_grad = False
    for p in parts["focus_backbone"].parameters():
        p.requires_grad = True
    for p in parts["ee_branch_backbone"].parameters():
        p.requires_grad = True
    for p in parts["exit1"].parameters():
        p.requires_grad = True
    for p in parts["saliency_head"].parameters():
        p.requires_grad = True
    for p in parts["final_exit"].parameters():
        p.requires_grad = True

    optimizer = torch.optim.Adam(
        [
            {"params": list(parts["ee_branch_backbone"].parameters()), "lr": lr},
            {"params": list(parts["exit1"].parameters()), "lr": lr},
            {"params": list(parts["saliency_head"].parameters()), "lr": lr},
            {"params": list(parts["focus_backbone"].parameters()), "lr": lr},
            {"params": list(parts["final_exit"].parameters()), "lr": lr},
        ]
    )

    for _epoch in range(int(epochs)):
        for m in parts.values():
            if isinstance(m, nn.Module):
                m.train()
        for imgs, labels in train_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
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
            logits_ee, logits_final, hm = forward_train_both_exits(
                parts, imgs, crop_size=int(crop_size), crop_mode="peak"
            )
            loss = early_exit_loss(
                logits_ee,
                logits_final,
                labels,
                alpha=float(alpha),
                fn_penalty=float(fn_penalty),
                heatmap=hm,
                saliency_beta=float(saliency_beta),
                ee_class_weights=ee_class_w,
                separation_weight=float(separation_weight),
                separation_margin=float(separation_margin),
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def main() -> None:
    ap = argparse.ArgumentParser(description="Structured pruning sweep with prune->finetune->eval iterations.")
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--weights-dir", type=str, default=None)
    ap.add_argument("--source-weights", type=str, default="final_ee_model_further.pt")
    ap.add_argument("--run-name", type=str, default="default")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--test-fraction", type=float, default=1.0)
    ap.add_argument("--test-subset-seed", type=int, default=42)
    ap.add_argument("--ee-threshold", type=float, default=0.5)
    ap.add_argument("--prune-amounts", type=float, nargs="+", default=[0.10, 0.10, 0.10, 0.10])
    ap.add_argument("--finetune-epochs-per-iter", type=int, default=2)
    ap.add_argument("--finetune-lr", type=float, default=1e-5)
    ap.add_argument("--save-iter-checkpoints", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wdir = Path(args.weights_dir) if args.weights_dir else (_PKG / "weights")
    source_path = _resolve_checkpoint(args.source_weights, wdir)
    if not source_path.is_file():
        raise FileNotFoundError(f"Missing source checkpoint: {source_path}")

    parts, cfg = _load_parts(source_path, device)
    input_size = int(cfg.get("input_size", 128))
    crop_size = int(cfg.get("crop_size", 112))
    alpha = float(cfg.get("phase2_alpha", 0.4))
    fn_penalty = float(cfg.get("phase2_fn_penalty", 15.0))
    saliency_beta = float(cfg.get("saliency_beta", 0.35))
    separation_weight = float(cfg.get("phase2_separation_weight", 0.50))
    separation_margin = float(cfg.get("phase2_separation_margin", 0.75))

    data_root = Path(args.data_root) if args.data_root else default_dataset_root()
    train_loader = _build_balanced_train_loader(
        data_root,
        batch_size=int(args.batch_size),
        input_size=input_size,
        num_workers=0,
    )
    _train_loader, val_loader, test_loader = make_loaders(
        path=data_root,
        batch_size=int(args.batch_size),
        num_workers=0,
        input_size=input_size,
    )
    eval_test_loader, n_test_used = make_subsampled_eval_loader(
        test_loader,
        fraction=float(args.test_fraction),
        seed=int(args.test_subset_seed),
    )

    out_dir = _artifacts_root() / str(args.run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    total_iters = len(args.prune_amounts)
    print(
        "[pruning] start",
        {
            "run_name": str(args.run_name),
            "source": str(source_path.resolve()),
            "device": device.type,
            "iterations": int(total_iters),
            "finetune_epochs_per_iter": int(args.finetune_epochs_per_iter),
        },
    )

    rows: list[dict] = []
    baseline = evaluate_ee_threshold_with_latency(parts, val_loader, device, float(args.ee_threshold))
    base_size_mb = _state_dict_size_mb(parts, cfg)
    print(
        "[pruning] baseline",
        {
            "top1_acc": round(float(baseline["val_acc"]), 4),
            "latency_ms": round(float(baseline["mean_latency_ms"]), 3),
            "sparsity_pct": round(float(_global_sparsity(parts) * 100.0), 3),
            "model_size_mb": round(float(base_size_mb), 3),
        },
    )
    rows.append(
        {
            "iteration": 0,
            "prune_amount": 0.0,
            "top1_acc": float(baseline["val_acc"]),
            "top5_acc": None,
            "sparsity_pct": float(_global_sparsity(parts) * 100.0),
            "latency_ms": float(baseline["mean_latency_ms"]),
            "model_size_mb": float(base_size_mb),
            "exit_rate": float(baseline["exit_rate"]),
            "layer_sparsity": _collect_layer_sparsity(parts),
            "note": "baseline (unpruned)",
        }
    )

    cumulative = 0.0
    for i, amount in enumerate(args.prune_amounts, start=1):
        print(
            f"[pruning] iter {i}/{total_iters} begin",
            {"prune_amount": float(amount), "cumulative_est_before": round(float(cumulative), 4)},
        )
        touched_layers = _apply_structured_pruning(parts, float(amount))
        cumulative = 1.0 - ((1.0 - cumulative) * (1.0 - float(amount)))
        print(
            f"[pruning] iter {i}/{total_iters} pruned",
            {"layers_touched": int(len(touched_layers)), "cumulative_est_after": round(float(cumulative), 4)},
        )
        _fine_tune_after_prune(
            parts,
            train_loader,
            device,
            epochs=int(args.finetune_epochs_per_iter),
            crop_size=crop_size,
            alpha=alpha,
            fn_penalty=fn_penalty,
            saliency_beta=saliency_beta,
            separation_weight=separation_weight,
            separation_margin=separation_margin,
            lr=float(args.finetune_lr),
        )
        print(
            f"[pruning] iter {i}/{total_iters} finetune_done",
            {"epochs": int(args.finetune_epochs_per_iter), "lr": float(args.finetune_lr)},
        )
        val_eval = evaluate_ee_threshold_with_latency(parts, val_loader, device, float(args.ee_threshold))
        test_eval = evaluate_ee_threshold_with_latency(parts, eval_test_loader, device, float(args.ee_threshold))
        row = {
            "iteration": int(i),
            "prune_amount": float(amount),
            "cumulative_prune_ratio_estimate": float(cumulative),
            "top1_acc": float(val_eval["val_acc"]),
            "top5_acc": None,
            "sparsity_pct": float(_global_sparsity(parts) * 100.0),
            "latency_ms": float(val_eval["mean_latency_ms"]),
            "model_size_mb": float(_state_dict_size_mb(parts, cfg)),
            "exit_rate": float(val_eval["exit_rate"]),
            "test_top1_acc": float(test_eval["val_acc"]),
            "test_latency_ms": float(test_eval["mean_latency_ms"]),
            "layer_sparsity": _collect_layer_sparsity(parts),
            "layers_pruned_this_iter": touched_layers,
        }
        rows.append(row)
        print(
            f"[pruning] iter {i}/{total_iters} metrics",
            {
                "val_top1": round(float(row["top1_acc"]), 4),
                "test_top1": round(float(row["test_top1_acc"]), 4),
                "latency_ms": round(float(row["latency_ms"]), 3),
                "sparsity_pct": round(float(row["sparsity_pct"]), 3),
            },
        )

        if args.save_iter_checkpoints:
            pruning_meta = {
                "iteration": int(i),
                "prune_amount": float(amount),
                "cumulative_prune_ratio_estimate": float(cumulative),
                "source": str(source_path),
            }
            ckpt = _build_export_checkpoint(parts, cfg, pruning_meta=pruning_meta)
            torch.save(ckpt, out_dir / f"iter_{i:02d}_model.pt")
            print(f"[pruning] iter {i}/{total_iters} checkpoint saved", {"name": f"iter_{i:02d}_model.pt"})

    csv_path = out_dir / "metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "iteration",
                "prune_amount",
                "top1_acc",
                "top5_acc",
                "sparsity_pct",
                "latency_ms",
                "model_size_mb",
                "exit_rate",
                "test_top1_acc",
                "test_latency_ms",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r.get("iteration"),
                    r.get("prune_amount"),
                    r.get("top1_acc"),
                    r.get("top5_acc"),
                    r.get("sparsity_pct"),
                    r.get("latency_ms"),
                    r.get("model_size_mb"),
                    r.get("exit_rate"),
                    r.get("test_top1_acc"),
                    r.get("test_latency_ms"),
                ]
            )

    summary = {
        "created_at_unix": time.time(),
        "settings": {
            "data_root": str(data_root.resolve()),
            "source_weights": str(source_path.resolve()),
            "run_name": str(args.run_name),
            "batch_size": int(args.batch_size),
            "ee_threshold": float(args.ee_threshold),
            "prune_amounts": [float(x) for x in args.prune_amounts],
            "finetune_epochs_per_iter": int(args.finetune_epochs_per_iter),
            "finetune_lr": float(args.finetune_lr),
            "test_fraction": float(args.test_fraction),
            "test_subset_seed": int(args.test_subset_seed),
            "test_images_used": int(n_test_used),
            "test_images_total": int(len(test_loader.dataset)),
            "top5_note": "top5_acc is None for binary (num_classes=2).",
        },
        "rows": rows,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[pruning] complete: wrote {out_dir}")


if __name__ == "__main__":
    main()

"""Ablation: Stage-1 separation settings for stable 0.4 / 0.6 routing.

Compares a small set of phase-2 EE-loss configurations on top of a shared phase-1
backbone/final-head warm start. The goal is to widen class separation so that:

- clear forest scenes fall below ``p_fire <= 0.40`` and can exit early
- fire/smoke scenes rise above ``p_fire >= 0.60`` and stay on Deep Focus

Outputs:
- ``artifacts/ablations/stage1_separation_settings/<run>/metrics.json``
- ``artifacts/ablations/stage1_separation_settings/_summary/summary.json``
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from data.data_loader import default_dataset_root, make_loaders
from experiments.common import run_dir, save_metrics, save_parts_checkpoint
from models.ghostnet_ee import (
    build_active_ghost_net_parts,
    forward_train_both_exits,
    gap_flatten_features,
)
from training.cost_functions import early_exit_loss
from training.eval_loop import evaluate_ee_parts_final_only

INPUT_SIZE = 224
FOCUS_CROP_SIZE = 96
EXIT_AFTER_INNER_BLOCK = 4
BACKBONE_LR = 1e-4
BRANCH_LR = 1e-4
GLANCE_ADAPTER_LR = 4e-4
EXIT1_HEAD_TYPE = "dual_pool_mlp_no_norm"
EXIT1_HEAD_HIDDEN_DIM = 256
STABLE_CLEAR_PFIRE = 0.40
STABLE_FIRE_PFIRE = 0.60

DEFAULT_RUNS: list[dict[str, float | str]] = [
    {
        "name": "baseline",
        "phase2_alpha": 0.60,
        "phase2_fn_penalty": 20.0,
        "separation_weight": 0.20,
        "separation_margin": 0.45,
        "saliency_beta": 0.35,
    },
    {
        "name": "strong_sep",
        "phase2_alpha": 0.60,
        "phase2_fn_penalty": 20.0,
        "separation_weight": 0.35,
        "separation_margin": 0.70,
        "saliency_beta": 0.35,
    },
    {
        "name": "ee_focus",
        "phase2_alpha": 0.70,
        "phase2_fn_penalty": 20.0,
        "separation_weight": 0.35,
        "separation_margin": 0.70,
        "saliency_beta": 0.35,
    },
    {
        "name": "balanced_sep",
        "phase2_alpha": 0.70,
        "phase2_fn_penalty": 15.0,
        "separation_weight": 0.35,
        "separation_margin": 0.70,
        "saliency_beta": 0.35,
    },
]


def _build_loader(data_root: Path, batch_size: int):
    train_loader, val_loader, _test_loader = make_loaders(
        path=data_root,
        batch_size=batch_size,
        num_workers=0,
        input_size=INPUT_SIZE,
    )
    ds = train_loader.dataset
    labels = getattr(ds, "labels", None)
    if labels is None:
        return train_loader, val_loader
    n0 = sum(1 for y in labels if int(y) == 0)
    n1 = sum(1 for y in labels if int(y) == 1)
    if n0 == 0 or n1 == 0:
        return train_loader, val_loader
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
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
    )
    print(
        "[stage1_separation] balanced sampler enabled:",
        {"n_clear": int(n0), "n_fire": int(n1), "w_clear": w0, "w_fire": w1},
    )
    return balanced_loader, val_loader


def _set_requires_grad(parts: dict, *, backbone: bool, ee_sal: bool, final: bool) -> None:
    for p in parts["glance_backbone"].parameters():
        p.requires_grad = backbone
    for p in parts["focus_backbone"].parameters():
        p.requires_grad = backbone
    for p in parts["exit1"].parameters():
        p.requires_grad = ee_sal
    for p in parts["saliency_head"].parameters():
        p.requires_grad = ee_sal
    for p in parts["final_exit"].parameters():
        p.requires_grad = final


def _train_phase1(parts: dict, loader, device: torch.device, *, epochs: int) -> None:
    _set_requires_grad(parts, backbone=True, ee_sal=False, final=True)
    optimizer = torch.optim.Adam(
        list(parts["glance_backbone"].parameters())
        + list(parts["focus_backbone"].parameters())
        + list(parts["final_exit"].parameters()),
        lr=BACKBONE_LR,
    )
    for epoch in range(epochs):
        for m in parts.values():
            if isinstance(m, nn.Module):
                m.train()
        total = 0.0
        n = 0
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            _logits_ee, logits_final, _hm = forward_train_both_exits(
                parts, imgs, crop_size=FOCUS_CROP_SIZE, crop_mode="peak"
            )
            loss = nn.functional.cross_entropy(logits_final, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.item())
            n += 1
        print(
            f"[stage1_separation] phase1 epoch {epoch + 1}/{epochs} "
            f"train_loss={total / max(n, 1):.4f}"
        )


def _train_phase2(parts: dict, loader, device: torch.device, *, cfg: dict, epochs: int) -> None:
    _set_requires_grad(parts, backbone=True, ee_sal=True, final=False)
    for p in parts["focus_backbone"].parameters():
        p.requires_grad = False
    optimizer = torch.optim.Adam(
        [
            {"params": list(parts["exit1"].parameters()), "lr": BRANCH_LR},
            {"params": list(parts["saliency_head"].parameters()), "lr": BRANCH_LR},
            {"params": list(parts["glance_backbone"].parameters()), "lr": GLANCE_ADAPTER_LR},
        ]
    )
    for epoch in range(epochs):
        for m in parts.values():
            if isinstance(m, nn.Module):
                m.train()
        total = 0.0
        n = 0
        for imgs, labels in loader:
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
                parts, imgs, crop_size=FOCUS_CROP_SIZE, crop_mode="peak"
            )
            loss = early_exit_loss(
                logits_ee,
                logits_final,
                labels,
                alpha=float(cfg["phase2_alpha"]),
                fn_penalty=float(cfg["phase2_fn_penalty"]),
                heatmap=hm,
                saliency_beta=float(cfg["saliency_beta"]),
                ee_class_weights=ee_class_w,
                separation_weight=float(cfg["separation_weight"]),
                separation_margin=float(cfg["separation_margin"]),
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.item())
            n += 1
        print(
            f"[stage1_separation] {cfg['name']} phase2 epoch {epoch + 1}/{epochs} "
            f"train_loss={total / max(n, 1):.4f}"
        )


def _copy_module_state(parts: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for name, module in parts.items():
        if isinstance(module, nn.Module):
            out[name] = copy.deepcopy(module.state_dict())
    return out


def _load_module_state(parts: dict, state: dict[str, dict]) -> None:
    for name, module in parts.items():
        if isinstance(module, nn.Module) and name in state:
            module.load_state_dict(state[name], strict=True)


@torch.no_grad()
def _evaluate_stage1_band_metrics(parts: dict, loader, device: torch.device) -> dict[str, float | int]:
    for module in parts.values():
        if isinstance(module, nn.Module):
            module.eval()

    total = 0
    glance_correct = 0
    routed_correct = 0
    early_n = 0
    clear_n = 0
    fire_n = 0
    clear_stable_n = 0
    fire_stable_n = 0
    ambiguous_n = 0
    margin_values: list[float] = []
    margin_clear: list[float] = []
    margin_fire: list[float] = []

    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        feat = parts["glance_backbone"](imgs)
        logits_ee = parts["exit1"](feat)
        probs_ee = torch.softmax(logits_ee, dim=1)
        p_fire = probs_ee[:, 1]
        pred_glance = torch.argmax(logits_ee, dim=1)
        feat_focus = parts["focus_backbone"](feat)
        logits_final = parts["final_exit"](gap_flatten_features(feat_focus))

        margin = (logits_ee[:, 1] - logits_ee[:, 0]).detach().cpu()
        labels_cpu = labels.detach().cpu()
        p_fire_cpu = p_fire.detach().cpu()
        pred_glance_cpu = pred_glance.detach().cpu()
        pred_final_cpu = torch.argmax(logits_final, dim=1).detach().cpu()

        for i in range(labels.size(0)):
            y = int(labels_cpu[i].item())
            pf = float(p_fire_cpu[i].item())
            mg = float(margin[i].item())
            total += 1
            glance_correct += int(int(pred_glance_cpu[i].item()) == y)
            margin_values.append(mg)
            if y == 0:
                clear_n += 1
                margin_clear.append(mg)
                if pf <= STABLE_CLEAR_PFIRE:
                    clear_stable_n += 1
            else:
                fire_n += 1
                margin_fire.append(mg)
                if pf >= STABLE_FIRE_PFIRE:
                    fire_stable_n += 1

            if STABLE_CLEAR_PFIRE < pf < STABLE_FIRE_PFIRE:
                ambiguous_n += 1

            use_early = pf <= STABLE_CLEAR_PFIRE
            if use_early:
                early_n += 1
                pred = int(pred_glance_cpu[i].item())
            else:
                pred = int(pred_final_cpu[i].item())
            routed_correct += int(pred == y)

    margin_gap = (
        float(sum(margin_fire) / max(len(margin_fire), 1))
        - float(sum(margin_clear) / max(len(margin_clear), 1))
    )
    margin_mean = float(sum(margin_values) / max(len(margin_values), 1))
    margin_std = 0.0
    if margin_values:
        t = torch.tensor(margin_values, dtype=torch.float32)
        margin_std = float(t.std(unbiased=False).item())

    return {
        "n_samples": int(total),
        "val_acc_glance_only": float(glance_correct / max(total, 1)),
        "val_acc_band_routing": float(routed_correct / max(total, 1)),
        "early_exit_rate_band": float(early_n / max(total, 1)),
        "clear_stable_exit_rate": float(clear_stable_n / max(clear_n, 1)),
        "fire_stable_deep_rate": float(fire_stable_n / max(fire_n, 1)),
        "ambiguous_rate": float(ambiguous_n / max(total, 1)),
        "margin_mean": float(margin_mean),
        "margin_std": float(margin_std),
        "margin_mean_clear": float(sum(margin_clear) / max(len(margin_clear), 1)),
        "margin_mean_fire": float(sum(margin_fire) / max(len(margin_fire), 1)),
        "margin_gap": float(margin_gap),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Sequential EE ablation over Stage-1 separation settings."
    )
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--phase1-epochs", type=int, default=12)
    ap.add_argument("--phase2-epochs", type=int, default=12)
    ap.add_argument(
        "--save-checkpoints",
        action="store_true",
        help="Save model.pt for each run (large).",
    )
    args = ap.parse_args()

    root = Path(args.data_root) if args.data_root else default_dataset_root()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = _build_loader(root, batch_size=args.batch_size)

    print(
        f"[stage1_separation] data_root={root.resolve()}  device={device}  "
        f"phase1_epochs={args.phase1_epochs}  phase2_epochs={args.phase2_epochs}  "
        f"batch_size={args.batch_size}"
    )

    base_parts = build_active_ghost_net_parts(
        num_classes=2,
        pretrained=True,
        exit_after_inner_block=EXIT_AFTER_INNER_BLOCK,
        exit_head_type=EXIT1_HEAD_TYPE,
        exit_head_hidden_dim=EXIT1_HEAD_HIDDEN_DIM,
    )
    for module in base_parts.values():
        if isinstance(module, nn.Module):
            module.to(device)

    print("\n[stage1_separation] shared phase1 warm start …")
    _train_phase1(base_parts, train_loader, device, epochs=args.phase1_epochs)
    phase1_state = _copy_module_state(base_parts)

    runs_out: list[dict] = []
    summary_dir = run_dir("stage1_separation_settings", "_summary")
    for idx, cfg in enumerate(DEFAULT_RUNS, start=1):
        name = str(cfg["name"])
        print(
            f"\n[stage1_separation] ({idx}/{len(DEFAULT_RUNS)}) run={name} "
            f"alpha={cfg['phase2_alpha']} fn={cfg['phase2_fn_penalty']} "
            f"sep_w={cfg['separation_weight']} sep_m={cfg['separation_margin']}"
        )
        parts = build_active_ghost_net_parts(
            num_classes=2,
            pretrained=True,
            exit_after_inner_block=EXIT_AFTER_INNER_BLOCK,
            exit_head_type=EXIT1_HEAD_TYPE,
            exit_head_hidden_dim=EXIT1_HEAD_HIDDEN_DIM,
        )
        for module in parts.values():
            if isinstance(module, nn.Module):
                module.to(device)
        _load_module_state(parts, phase1_state)
        _train_phase2(parts, train_loader, device, cfg=cfg, epochs=args.phase2_epochs)

        final_metrics = evaluate_ee_parts_final_only(parts, val_loader, device)
        band_metrics = _evaluate_stage1_band_metrics(parts, val_loader, device)
        row = {
            "name": name,
            "phase1_epochs": int(args.phase1_epochs),
            "phase2_epochs": int(args.phase2_epochs),
            "phase2_alpha": float(cfg["phase2_alpha"]),
            "phase2_fn_penalty": float(cfg["phase2_fn_penalty"]),
            "separation_weight": float(cfg["separation_weight"]),
            "separation_margin": float(cfg["separation_margin"]),
            "saliency_beta": float(cfg["saliency_beta"]),
            "stable_clear_pfire": STABLE_CLEAR_PFIRE,
            "stable_fire_pfire": STABLE_FIRE_PFIRE,
            "val_loss_final_only": float(final_metrics["val_loss"]),
            "val_acc_final_only": float(final_metrics["val_acc"]),
            "confusion_final_only": final_metrics["confusion"],
            **band_metrics,
        }
        out = run_dir("stage1_separation_settings", name)
        save_metrics(out / "metrics.json", row)
        if args.save_checkpoints:
            save_parts_checkpoint(parts, out / "model.pt")
        runs_out.append(row)
        print(
            f"[stage1_separation] {name}: final_acc={row['val_acc_final_only']:.4f}  "
            f"band_acc={row['val_acc_band_routing']:.4f}  "
            f"clear<=0.4={row['clear_stable_exit_rate']:.4f}  "
            f"fire>=0.6={row['fire_stable_deep_rate']:.4f}  "
            f"ambiguous={row['ambiguous_rate']:.4f}  "
            f"margin_gap={row['margin_gap']:.4f}"
        )

    payload = {
        "settings": {
            "data_root": str(root.resolve()),
            "batch_size": int(args.batch_size),
            "phase1_epochs": int(args.phase1_epochs),
            "phase2_epochs": int(args.phase2_epochs),
            "stable_clear_pfire": STABLE_CLEAR_PFIRE,
            "stable_fire_pfire": STABLE_FIRE_PFIRE,
            "exit_head_type": EXIT1_HEAD_TYPE,
            "exit_head_hidden_dim": EXIT1_HEAD_HIDDEN_DIM,
        },
        "runs": runs_out,
    }
    out_json = summary_dir / "summary.json"
    save_metrics(out_json, payload)
    print(f"\n[stage1_separation] wrote {out_json.resolve()}")


if __name__ == "__main__":
    main()

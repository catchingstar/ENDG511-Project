"""Diagnose and calibrate early-exit branch saturation.

This script helps when Stage-1 confidence is flat (e.g. ~0.4 / ~0.6 for most frames).

Features:
- Print raw early-exit logits statistics.
- Sweep temperature scaling for Softmax(logits / T) and report early-exit rate at tau.
- Optional probability recentering using class-conditional means.
- Optional quick fine-tuning of only the EE branch on clear samples (2 epochs default).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from data.data_loader import default_dataset_root, make_loaders
from models.ghostnet_ee import (
    build_active_ghost_net_parts,
    calibrate_ee_logits,
    ee_parts_build_kwargs_from_config,
)


def _make_loader(data_root: Path, *, batch_size: int = 32, input_size: int = 224):
    train_loader, val_loader, _test_loader = make_loaders(
        path=data_root,
        batch_size=batch_size,
        num_workers=0,
        input_size=input_size,
    )
    return train_loader, val_loader


def _load_parts(weights_path: Path, device: torch.device) -> tuple[dict, dict]:
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    cfg = (ckpt.get("config") or {}) if isinstance(ckpt, dict) else {}
    parts = build_active_ghost_net_parts(
        num_classes=2,
        pretrained=True,
        **ee_parts_build_kwargs_from_config(cfg),
    )
    for v in parts.values():
        if isinstance(v, nn.Module):
            v.to(device)
            v.eval()
    if isinstance(ckpt, dict):
        for name, module in parts.items():
            if isinstance(module, nn.Module) and name in ckpt:
                module.load_state_dict(ckpt[name], strict=True)
    return parts, cfg


@torch.no_grad()
def _collect_logits_labels(parts: dict, loader, device: torch.device):
    logits_all = []
    labels_all = []
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        feat = parts["glance_backbone"](imgs)
        logits = parts["exit1"](feat)
        logits_all.append(logits.detach().cpu())
        labels_all.append(labels.detach().cpu())
    if not logits_all:
        return torch.empty(0, 2), torch.empty(0, dtype=torch.long)
    return torch.cat(logits_all, dim=0), torch.cat(labels_all, dim=0)


def _probs_from_logits(
    logits: torch.Tensor,
    temperature: float,
    clear_bias: float = 0.0,
) -> torch.Tensor:
    logits_cal = calibrate_ee_logits(
        logits,
        temperature=temperature,
        clear_bias=clear_bias,
    )
    return torch.softmax(logits_cal, dim=1)


def _recenter_pclear(
    p_clear: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, float, float, float]:
    """Shift p(clear) by class-conditional midpoint so decision center is near 0.5."""
    clear_mask = labels == 0
    fire_mask = labels == 1
    if int(clear_mask.sum()) == 0 or int(fire_mask.sum()) == 0:
        return p_clear, 0.0, float("nan"), float("nan")

    mean_clear = float(p_clear[clear_mask].mean().item())
    mean_fire = float(p_clear[fire_mask].mean().item())
    center = 0.5 * (mean_clear + mean_fire)
    shift = 0.5 - center
    p_adj = torch.clamp(p_clear + shift, min=0.0, max=1.0)
    return p_adj, float(shift), mean_clear, mean_fire


def _report_temperature_sweep(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    tau: float,
    temperatures: list[float],
    use_recentering: bool,
    clear_bias: float,
    min_std: float,
    min_spread: float,
    min_gap: float,
    selection_objective: str,
) -> dict | None:
    print(
        f"\nTemperature sweep (tau={tau:.2f}, recenter={use_recentering}, "
        f"clear_bias={clear_bias:+.2f}, objective={selection_objective}):"
    )
    best = None
    candidates: list[dict] = []
    for temp in temperatures:
        probs = _probs_from_logits(logits, temp, clear_bias)
        p_clear = probs[:, 0]
        shift = 0.0
        mean_clear = float("nan")
        mean_fire = float("nan")
        if use_recentering:
            p_clear, shift, mean_clear, mean_fire = _recenter_pclear(p_clear, labels)
        class_gap = float("nan")
        clear_mask = labels == 0
        fire_mask = labels == 1
        if int(clear_mask.sum()) > 0 and int(fire_mask.sum()) > 0:
            pclear_mean_clear = float(p_clear[clear_mask].mean().item())
            pclear_mean_fire = float(p_clear[fire_mask].mean().item())
            class_gap = float(pclear_mean_clear - pclear_mean_fire)
        pred = (p_clear < 0.5).long()  # class 1 if p_clear < 0.5
        acc = float((pred == labels).float().mean().item())
        eer = float((p_clear >= tau).float().mean().item()) * 100.0
        std = float(p_clear.std().item())
        spread = float((p_clear.max() - p_clear.min()).item())
        line = (
            f"  T={temp:>4.2f} | EER={eer:>6.2f}% | acc={acc:>5.3f} "
            f"| pclear std={std:>7.5f} spread={spread:>7.5f} gap={class_gap:>7.5f}"
        )
        if use_recentering:
            line += (
                f" | shift={shift:+.4f} mean_clear={mean_clear:.4f} mean_fire={mean_fire:.4f}"
            )
        print(line)
        candidate = {
            "temp": float(temp),
            "eer": float(eer),
            "acc": float(acc),
            "std": float(std),
            "spread": float(spread),
            "shift": float(shift),
            "mean_clear": float(mean_clear),
            "mean_fire": float(mean_fire),
            "gap": float(class_gap),
            "clear_bias": float(clear_bias),
        }
        candidates.append(candidate)
        if best is None:
            best = candidate
        else:
            # Default fallback: prefer higher accuracy first, then higher early-exit rate.
            if (candidate["acc"], candidate["eer"]) > (best["acc"], best["eer"]):
                best = candidate

    def _balanced_score(pool: list[dict], cand: dict) -> float:
        if len(pool) <= 1:
            return 1.0

        def _norm(key: str) -> float:
            vals = [float(x[key]) for x in pool]
            lo = min(vals)
            hi = max(vals)
            if hi <= lo + 1e-9:
                return 1.0
            return (float(cand[key]) - lo) / (hi - lo)

        # Balance predictive quality and routing separation without letting one dominate.
        return 0.5 * _norm("acc") + 0.4 * _norm("gap") + 0.1 * _norm("eer")

    best_stable = None
    stable_pool = [
        c
        for c in candidates
        if (
            c["std"] >= float(min_std)
            and c["spread"] >= float(min_spread)
            and c["gap"] >= float(min_gap)
        )
    ]
    if stable_pool:
        if selection_objective == "routing":
            # Prefer cleaner class separation first, then accuracy, then routing efficiency.
            best_stable = max(
                stable_pool,
                key=lambda c: (c["gap"], c["acc"], c["eer"], c["std"]),
            )
        elif selection_objective == "accuracy":
            # Prefer validation accuracy first, while staying inside the stability pool.
            best_stable = max(
                stable_pool,
                key=lambda c: (c["acc"], c["gap"], c["eer"], c["std"]),
            )
        else:
            # Blend accuracy and class separation, then break ties with routing efficiency.
            best_stable = max(
                stable_pool,
                key=lambda c: (
                    _balanced_score(stable_pool, c),
                    c["acc"],
                    c["gap"],
                    c["eer"],
                    c["std"],
                ),
            )

    if best_stable is not None:
        chosen = best_stable
        chosen_source = "stable_pool"
    else:
        chosen = best
        chosen_source = "fallback_best_acc"
    if chosen is not None:
        eer, acc, temp = chosen["eer"], chosen["acc"], chosen["temp"]
        print(
            f"Chosen temperature: T={temp:.2f}  EER={eer:.2f}%  acc={acc:.3f} "
            f"gap={chosen['gap']:.4f} "
            f"(tau={tau:.2f}, recenter={use_recentering}, "
            f"objective={selection_objective}, source={chosen_source}, "
            f"stable_pool={len(stable_pool)}, min_std={min_std:.2f}, "
            f"min_spread={min_spread:.2f}, min_gap={min_gap:.2f})"
        )
        chosen = dict(chosen)
        chosen["selection_objective"] = str(selection_objective)
        chosen["selection_source"] = str(chosen_source)
        if selection_objective == "balanced" and stable_pool:
            chosen["selection_score"] = float(_balanced_score(stable_pool, chosen))
    return chosen


def _print_logit_diagnostics(logits: torch.Tensor, labels: torch.Tensor) -> None:
    if logits.numel() == 0:
        print("No logits collected.")
        return
    clear_logit = logits[:, 0]
    fire_logit = logits[:, 1]
    margin = fire_logit - clear_logit
    print("EE logits diagnostics:")
    print(
        f"  clear_logit mean={clear_logit.mean():.4f} std={clear_logit.std():.4f} "
        f"min={clear_logit.min():.4f} max={clear_logit.max():.4f}"
    )
    print(
        f"  fire_logit  mean={fire_logit.mean():.4f} std={fire_logit.std():.4f} "
        f"min={fire_logit.min():.4f} max={fire_logit.max():.4f}"
    )
    print(
        f"  margin(fire-clear) mean={margin.mean():.4f} std={margin.std():.4f} "
        f"min={margin.min():.4f} max={margin.max():.4f}"
    )
    if labels.numel() > 0:
        clear_mask = labels == 0
        fire_mask = labels == 1
        if int(clear_mask.sum()) > 0:
            m0 = margin[clear_mask]
            print(
                f"  margin | clear samples mean={m0.mean():.4f} std={m0.std():.4f} n={int(clear_mask.sum())}"
            )
        if int(fire_mask.sum()) > 0:
            m1 = margin[fire_mask]
            print(
                f"  margin | fire  samples mean={m1.mean():.4f} std={m1.std():.4f} n={int(fire_mask.sum())}"
            )


def _fine_tune_ee_on_clear(
    parts: dict,
    train_loader,
    device: torch.device,
    *,
    epochs: int = 2,
    lr: float = 1e-3,
    clear_bias: float = 1.25,
) -> None:
    print(
        "\nFine-tuning EE head with class-weighted CE "
        f"(clear-biased): epochs={epochs}, lr={lr}, clear_bias={clear_bias:.2f}"
    )
    for p in parts["glance_backbone"].parameters():
        p.requires_grad = False
    for p in parts["focus_backbone"].parameters():
        p.requires_grad = False
    for p in parts["final_exit"].parameters():
        p.requires_grad = False
    for p in parts["saliency_head"].parameters():
        p.requires_grad = False
    for p in parts["exit1"].parameters():
        p.requires_grad = True

    opt = torch.optim.Adam(parts["exit1"].parameters(), lr=lr)
    parts["exit1"].train()
    parts["glance_backbone"].eval()
    for ep in range(epochs):
        total_loss = 0.0
        n_batches = 0
        n_samples = 0
        n_clear = 0
        n_fire = 0
        for imgs, labels in train_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            n0 = int((labels == 0).sum().item())
            n1 = int((labels == 1).sum().item())
            n_clear += n0
            n_fire += n1
            if n0 == 0 and n1 == 0:
                continue

            # Batch-adaptive class weights (inverse frequency) with optional clear bias.
            if n0 > 0 and n1 > 0:
                w0 = float(n1) / float(n0 + n1)
                w1 = float(n0) / float(n0 + n1)
            elif n0 > 0:
                w0, w1 = 1.0, 0.2
            else:
                w0, w1 = 0.2, 1.0
            w0 *= float(clear_bias)
            class_w = torch.tensor([w0, w1], dtype=torch.float32, device=device)

            with torch.no_grad():
                feat = parts["glance_backbone"](imgs)
            logits = parts["exit1"](feat)
            loss = F.cross_entropy(logits, labels, weight=class_w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            n_batches += 1
            n_samples += int(labels.numel())
        avg = total_loss / max(n_batches, 1)
        print(
            f"  epoch {ep + 1}/{epochs}: loss={avg:.4f} "
            f"samples={n_samples} clear={n_clear} fire={n_fire}"
        )
    parts["exit1"].eval()


def main() -> None:
    ap = argparse.ArgumentParser(description="Diagnose and calibrate EE branch saturation.")
    ap.add_argument("--weights", type=str, default=str(_PKG / "weights" / "final_ee_model.pt"))
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument(
        "--tau",
        type=float,
        default=0.50,
        help="Reference routing threshold for reporting calibration stats.",
    )
    ap.add_argument(
        "--temps",
        type=float,
        nargs="+",
        default=[0.80, 0.90, 1.00],
        help="Conservative temperature values to test around the uncalibrated model.",
    )
    ap.add_argument(
        "--recenter",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply class-conditional p(clear) recentering before EER/acc stats (default: disabled).",
    )
    ap.add_argument(
        "--fine-tune-clear",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run quick EE-head-only fine-tuning on clear samples (default: disabled).",
    )
    ap.add_argument("--ft-epochs", type=int, default=5)
    ap.add_argument("--ft-lr", type=float, default=1e-4)
    ap.add_argument(
        "--ft-clear-bias",
        type=float,
        default=1.25,
        help="Extra multiplier for clear-class loss weight during EE fine-tuning.",
    )
    ap.add_argument(
        "--save-calibrated",
        type=str,
        default=str(_PKG / "weights" / "final_ee_model_calibrated.pt"),
        help="Where to save checkpoint after optional fine-tuning.",
    )
    ap.add_argument(
        "--clear-bias",
        type=float,
        default=0.2,
        help="Bias added to the clear logit before softmax(logits / T).",
    )
    ap.add_argument(
        "--min-std",
        type=float,
        default=0.16,
        help="Minimum p(clear) std for candidates considered sufficiently separated.",
    )
    ap.add_argument(
        "--min-spread",
        type=float,
        default=0.75,
        help="Minimum p(clear) spread (max-min) for stable candidate pool.",
    )
    ap.add_argument(
        "--min-gap",
        type=float,
        default=0.65,
        help="Minimum class-mean p(clear) gap: mean(clear)-mean(fire).",
    )
    ap.add_argument(
        "--selection-objective",
        choices=("routing", "accuracy", "balanced"),
        default="accuracy",
        help=(
            "How to choose the recommended temperature: "
            "'routing' favors stronger class separation for EE decisions; "
            "'accuracy' favors the highest validation accuracy within the stable pool; "
            "'balanced' trades off accuracy and separation."
        ),
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.data_root) if args.data_root else default_dataset_root()
    weights_path = Path(args.weights)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing weights: {weights_path}")

    parts, model_cfg = _load_parts(weights_path, device)
    train_loader, val_loader = _make_loader(
        root,
        batch_size=args.batch_size,
        input_size=int(model_cfg.get("input_size", 224)),
    )

    print(f"device={device}  data_root={root.resolve()}  weights={weights_path.resolve()}")
    logits, labels = _collect_logits_labels(parts, val_loader, device)
    _print_logit_diagnostics(logits, labels)
    best_pre = _report_temperature_sweep(
        logits,
        labels,
        tau=float(args.tau),
        temperatures=[float(t) for t in args.temps],
        use_recentering=bool(args.recenter),
        clear_bias=float(args.clear_bias),
        min_std=float(args.min_std),
        min_spread=float(args.min_spread),
        min_gap=float(args.min_gap),
        selection_objective=str(args.selection_objective),
    )
    best_post = None

    if args.fine_tune_clear:
        _fine_tune_ee_on_clear(
            parts,
            train_loader,
            device,
            epochs=int(args.ft_epochs),
            lr=float(args.ft_lr),
            clear_bias=float(args.ft_clear_bias),
        )
        logits2, labels2 = _collect_logits_labels(parts, val_loader, device)
        print("\nAfter fine-tuning:")
        _print_logit_diagnostics(logits2, labels2)
        best_post = _report_temperature_sweep(
            logits2,
            labels2,
            tau=float(args.tau),
            temperatures=[float(t) for t in args.temps],
            use_recentering=bool(args.recenter),
            clear_bias=float(args.clear_bias),
            min_std=float(args.min_std),
            min_spread=float(args.min_spread),
            min_gap=float(args.min_gap),
            selection_objective=str(args.selection_objective),
        )

    out = Path(args.save_calibrated)
    out.parent.mkdir(parents=True, exist_ok=True)
    best = best_post if best_post is not None else best_pre
    ckpt = {k: v.state_dict() for k, v in parts.items() if isinstance(v, nn.Module)}
    ckpt["config"] = dict(model_cfg)
    ckpt["calibration"] = {
        "fine_tune_clear": bool(args.fine_tune_clear),
        "ft_epochs": int(args.ft_epochs),
        "ft_lr": float(args.ft_lr),
        "ft_clear_bias": float(args.ft_clear_bias),
        "temps_tested": [float(t) for t in args.temps],
        "tau": float(args.tau),
        "recenter": bool(args.recenter),
        "clear_bias": float(args.clear_bias),
        "min_std": float(args.min_std),
        "min_spread": float(args.min_spread),
        "min_gap": float(args.min_gap),
        "selection_objective": str(args.selection_objective),
        "recommended": best,
    }
    torch.save(ckpt, out)
    print(f"Saved calibrated checkpoint: {out.resolve()}")


if __name__ == "__main__":
    main()

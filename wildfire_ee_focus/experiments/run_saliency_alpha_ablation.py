"""Ablation: joint training grid over ``alpha`` (exit1 vs final CE mix) and ``saliency_beta``.

``alpha`` weights :func:`training.cost_functions.early_exit_loss` between Stage-1 and
Stage-2 logits; ``saliency_beta`` scales the differentiable global saliency auxiliary
term (see ``saliency_weak_localization_loss``).

Writes ``artifacts/ablations/saliency_alpha_grid/_summary/summary.json`` and one
subfolder per grid cell with ``metrics.json`` (and optional ``model.pt``).

Default is a **4×4** (α × β) joint-training grid (16 runs × ``epochs``); override with
``--alphas`` / ``--saliency-betas`` / ``--saliency-gammas`` when you want a smaller sweep.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import torch
from torch import nn

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from data.data_loader import default_dataset_root, make_loaders
from experiments.common import run_dir, save_metrics, save_parts_checkpoint
from experiments.ee_train import train_joint
# Default 4×4 α×β grid (single γ → 16 joint-training cells).
DEFAULT_ALPHAS_GRID = (0.3, 0.35, 0.4, 0.5)
DEFAULT_SALIENCY_BETAS_GRID = (0.0, 0.1, 0.2, 0.35)
DEFAULT_SALIENCY_GAMMAS_GRID = (3.0,)
from models.ghostnet_ee import (
    build_active_ghost_net_parts,
    gap_flatten_features,
)
from training.eval_loop import evaluate_ee_parts_final_only, evaluate_ee_threshold


def _tag(alpha: float, saliency_beta: float) -> str:
    """Filesystem-safe run name, e.g. ``a0p4_sb0p2``."""
    a = f"{alpha:g}".replace(".", "p")
    s = f"{saliency_beta:g}".replace(".", "p")
    return f"a{a}_sb{s}"


def _tag_ext(alpha: float, saliency_beta: float, saliency_gamma: float, saliency_mode: str) -> str:
    mode = saliency_mode.replace("-", "")
    g = f"{saliency_gamma:g}".replace(".", "p")
    return f"{_tag(alpha, saliency_beta)}_sg{g}_{mode}"


def _peak_center_from_heatmap(heatmap: torch.Tensor, *, out_h: int, out_w: int) -> tuple[float, float]:
    hm = heatmap.squeeze().detach().float().cpu()
    idx = int(torch.argmax(hm).item())
    y, x = divmod(idx, int(hm.shape[1]))
    scale_y = float(out_h) / float(hm.shape[0])
    scale_x = float(out_w) / float(hm.shape[1])
    return float(x) * scale_x, float(y) * scale_y


def _bbox_from_center(*, cx: float, cy: float, crop_size: int, img_h: int, img_w: int):
    s = int(min(crop_size, img_h, img_w))
    half = s // 2
    x1 = int(round(cx)) - half
    y1 = int(round(cy)) - half
    x1 = max(0, min(x1, img_w - s))
    y1 = max(0, min(y1, img_h - s))
    return x1, y1, x1 + s, y1 + s


def _spatial_prior(
    *,
    h: int,
    w: int,
    center_y: float,
    sigma_x: float,
    sigma_y: float,
    device: torch.device,
) -> torch.Tensor:
    ys = torch.linspace(0.0, 1.0, steps=h, device=device).view(h, 1)
    xs = torch.linspace(0.0, 1.0, steps=w, device=device).view(1, w)
    cx, cy = 0.5, float(center_y)
    g = torch.exp(
        -(
            ((xs - cx) ** 2) / (2.0 * sigma_x**2)
            + ((ys - cy) ** 2) / (2.0 * sigma_y**2)
        )
    )
    g = g / g.max().clamp_min(1e-8)
    return g.unsqueeze(0).unsqueeze(0)


def _fire_gradcam_from_exit1(feat_glance: torch.Tensor, logits_ee: torch.Tensor) -> torch.Tensor:
    score = logits_ee[:, 1]
    grads = torch.autograd.grad(
        outputs=score.sum(),
        inputs=feat_glance,
        retain_graph=True,
        create_graph=False,
        allow_unused=False,
    )[0]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * feat_glance).sum(dim=1, keepdim=True))
    cam = cam.detach()
    cam = cam - cam.amin(dim=(2, 3), keepdim=True)
    cam = cam / cam.amax(dim=(2, 3), keepdim=True).clamp_min(1e-8)
    return cam


def _contrastive_gradcam_from_exit1(feat_glance: torch.Tensor, logits_ee: torch.Tensor) -> torch.Tensor:
    score = logits_ee[:, 1] - logits_ee[:, 0]
    grads = torch.autograd.grad(
        outputs=score.sum(),
        inputs=feat_glance,
        retain_graph=True,
        create_graph=False,
        allow_unused=False,
    )[0]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * feat_glance).sum(dim=1, keepdim=True))
    cam = cam.detach()
    cam = cam - cam.amin(dim=(2, 3), keepdim=True)
    cam = cam / cam.amax(dim=(2, 3), keepdim=True).clamp_min(1e-8)
    return cam


def _evaluate_ee_threshold_with_saliency(
    parts: dict,
    loader,
    device: torch.device,
    *,
    ee_threshold: float,
    ee_temperature: float,
    saliency_mode: str,
    saliency_gamma: float,
    prior_center_y: float,
    prior_sigma_x: float,
    prior_sigma_y: float,
) -> dict:
    """
    EE-routing eval with calibrated threshold and inference-style saliency controls.
    """
    for p in parts.values():
        if isinstance(p, nn.Module):
            p.eval()
    t = max(float(ee_temperature), 1e-4)
    correct = total = early_n = 0
    tn = fp = fn = tp = 0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        for i in range(imgs.size(0)):
            x = imgs[i : i + 1]
            with torch.enable_grad():
                feat = parts["glance_backbone"](x)
                feat.requires_grad_(True)
                logits_ee = parts["exit1"](feat)
                probs = torch.softmax(logits_ee / t, dim=1)
                p_clear = float(probs[0, 0].item())
                if p_clear >= ee_threshold:
                    logits = logits_ee / t
                    mode = "Early Exit"
                else:
                    if saliency_mode == "gradcam-fire":
                        heat = _fire_gradcam_from_exit1(feat, logits_ee)
                    elif saliency_mode == "gradcam-contrast":
                        heat = _contrastive_gradcam_from_exit1(feat, logits_ee)
                    else:
                        heat = torch.sigmoid(parts["saliency_head"](feat)).detach()
                    prior = _spatial_prior(
                        h=int(heat.shape[2]),
                        w=int(heat.shape[3]),
                        center_y=prior_center_y,
                        sigma_x=prior_sigma_x,
                        sigma_y=prior_sigma_y,
                        device=heat.device,
                    )
                    heat = heat * prior
                    heat = heat / heat.amax(dim=(2, 3), keepdim=True).clamp_min(1e-8)
                    heat = torch.pow(heat, float(saliency_gamma))
                    cx, cy = _peak_center_from_heatmap(
                        heat, out_h=int(x.shape[2]), out_w=int(x.shape[3])
                    )
                    x1, y1, x2, y2 = _bbox_from_center(
                        cx=cx, cy=cy, crop_size=96, img_h=int(x.shape[2]), img_w=int(x.shape[3])
                    )
                    crop = x[:, :, y1:y2, x1:x2]
                    with torch.no_grad():
                        feat_crop = parts["glance_backbone"](crop)
                        feat_focus = parts["focus_backbone"](feat_crop)
                        logits = parts["final_exit"](gap_flatten_features(feat_focus))
                    mode = "Deep Focus"
            pred = int(torch.argmax(logits, dim=1).item())
            y = int(labels[i].item())
            correct += int(pred == y)
            total += 1
            if mode == "Early Exit":
                early_n += 1
            if y == 0 and pred == 0:
                tn += 1
            elif y == 0 and pred == 1:
                fp += 1
            elif y == 1 and pred == 0:
                fn += 1
            else:
                tp += 1
    return {
        "val_acc": correct / max(total, 1),
        "exit_rate": early_n / max(total, 1),
        "confusion": [[tn, fp], [fn, tp]],
        "n_samples": total,
        "threshold": ee_threshold,
        "temperature": t,
        "saliency_mode": saliency_mode,
        "saliency_gamma": saliency_gamma,
        "prior_center_y": prior_center_y,
        "prior_sigma_x": prior_sigma_x,
        "prior_sigma_y": prior_sigma_y,
    }


def _plot_grids(summary: dict, out_dir: Path) -> None:
    """Save heatmaps of val accuracy for final-only and EE-routing eval."""
    import matplotlib.pyplot as plt
    import numpy as np

    runs = summary.get("runs") or []
    if not runs:
        return

    alphas = sorted({float(r["alpha"]) for r in runs})
    betas = sorted({float(r["saliency_beta"]) for r in runs})
    if len(alphas) < 2 and len(betas) < 2:
        return

    def mat(key_acc: str) -> np.ndarray:
        z = np.full((len(alphas), len(betas)), np.nan, dtype=np.float64)
        for r in runs:
            i = alphas.index(float(r["alpha"]))
            j = betas.index(float(r["saliency_beta"]))
            z[i, j] = float(r.get(key_acc, 0.0) or 0.0)
        return z

    z_final = mat("val_acc_final_only")
    z_ee = mat("val_acc_ee_routing")

    for z, title, fname in (
        (z_final, "Val acc — always deep path (final logits)", "fig_saliency_alpha_grid_final_only.png"),
        (z_ee, f"Val acc — EE routing (τ={summary.get('settings', {}).get('ee_threshold')})", "fig_saliency_alpha_grid_ee_routing.png"),
    ):
        if np.all(np.isnan(z)):
            continue
        fig, ax = plt.subplots(figsize=(max(5.0, len(betas) * 1.2), max(4.0, len(alphas) * 0.9)))
        im = ax.imshow(z, aspect="auto", cmap="viridis", vmin=np.nanmin(z), vmax=np.nanmax(z))
        ax.set_xticks(range(len(betas)))
        ax.set_xticklabels([f"{b:g}" for b in betas])
        ax.set_yticks(range(len(alphas)))
        ax.set_yticklabels([f"{a:g}" for a in alphas])
        ax.set_xlabel("saliency_beta")
        ax.set_ylabel("alpha")
        ax.set_title(title)
        for i in range(z.shape[0]):
            for j in range(z.shape[1]):
                v = z[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.3f}", ha="center", va="center", color="white", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=150)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Grid ablation: alpha vs saliency_beta (joint EE training)."
    )
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=list(DEFAULT_ALPHAS_GRID),
        help="Weights for Stage-1 vs Stage-2 in early_exit_loss (default: 4×4 grid αs).",
    )
    ap.add_argument(
        "--saliency-betas",
        type=float,
        nargs="+",
        default=list(DEFAULT_SALIENCY_BETAS_GRID),
        help="Scale for saliency_weak_localization_loss (default: 4×4 grid βs).",
    )
    ap.add_argument(
        "--ee-threshold",
        type=float,
        default=0.70,
        help="Threshold for evaluate_ee_threshold (P(clear) early exit).",
    )
    ap.add_argument(
        "--ee-temperature",
        type=float,
        default=1.0,
        help="Temperature scaling for Stage-1 softmax: Softmax(logits / T).",
    )
    ap.add_argument(
        "--saliency-mode",
        type=str,
        choices=["activation", "gradcam-fire", "gradcam-contrast"],
        default="activation",
        help="Saliency type used for Deep Focus crop selection during EE routing eval.",
    )
    ap.add_argument(
        "--saliency-gammas",
        type=float,
        nargs="+",
        default=list(DEFAULT_SALIENCY_GAMMAS_GRID),
        help="Power-law sharpness for EE-routing eval heatmap (default: single γ → true 4×4 α×β plot).",
    )
    ap.add_argument("--prior-center-y", type=float, default=0.58)
    ap.add_argument("--prior-sigma-x", type=float, default=0.28)
    ap.add_argument("--prior-sigma-y", type=float, default=0.22)
    ap.add_argument(
        "--save-checkpoints",
        action="store_true",
        help="Save model.pt for each grid cell (large).",
    )
    ap.add_argument(
        "--plot",
        action="store_true",
        help="Write heatmap PNGs under saliency_alpha_grid/_summary/.",
    )
    args = ap.parse_args()

    root = Path(args.data_root) if args.data_root else default_dataset_root()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, _test_loader = make_loaders(
        path=root,
        batch_size=args.batch_size,
        num_workers=0,
    )

    grid = list(itertools.product(args.alphas, args.saliency_betas, args.saliency_gammas))
    print(
        f"[saliency_alpha] data_root={root.resolve()}  device={device}  "
        f"grid={len(grid)}  epochs={args.epochs}  ee_threshold={args.ee_threshold}  "
        f"T={args.ee_temperature}  saliency_mode={args.saliency_mode}"
    )

    summary_dir = run_dir("saliency_alpha_grid", "_summary")
    runs_out: list[dict] = []

    for idx, (alpha, saliency_beta, saliency_gamma) in enumerate(grid, start=1):
        tag = _tag_ext(alpha, saliency_beta, saliency_gamma, args.saliency_mode)
        print(
            f"\n[saliency_alpha] ({idx}/{len(grid)}) alpha={alpha}  "
            f"saliency_beta={saliency_beta}  saliency_gamma={saliency_gamma}  → {tag}"
        )

        parts = build_active_ghost_net_parts(num_classes=2, pretrained=True, exit_after_inner_block=None)
        train_joint(
            parts,
            train_loader,
            device,
            args.epochs,
            args.lr,
            alpha,
            saliency_beta=saliency_beta,
            label=f"joint_{tag}",
        )

        m_final = evaluate_ee_parts_final_only(parts, val_loader, device)
        m_ee = _evaluate_ee_threshold_with_saliency(
            parts,
            val_loader,
            device,
            ee_threshold=args.ee_threshold,
            ee_temperature=args.ee_temperature,
            saliency_mode=args.saliency_mode,
            saliency_gamma=saliency_gamma,
            prior_center_y=args.prior_center_y,
            prior_sigma_x=args.prior_sigma_x,
            prior_sigma_y=args.prior_sigma_y,
        )

        cell_dir = run_dir("saliency_alpha_grid", tag)
        cell_metrics = {
            "alpha": alpha,
            "saliency_beta": saliency_beta,
            "saliency_gamma": saliency_gamma,
            "saliency_mode": args.saliency_mode,
            "tag": tag,
            "val_final_only": m_final,
            "ee_routing": m_ee,
        }
        save_metrics(cell_dir / "metrics.json", cell_metrics)
        if args.save_checkpoints:
            save_parts_checkpoint(parts, cell_dir / "model.pt")

        runs_out.append(
            {
                "alpha": alpha,
                "saliency_beta": saliency_beta,
                "saliency_gamma": saliency_gamma,
                "saliency_mode": args.saliency_mode,
                "tag": tag,
                "val_acc_final_only": m_final.get("val_acc"),
                "val_acc_ee_routing": m_ee.get("val_acc"),
                "exit_rate": m_ee.get("exit_rate"),
                "confusion_final_only": m_final.get("confusion"),
                "confusion_ee_routing": m_ee.get("confusion"),
                "run_dir": str(cell_dir.resolve()),
            }
        )

        print(
            f"  val_acc (final only)={m_final.get('val_acc'):.4f}  "
            f"val_acc (EE τ={args.ee_threshold})={m_ee.get('val_acc'):.4f}  "
            f"exit_rate={m_ee.get('exit_rate'):.4f}"
        )

    payload = {
        "settings": {
            "data_root": str(root.resolve()),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "ee_threshold": args.ee_threshold,
            "ee_temperature": args.ee_temperature,
            "saliency_mode": args.saliency_mode,
            "alphas": args.alphas,
            "saliency_betas": args.saliency_betas,
            "saliency_gammas": args.saliency_gammas,
            "prior_center_y": args.prior_center_y,
            "prior_sigma_x": args.prior_sigma_x,
            "prior_sigma_y": args.prior_sigma_y,
        },
        "runs": runs_out,
    }
    out_json = summary_dir / "summary.json"
    save_metrics(out_json, payload)
    print(f"\n[saliency_alpha] wrote {out_json.resolve()}")

    if args.plot:
        try:
            _plot_grids(payload, summary_dir)
            print(f"[saliency_alpha] figures in {summary_dir.resolve()}")
        except Exception as e:
            print("[saliency_alpha] plot failed:", e, file=sys.stderr)


if __name__ == "__main__":
    main()

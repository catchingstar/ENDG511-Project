"""
Final-report figures: efficiency vs accuracy, VRAM, exit histograms, saliency grid,
confusion with FN emphasis, per-sample GFLOPs, and a summary metrics table.

Run with ``--collect`` to measure a validation split and write ``report_cache.json``,
then generate PNGs. Requires a trained EE checkpoint (same architecture as
``build_active_ghost_net_parts(exit_after_inner_block=None)``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from data.data_loader import (
    default_dataset_root,
    make_eval_transform,
    make_loaders,
)
from experiments.common import artifacts_root, load_metrics, save_metrics
from models.ghostnet_ee import (
    build_active_ghost_net_parts,
    build_standard_ghostnet,
    crop_coordinates_from_heatmap,
    move_parts_to_device,
)
from training.eval_loop import (
    collect_exit_by_fine_class_and_gflops,
    collect_stage1_neutral_confidence_stats,
    evaluate_classifier,
    sweep_threshold_accuracy_latency,
)
from utils.profile_ee import (
    estimate_deep_inference_path_gflops,
    estimate_glance_exit_inference_gflops,
    peak_vram_baseline_classifier_mib,
    peak_vram_ee_inference_path_mib,
)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _denorm_chw(t: torch.Tensor) -> torch.Tensor:
    """(3,H,W) tensor → RGB float [0,1]."""
    out = t.detach().cpu().float().clone()
    mean = torch.tensor(_IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(_IMAGENET_STD).view(3, 1, 1)
    out = out * std + mean
    return out.clamp(0.0, 1.0)


def _val_image_paths(
    root: Path,
    *,
    max_images: int | None,
) -> list[Path]:
    """Paths from the dataset's fixed ``val`` split."""
    _, val_loader, _ = make_loaders(path=root, batch_size=8, num_workers=0)
    paths = list(getattr(val_loader.dataset, "paths", []))
    if max_images is not None:
        paths = paths[:max_images]
    return paths


def collect_report_cache(
    *,
    data_root: Path,
    checkpoint: Path | None,
    ee_threshold_default: float,
    threshold_list: list[float],
    max_images_exit_hist: int,
    max_images_saliency: int,
    device: torch.device,
) -> dict:
    """Build a JSON-serializable dict for all figures."""
    transform = make_eval_transform(input_size=224)
    train_loader, val_loader, _test_loader = make_loaders(
        path=data_root,
        batch_size=8,
        num_workers=0,
        input_size=224,
    )

    parts = build_active_ghost_net_parts(num_classes=2, pretrained=True, exit_after_inner_block=None)
    if checkpoint is not None and checkpoint.is_file():
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        for k, v in parts.items():
            if isinstance(v, torch.nn.Module) and k in ckpt:
                v.load_state_dict(ckpt[k])
    move_parts_to_device(parts, device)

    g_early = estimate_glance_exit_inference_gflops(parts)
    g_deep = estimate_deep_inference_path_gflops(parts)

    sweep = sweep_threshold_accuracy_latency(parts, val_loader, device, threshold_list)

    vram_base = peak_vram_baseline_classifier_mib(num_classes=2, pretrained=True, batch_size=1)
    vram_ee_early = peak_vram_ee_inference_path_mib(parts, early_only=True, batch_size=1)
    vram_ee_deep = peak_vram_ee_inference_path_mib(parts, early_only=False, batch_size=1)

    paths = _val_image_paths(data_root, max_images=max_images_exit_hist)
    hist: dict = {}
    per_sample: list = []
    ge = float(g_early) if g_early is not None else 0.0
    gd = float(g_deep) if g_deep is not None else 0.0
    if paths:
        hist, per_sample = collect_exit_by_fine_class_and_gflops(
            parts,
            paths,
            transform,
            device,
            ee_threshold_default,
            gflops_early=ge,
            gflops_deep=gd,
        )

    sample_paths = _val_image_paths(data_root, max_images=max_images_saliency)
    saliency_paths = [str(p) for p in sample_paths[:6]]

    baseline = build_standard_ghostnet(num_classes=2, pretrained=True).to(device)
    baseline.eval()
    base_metrics = evaluate_classifier(baseline, val_loader, device)
    # Mean latency baseline (one forward per image)
    use_cuda = device.type == "cuda"

    def sync():
        if use_cuda:
            torch.cuda.synchronize(device)

    lat_base: list[float] = []
    max_lat_batches = 32
    with torch.no_grad():
        for bi, (imgs, _) in enumerate(val_loader):
            if bi >= max_lat_batches:
                break
            imgs = imgs.to(device)
            for i in range(imgs.size(0)):
                xi = imgs[i : i + 1]
                sync()
                t0 = time.perf_counter()
                _ = baseline(xi)
                sync()
                lat_base.append((time.perf_counter() - t0) * 1000.0)
    mean_lat_base = sum(lat_base) / max(len(lat_base), 1)

    ee_eval = sweep_threshold_accuracy_latency(
        parts, val_loader, device, [ee_threshold_default]
    )[0]

    stage1_clear_prob = collect_stage1_neutral_confidence_stats(
        parts, val_loader, device, max_samples=2000
    )

    cache = {
        "meta": {
            "data_root": str(data_root),
            "checkpoint": str(checkpoint) if checkpoint else None,
            "ee_threshold_default": ee_threshold_default,
            "gflops_glance_exit": g_early,
            "gflops_deep_path": g_deep,
            "stage1_neutral_prob_histogram": stage1_clear_prob,
        },
        "threshold_sweep": sweep,
        "vram_mib": {
            "baseline_ghostnet_forward": vram_base,
            "ee_stage1_early": vram_ee_early,
            "ee_stage2_deep": vram_ee_deep,
        },
        "exit_histogram_fine_class": hist,
        "per_sample_gflops": per_sample,
        "saliency_paths": saliency_paths,
        "confusion_at_default_threshold": ee_eval.get("confusion"),
        "baseline": {
            "val_acc": base_metrics["val_acc"],
            "mean_latency_ms_sampled": mean_lat_base,
            "confusion": base_metrics["confusion"],
        },
        "ee_at_default": {
            "val_acc": ee_eval.get("val_acc"),
            "mean_latency_ms": ee_eval.get("mean_latency_ms"),
            "exit_rate": ee_eval.get("exit_rate"),
        },
    }
    return cache


def plot_stage1_neutral_histogram(data: dict, out: Path) -> None:
    """Histogram of P(clear) from Stage-1 softmax — calibrate exit threshold."""
    import matplotlib.pyplot as plt
    import numpy as np

    meta = data.get("meta") or {}
    hdata = meta.get("stage1_neutral_prob_histogram") or {}
    edges = hdata.get("bin_edges") or []
    counts = hdata.get("bins") or []
    pct = hdata.get("percentiles") or {}
    if not edges or len(counts) != len(edges) - 1:
        return

    centers = (np.array(edges[:-1]) + np.array(edges[1:])) / 2.0
    plt.figure(figsize=(8, 4))
    plt.bar(centers, counts, width=(edges[1] - edges[0]) * 0.9, color="#457b9d", alpha=0.85)
    th = meta.get("ee_threshold_default")
    if th is not None:
        plt.axvline(float(th), color="crimson", linestyle="--", linewidth=2, label=f"default τ={th}")
    p95 = pct.get("p95")
    if p95 is not None:
        plt.axvline(float(p95), color="orange", linestyle=":", linewidth=2, label=f"p95 = {p95:.3f}")
    plt.xlabel("Stage-1 P(neutral / clear)")
    plt.ylabel("Count")
    plt.title("Stage-1 neutral confidence (calibrate early-exit threshold)")
    plt.legend(loc="upper right", fontsize=9)
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "fig_stage1_neutral_prob_hist.png", dpi=160)
    plt.close()


def plot_accuracy_latency_tradeoff(data: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    sweep = data.get("threshold_sweep") or []
    if not sweep:
        return
    th = [row["threshold"] for row in sweep]
    acc = [row["val_acc"] for row in sweep]
    lat = [row["mean_latency_ms"] for row in sweep]

    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(th, acc, color="tab:blue", marker="o", label="Accuracy")
    ax1.set_xlabel("Exit threshold (neutral confidence)")
    ax1.set_ylabel("Accuracy", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(th, lat, color="tab:green", marker="s", label="Mean latency (ms)")
    ax2.set_ylabel("Mean latency per image (ms)", color="tab:green")
    ax2.tick_params(axis="y", labelcolor="tab:green")

    plt.title("Accuracy–efficiency trade-off (threshold sweep)")
    fig.tight_layout()
    fig.savefig(out / "fig_A_threshold_acc_latency.png", dpi=160)
    plt.close(fig)


def plot_vram_bars(data: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    v = data.get("vram_mib") or {}
    labels = []
    vals = []
    for key, title in (
        ("baseline_ghostnet_forward", "Baseline GhostNet"),
        ("ee_stage1_early", "EE Stage 1 (early exit)"),
        ("ee_stage2_deep", "EE Stage 2 (deep path)"),
    ):
        if v.get(key) is not None:
            labels.append(title)
            vals.append(float(v[key]))
    if not vals:
        return
    plt.figure(figsize=(7, 4))
    plt.bar(range(len(vals)), vals, color=["#6c757d", "#2a9d8f", "#e76f51"])
    plt.xticks(range(len(labels)), labels, rotation=12, ha="right")
    plt.ylabel("Peak forward VRAM (MiB)")
    plt.title("VRAM comparison (single forward, batch size 1)")
    plt.tight_layout()
    plt.savefig(out / "fig_B_vram_comparison.png", dpi=160)
    plt.close()


def plot_exit_histogram(data: dict, out: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    hist = data.get("exit_histogram_fine_class") or {}
    if not hist:
        return
    classes = ["Normal", "Smoke", "Fire"]
    s1 = [hist.get(c, {}).get("stage1", 0) for c in classes]
    s2 = [hist.get(c, {}).get("stage2", 0) for c in classes]
    x = np.arange(len(classes))
    w = 0.35
    plt.figure(figsize=(7, 4))
    plt.bar(x - w / 2, s1, width=w, label="Exit stage 1 (glance)", color="#457b9d")
    plt.bar(x + w / 2, s2, width=w, label="Exit stage 2 (deep focus)", color="#e63946")
    plt.xticks(x, classes)
    plt.ylabel("Count")
    plt.title("Exit distribution by scene type (path-based labels)")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "fig_C_exit_histogram_by_class.png", dpi=160)
    plt.close()


def plot_saliency_grid(data: dict, out: Path, data_root: Path, device: torch.device) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    import torch.nn.functional as F

    meta_list = data.get("saliency_paths") or data.get("saliency_meta") or []
    if not meta_list:
        return

    transform = make_eval_transform(input_size=224)
    parts = build_active_ghost_net_parts(num_classes=2, pretrained=True, exit_after_inner_block=None)
    ck = data.get("meta", {}).get("checkpoint")
    if ck:
        p = Path(ck)
        if p.is_file():
            ckpt = torch.load(p, map_location=device, weights_only=False)
            for k, v in parts.items():
                if isinstance(v, torch.nn.Module) and k in ckpt:
                    v.load_state_dict(ckpt[k])
    move_parts_to_device(parts, device)
    for m in parts.values():
        if isinstance(m, torch.nn.Module):
            m.eval()

    from PIL import Image

    n = min(6, len(meta_list))
    fig, axes = plt.subplots(n, 3, figsize=(9, 2.8 * n))
    if n == 1:
        axes = np.array([axes])
    for row in range(n):
        item = meta_list[row]
        path = Path(item) if isinstance(item, str) else Path(item["path"])
        with Image.open(path) as im:
            x = transform(im.convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = parts["glance_backbone"](x)
            hm = torch.sigmoid(parts["saliency_head"](feat))
        H, W = x.shape[2], x.shape[3]
        hm_up = F.interpolate(hm, size=(H, W), mode="bilinear", align_corners=False)
        hm_np = hm_up[0, 0].detach().cpu().numpy()
        rgb = _denorm_chw(x[0]).numpy().transpose(1, 2, 0)
        overlay = rgb.copy()
        heat = plt.cm.hot(hm_np / max(hm_np.max(), 1e-6))[:, :, :3]
        overlay = 0.55 * overlay + 0.45 * heat
        y1, x1, y2, x2 = crop_coordinates_from_heatmap(hm, x.shape[2:], crop_size=96)
        crop = x[:, :, y1:y2, x1:x2]
        crop_rgb = _denorm_chw(crop[0]).numpy().transpose(1, 2, 0)

        axes[row, 0].imshow(rgb)
        axes[row, 0].set_title("Original")
        axes[row, 0].axis("off")
        axes[row, 1].imshow(overlay)
        axes[row, 1].set_title("Saliency overlay")
        axes[row, 1].axis("off")
        axes[row, 2].imshow(crop_rgb)
        axes[row, 2].set_title("Focus crop")
        axes[row, 2].axis("off")

    plt.suptitle("Qualitative saliency + focus crop", y=1.02)
    plt.tight_layout()
    plt.savefig(out / "fig_D_saliency_grid.png", dpi=160, bbox_inches="tight")
    plt.close()


def plot_confusion_fn_highlight(data: dict, out: Path) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np

    cm = data.get("confusion_at_default_threshold")
    if not cm:
        return
    arr = np.array(cm, dtype=float)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred 0 (clear)", "Pred 1 (fire)"])
    ax.set_yticklabels(["True 0 (clear)", "True 1 (fire)"])
    for (i, j), v in np.ndenumerate(arr):
        ax.text(j, i, f"{int(v)}", ha="center", va="center", color="black", fontsize=12)
    # False negative: true fire (row 1), pred clear (col 0)
    ax.add_patch(
        mpatches.Rectangle(
            (-0.5, 0.5), 1, 1, fill=False, edgecolor="red", linewidth=3
        )
    )
    ax.set_title("Confusion (FN = red box: missed fire)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out / "fig_E_confusion_fn_highlight.png", dpi=160)
    plt.close(fig)


def plot_gflops_per_sample(data: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    rows = data.get("per_sample_gflops") or []
    if not rows:
        return
    idx = [r["idx"] for r in rows]
    g = [r["gflops"] for r in rows]
    plt.figure(figsize=(10, 4))
    plt.scatter(idx, g, c=["#2a9d8f" if r["stage"] == 1 else "#e76f51" for r in rows], s=22, alpha=0.85)
    plt.xlabel("Image index (validation order)")
    plt.ylabel("Approx. GFLOPs (early vs deep estimate)")
    plt.title("Per-sample compute (green = stage 1, coral = stage 2)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "fig_F_gflops_per_sample.png", dpi=160)
    plt.close()


def plot_summary_table(data: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    b = data.get("baseline") or {}
    e = data.get("ee_at_default") or {}
    meta = data.get("meta") or {}

    def pct_imp(old: float | None, new: float | None, *, lower_is_better: bool) -> str:
        if old is None or new is None or old == 0:
            return "—"
        if lower_is_better:
            imp = (old - new) / old * 100.0
        else:
            imp = (new - old) / old * 100.0
        return f"{imp:+.1f}%"

    ge = meta.get("gflops_glance_exit")
    gd = meta.get("gflops_deep_path")
    exr = e.get("exit_rate")
    ee_mix = None
    energy_note = "—"
    if ge is not None and gd is not None and exr is not None:
        ee_mix = float(exr) * float(ge) + (1.0 - float(exr)) * float(gd)
        if float(gd) > 0:
            energy_note = f"{(1.0 - ee_mix / float(gd)) * 100:.1f}% lower vs always-deep"

    rows = [
        [
            "Top-1 accuracy",
            f"{b.get('val_acc', 0) * 100:.2f}%" if b.get("val_acc") is not None else "—",
            f"{e.get('val_acc', 0) * 100:.2f}%" if e.get("val_acc") is not None else "—",
            pct_imp(b.get("val_acc"), e.get("val_acc"), lower_is_better=False),
        ],
        [
            "Mean latency / image (ms)",
            f"{b.get('mean_latency_ms_sampled', 0):.2f}",
            f"{e.get('mean_latency_ms', 0):.2f}",
            pct_imp(b.get("mean_latency_ms_sampled"), e.get("mean_latency_ms"), lower_is_better=True),
        ],
        [
            "Peak VRAM (MiB)",
            f"{data.get('vram_mib', {}).get('baseline_ghostnet_forward') or '—'}",
            f"early {data.get('vram_mib', {}).get('ee_stage1_early') or '—'} / deep {data.get('vram_mib', {}).get('ee_stage2_deep') or '—'}",
            "—",
        ],
        [
            "Early-exit rate",
            "0%",
            f"{(e.get('exit_rate') or 0) * 100:.1f}%",
            "—",
        ],
        [
            "Est. compute vs always-deep (GFLOPs)",
            f"{float(gd):.3f}" if gd is not None else "—",
            f"mix {float(ee_mix):.3f}" if ee_mix is not None else "—",
            energy_note,
        ],
    ]

    col_labels = ["Metric", "Baseline GhostNet", "Adaptive EE", "% vs baseline"]
    fig, ax = plt.subplots(figsize=(11, 2.8))
    ax.axis("off")
    tbl = ax.table(
        cellText=rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    tbl.scale(1, 1.4)
    ax.set_title(
        f"Summary (default EE threshold = {meta.get('ee_threshold_default', '—')})",
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(out / "fig_summary_metrics_table.png", dpi=160)
    plt.close(fig)

    with open(out / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "baseline": b,
                "ee": e,
                "vram_mib": data.get("vram_mib"),
                "meta": meta,
            },
            f,
            indent=2,
        )


def run_plots(cache_path: Path, out_dir: Path, data_root: Path, device: torch.device) -> None:
    data = load_metrics(cache_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_stage1_neutral_histogram(data, out_dir)
    plot_accuracy_latency_tradeoff(data, out_dir)
    plot_vram_bars(data, out_dir)
    plot_exit_histogram(data, out_dir)
    plot_saliency_grid(data, out_dir, data_root, device)
    plot_confusion_fn_highlight(data, out_dir)
    plot_gflops_per_sample(data, out_dir)
    plot_summary_table(data, out_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Final report plots (collect + render).")
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="EE model.pt (e.g. artifacts/ablations/joint_vs_sequential/joint/model.pt)",
    )
    ap.add_argument("--cache", type=str, default=None)
    ap.add_argument("--figures-out", type=str, default=None)
    ap.add_argument("--collect", action="store_true")
    ap.add_argument(
        "--ee-threshold",
        type=float,
        default=0.70,
        help="Exit when P(clear) > τ. Use fig_stage1_neutral_prob_hist.png to pick τ vs data (0.92 often yields 0%% exits).",
    )
    ap.add_argument(
        "--threshold-range",
        type=float,
        nargs="+",
        default=[round(0.5 + i * (0.49 / 24), 3) for i in range(25)],
    )
    ap.add_argument("--max-images-exit-hist", type=int, default=400)
    ap.add_argument("--max-images-saliency", type=int, default=12)
    args = ap.parse_args()

    root = Path(args.data_root) if args.data_root else default_dataset_root()
    cache_path = Path(args.cache) if args.cache else artifacts_root().parent / "report" / "report_cache.json"
    out_dir = Path(args.figures_out) if args.figures_out else artifacts_root().parent / "report" / "figures"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = Path(args.checkpoint) if args.checkpoint else None

    if args.collect:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        data = collect_report_cache(
            data_root=root,
            checkpoint=ck,
            ee_threshold_default=args.ee_threshold,
            threshold_list=sorted(args.threshold_range),
            max_images_exit_hist=args.max_images_exit_hist,
            max_images_saliency=args.max_images_saliency,
            device=device,
        )
        save_metrics(cache_path, data)
        print("Wrote cache:", cache_path)

    if not cache_path.is_file():
        print(
            "No cache at",
            cache_path,
            "\nRun once from the wildfire_ee_focus folder (writes cache, then builds figures):\n"
            "  python experiments/plot_final_report.py --collect",
            file=sys.stderr,
        )
        sys.exit(1)

    run_plots(cache_path, out_dir, root, device)
    print("Figures in:", out_dir)


if __name__ == "__main__":
    main()

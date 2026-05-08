"""Build report figures from saved ``artifacts/ablations/*/metrics.json`` outputs."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from experiments.common import artifacts_root, load_metrics


def _load_json(p: Path) -> dict:
    if not p.is_file():
        return {}
    return load_metrics(p)


def plot_exit_depth_scatter(root: Path, out: Path) -> None:
    import matplotlib.pyplot as plt

    xs, ys, labels = [], [], []
    exp = root / "exit_depth"
    if not exp.is_dir():
        return
    for d in sorted(exp.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        m = _load_json(d / "metrics.json")
        if not m:
            continue
        g = m.get("gflops_train_path")
        if g is None:
            continue
        xs.append(g)
        ys.append(m.get("val_acc", 0.0))
        labels.append(d.name)
    if not xs:
        return
    plt.figure(figsize=(6, 4))
    plt.scatter(xs, ys, s=80)
    for x, y, lb in zip(xs, ys, labels):
        plt.annotate(lb, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    plt.xlabel("Train-path GFLOPs (approx.)")
    plt.ylabel("Validation accuracy")
    plt.title("Exit placement: accuracy vs compute")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "fig_exit_depth_acc_vs_gflops.png", dpi=150)
    plt.close()


def plot_transfer_curves(root: Path, out: Path) -> None:
    import matplotlib.pyplot as plt

    exp = root / "transfer_learning"
    if not exp.is_dir():
        return
    plt.figure(figsize=(7, 4))
    for d in sorted(exp.iterdir()):
        if not d.is_dir():
            continue
        h = _load_json(d / "history.json")
        if not h:
            continue
        plt.plot(h["epochs"], h["val_loss"], label=d.name)
    plt.xlabel("Epoch")
    plt.ylabel("Validation loss")
    plt.title("Transfer learning: convergence")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "fig_transfer_learning_val_loss.png", dpi=150)
    plt.close()


def plot_joint_seq_confusion(root: Path, out: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    p = root / "joint_vs_sequential" / "_summary" / "compare.json"
    data = _load_json(p)
    if not data:
        return
    for name, key in [("Joint", "joint"), ("Sequential", "sequential")]:
        cm = np.array(data[key]["confusion"], dtype=float)
        fig, ax = plt.subplots(figsize=(4, 3))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticklabels(["True 0", "True 1"])
        ax.set_title(f"Confusion — {name}")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{int(v)}", ha="center", va="center", color="black")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(out / f"fig_confusion_{key}.png", dpi=150)
        plt.close(fig)


def plot_focus_grouped(root: Path, out: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    p = root / "focus_ablation" / "default" / "by_size_bins.json"
    data = _load_json(p)
    if not data:
        return
    modes = ["glance", "standard", "focus"]
    bins = ["small", "medium", "large"]
    acc = np.zeros((len(modes), len(bins)))
    for mi, mode in enumerate(modes):
        for bi, bname in enumerate(bins):
            acc[mi, bi] = data.get(mode, {}).get(bname, {}).get("acc", 0.0)
    x = np.arange(len(bins))
    w = 0.25
    plt.figure(figsize=(8, 4))
    for i, mode in enumerate(modes):
        plt.bar(x + (i - 1) * w, acc[i], width=w, label=mode)
    plt.xticks(x, bins)
    plt.ylabel("Accuracy")
    plt.title("Focus ablation by saliency-area bin (proxy for object size)")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "fig_focus_by_size.png", dpi=150)
    plt.close()


def plot_saliency_alpha_grid(root: Path, out: Path) -> None:
    """Heatmaps from ``saliency_alpha_grid/_summary/summary.json`` (run_saliency_alpha_ablation)."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FormatStrFormatter

    p = root / "saliency_alpha_grid" / "_summary" / "summary.json"
    summary = _load_json(p)
    runs = summary.get("runs") or []
    if not runs:
        return

    # Multiple runs can share (alpha, beta) when sweeping saliency_gamma — average metrics.
    buckets: dict[tuple[float, float], list[dict]] = defaultdict(list)
    for r in runs:
        buckets[(float(r["alpha"]), float(r["saliency_beta"]))].append(r)

    merged: list[dict] = []
    for (a, b), group in sorted(buckets.items()):
        row: dict = {"alpha": a, "saliency_beta": b}
        for key in ("val_acc_final_only", "val_acc_ee_routing", "exit_rate"):
            xs = [float(x[key]) for x in group if x.get(key) is not None]
            if xs:
                row[key] = float(sum(xs) / len(xs))
        merged.append(row)

    alphas = sorted({float(r["alpha"]) for r in merged})
    betas = sorted({float(r["saliency_beta"]) for r in merged})
    if not alphas or not betas:
        return

    def build_matrix(key: str) -> np.ndarray:
        z = np.full((len(alphas), len(betas)), np.nan, dtype=np.float64)
        for r in merged:
            i = alphas.index(float(r["alpha"]))
            j = betas.index(float(r["saliency_beta"]))
            v = r.get(key)
            if v is not None:
                z[i, j] = float(v)
        return z

    z_final = build_matrix("val_acc_final_only")
    z_ee = build_matrix("val_acc_ee_routing")
    z_aer = build_matrix("exit_rate")

    settings = summary.get("settings") or {}
    tau = settings.get("ee_threshold")
    tau_s = f"{tau:g}" if tau is not None else "—"
    ee_t = settings.get("ee_temperature")
    t_s = f"{ee_t:g}" if ee_t is not None else "—"
    sal_mode = settings.get("saliency_mode") or "—"

    # Fixed [0, 1] scales: avoids matplotlib colorbar "1e-6 + …" offset when variance is zero.
    vmin_acc, vmax_acc = 0.0, 1.0
    vmin_aer, vmax_aer = 0.0, 1.0
    single_cell = len(alphas) == 1 and len(betas) == 1

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    panels = [
        (z_final, "Val acc — deep path only\n(final logits, no EE shortcut)", "viridis", vmin_acc, vmax_acc),
        (
            z_ee,
            f"Val acc — EE routing\n(softmax(logits/T), P(clear)>τ, τ={tau_s}, T={t_s})",
            "viridis",
            vmin_acc,
            vmax_acc,
        ),
        (z_aer, "Early-exit rate (AER)\n(fraction exiting at Stage 1)", "cividis", vmin_aer, vmax_aer),
    ]

    for ax, (z, title, cmap, vmin, vmax) in zip(axes, panels):
        if np.all(np.isnan(z)):
            ax.set_axis_off()
            ax.set_title(title)
            continue
        im = ax.imshow(z, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_xticks(range(len(betas)))
        ax.set_xticklabels([f"{b:g}" for b in betas])
        ax.set_yticks(range(len(alphas)))
        ax.set_yticklabels([f"{a:g}" for a in alphas])
        ax.set_xlabel("saliency_beta")
        ax.set_ylabel("alpha (Stage-1 vs Stage-2 mix)")
        ax.set_title(title, fontsize=10)
        for i in range(z.shape[0]):
            for j in range(z.shape[1]):
                v = z[i, j]
                if not np.isnan(v):
                    rel = (v - vmin) / (vmax - vmin + 1e-9)
                    ax.text(
                        j,
                        i,
                        f"{v:.3f}",
                        ha="center",
                        va="center",
                        color="white" if rel < 0.55 else "black",
                        fontsize=8,
                    )
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        cbar.ax.yaxis.get_offset_text().set_visible(False)

    title_lines = [
        f"Saliency auxiliary (β) vs. CE mix (α) — saliency_mode={sal_mode}",
    ]
    if single_cell:
        title_lines.append(
            "Note: only one (α, β) cell — pass multiple --alphas and --saliency-betas for a full grid."
        )
    fig.suptitle(
        "\n".join(title_lines),
        fontsize=10,
        y=1.08 if single_cell else 1.05,
    )
    fig.tight_layout()
    fig.savefig(out / "fig_saliency_alpha_ablation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_tradeoff(root: Path, out: Path) -> None:
    import matplotlib.pyplot as plt

    p = root / "threshold_sweep" / "default" / "sweep.json"
    data = _load_json(p)
    rows = data.get("thresholds", [])
    if not rows:
        return
    th = [r["threshold"] for r in rows]
    acc = [r["val_acc"] for r in rows]
    aer = [r["exit_rate"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(th, acc, color="tab:blue", label="Accuracy")
    ax1.set_xlabel("EE threshold (neutral prob)")
    ax1.set_ylabel("Accuracy", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(th, aer, color="tab:orange", label="AER (early-exit rate)")
    ax2.set_ylabel("Early-exit rate", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")
    plt.title("Threshold sensitivity: accuracy vs AER")
    fig.tight_layout()
    fig.savefig(out / "fig_threshold_acc_vs_aer.png", dpi=150)
    plt.close(fig)


def plot_memory_stacked(root: Path, out: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    p = root / "memory_profile" / "default" / "profile.json"
    data = _load_json(p)
    if not data:
        return
    names = []
    weights = []
    activ = []
    for k, v in data.items():
        if not isinstance(v, dict) or "error" in v or "weights_mib" not in v:
            continue
        names.append(k)
        weights.append(float(v["weights_mib"]))
        peak = v.get("peak_train_vram_mib") or v.get("forward_peak_mib")
        peak = float(peak) if peak is not None else weights[-1]
        activ.append(max(0.0, peak - weights[-1]))
    if not names:
        return
    x = np.arange(len(names))
    plt.figure(figsize=(8, 4))
    plt.bar(x, weights, label="Weights (param memory)")
    plt.bar(x, activ, bottom=weights, label="Non-weight peak (activations / overhead)")
    plt.xticks(x, names, rotation=15, ha="right")
    plt.ylabel("MiB")
    plt.title("Memory profile (CUDA peak heuristic)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "fig_memory_stacked.png", dpi=150)
    plt.close()


def plot_stage1_separation_settings(root: Path, out: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    p = root / "stage1_separation_settings" / "_summary" / "summary.json"
    data = _load_json(p)
    runs = data.get("runs") or []
    runs = runs[:2]
    if not runs:
        return

    labels = [str(r.get("name", f"run{i+1}")) for i, r in enumerate(runs)]
    clear_rate = [float(r.get("clear_stable_exit_rate", 0.0) or 0.0) for r in runs]
    fire_rate = [float(r.get("fire_stable_deep_rate", 0.0) or 0.0) for r in runs]
    routed_acc = [float(r.get("val_acc_band_routing", 0.0) or 0.0) for r in runs]
    ambiguous = [float(r.get("ambiguous_rate", 0.0) or 0.0) for r in runs]

    x = np.arange(len(labels))
    w = 0.28
    fig, ax1 = plt.subplots(figsize=(9, 4.6))
    ax1.bar(x - w / 2, clear_rate, width=w, label="Clear stable exit (p_fire<=0.40)")
    ax1.bar(x + w / 2, fire_rate, width=w, label="Fire stable deep (p_fire>=0.60)")
    # ax1.plot(x, ambiguous, color="tab:gray", marker="o", linewidth=2, label="Ambiguous band rate")
    ax1.set_ylabel("Rate")
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_title("Stage-1 separation settings: baseline vs strong separation")
    ax1.grid(True, axis="y", alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(
        x,
        routed_acc,
        color="tab:red",
        marker="s",
        linewidth=2,
        label="routed val acc",
    )
    ax2.set_ylabel("Accuracy", color="tab:red")
    ax2.set_ylim(0.0, 1.0)
    ax2.tick_params(axis="y", labelcolor="tab:red")

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out / "fig_stage1_separation_settings.png", dpi=150)
    plt.close(fig)


def plot_crop_policy_inference(root: Path, out: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    exp = root / "crop_policy_inference"
    if not exp.is_dir():
        return

    # Plot one figure per run directory to avoid mixing unrelated checkpoints.
    for run in sorted(exp.iterdir()):
        if not run.is_dir() or run.name.startswith("_"):
            continue
        data = _load_json(run / "metrics.json")
        if not data:
            continue
        results = data.get("results") or {}
        if not results:
            continue

        splits = [s for s in ("val", "test") if s in results]
        if not splits:
            continue

        metrics = ("acc", "fire_recall", "fire_precision")
        metric_titles = {
            "acc": "Accuracy",
            "fire_recall": "Fire recall",
            "fire_precision": "Fire precision",
        }

        fig, axes = plt.subplots(len(splits), 2, figsize=(12, 4.2 * len(splits)))
        if len(splits) == 1:
            axes = np.expand_dims(axes, axis=0)

        for i, split in enumerate(splits):
            row = results.get(split, {})
            crop = row.get("crop_policy", {})
            full = row.get("full_resize_policy", {})
            delta = row.get("delta_crop_minus_full", {})

            ax_bar = axes[i, 0]
            x = np.arange(len(metrics))
            w = 0.35
            crop_vals = [float(crop.get(m, 0.0) or 0.0) for m in metrics]
            full_vals = [float(full.get(m, 0.0) or 0.0) for m in metrics]
            ax_bar.bar(x - w / 2, crop_vals, width=w, label="Crop policy")
            ax_bar.bar(x + w / 2, full_vals, width=w, label="Full-resize policy")
            ax_bar.set_xticks(x)
            ax_bar.set_xticklabels([metric_titles[m] for m in metrics], rotation=10, ha="right")
            ax_bar.set_ylim(0.0, 1.0)
            ax_bar.set_ylabel("Score")
            ax_bar.set_title(
                f"{split}: crop vs full | "
                f"loss={float(crop.get('val_loss', 0.0)):.4f} vs {float(full.get('val_loss', 0.0)):.4f}"
            )
            ax_bar.grid(True, axis="y", alpha=0.3)
            ax_bar.legend(fontsize=8)

            ax_delta = axes[i, 1]
            dvals = [float(delta.get(m, 0.0) or 0.0) for m in metrics]
            colors = ["#2ca02c" if v >= 0.0 else "#d62728" for v in dvals]
            ax_delta.bar(range(len(metrics)), dvals, color=colors)
            ax_delta.axhline(0.0, color="black", linewidth=1.0)
            ax_delta.set_xticks(range(len(metrics)))
            ax_delta.set_xticklabels([metric_titles[m] for m in metrics], rotation=10, ha="right")
            ax_delta.set_ylabel("Delta (crop - full)")
            ax_delta.set_title(f"{split}: delta (crop minus full)")
            ax_delta.grid(True, axis="y", alpha=0.3)
            for j, v in enumerate(dvals):
                ax_delta.text(
                    j,
                    v + (0.01 if v >= 0 else -0.01),
                    f"{v:+.3f}",
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                    fontsize=8,
                )

        meta = data.get("_meta", {})
        fig.suptitle(
            "Crop-policy inference ablation"
            f" | run={run.name}"
            f" | crop_mode={meta.get('crop_mode', 'peak')}"
            f" | crop_size={meta.get('crop_size', 'n/a')}",
            fontsize=11,
        )
        fig.tight_layout()
        fig.savefig(out / f"fig_crop_policy_inference_{run.name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_unfreeze_blocks_ablation(root: Path, out: Path) -> None:
    import matplotlib.pyplot as plt

    exp = root / "unfreeze_blocks"
    if not exp.is_dir():
        return

    rows = []
    for d in sorted(exp.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        m = _load_json(d / "metrics.json")
        if not m:
            continue
        rows.append(
            {
                "blocks": int(m.get("actual_unfrozen_blocks", m.get("requested_unfrozen_blocks", 0))),
                "val_acc": float((m.get("best_val") or {}).get("val_acc", 0.0) or 0.0),
                "test_acc": float((m.get("test") or {}).get("val_acc", 0.0) or 0.0),
            }
        )
    if not rows:
        return
    rows.sort(key=lambda r: r["blocks"])

    xs = [r["blocks"] for r in rows]
    ys_val = [r["val_acc"] for r in rows]
    ys_test = [r["test_acc"] for r in rows]

    plt.figure(figsize=(7.5, 4.5))
    plt.plot(xs, ys_val, marker="o", linewidth=2, label="Best validation accuracy")
    plt.plot(xs, ys_test, marker="s", linewidth=2, label="Test accuracy")
    for x, y in zip(xs, ys_test):
        plt.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    plt.xlabel("Unfrozen backbone blocks (last N)")
    plt.ylabel("Accuracy")
    plt.ylim(0.0, 1.0)
    plt.title("Baseline fine-tuning depth ablation")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "fig_unfreeze_blocks_ablation.png", dpi=150)
    plt.close()


def plot_ee_extra_block_ablation(root: Path, out: Path) -> None:
    import matplotlib.pyplot as plt

    p = root / "ee_extra_block" / "_summary" / "summary.json"
    data = _load_json(p)
    runs = data.get("runs") or []
    if not runs:
        return

    rows = []
    for r in runs:
        rows.append(
            {
                "blocks": int(r.get("ee_extra_inner_blocks", 0) or 0),
                "val_routed_acc": float((r.get("val_routed") or {}).get("val_acc", 0.0) or 0.0),
                "val_exit_rate": float((r.get("val_routed") or {}).get("exit_rate", 0.0) or 0.0),
                "test_routed_acc": float((r.get("test_routed") or {}).get("val_acc", 0.0) or 0.0),
            }
        )
    rows.sort(key=lambda x: x["blocks"])
    if not rows:
        return

    xs = [r["blocks"] for r in rows]
    val_acc = [r["val_routed_acc"] for r in rows]
    test_acc = [r["test_routed_acc"] for r in rows]
    exit_rate = [r["val_exit_rate"] for r in rows]

    fig, ax1 = plt.subplots(figsize=(8, 4.6))
    ax1.plot(xs, val_acc, marker="o", linewidth=2, label="Val routed acc")
    ax1.plot(xs, test_acc, marker="s", linewidth=2, label="Test routed acc")
    ax1.set_xlabel("EE-only extra GhostNet blocks")
    ax1.set_ylabel("Accuracy")
    ax1.set_ylim(0.0, 1.0)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(xs, exit_rate, marker="^", linewidth=2, color="tab:orange", label="Val exit rate")
    ax2.set_ylabel("Early-exit rate", color="tab:orange")
    ax2.set_ylim(0.0, 1.0)
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower right")

    fig.suptitle("EE extra-block ablation: routed performance and exit behavior")
    fig.tight_layout()
    fig.savefig(out / "fig_ee_extra_block_ablation.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    root = Path(args.artifacts) if args.artifacts else artifacts_root()
    out = Path(args.out) if args.out else root / "_figures"
    out.mkdir(parents=True, exist_ok=True)

    # plot_exit_depth_scatter(root, out)
    # plot_transfer_curves(root, out)
    # plot_joint_seq_confusion(root, out)
    # plot_focus_grouped(root, out)
    # plot_saliency_alpha_grid(root, out)
    # plot_threshold_tradeoff(root, out)
    # plot_memory_stacked(root, out)
    plot_stage1_separation_settings(root, out)
    # plot_crop_policy_inference(root, out)
    # plot_unfreeze_blocks_ablation(root, out)
    # plot_ee_extra_block_ablation(root, out)
    print("Figures written to", out)


if __name__ == "__main__":
    main()

"""Generate final-report comparison figures for selected non-quantized models.

Compares:
- base_model_further
- final_ee_model
- final_ee_model_further
- final_ee_model_further_deep_recovered
- final_ee_model_pruned
"""

from __future__ import annotations

import argparse
import csv
import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

_PKG = Path(__file__).resolve().parent


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def _binary_metrics_from_confusion(confusion: list[list[float]]) -> dict[str, float]:
    cm = np.array(confusion, dtype=float)
    if cm.shape != (2, 2):
        raise ValueError(f"Expected 2x2 confusion matrix, got shape={cm.shape}")
    tn, fp = cm[0]
    fn, tp = cm[1]
    total = float(cm.sum())
    acc = _safe_div(tp + tn, total)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    precision_clear = _safe_div(tn, tn + fn)
    recall_clear = _safe_div(tn, tn + fp)
    specificity = _safe_div(tn, tn + fp)
    f1_clear = _safe_div(2.0 * precision_clear * recall_clear, precision_clear + recall_clear)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    fpr = _safe_div(fp, fp + tn)
    fnr = _safe_div(fn, fn + tp)
    bal_acc = (recall + specificity) / 2.0
    mcc_num = (tp * tn) - (fp * fn)
    mcc_den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = _safe_div(mcc_num, mcc_den)
    weighted_error = _safe_div((5.0 * fn + fp), total)
    return {
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
        "n_samples": total,
        "accuracy": float(acc),
        "precision_clear": float(precision_clear),
        "recall_clear": float(recall_clear),
        "f1_clear": float(f1_clear),
        "precision_fire": float(precision),
        "recall_fire": float(recall),
        "f1_fire": float(f1),
        "specificity_clear": float(specificity),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "balanced_accuracy": float(bal_acc),
        "mcc": float(mcc),
        "weighted_error_fn5_fp1": float(weighted_error),
    }


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_ee_eval(path: Path, split: str) -> dict[str, Any]:
    blob = _load_json(path)
    split_blob = blob["splits"][split]
    routed = split_blob["routed"]
    confusion = routed["confusion"]
    out = _binary_metrics_from_confusion(confusion)
    out.update(
        {
            "source": str(path),
            "family": "ee",
            "tau": float(blob.get("tau", routed.get("threshold", 0.5))),
            "latency_ms": np.nan,
            "model_size_mb": np.nan,
            "exit_rate": float(routed.get("exit_rate", np.nan)),
            "sparsity_pct": np.nan,
            "routed_val_acc": float(routed.get("val_acc", np.nan)),
            "final_only_val_acc": float(split_blob["final_only"].get("val_acc", np.nan)),
            "glance_only_val_acc": float(split_blob["glance_only"].get("val_acc", np.nan)),
        }
    )
    return out


def _load_baseline(path: Path, split: str) -> dict[str, Any]:
    blob = _load_json(path)
    split_blob = blob.get("splits", {}).get(split, {})
    if "baseline" in split_blob:
        # Explicit split-based baseline report.
        base = split_blob["baseline"]
    elif "baseline" in blob:
        # Legacy format.
        base = blob["baseline"]
    else:
        raise ValueError(
            f"Baseline file {path} must contain either baseline or splits.{split}.baseline."
        )
    out = _binary_metrics_from_confusion(base["confusion"])
    out.update(
        {
            "source": str(path),
            "family": "baseline",
            "tau": np.nan,
            "latency_ms": float(base.get("mean_latency_ms_sampled", np.nan)),
            "model_size_mb": np.nan,
            "exit_rate": 0.0,
            "sparsity_pct": np.nan,
            "routed_val_acc": float(base.get("val_acc", np.nan)),
            "final_only_val_acc": float(base.get("val_acc", np.nan)),
            "glance_only_val_acc": np.nan,
        }
    )
    return out


def _load_pruned(final_selection_json: Path, split: str) -> dict[str, Any]:
    blob = _load_json(final_selection_json)
    row = blob["selection_row"]
    key_top1 = "test_top1_acc" if split == "test" else "top1_acc"
    key_latency = "test_latency_ms" if split == "test" else "latency_ms"
    acc = float(row.get(key_top1, row.get("top1_acc", np.nan)))
    out = {
        "source": str(final_selection_json),
        "family": "pruned",
        "tau": np.nan,
        "latency_ms": float(row.get(key_latency, np.nan)),
        "model_size_mb": float(row.get("model_size_mb", np.nan)),
        "exit_rate": float(row.get("exit_rate", np.nan)),
        "sparsity_pct": float(row.get("sparsity_pct", np.nan)),
        "routed_val_acc": acc,
        "final_only_val_acc": acc,
        "glance_only_val_acc": np.nan,
        "accuracy": acc,
        "precision_clear": np.nan,
        "recall_clear": np.nan,
        "f1_clear": np.nan,
        "precision_fire": np.nan,
        "recall_fire": np.nan,
        "f1_fire": np.nan,
        "specificity_clear": np.nan,
        "fpr": np.nan,
        "fnr": np.nan,
        "balanced_accuracy": np.nan,
        "mcc": np.nan,
        "weighted_error_fn5_fp1": np.nan,
        "auroc": np.nan,
        "auprc_fire": np.nan,
        "ece": np.nan,
        "brier": np.nan,
        "tn": np.nan,
        "fp": np.nan,
        "fn": np.nan,
        "tp": np.nan,
        "n_samples": np.nan,
    }
    return out


def _save_figure(fig: plt.Figure, out_dir: Path, filename: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_metric_bars(rows: list[dict[str, Any]], out_dir: Path) -> None:
    labels = [r["name"] for r in rows]
    metrics = [
        ("accuracy", "Accuracy"),
        ("precision_clear", "Precision (Clear)"),
        ("recall_clear", "Recall (Clear)"),
        ("f1_clear", "F1 (Clear)"),
        ("precision_fire", "Precision (Fire)"),
        ("recall_fire", "Recall (Fire)"),
        ("f1_fire", "F1 (Fire)"),
        ("specificity_clear", "Specificity (Clear)"),
        ("balanced_accuracy", "Balanced Accuracy"),
        ("mcc", "Matthews Corr. Coef."),
        ("weighted_error_fn5_fp1", "Weighted Error (5*FN + FP)/N"),
    ]

    for key, title in metrics:
        vals = np.array([float(r.get(key, np.nan)) for r in rows], dtype=float)
        mask = ~np.isnan(vals)
        fig, ax = plt.subplots(figsize=(10, 4.8))
        bars = ax.bar(np.array(labels)[mask], vals[mask], color="steelblue")
        if key == "mcc":
            ax.set_ylim(-1.0, 1.0)
        else:
            ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("Score")
        ax.set_title(f"{title} by model")
        ax.grid(axis="y", alpha=0.25)
        for b, v in zip(bars, vals[mask]):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
        _save_figure(fig, out_dir, f"fig_{key}_bars.png")


def _plot_latency_exit_sparsity(rows: list[dict[str, Any]], out_dir: Path) -> None:
    labels = [r["name"] for r in rows]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
    specs = [
        ("latency_ms", "Latency (ms)", "darkorange"),
        ("exit_rate", "Early-exit rate", "teal"),
        ("sparsity_pct", "Sparsity (%)", "purple"),
    ]
    for ax, (key, title, color) in zip(axs, specs):
        vals = np.array([float(r.get(key, np.nan)) for r in rows], dtype=float)
        mask = ~np.isnan(vals)
        bars = ax.bar(np.array(labels)[mask], vals[mask], color=color)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        for b, v in zip(bars, vals[mask]):
            ax.text(b.get_x() + b.get_width() / 2.0, v + (0.02 if key == "exit_rate" else 0.2), f"{v:.3f}", ha="center", fontsize=8)
    _save_figure(fig, out_dir, "fig_latency_exit_sparsity_triptych.png")


def _plot_confusion_heatmaps(rows: list[dict[str, Any]], out_dir: Path) -> None:
    cm_rows = [r for r in rows if not np.isnan(float(r.get("tn", np.nan)))]
    if not cm_rows:
        return
    n = len(cm_rows)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.2))
    if n == 1:
        axes = [axes]
    vmax = 0.0
    cms = []
    for row in cm_rows:
        cm = np.array(
            [[row["tn"], row["fp"]], [row["fn"], row["tp"]]],
            dtype=float,
        )
        cms.append(cm)
        vmax = max(vmax, float(cm.max()))
    for ax, row, cm in zip(axes, cm_rows, cms):
        im = ax.imshow(cm, cmap="Blues", vmin=0.0, vmax=vmax)
        ax.set_title(row["name"])
        ax.set_xticks([0, 1], labels=["Pred Clear", "Pred Fire"])
        ax.set_yticks([0, 1], labels=["True Clear", "True Fire"])
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{int(v)}", ha="center", va="center", color="white" if v > vmax * 0.5 else "black")
    fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    _save_figure(fig, out_dir, "fig_confusion_matrices.png")


def _plot_confusion_heatmaps_normalized(rows: list[dict[str, Any]], out_dir: Path) -> None:
    cm_rows = [r for r in rows if not np.isnan(float(r.get("tn", np.nan)))]
    if not cm_rows:
        return
    n = len(cm_rows)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.2))
    if n == 1:
        axes = [axes]
    for ax, row in zip(axes, cm_rows):
        cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]], dtype=float)
        row_sums = cm.sum(axis=1, keepdims=True)
        norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)
        im = ax.imshow(norm, cmap="Greens", vmin=0.0, vmax=1.0)
        ax.set_title(row["name"])
        ax.set_xticks([0, 1], labels=["Pred Clear", "Pred Fire"])
        ax.set_yticks([0, 1], labels=["True Clear", "True Fire"])
        for (i, j), v in np.ndenumerate(norm):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.6 else "black")
    fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02, label="Row-normalized rate")
    _save_figure(fig, out_dir, "fig_confusion_matrices_normalized.png")


def _plot_error_rate_breakdown(rows: list[dict[str, Any]], out_dir: Path) -> None:
    labels = [r["name"] for r in rows]
    fnr = np.array([float(r.get("fnr", np.nan)) for r in rows], dtype=float)
    fpr = np.array([float(r.get("fpr", np.nan)) for r in rows], dtype=float)
    mask = ~(np.isnan(fnr) | np.isnan(fpr))
    if not np.any(mask):
        return
    x = np.arange(mask.sum())
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    ax.bar(x, fnr[mask], label="FNR (missed fire)", color="crimson")
    ax.bar(x, fpr[mask], bottom=fnr[mask], label="FPR (false alarm)", color="goldenrod")
    ax.set_xticks(x, np.array(labels)[mask], rotation=15, ha="right")
    ax.set_ylabel("Rate")
    ax.set_title("Error-rate composition by model")
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    _save_figure(fig, out_dir, "fig_error_rate_breakdown.png")


def _plot_error_counts(rows: list[dict[str, Any]], out_dir: Path) -> None:
    labels = [r["name"] for r in rows]
    fp = np.array([float(r.get("fp", np.nan)) for r in rows], dtype=float)
    fn = np.array([float(r.get("fn", np.nan)) for r in rows], dtype=float)
    mask = ~(np.isnan(fp) | np.isnan(fn))
    if not np.any(mask):
        return
    x = np.arange(mask.sum())
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    ax.bar(x, fn[mask], label="False Negatives", color="crimson")
    ax.bar(x, fp[mask], bottom=fn[mask], label="False Positives", color="goldenrod")
    ax.set_xticks(x, np.array(labels)[mask], rotation=15, ha="right")
    ax.set_ylabel("Count")
    ax.set_title("Error count composition by model")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    _save_figure(fig, out_dir, "fig_error_count_breakdown.png")


def _plot_tradeoff_scatter(rows: list[dict[str, Any]], out_dir: Path) -> None:
    lat = np.array([float(r.get("latency_ms", np.nan)) for r in rows], dtype=float)
    rec = np.array([float(r.get("recall_fire", np.nan)) for r in rows], dtype=float)
    acc = np.array([float(r.get("accuracy", np.nan)) for r in rows], dtype=float)
    labels = [r["name"] for r in rows]
    mask = ~(np.isnan(lat) | np.isnan(acc))
    if not np.any(mask):
        return
    fig, ax = plt.subplots(figsize=(8, 6))
    size = np.where(np.isnan(rec), 90.0, 80.0 + rec * 220.0)
    sc = ax.scatter(lat[mask], acc[mask], s=size[mask], c=np.where(np.isnan(rec[mask]), 0.0, rec[mask]), cmap="viridis", alpha=0.85)
    for i, name in enumerate(labels):
        if mask[i]:
            ax.annotate(name, (lat[i], acc[i]), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy-latency trade-off (bubble color/size: recall)")
    ax.grid(alpha=0.25)
    fig.colorbar(sc, ax=ax, label="Recall (Fire)")
    _save_figure(fig, out_dir, "fig_tradeoff_accuracy_latency.png")


def _plot_pareto_recall_latency(rows: list[dict[str, Any]], out_dir: Path) -> None:
    labels = [r["name"] for r in rows]
    lat = np.array([float(r.get("latency_ms", np.nan)) for r in rows], dtype=float)
    rec = np.array([float(r.get("recall_fire", np.nan)) for r in rows], dtype=float)
    mask = ~(np.isnan(lat) | np.isnan(rec))
    if not np.any(mask):
        return
    pts = np.column_stack([lat[mask], rec[mask]])
    is_pareto = np.ones(len(pts), dtype=bool)
    for i in range(len(pts)):
        for j in range(len(pts)):
            if i == j:
                continue
            better_or_equal = (pts[j, 0] <= pts[i, 0]) and (pts[j, 1] >= pts[i, 1])
            strictly_better = (pts[j, 0] < pts[i, 0]) or (pts[j, 1] > pts[i, 1])
            if better_or_equal and strictly_better:
                is_pareto[i] = False
                break
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(pts[~is_pareto, 0], pts[~is_pareto, 1], s=80, color="lightgray", label="Dominated")
    ax.scatter(pts[is_pareto, 0], pts[is_pareto, 1], s=120, color="darkgreen", label="Pareto-optimal")
    for idx, name in enumerate(np.array(labels)[mask]):
        ax.annotate(name, (pts[idx, 0], pts[idx, 1]), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Latency (ms) lower is better")
    ax.set_ylabel("Recall (Fire) higher is better")
    ax.set_title("Pareto frontier: recall vs latency")
    ax.grid(alpha=0.25)
    ax.legend()
    _save_figure(fig, out_dir, "fig_pareto_recall_vs_latency.png")


def _plot_tau_vs_performance(rows: list[dict[str, Any]], out_dir: Path) -> None:
    ee_rows = [r for r in rows if r.get("family") == "ee"]
    if not ee_rows:
        return
    tau = np.array([float(r.get("tau", np.nan)) for r in ee_rows], dtype=float)
    acc = np.array([float(r.get("accuracy", np.nan)) for r in ee_rows], dtype=float)
    exr = np.array([float(r.get("exit_rate", np.nan)) for r in ee_rows], dtype=float)
    names = [r["name"] for r in ee_rows]
    mask = ~(np.isnan(tau) | np.isnan(acc) | np.isnan(exr))
    if not np.any(mask):
        return
    fig, ax1 = plt.subplots(figsize=(8.5, 5.5))
    ax2 = ax1.twinx()
    ax1.plot(tau[mask], acc[mask], marker="o", color="navy", label="Accuracy")
    ax2.plot(tau[mask], exr[mask], marker="s", color="teal", label="Exit rate")
    for i, name in enumerate(np.array(names)[mask]):
        ax1.annotate(name, (tau[mask][i], acc[mask][i]), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax1.set_xlabel("Tau / routing threshold")
    ax1.set_ylabel("Accuracy", color="navy")
    ax2.set_ylabel("Exit rate", color="teal")
    ax1.set_title("Threshold relationship: accuracy vs early-exit rate")
    ax1.grid(alpha=0.25)
    _save_figure(fig, out_dir, "fig_tau_vs_accuracy_exit_rate.png")


def _plot_radar(rows: list[dict[str, Any]], out_dir: Path) -> None:
    metrics = ["accuracy", "precision_fire", "recall_fire", "f1_fire", "specificity_clear", "balanced_accuracy"]
    valid_rows = []
    for r in rows:
        v = np.array([float(r.get(m, np.nan)) for m in metrics], dtype=float)
        if np.any(np.isnan(v)):
            continue
        valid_rows.append((r["name"], v))
    if not valid_rows:
        return
    theta = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
    theta = np.concatenate([theta, theta[:1]])
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"projection": "polar"})
    for name, vals in valid_rows:
        vals = np.concatenate([vals, vals[:1]])
        ax.plot(theta, vals, linewidth=2, label=name)
        ax.fill(theta, vals, alpha=0.08)
    ax.set_xticks(theta[:-1], ["Acc", "Prec", "Rec", "F1", "Spec", "BalAcc"])
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Classification quality profile")
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=8)
    _save_figure(fig, out_dir, "fig_quality_radar.png")


def _plot_delta_vs_baseline(rows: list[dict[str, Any]], out_dir: Path) -> None:
    baseline = next((r for r in rows if r["name"] == "base_model_further"), None)
    if baseline is None:
        return
    labels = [r["name"] for r in rows if r["name"] != "base_model_further"]
    ref_acc = float(baseline.get("accuracy", np.nan))
    ref_f1 = float(baseline.get("f1_fire", np.nan))
    ref_rec = float(baseline.get("recall_fire", np.nan))
    d_acc, d_f1, d_rec = [], [], []
    for r in rows:
        if r["name"] == "base_model_further":
            continue
        d_acc.append(float(r.get("accuracy", np.nan)) - ref_acc)
        d_f1.append(float(r.get("f1_fire", np.nan)) - ref_f1)
        d_rec.append(float(r.get("recall_fire", np.nan)) - ref_rec)
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - w, d_acc, width=w, label="Delta Accuracy", color="royalblue")
    ax.bar(x, d_f1, width=w, label="Delta F1 (Fire)", color="darkorange")
    ax.bar(x + w, d_rec, width=w, label="Delta Recall (Fire)", color="seagreen")
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylabel("Improvement vs baseline")
    ax.set_title("Metric deltas vs base_model_further")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    _save_figure(fig, out_dir, "fig_delta_vs_baseline.png")


def _plot_overall_rank_score(rows: list[dict[str, Any]], out_dir: Path) -> None:
    names, scores = [], []
    for r in rows:
        acc = float(r.get("accuracy", np.nan))
        f1 = float(r.get("f1_fire", np.nan))
        rec = float(r.get("recall_fire", np.nan))
        lat = float(r.get("latency_ms", np.nan))
        components = [c for c in (acc, f1, rec) if not np.isnan(c)]
        if not components:
            continue
        quality = float(np.mean(components))
        penalty = 0.0 if np.isnan(lat) else min(lat / 100.0, 0.3)
        score = quality - 0.15 * penalty
        names.append(r["name"])
        scores.append(score)
    if not scores:
        return
    order = np.argsort(scores)[::-1]
    names = [names[i] for i in order]
    scores = [scores[i] for i in order]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, scores, color="slateblue")
    ax.set_ylabel("Composite score")
    ax.set_title("Overall ranking (quality with latency penalty)")
    ax.grid(axis="y", alpha=0.25)
    for b, s in zip(bars, scores):
        ax.text(b.get_x() + b.get_width() / 2.0, s + 0.005, f"{s:.3f}", ha="center", fontsize=8)
    _save_figure(fig, out_dir, "fig_overall_ranking_score.png")


def _plot_ee_branch_accuracy(rows: list[dict[str, Any]], out_dir: Path) -> None:
    ee_rows = [r for r in rows if r.get("family") == "ee"]
    if not ee_rows:
        return
    labels = [r["name"] for r in ee_rows]
    glance = np.array([float(r.get("glance_only_val_acc", np.nan)) for r in ee_rows], dtype=float)
    final = np.array([float(r.get("final_only_val_acc", np.nan)) for r in ee_rows], dtype=float)
    routed = np.array([float(r.get("routed_val_acc", np.nan)) for r in ee_rows], dtype=float)
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - w, glance, width=w, label="Glance-only", color="gray")
    ax.bar(x, final, width=w, label="Final-only", color="dodgerblue")
    ax.bar(x + w, routed, width=w, label="Routed", color="mediumseagreen")
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title("EE branch behavior comparison")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    _save_figure(fig, out_dir, "fig_ee_branch_accuracy_triplet.png")


def _maybe_float(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(v) else v


def _write_report_extras(rows: list[dict[str, Any]], split: str, out_dir: Path) -> None:
    model_entries: list[dict[str, Any]] = []
    for r in rows:
        model_entries.append(
            {
                "name": r["name"],
                "family": r.get("family"),
                "source": r.get("source"),
                "metrics": {
                    "accuracy": _maybe_float(r.get("accuracy")),
                    "precision_clear": _maybe_float(r.get("precision_clear")),
                    "recall_clear": _maybe_float(r.get("recall_clear")),
                    "f1_clear": _maybe_float(r.get("f1_clear")),
                    "precision_fire": _maybe_float(r.get("precision_fire")),
                    "recall_fire": _maybe_float(r.get("recall_fire")),
                    "f1_fire": _maybe_float(r.get("f1_fire")),
                    "specificity_clear": _maybe_float(r.get("specificity_clear")),
                    "balanced_accuracy": _maybe_float(r.get("balanced_accuracy")),
                    "mcc": _maybe_float(r.get("mcc")),
                    "weighted_error_fn5_fp1": _maybe_float(r.get("weighted_error_fn5_fp1")),
                    "auroc": _maybe_float(r.get("auroc")),
                    "auprc_fire": _maybe_float(r.get("auprc_fire")),
                },
                "errors": {
                    "fpr": _maybe_float(r.get("fpr")),
                    "fnr": _maybe_float(r.get("fnr")),
                    "false_positives": _maybe_float(r.get("fp")),
                    "false_negatives": _maybe_float(r.get("fn")),
                },
                "calibration": {
                    "ece": _maybe_float(r.get("ece")),
                    "brier": _maybe_float(r.get("brier")),
                    "n_bins": 15,
                },
                "latency_ms": {
                    "mean": _maybe_float(r.get("latency_ms")),
                    "std": None,
                    "p50": None,
                    "p90": None,
                    "p95": None,
                    "p99": None,
                },
                "size": {
                    "checkpoint_mb": _maybe_float(r.get("model_size_mb")),
                    "params_million": None,
                },
                "ee_specific": {
                    "tau": _maybe_float(r.get("tau")),
                    "exit_rate_overall": _maybe_float(r.get("exit_rate")),
                    "glance_only_acc": _maybe_float(r.get("glance_only_val_acc")),
                    "final_only_acc": _maybe_float(r.get("final_only_val_acc")),
                    "routed_acc": _maybe_float(r.get("routed_val_acc")),
                },
            }
        )
    payload = {
        "report_meta": {
            "project": "wildfire_ee_focus",
            "split": split,
            "task": "binary_fire_detection",
            "positive_class": "fire",
            "notes": "Non-quantized comparison set",
        },
        "models": model_entries,
        "dataset": {
            "n_samples": _maybe_float(rows[0].get("n_samples")) if rows else None,
            "class_counts": {"clear": None, "fire": None},
            "class_priors": {"clear": None, "fire": None},
        },
        "unavailable_fields": [
            "auroc",
            "auprc_fire",
            "ece",
            "brier",
            "latency_distribution_percentiles",
            "slice_metrics",
            "top_error_examples",
        ],
    }
    with (out_dir / "report_extras.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _write_table(rows: list[dict[str, Any]], out_dir: Path) -> None:
    keys = [
        "name",
        "family",
        "source",
        "accuracy",
        "precision_clear",
        "recall_clear",
        "f1_clear",
        "precision_fire",
        "recall_fire",
        "f1_fire",
        "specificity_clear",
        "balanced_accuracy",
        "mcc",
        "weighted_error_fn5_fp1",
        "fpr",
        "fnr",
        "latency_ms",
        "exit_rate",
        "sparsity_pct",
        "model_size_mb",
        "tau",
        "n_samples",
    ]
    out_csv = out_dir / "model_comparison_summary.csv"
    out_json = out_dir / "model_comparison_summary.json"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in keys})
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


def build_rows(
    split: str,
    baseline_json: Path,
    ee_json: Path,
    ee_further_json: Path,
    ee_deep_recovered_json: Path,
    pruned_selection_json: Path,
) -> list[dict[str, Any]]:
    rows = []
    rows.append({"name": "base_model_further", **_load_baseline(baseline_json, split=split)})
    rows.append({"name": "final_ee_model", **_load_ee_eval(ee_json, split=split)})
    rows.append({"name": "final_ee_model_further", **_load_ee_eval(ee_further_json, split=split)})
    rows.append(
        {
            "name": "final_ee_model_further_deep_recovered",
            **_load_ee_eval(ee_deep_recovered_json, split=split),
        }
    )
    rows.append({"name": "final_ee_model_pruned", **_load_pruned(pruned_selection_json, split=split)})
    return rows


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate final-report comparison figures (non-quantized only).")
    ap.add_argument("--split", choices=("val", "test"), default="test")
    ap.add_argument(
        "--baseline-json",
        type=Path,
        default=_PKG / "artifacts" / "report" / "figures" / "summary_metrics.json",
        help="Baseline metrics JSON containing baseline confusion/accuracy.",
    )
    ap.add_argument(
        "--ee-json",
        type=Path,
        default=_PKG / "artifacts" / "ee_model_eval.json",
    )
    ap.add_argument(
        "--ee-further-json",
        type=Path,
        default=_PKG / "artifacts" / "ee_model_eval_further.json",
    )
    ap.add_argument(
        "--ee-deep-recovered-json",
        type=Path,
        default=_PKG / "artifacts" / "ee_model_eval_deep_recovered_3.json",
    )
    ap.add_argument(
        "--pruned-selection-json",
        type=Path,
        default=_PKG / "artifacts" / "pruning" / "default" / "final_selection.json",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=_PKG / "artifacts" / "final_figures",
        help="Output directory for final-report figures.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = build_rows(
        split=args.split,
        baseline_json=args.baseline_json.resolve(),
        ee_json=args.ee_json.resolve(),
        ee_further_json=args.ee_further_json.resolve(),
        ee_deep_recovered_json=args.ee_deep_recovered_json.resolve(),
        pruned_selection_json=args.pruned_selection_json.resolve(),
    )

    _write_table(rows, out_dir)
    _plot_metric_bars(rows, out_dir)
    _plot_latency_exit_sparsity(rows, out_dir)
    _plot_confusion_heatmaps(rows, out_dir)
    _plot_confusion_heatmaps_normalized(rows, out_dir)
    _plot_error_rate_breakdown(rows, out_dir)
    _plot_error_counts(rows, out_dir)
    _plot_tradeoff_scatter(rows, out_dir)
    _plot_pareto_recall_latency(rows, out_dir)
    _plot_tau_vs_performance(rows, out_dir)
    _plot_radar(rows, out_dir)
    _plot_delta_vs_baseline(rows, out_dir)
    _plot_overall_rank_score(rows, out_dir)
    _plot_ee_branch_accuracy(rows, out_dir)
    _write_report_extras(rows, split=args.split, out_dir=out_dir)

    print(f"Saved final comparison figures to: {out_dir}")
    for p in sorted(out_dir.glob("*.png")):
        print(f" - {p.name}")
    print("Saved summary files:")
    print(f" - {(out_dir / 'model_comparison_summary.csv').name}")
    print(f" - {(out_dir / 'model_comparison_summary.json').name}")
    print(f" - {(out_dir / 'report_extras.json').name}")


if __name__ == "__main__":
    main()

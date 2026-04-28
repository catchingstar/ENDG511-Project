"""Plot quantization sweep results (accuracy, latency, size tradeoffs)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load_summary(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _rows(summary: dict) -> list[dict]:
    return [r for r in (summary.get("rows") or []) if not r.get("skipped")]


def _load_confusion_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        report = json.load(f)
    rows = [r for r in (report.get("rows") or []) if not r.get("skipped")]
    out: list[dict] = []
    for r in rows:
        out.append(
            {
                "variant": str(r.get("variant", "?")),
                "top1_acc": r.get("val_acc"),
                "test_top1_acc": r.get("test_acc"),
                # no latency/size in confusion report; keep as None
                "latency_ms": None,
                "model_size_mb": None,
                "source": "confusion_report",
            }
        )
    return out


def _plot_pareto(rows: list[dict], out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    rows = [
        r
        for r in rows
        if (r.get("latency_ms") is not None) and (r.get("top1_acc") is not None)
    ]
    if not rows:
        return
    xs = [float(r.get("latency_ms", 0.0) or 0.0) for r in rows]
    ys = [float(r.get("top1_acc", 0.0) or 0.0) for r in rows]
    labels = [str(r.get("variant", "?")) for r in rows]
    plt.figure(figsize=(7, 4.5))
    plt.scatter(xs, ys, s=90)
    for x, y, lb in zip(xs, ys, labels):
        plt.annotate(lb, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    plt.xlabel("Inference latency (ms)")
    plt.ylabel("Top-1 accuracy")
    plt.title("Quantization pareto frontier: accuracy vs latency")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "fig_quant_pareto_acc_vs_latency.png", dpi=150)
    plt.close()


def _plot_size_and_latency(rows: list[dict], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    rows = [
        r
        for r in rows
        if (r.get("latency_ms") is not None) and (r.get("model_size_mb") is not None)
    ]
    if not rows:
        return
    names = [str(r.get("variant", "?")) for r in rows]
    sizes = [float(r.get("model_size_mb", 0.0) or 0.0) for r in rows]
    lats = [float(r.get("latency_ms", 0.0) or 0.0) for r in rows]

    x = np.arange(len(names))
    w = 0.4
    fig, ax1 = plt.subplots(figsize=(8.5, 4.8))
    ax1.bar(x - w / 2, sizes, width=w, label="Model size (MB)", color="tab:blue")
    ax1.set_ylabel("Model size (MB)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=15, ha="right")
    ax1.grid(True, axis="y", alpha=0.3)

    ax2 = ax1.twinx()
    ax2.bar(x + w / 2, lats, width=w, label="Latency (ms)", color="tab:orange")
    ax2.set_ylabel("Latency (ms)", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right")
    fig.suptitle("Quantization: model size and latency")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_quant_size_and_latency.png", dpi=150)
    plt.close(fig)


def _plot_accuracy_bars(rows: list[dict], out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    rows = [
        r
        for r in rows
        if (r.get("top1_acc") is not None) and (r.get("test_top1_acc") is not None)
    ]
    if not rows:
        return
    names = [str(r.get("variant", "?")) for r in rows]
    val_acc = [float(r.get("top1_acc", 0.0) or 0.0) for r in rows]
    test_acc = [float(r.get("test_top1_acc", 0.0) or 0.0) for r in rows]
    x = range(len(names))
    plt.figure(figsize=(8.5, 4.8))
    plt.bar([i - 0.2 for i in x], val_acc, width=0.4, label="Val Top-1")
    plt.bar([i + 0.2 for i in x], test_acc, width=0.4, label="Test Top-1")
    plt.xticks(list(x), names, rotation=15, ha="right")
    plt.ylabel("Accuracy")
    plt.ylim(0.0, 1.0)
    plt.title("Quantization accuracy by variant")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fig_quant_accuracy_bars.png", dpi=150)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate quantization sweep plots.")
    ap.add_argument("--summary", type=Path, default="wildfire_ee_focus/artifacts/quantization/default/summary.json", help="Path to quantization summary.json")
    ap.add_argument(
        "--confusion-report",
        type=Path,
        default="wildfire_ee_focus/artifacts/quantization/_figures/quantization_confusion_report.json",
        help="Optional quantization_confusion_report.json to include ONNX rows in accuracy bars.",
    )
    ap.add_argument("--out", type=Path, default=None, help="Output directory for figures")
    args = ap.parse_args()

    summary = _load_summary(args.summary)
    rows = _rows(summary)
    if args.confusion_report is not None:
        rows.extend(_load_confusion_rows(args.confusion_report))
    if not rows:
        raise ValueError("No non-skipped rows in summary.")

    out_dir = args.out if args.out is not None else args.summary.parent / "_figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    _plot_pareto(rows, out_dir)
    _plot_size_and_latency(rows, out_dir)
    _plot_accuracy_bars(rows, out_dir)
    print(f"[quantization] figures written to {out_dir}")


if __name__ == "__main__":
    main()

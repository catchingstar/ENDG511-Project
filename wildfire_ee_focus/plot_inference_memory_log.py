"""Plot telemetry exported by run_inference GPU memory logger (JSONL)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

_PKG = Path(__file__).resolve().parent


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    if not rows:
        raise RuntimeError(f"No rows in memory log: {path}")
    return rows


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    w = max(1, int(window))
    if w <= 1 or values.size == 0:
        return values.copy()
    kernel = np.ones(w, dtype=np.float64) / float(w)
    return np.convolve(values, kernel, mode="same")


def _group_by_mode(rows: list[dict[str, Any]], key: str) -> tuple[list[float], list[float]]:
    ee = [float(r[key]) for r in rows if str(r.get("mode", "")).upper() == "EE"]
    deep = [float(r[key]) for r in rows if str(r.get("mode", "")).upper() == "DEEP"]
    return ee, deep


def plot_memory_log(rows: list[dict[str, Any]], out_png: Path, *, rolling_window: int) -> dict[str, Any]:
    frames = np.array([int(r["frame_idx"]) for r in rows], dtype=np.int64)
    alloc = np.array([float(r["gpu_alloc_mb"]) for r in rows], dtype=np.float64)
    reserved = np.array([float(r["gpu_reserved_mb"]) for r in rows], dtype=np.float64)
    latency = np.array([float(r["latency_ms"]) for r in rows], dtype=np.float64)
    modes = np.array([str(r.get("mode", "UNKNOWN")).upper() for r in rows], dtype=object)

    alloc_roll = _rolling_mean(alloc, rolling_window)
    reserved_roll = _rolling_mean(reserved, rolling_window)
    latency_roll = _rolling_mean(latency, rolling_window)

    ee_alloc, deep_alloc = _group_by_mode(rows, "gpu_alloc_mb")
    ee_reserved, deep_reserved = _group_by_mode(rows, "gpu_reserved_mb")
    ee_latency, deep_latency = _group_by_mode(rows, "latency_ms")

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    axes = axes.reshape(2, 2)

    # Timeline plot
    ax = axes[0, 0]
    ax.plot(frames, alloc, color="#1f77b4", alpha=0.35, linewidth=1.0, label="alloc")
    ax.plot(frames, reserved, color="#ff7f0e", alpha=0.30, linewidth=1.0, label="reserved")
    ax.plot(frames, alloc_roll, color="#1f77b4", linewidth=2.0, label=f"alloc roll({rolling_window})")
    ax.plot(frames, reserved_roll, color="#ff7f0e", linewidth=2.0, label=f"reserved roll({rolling_window})")
    ax.set_title("GPU memory over frames")
    ax.set_xlabel("frame_idx")
    ax.set_ylabel("MB")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=8)

    # Latency timeline with mode color
    ax = axes[0, 1]
    ee_mask = modes == "EE"
    deep_mask = modes == "DEEP"
    ax.scatter(frames[ee_mask], latency[ee_mask], s=10, alpha=0.5, color="#2ca02c", label="EE")
    ax.scatter(frames[deep_mask], latency[deep_mask], s=10, alpha=0.5, color="#d62728", label="DEEP")
    ax.plot(frames, latency_roll, color="black", linewidth=1.8, label=f"roll({rolling_window})")
    ax.set_title("Latency over frames (by mode)")
    ax.set_xlabel("frame_idx")
    ax.set_ylabel("ms")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=8)

    # Histogram by mode (allocated memory)
    ax = axes[1, 0]
    bins = 30
    if ee_alloc:
        ax.hist(ee_alloc, bins=bins, alpha=0.55, color="#2ca02c", label="EE alloc")
    if deep_alloc:
        ax.hist(deep_alloc, bins=bins, alpha=0.55, color="#1f77b4", label="DEEP alloc")
    ax.set_title("Allocated memory distribution by mode")
    ax.set_xlabel("MB")
    ax.set_ylabel("count")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=8)

    # Boxplot summary
    ax = axes[1, 1]
    data = []
    labels = []
    if ee_latency:
        data.append(ee_latency)
        labels.append("EE lat")
    if deep_latency:
        data.append(deep_latency)
        labels.append("DEEP lat")
    if ee_reserved:
        data.append(ee_reserved)
        labels.append("EE res")
    if deep_reserved:
        data.append(deep_reserved)
        labels.append("DEEP res")
    if data:
        ax.boxplot(data, labels=labels, showfliers=False)
    ax.set_title("Mode summary distributions")
    ax.grid(alpha=0.3, linestyle="--")

    fig.suptitle(f"Inference memory telemetry | {out_png.stem}", fontsize=12)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "n_frames": int(frames.size),
        "alloc_mb_mean": float(np.mean(alloc)),
        "alloc_mb_peak": float(np.max(alloc)),
        "reserved_mb_mean": float(np.mean(reserved)),
        "reserved_mb_peak": float(np.max(reserved)),
        "latency_ms_mean": float(np.mean(latency)),
        "latency_ms_p95": float(np.percentile(latency, 95)),
        "ee_count": int(np.sum(ee_mask)),
        "deep_count": int(np.sum(deep_mask)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot GPU memory telemetry from run_inference JSONL log.")
    ap.add_argument(
        "--log",
        type=Path,
        default=_PKG / "artifacts" / "inference_memory_log.jsonl",
        help="Path to JSONL file produced by run_inference.py",
    )
    ap.add_argument(
        "--rolling-window",
        type=int,
        default=25,
        help="Rolling window size (frames) for smooth trend lines.",
    )
    ap.add_argument(
        "--out-png",
        type=Path,
        default=_PKG / "artifacts" / "inference_memory_timeline.png",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=_PKG / "artifacts" / "inference_memory_timeline_summary.json",
    )
    args = ap.parse_args()

    log_path = args.log.resolve()
    if not log_path.is_file():
        raise FileNotFoundError(f"Missing log file: {log_path}")

    rows = _read_jsonl(log_path)
    summary = plot_memory_log(
        rows,
        args.out_png,
        rolling_window=max(1, int(args.rolling_window)),
    )
    summary.update({"log_path": str(log_path)})

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Saved PNG: {args.out_png.resolve()}")
    print(f"Saved JSON: {args.out_json.resolve()}")


if __name__ == "__main__":
    main()


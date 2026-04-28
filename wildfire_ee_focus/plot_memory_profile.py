"""Plot memory + latency profile for EE branch versus deep/final path."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from data.data_loader import default_dataset_root, make_loaders
from models.ghostnet_ee import (
    build_active_ghost_net_parts,
    ee_parts_build_kwargs_from_config,
    forward_train_both_exits,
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


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure_forward_cuda(
    fn,
    *,
    device: torch.device,
) -> dict[str, float]:
    _sync(device)
    alloc_before = torch.cuda.memory_allocated(device) / (1024.0 * 1024.0)
    reserved_before = torch.cuda.memory_reserved(device) / (1024.0 * 1024.0)
    torch.cuda.reset_peak_memory_stats(device)
    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    start_evt.record()
    _ = fn()
    end_evt.record()
    _sync(device)
    dt_ms = float(start_evt.elapsed_time(end_evt))
    alloc_after = torch.cuda.memory_allocated(device) / (1024.0 * 1024.0)
    reserved_after = torch.cuda.memory_reserved(device) / (1024.0 * 1024.0)
    alloc_peak = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    reserved_peak = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)
    return {
        "latency_ms": dt_ms,
        "alloc_before_mb": alloc_before,
        "alloc_after_mb": alloc_after,
        "alloc_peak_mb": alloc_peak,
        "alloc_delta_peak_mb": max(0.0, alloc_peak - alloc_before),
        "reserved_before_mb": reserved_before,
        "reserved_after_mb": reserved_after,
        "reserved_peak_mb": reserved_peak,
        "reserved_delta_peak_mb": max(0.0, reserved_peak - reserved_before),
    }


def _measure_forward_cpu(fn) -> dict[str, float]:
    tracemalloc.start()
    t0 = time.perf_counter()
    _ = fn()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = float(peak) / (1024.0 * 1024.0)
    return {
        "latency_ms": dt_ms,
        "alloc_before_mb": 0.0,
        "alloc_after_mb": 0.0,
        "alloc_peak_mb": peak_mb,
        "alloc_delta_peak_mb": peak_mb,
        "reserved_before_mb": 0.0,
        "reserved_after_mb": 0.0,
        "reserved_peak_mb": 0.0,
        "reserved_delta_peak_mb": 0.0,
    }


def _percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    if len(vals) == 1:
        return float(vals[0])
    xs = sorted(float(v) for v in vals)
    pos = max(0.0, min(1.0, q)) * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    w = pos - lo
    return float(xs[lo] * (1.0 - w) + xs[hi] * w)


@torch.no_grad()
def profile_memory(
    parts: dict,
    loader,
    device: torch.device,
    *,
    max_samples: int,
    crop_size: int,
    warmup_samples: int,
    repeats_per_batch: int,
) -> dict[str, Any]:
    branch_lat_ms: list[float] = []
    branch_mem_mb: list[float] = []
    branch_mem_reserved_mb: list[float] = []
    branch_alloc_before_mb: list[float] = []
    branch_alloc_after_mb: list[float] = []
    branch_alloc_peak_mb: list[float] = []
    branch_reserved_before_mb: list[float] = []
    branch_reserved_after_mb: list[float] = []
    branch_reserved_peak_mb: list[float] = []
    deep_lat_ms: list[float] = []
    deep_mem_mb: list[float] = []
    deep_mem_reserved_mb: list[float] = []
    deep_alloc_before_mb: list[float] = []
    deep_alloc_after_mb: list[float] = []
    deep_alloc_peak_mb: list[float] = []
    deep_reserved_before_mb: list[float] = []
    deep_reserved_after_mb: list[float] = []
    deep_reserved_peak_mb: list[float] = []
    n_seen = 0
    n_warm = 0
    repeats_per_batch = max(1, int(repeats_per_batch))

    for imgs, _labels in loader:
        if n_seen >= max_samples:
            break
        imgs = imgs.to(device)
        remaining = max_samples - n_seen
        if imgs.size(0) > remaining:
            x = imgs[:remaining]
        else:
            x = imgs
        batch_n = int(x.size(0))
        if batch_n == 0:
            continue

        def _run_branch():
            feat = parts["glance_backbone"](x)
            return parts["exit1"](feat)

        def _run_deep():
            _logits_ee, logits_final, _hm = forward_train_both_exits(
                parts, x, crop_size=crop_size, crop_mode="peak"
            )
            return logits_final

        for _ in range(repeats_per_batch):
            if device.type == "cuda":
                b = _measure_forward_cuda(_run_branch, device=device)
                d = _measure_forward_cuda(_run_deep, device=device)
            else:
                b = _measure_forward_cpu(_run_branch)
                d = _measure_forward_cpu(_run_deep)

            # Normalize batch timings/memory to per-sample stats.
            b_ms = float(b["latency_ms"]) / float(batch_n)
            d_ms = float(d["latency_ms"]) / float(batch_n)
            b_mem = float(b["alloc_delta_peak_mb"]) / float(batch_n)
            d_mem = float(d["alloc_delta_peak_mb"]) / float(batch_n)
            b_mem_r = float(b["reserved_delta_peak_mb"]) / float(batch_n)
            d_mem_r = float(d["reserved_delta_peak_mb"]) / float(batch_n)
            b_alloc_before = float(b["alloc_before_mb"]) / float(batch_n)
            b_alloc_after = float(b["alloc_after_mb"]) / float(batch_n)
            b_alloc_peak = float(b["alloc_peak_mb"]) / float(batch_n)
            b_reserved_before = float(b["reserved_before_mb"]) / float(batch_n)
            b_reserved_after = float(b["reserved_after_mb"]) / float(batch_n)
            b_reserved_peak = float(b["reserved_peak_mb"]) / float(batch_n)
            d_alloc_before = float(d["alloc_before_mb"]) / float(batch_n)
            d_alloc_after = float(d["alloc_after_mb"]) / float(batch_n)
            d_alloc_peak = float(d["alloc_peak_mb"]) / float(batch_n)
            d_reserved_before = float(d["reserved_before_mb"]) / float(batch_n)
            d_reserved_after = float(d["reserved_after_mb"]) / float(batch_n)
            d_reserved_peak = float(d["reserved_peak_mb"]) / float(batch_n)

            if n_warm < warmup_samples:
                n_warm += 1
                continue

            branch_lat_ms.append(b_ms)
            branch_mem_mb.append(b_mem)
            branch_mem_reserved_mb.append(b_mem_r)
            branch_alloc_before_mb.append(b_alloc_before)
            branch_alloc_after_mb.append(b_alloc_after)
            branch_alloc_peak_mb.append(b_alloc_peak)
            branch_reserved_before_mb.append(b_reserved_before)
            branch_reserved_after_mb.append(b_reserved_after)
            branch_reserved_peak_mb.append(b_reserved_peak)
            deep_lat_ms.append(d_ms)
            deep_mem_mb.append(d_mem)
            deep_mem_reserved_mb.append(d_mem_r)
            deep_alloc_before_mb.append(d_alloc_before)
            deep_alloc_after_mb.append(d_alloc_after)
            deep_alloc_peak_mb.append(d_alloc_peak)
            deep_reserved_before_mb.append(d_reserved_before)
            deep_reserved_after_mb.append(d_reserved_after)
            deep_reserved_peak_mb.append(d_reserved_peak)
        n_seen += batch_n

    if n_seen == 0:
        raise RuntimeError("No samples processed for memory profiling.")

    return {
        "n_samples": n_seen,
        "warmup_samples": n_warm,
        "repeats_per_batch": repeats_per_batch,
        "metric_note": (
            "Each datapoint comes from a full batch forward, repeated multiple times, "
            "then normalized to per-sample values. CUDA reports both allocated and "
            "reserved memory (before/after/peak and peak deltas). CPU uses tracemalloc "
            "peak MB as allocated proxy."
        ),
        "branch": {
            "latency_ms_mean": statistics.mean(branch_lat_ms),
            "latency_ms_std": statistics.pstdev(branch_lat_ms) if len(branch_lat_ms) > 1 else 0.0,
            "latency_ms_median": statistics.median(branch_lat_ms),
            "latency_ms_p95": _percentile(branch_lat_ms, 0.95),
            "memory_mb_mean": statistics.mean(branch_mem_mb),
            "memory_mb_std": statistics.pstdev(branch_mem_mb) if len(branch_mem_mb) > 1 else 0.0,
            "memory_mb_median": statistics.median(branch_mem_mb),
            "memory_mb_p95": _percentile(branch_mem_mb, 0.95),
            "memory_reserved_mb_mean": statistics.mean(branch_mem_reserved_mb),
            "memory_reserved_mb_std": statistics.pstdev(branch_mem_reserved_mb)
            if len(branch_mem_reserved_mb) > 1
            else 0.0,
            "memory_reserved_mb_median": statistics.median(branch_mem_reserved_mb),
            "memory_reserved_mb_p95": _percentile(branch_mem_reserved_mb, 0.95),
            "memory_alloc_before_mb_mean": statistics.mean(branch_alloc_before_mb),
            "memory_alloc_after_mb_mean": statistics.mean(branch_alloc_after_mb),
            "memory_alloc_peak_mb_mean": statistics.mean(branch_alloc_peak_mb),
            "memory_reserved_before_mb_mean": statistics.mean(branch_reserved_before_mb),
            "memory_reserved_after_mb_mean": statistics.mean(branch_reserved_after_mb),
            "memory_reserved_peak_mb_mean": statistics.mean(branch_reserved_peak_mb),
            "latency_ms_samples": branch_lat_ms,
            "memory_mb_samples": branch_mem_mb,
            "memory_reserved_mb_samples": branch_mem_reserved_mb,
            "memory_alloc_before_mb_samples": branch_alloc_before_mb,
            "memory_alloc_after_mb_samples": branch_alloc_after_mb,
            "memory_alloc_peak_mb_samples": branch_alloc_peak_mb,
            "memory_reserved_before_mb_samples": branch_reserved_before_mb,
            "memory_reserved_after_mb_samples": branch_reserved_after_mb,
            "memory_reserved_peak_mb_samples": branch_reserved_peak_mb,
        },
        "deep": {
            "latency_ms_mean": statistics.mean(deep_lat_ms),
            "latency_ms_std": statistics.pstdev(deep_lat_ms) if len(deep_lat_ms) > 1 else 0.0,
            "latency_ms_median": statistics.median(deep_lat_ms),
            "latency_ms_p95": _percentile(deep_lat_ms, 0.95),
            "memory_mb_mean": statistics.mean(deep_mem_mb),
            "memory_mb_std": statistics.pstdev(deep_mem_mb) if len(deep_mem_mb) > 1 else 0.0,
            "memory_mb_median": statistics.median(deep_mem_mb),
            "memory_mb_p95": _percentile(deep_mem_mb, 0.95),
            "memory_reserved_mb_mean": statistics.mean(deep_mem_reserved_mb),
            "memory_reserved_mb_std": statistics.pstdev(deep_mem_reserved_mb)
            if len(deep_mem_reserved_mb) > 1
            else 0.0,
            "memory_reserved_mb_median": statistics.median(deep_mem_reserved_mb),
            "memory_reserved_mb_p95": _percentile(deep_mem_reserved_mb, 0.95),
            "memory_alloc_before_mb_mean": statistics.mean(deep_alloc_before_mb),
            "memory_alloc_after_mb_mean": statistics.mean(deep_alloc_after_mb),
            "memory_alloc_peak_mb_mean": statistics.mean(deep_alloc_peak_mb),
            "memory_reserved_before_mb_mean": statistics.mean(deep_reserved_before_mb),
            "memory_reserved_after_mb_mean": statistics.mean(deep_reserved_after_mb),
            "memory_reserved_peak_mb_mean": statistics.mean(deep_reserved_peak_mb),
            "latency_ms_samples": deep_lat_ms,
            "memory_mb_samples": deep_mem_mb,
            "memory_reserved_mb_samples": deep_mem_reserved_mb,
            "memory_alloc_before_mb_samples": deep_alloc_before_mb,
            "memory_alloc_after_mb_samples": deep_alloc_after_mb,
            "memory_alloc_peak_mb_samples": deep_alloc_peak_mb,
            "memory_reserved_before_mb_samples": deep_reserved_before_mb,
            "memory_reserved_after_mb_samples": deep_reserved_after_mb,
            "memory_reserved_peak_mb_samples": deep_reserved_peak_mb,
        },
    }


def _plot_summary(summary: dict[str, Any], out_png: Path, title_suffix: str) -> None:
    labels = ["EE Branch", "Deep Path"]
    lat_means = [summary["branch"]["latency_ms_mean"], summary["deep"]["latency_ms_mean"]]
    lat_stds = [summary["branch"]["latency_ms_std"], summary["deep"]["latency_ms_std"]]
    mem_means = [summary["branch"]["memory_mb_mean"], summary["deep"]["memory_mb_mean"]]
    mem_stds = [summary["branch"]["memory_mb_std"], summary["deep"]["memory_mb_std"]]

    lat_lower = [min(m, s) for m, s in zip(lat_means, lat_stds)]
    mem_lower = [min(m, s) for m, s in zip(mem_means, mem_stds)]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes = axes.reshape(2, 2)

    axes[0, 0].bar(
        labels,
        lat_means,
        yerr=[lat_lower, lat_stds],
        capsize=5,
        color=["#2ca02c", "#1f77b4"],
    )
    axes[0, 0].scatter(
        [0, 1],
        [summary["branch"]["latency_ms_median"], summary["deep"]["latency_ms_median"]],
        marker="D",
        color="black",
        label="median",
        zorder=3,
    )
    axes[0, 0].scatter(
        [0, 1],
        [summary["branch"]["latency_ms_p95"], summary["deep"]["latency_ms_p95"]],
        marker="^",
        color="#8b0000",
        label="p95",
        zorder=3,
    )
    axes[0, 0].legend(fontsize=8, loc="upper left")
    axes[0, 0].set_ylabel("Latency (ms)")
    axes[0, 0].set_title("Per-sample latency")
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[0, 1].bar(
        labels,
        mem_means,
        yerr=[mem_lower, mem_stds],
        capsize=5,
        color=["#2ca02c", "#1f77b4"],
    )
    axes[0, 1].scatter(
        [0, 1],
        [summary["branch"]["memory_mb_median"], summary["deep"]["memory_mb_median"]],
        marker="D",
        color="black",
        label="median",
        zorder=3,
    )
    axes[0, 1].scatter(
        [0, 1],
        [summary["branch"]["memory_mb_p95"], summary["deep"]["memory_mb_p95"]],
        marker="^",
        color="#8b0000",
        label="p95",
        zorder=3,
    )
    axes[0, 1].legend(fontsize=8, loc="upper left")
    axes[0, 1].set_ylabel("Memory (MB)")
    axes[0, 1].set_title("Per-sample memory")
    axes[0, 1].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1, 0].boxplot(
        [summary["branch"]["latency_ms_samples"], summary["deep"]["latency_ms_samples"]],
        labels=labels,
        showfliers=False,
    )
    axes[1, 0].set_ylabel("Latency (ms)")
    axes[1, 0].set_title("Latency distribution (boxplot)")
    axes[1, 0].grid(axis="y", linestyle="--", alpha=0.3)

    axes[1, 1].boxplot(
        [summary["branch"]["memory_mb_samples"], summary["deep"]["memory_mb_samples"]],
        labels=labels,
        showfliers=False,
    )
    axes[1, 1].set_ylabel("Memory (MB)")
    axes[1, 1].set_title("Memory distribution (boxplot)")
    axes[1, 1].grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle(f"EE vs Deep memory profile | {title_suffix}", fontsize=11)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Profile and plot memory performance for EE branch and deep path.")
    ap.add_argument(
        "--weights",
        type=Path,
        default=_PKG / "weights" / "final_ee_model_deep_recovered.pt",
    )
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--input-size", type=int, default=None)
    ap.add_argument("--split", choices=("val", "test"), default="test")
    ap.add_argument("--max-samples", type=int, default=64)
    ap.add_argument(
        "--warmup-samples",
        type=int,
        default=8,
        help="Initial measured repeats to run but exclude from stats.",
    )
    ap.add_argument(
        "--repeats-per-batch",
        type=int,
        default=5,
        help="How many timed forwards to run for each batch.",
    )
    ap.add_argument("--crop-size", type=int, default=None)
    ap.add_argument(
        "--out-json",
        type=Path,
        default=_PKG / "artifacts" / "ee_memory_profile.json",
    )
    ap.add_argument(
        "--out-png",
        type=Path,
        default=_PKG / "artifacts" / "ee_memory_profile.png",
    )
    args = ap.parse_args()

    root = args.data_root.resolve() if args.data_root else default_dataset_root()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = args.weights.resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {weights}")

    parts, cfg = _load_ee_parts(weights, device)
    input_size = int(args.input_size) if args.input_size is not None else int(cfg.get("input_size", 224))
    crop_size = int(args.crop_size) if args.crop_size is not None else int(cfg.get("crop_size", 96))
    _train_loader, val_loader, test_loader = make_loaders(
        path=root,
        batch_size=int(args.batch_size),
        num_workers=0,
        input_size=input_size,
    )
    loader = val_loader if args.split == "val" else test_loader

    summary = profile_memory(
        parts,
        loader,
        device,
        max_samples=int(args.max_samples),
        crop_size=crop_size,
        warmup_samples=max(0, int(args.warmup_samples)),
        repeats_per_batch=max(1, int(args.repeats_per_batch)),
    )
    summary.update(
        {
            "weights": str(weights),
            "data_root": str(root),
            "device": str(device),
            "split": args.split,
            "input_size": input_size,
            "crop_size": crop_size,
        }
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    _plot_summary(summary, args.out_png, title_suffix=weights.name)
    print(json.dumps(summary, indent=2))
    print(f"Saved PNG: {args.out_png.resolve()}")
    print(f"Saved JSON: {args.out_json.resolve()}")


if __name__ == "__main__":
    main()


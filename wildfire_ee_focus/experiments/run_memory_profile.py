"""Profile memory plus measured latency/throughput for EE and baseline models."""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from experiments.common import run_dir, save_metrics
from models.ghostnet_ee import (
    build_active_ghost_net_parts,
    gap_flatten_features,
    move_parts_to_device,
)
from utils.profile_ee import (
    activation_memory_upper_bound_mib,
    peak_train_vram_mib,
    peak_vram_ee_inference_path_mib,
    weight_memory_mib,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _repeat_measure(fn, repeats: int) -> tuple[float | None, float | None, list[float]]:
    vals = []
    for _ in range(max(1, int(repeats))):
        v = fn()
        if v is not None:
            vals.append(float(v))
    if not vals:
        return None, None, []
    return float(statistics.mean(vals)), float(max(vals)), vals


def _measure_latency(module: nn.Module, x: torch.Tensor, device: torch.device, *, warmup: int, repeats: int) -> dict:
    module = module.to(device).eval()
    with torch.no_grad():
        for _ in range(max(0, int(warmup))):
            _sync(device)
            _ = module(x)
            _sync(device)
        times_ms = []
        for _ in range(max(1, int(repeats))):
            _sync(device)
            t0 = time.perf_counter()
            _ = module(x)
            _sync(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(statistics.mean(times_ms))
    return {
        "latency_ms_mean": mean_ms,
        "latency_ms_std": float(statistics.pstdev(times_ms)) if len(times_ms) > 1 else 0.0,
        "throughput_img_s": float((x.shape[0] * len(times_ms)) / max(sum(times_ms) / 1000.0, 1e-9)),
        "latency_ms_runs": [float(v) for v in times_ms],
    }


class _EarlyOnly(nn.Module):
    def __init__(self, parts: dict):
        super().__init__()
        self.glance_backbone = parts["glance_backbone"]
        self.exit1 = parts["exit1"]

    def forward(self, x):
        return self.exit1(self.glance_backbone(x))


class _DeepOnly(nn.Module):
    def __init__(self, parts: dict):
        super().__init__()
        self.glance_backbone = parts["glance_backbone"]
        self.saliency_head = parts["saliency_head"]
        self.focus_backbone = parts["focus_backbone"]
        self.final_exit = parts["final_exit"]

    def forward(self, x):
        from models.ghostnet_ee import crop_coordinates_from_heatmap

        feat_glance = self.glance_backbone(x)
        heatmap = torch.sigmoid(self.saliency_head(feat_glance))
        y1, x1, y2, x2 = crop_coordinates_from_heatmap(heatmap, x.shape[2:], crop_size=96)
        crop = x[:, :, y1:y2, x1:x2]
        feat_crop = self.glance_backbone(crop)
        feat_focus = self.focus_backbone(feat_crop)
        return self.final_exit(gap_flatten_features(feat_focus))


def main():
    ap = argparse.ArgumentParser(description="VRAM / memory profile for EE GhostNet and optional timm models.")
    ap.add_argument(
        "--timm-models",
        type=str,
        nargs="*",
        default=["ghostnet_100", "mobilenetv3_large_100"],
        help="Extra classifier models to profile (ImageNet classifiers, num_classes=2).",
    )
    ap.add_argument("--train-batch-size", type=int, default=4)
    ap.add_argument("--infer-batch-size", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[memory_profile] device={device}")
    rows = {
        "_meta": {
            "device": str(device),
            "train_batch_size": int(args.train_batch_size),
            "infer_batch_size": int(args.infer_batch_size),
            "repeats": int(args.repeats),
            "warmup": int(args.warmup),
        }
    }

    print("[memory_profile] profiling EE GhostNet parts (train + forward heuristics) …")
    parts = build_active_ghost_net_parts(num_classes=2, pretrained=False, exit_after_inner_block=None)
    move_parts_to_device(parts, device)
    infer_input = torch.zeros(int(args.infer_batch_size), 3, 224, 224, device=device)
    train_input_size = (int(args.train_batch_size), 3, 224, 224)
    train_peak_mean, train_peak_max, train_runs = _repeat_measure(
        lambda: peak_train_vram_mib(parts, device=device, batch_size=args.train_batch_size, input_size=train_input_size),
        args.repeats,
    )
    act_mean, act_max, act_runs = _repeat_measure(
        lambda: activation_memory_upper_bound_mib(parts, batch_size=args.infer_batch_size, input_size=(int(args.infer_batch_size), 3, 224, 224)),
        args.repeats,
    )
    early_peak_mean, early_peak_max, early_peak_runs = _repeat_measure(
        lambda: peak_vram_ee_inference_path_mib(
            parts,
            early_only=True,
            batch_size=args.infer_batch_size,
            input_size=(int(args.infer_batch_size), 3, 224, 224),
        ),
        args.repeats,
    )
    deep_peak_mean, deep_peak_max, deep_peak_runs = _repeat_measure(
        lambda: peak_vram_ee_inference_path_mib(
            parts,
            early_only=False,
            batch_size=args.infer_batch_size,
            input_size=(int(args.infer_batch_size), 3, 224, 224),
        ),
        args.repeats,
    )
    early_latency = _measure_latency(_EarlyOnly(parts), infer_input, device, warmup=args.warmup, repeats=args.repeats)
    deep_latency = _measure_latency(_DeepOnly(parts), infer_input, device, warmup=args.warmup, repeats=args.repeats)
    rows["ghostnet_ee_parts"] = {
        "weights_mib": weight_memory_mib(parts),
        "peak_train_vram_mib": train_peak_mean,
        "peak_train_vram_mib_max": train_peak_max,
        "peak_train_vram_mib_runs": train_runs,
        "activation_ub_mib": act_mean,
        "activation_ub_mib_max": act_max,
        "activation_ub_mib_runs": act_runs,
        "early_forward_peak_mib": early_peak_mean,
        "early_forward_peak_mib_max": early_peak_max,
        "early_forward_peak_mib_runs": early_peak_runs,
        "deep_forward_peak_mib": deep_peak_mean,
        "deep_forward_peak_mib_max": deep_peak_max,
        "deep_forward_peak_mib_runs": deep_peak_runs,
        **{f"early_{k}": v for k, v in early_latency.items()},
        **{f"deep_{k}": v for k, v in deep_latency.items()},
    }

    try:
        import timm
    except ImportError:
        timm = None

    if timm is not None:
        n_t = len(args.timm_models)
        for ti, name in enumerate(args.timm_models, start=1):
            print(f"[memory_profile] ({ti}/{n_t}) timm model={name} …")
            try:
                m = timm.create_model(name, pretrained=False, num_classes=2).to(device)
            except Exception as e:
                rows[name] = {"error": str(e)}
                print(f"  failed: {e}")
                continue
            w_mib = (
                sum(p.numel() * p.element_size() for p in m.parameters()) / (1024**2)
            )
            x = torch.zeros(int(args.infer_batch_size), 3, 224, 224, device=device)

            def _peak_forward():
                if device.type != "cuda":
                    return None
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.empty_cache()
                with torch.no_grad():
                    _ = m(x)
                _sync(device)
                return float(torch.cuda.max_memory_allocated(device) / (1024**2))

            peak_mean, peak_max, peak_runs = _repeat_measure(_peak_forward, args.repeats)
            latency = _measure_latency(m, x, device, warmup=args.warmup, repeats=args.repeats)
            rows[name] = {
                "weights_mib": w_mib,
                "forward_peak_mib": peak_mean,
                "forward_peak_mib_max": peak_max,
                "forward_peak_mib_runs": peak_runs,
                **latency,
            }

    out = run_dir("memory_profile", "default")
    out_json = out / "profile.json"
    save_metrics(out_json, rows)
    print(f"[memory_profile] done → {out_json.resolve()}")
    print(rows)


if __name__ == "__main__":
    main()

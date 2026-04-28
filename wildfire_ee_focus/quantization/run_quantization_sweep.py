"""Basic quantization sweep for EE checkpoints (deep-path static graph).

Outputs:
- artifacts/quantization/<run-name>/summary.json
- artifacts/quantization/<run-name>/metrics.csv
- artifacts/quantization/<run-name>/model_<variant>.pt
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn as nn

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from data.data_loader import default_dataset_root, make_loaders, make_subsampled_eval_loader
from models.ghostnet_ee import (
    build_active_ghost_net_parts,
    ee_parts_build_kwargs_from_config,
    gap_flatten_features,
)


class EEDeepFullFrameWrapper(nn.Module):
    """Static deep-path graph for quantization/deployment eval."""

    def __init__(self, parts: dict):
        super().__init__()
        self.glance_backbone = parts["glance_backbone"]
        self.focus_backbone = parts["focus_backbone"]
        self.final_exit = parts["final_exit"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.glance_backbone(x)
        deep = self.focus_backbone(feat)
        return self.final_exit(gap_flatten_features(deep))


def _artifacts_root() -> Path:
    return _PKG / "artifacts" / "quantization"


def _resolve_checkpoint(path_like: str | Path, weights_dir: Path) -> Path:
    p = Path(path_like)
    if p.is_absolute() and p.is_file():
        return p
    candidates = (weights_dir / p, _PKG / p, p)
    for c in candidates:
        if c.is_file():
            return c
    return weights_dir / p


def _load_parts(weights_path: Path, device: torch.device) -> tuple[dict, dict]:
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    cfg = (ckpt.get("config") or {}) if isinstance(ckpt, dict) else {}
    parts = build_active_ghost_net_parts(
        num_classes=2,
        pretrained=True,
        **ee_parts_build_kwargs_from_config(cfg),
    )
    for m in parts.values():
        if isinstance(m, nn.Module):
            m.to(device)
    if isinstance(ckpt, dict):
        for k, m in parts.items():
            if isinstance(m, nn.Module) and k in ckpt:
                m.load_state_dict(ckpt[k], strict=True)
    for m in parts.values():
        if isinstance(m, nn.Module):
            m.eval()
    return parts, cfg


@torch.no_grad()
def _evaluate_classifier_latency(
    model: nn.Module,
    loader,
    device: torch.device,
    *,
    warmup: int = 2,
    use_half: bool = False,
) -> dict:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    use_cuda = device.type == "cuda"

    def sync() -> None:
        if use_cuda:
            torch.cuda.synchronize(device)

    # warmup
    for imgs, _labels in loader:
        imgs = imgs.to(device)
        if use_half:
            imgs = imgs.half()
        for i in range(min(warmup, imgs.size(0))):
            x = imgs[i : i + 1]
            sync()
            _ = model(x)
            sync()
        break

    total_loss = 0.0
    correct = 0
    total = 0
    tn = fp = fn = tp = 0
    latencies_ms: list[float] = []

    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        if use_half:
            imgs = imgs.half()
        logits = model(imgs)
        loss = criterion(logits.float(), labels)
        total_loss += float(loss.item()) * imgs.size(0)
        pred = torch.argmax(logits, dim=1)
        correct += int((pred == labels).sum().item())
        total += imgs.size(0)
        for p, t in zip(pred.tolist(), labels.tolist()):
            if t == 0 and p == 0:
                tn += 1
            elif t == 0 and p == 1:
                fp += 1
            elif t == 1 and p == 0:
                fn += 1
            else:
                tp += 1
        # latency as per-image forward timings
        for i in range(imgs.size(0)):
            x = imgs[i : i + 1]
            sync()
            t0 = time.perf_counter()
            _ = model(x)
            sync()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "val_loss": total_loss / max(total, 1),
        "val_acc": correct / max(total, 1),
        "confusion": [[tn, fp], [fn, tp]],
        "n_samples": total,
        "mean_latency_ms": sum(latencies_ms) / max(len(latencies_ms), 1),
    }


def _model_size_mb(obj) -> float:
    with TemporaryDirectory() as td:
        p = Path(td) / "tmp_model.pt"
        torch.save(obj, p)
        return float(p.stat().st_size) / (1024.0 * 1024.0)


def _variant_fp32(base_model: nn.Module, device: torch.device) -> tuple[nn.Module, str]:
    m = copy.deepcopy(base_model).to(device).eval()
    return m, "fp32"


def _variant_fp16(base_model: nn.Module, device: torch.device) -> tuple[nn.Module | None, str]:
    if device.type != "cuda":
        return None, "fp16_unavailable_non_cuda"
    m = copy.deepcopy(base_model).to(device).eval().half()
    return m, "fp16"


def _variant_dynamic_int8(base_model: nn.Module, device: torch.device) -> tuple[nn.Module | None, str]:
    # Dynamic quantization is CPU-only in standard PyTorch flows.
    if device.type != "cpu":
        return None, "int8_dynamic_linear_unavailable_non_cpu"
    m = copy.deepcopy(base_model).cpu().eval()
    q = torch.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8)
    return q, "int8_dynamic_linear"


def main() -> None:
    ap = argparse.ArgumentParser(description="Run basic quantization sweep and log metrics/plots inputs.")
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--weights-dir", type=str, default=None)
    ap.add_argument("--source-weights", type=str, default="final_ee_model_pruned.pt")
    ap.add_argument("--run-name", type=str, default="default")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--test-fraction", type=float, default=1.0)
    ap.add_argument("--test-subset-seed", type=int, default=42)
    ap.add_argument("--variants", type=str, nargs="+", default=["fp32", "int8_dynamic_linear", "fp16"])
    ap.add_argument("--device", type=str, choices=["cpu", "cuda"], default="cpu")
    args = ap.parse_args()

    requested_device = torch.device(args.device)
    if requested_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda but CUDA is not available.")
    device = requested_device

    wdir = Path(args.weights_dir) if args.weights_dir else (_PKG / "weights")
    source_path = _resolve_checkpoint(args.source_weights, wdir)
    if not source_path.is_file():
        raise FileNotFoundError(f"Missing source checkpoint: {source_path}")

    parts, cfg = _load_parts(source_path, device=torch.device("cpu"))
    base_model = EEDeepFullFrameWrapper(parts).eval()

    input_size = int(cfg.get("input_size", 128))
    data_root = Path(args.data_root) if args.data_root else default_dataset_root()
    _train_loader, val_loader, test_loader = make_loaders(
        path=data_root,
        batch_size=int(args.batch_size),
        num_workers=0,
        input_size=input_size,
    )
    eval_test_loader, n_test_used = make_subsampled_eval_loader(
        test_loader,
        fraction=float(args.test_fraction),
        seed=int(args.test_subset_seed),
    )

    out_dir = _artifacts_root() / str(args.run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    total_variants = len(args.variants)
    print(
        "[quantization] start",
        {
            "run_name": str(args.run_name),
            "source": str(source_path.resolve()),
            "device": device.type,
            "variants": list(args.variants),
        },
    )

    makers = {
        "fp32": _variant_fp32,
        "fp16": _variant_fp16,
        "int8_dynamic_linear": _variant_dynamic_int8,
    }
    rows: list[dict] = []
    for idx, name in enumerate(args.variants, start=1):
        print(f"[quantization] variant {idx}/{total_variants} begin", {"variant": name})
        if name not in makers:
            rows.append({"variant": name, "skipped": True, "reason": "unknown_variant"})
            print(f"[quantization] variant {idx}/{total_variants} skipped", {"reason": "unknown_variant"})
            continue
        model, variant_name = makers[name](base_model, device)
        if model is None:
            rows.append({"variant": variant_name, "skipped": True})
            print(
                f"[quantization] variant {idx}/{total_variants} skipped",
                {"variant": variant_name, "reason": "unsupported_on_selected_device"},
            )
            continue
        use_half = name == "fp16"
        print(f"[quantization] variant {idx}/{total_variants} evaluating", {"variant": name})
        eval_val = _evaluate_classifier_latency(model, val_loader, device, use_half=use_half)
        eval_test = _evaluate_classifier_latency(model, eval_test_loader, device, use_half=use_half)
        model_path = out_dir / f"model_{name}.pt"
        torch.save(model, model_path)
        row = {
            "variant": name,
            "top1_acc": float(eval_val["val_acc"]),
            "top5_acc": None,
            "latency_ms": float(eval_val["mean_latency_ms"]),
            "model_size_mb": float(_model_size_mb(model)),
            "test_top1_acc": float(eval_test["val_acc"]),
            "test_latency_ms": float(eval_test["mean_latency_ms"]),
            "checkpoint": str(model_path.resolve()),
            "n_samples_val": int(eval_val["n_samples"]),
            "n_samples_test": int(eval_test["n_samples"]),
        }
        rows.append(row)
        print(
            f"[quantization] variant {idx}/{total_variants} metrics",
            {
                "variant": name,
                "val_top1": round(float(row["top1_acc"]), 4),
                "test_top1": round(float(row["test_top1_acc"]), 4),
                "latency_ms": round(float(row["latency_ms"]), 3),
                "model_size_mb": round(float(row["model_size_mb"]), 3),
            },
        )

    csv_path = out_dir / "metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "variant",
                "top1_acc",
                "top5_acc",
                "latency_ms",
                "model_size_mb",
                "test_top1_acc",
                "test_latency_ms",
                "checkpoint",
                "skipped",
                "reason",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r.get("variant"),
                    r.get("top1_acc"),
                    r.get("top5_acc"),
                    r.get("latency_ms"),
                    r.get("model_size_mb"),
                    r.get("test_top1_acc"),
                    r.get("test_latency_ms"),
                    r.get("checkpoint"),
                    r.get("skipped"),
                    r.get("reason"),
                ]
            )

    summary = {
        "created_at_unix": time.time(),
        "settings": {
            "data_root": str(data_root.resolve()),
            "source_weights": str(source_path.resolve()),
            "run_name": str(args.run_name),
            "batch_size": int(args.batch_size),
            "variants": list(args.variants),
            "device": device.type,
            "test_fraction": float(args.test_fraction),
            "test_subset_seed": int(args.test_subset_seed),
            "test_images_used": int(n_test_used),
            "test_images_total": int(len(test_loader.dataset)),
            "top5_note": "top5_acc is None for binary (num_classes=2).",
        },
        "rows": rows,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[quantization] complete: wrote {out_dir}")


if __name__ == "__main__":
    main()

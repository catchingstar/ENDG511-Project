"""Validation metrics for baseline classifiers and early-exit part dicts."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from torch import nn


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader,
    device: torch.device,
    *,
    criterion: nn.Module | None = None,
) -> dict:
    """Returns val_loss, accuracy, confusion matrix [[tn, fp], [fn, tp]] for binary."""
    model.eval()
    criterion = criterion or nn.CrossEntropyLoss()
    total_loss = 0.0
    n = 0
    correct = 0
    total = 0
    tn = fp = fn = tp = 0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        logits = model(imgs)
        loss = criterion(logits, labels)
        total_loss += float(loss.item()) * imgs.size(0)
        n += imgs.size(0)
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
    return {
        "val_loss": total_loss / max(n, 1),
        "val_acc": correct / max(total, 1),
        "confusion": [[tn, fp], [fn, tp]],
        "n_samples": total,
    }


@torch.no_grad()
def evaluate_ee_parts_final_only(
    parts: dict,
    loader,
    device: torch.device,
) -> dict:
    """Accuracy / confusion using final-exit logits (always deep path, no early shortcut)."""
    for p in parts.values():
        if isinstance(p, nn.Module):
            p.eval()
    total_loss = 0.0
    n = 0
    correct = 0
    total = 0
    tn = fp = fn = tp = 0
    from models.ghostnet_ee import forward_train_both_exits

    criterion = nn.CrossEntropyLoss()
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        logits_ee, logits_final, _heatmap = forward_train_both_exits(parts, imgs)
        loss = criterion(logits_final, labels)
        total_loss += float(loss.item()) * imgs.size(0)
        n += imgs.size(0)
        pred = torch.argmax(logits_final, dim=1)
        correct += int((pred == labels).sum().item())
        total += imgs.size(0)
        for p_i, t in zip(pred.tolist(), labels.tolist()):
            if t == 0 and p_i == 0:
                tn += 1
            elif t == 0 and p_i == 1:
                fp += 1
            elif t == 1 and p_i == 0:
                fn += 1
            else:
                tp += 1
    return {
        "val_loss": total_loss / max(n, 1),
        "val_acc": correct / max(total, 1),
        "confusion": [[tn, fp], [fn, tp]],
        "n_samples": total,
    }


@torch.no_grad()
def evaluate_ee_threshold(
    parts: dict,
    loader,
    device: torch.device,
    ee_threshold: float,
) -> dict:
    """
    Simulate inference routing: early exit when neutral prob > threshold, else final logits.
    Reports accuracy and average early-exit rate (fraction of samples that took EE path).
    """
    for p in parts.values():
        if isinstance(p, nn.Module):
            p.eval()
    from models.ghostnet_ee import forward_inference

    correct = 0
    total = 0
    early_n = 0
    tn = fp = fn = tp = 0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        for i in range(imgs.size(0)):
            x = imgs[i : i + 1]
            logits, _bbox, mode = forward_inference(parts, x, ee_threshold=ee_threshold)
            pred = int(torch.argmax(logits, dim=1).item())
            t = int(labels[i].item())
            if pred == t:
                correct += 1
            total += 1
            if mode == "Early Exit":
                early_n += 1
            if t == 0 and pred == 0:
                tn += 1
            elif t == 0 and pred == 1:
                fp += 1
            elif t == 1 and pred == 0:
                fn += 1
            else:
                tp += 1
    return {
        "val_acc": correct / max(total, 1),
        "exit_rate": early_n / max(total, 1),
        "confusion": [[tn, fp], [fn, tp]],
        "n_samples": total,
        "threshold": ee_threshold,
    }


@torch.no_grad()
def evaluate_ee_threshold_with_latency(
    parts: dict,
    loader,
    device: torch.device,
    ee_threshold: float,
    *,
    warmup: int = 2,
) -> dict:
    """
    Like :func:`evaluate_ee_threshold` but reports mean per-image forward latency (ms).
    Uses CUDA synchronization when CUDA is available.
    """
    for p in parts.values():
        if isinstance(p, nn.Module):
            p.eval()
    from models.ghostnet_ee import forward_inference

    use_cuda = device.type == "cuda"
    latencies: list[float] = []

    def sync():
        if use_cuda:
            torch.cuda.synchronize(device)

    # Warmup (not counted in mean latency)
    for imgs, _labels in loader:
        imgs = imgs.to(device)
        for i in range(min(warmup, imgs.size(0))):
            x = imgs[i : i + 1]
            sync()
            _ = forward_inference(parts, x, ee_threshold=ee_threshold)
            sync()
        break

    correct = 0
    total = 0
    early_n = 0
    tn = fp = fn = tp = 0
    latencies.clear()

    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        for i in range(imgs.size(0)):
            x = imgs[i : i + 1]
            sync()
            t0 = time.perf_counter()
            logits, _bbox, mode = forward_inference(parts, x, ee_threshold=ee_threshold)
            sync()
            latencies.append((time.perf_counter() - t0) * 1000.0)
            pred = int(torch.argmax(logits, dim=1).item())
            t = int(labels[i].item())
            if pred == t:
                correct += 1
            total += 1
            if mode == "Early Exit":
                early_n += 1
            if t == 0 and pred == 0:
                tn += 1
            elif t == 0 and pred == 1:
                fp += 1
            elif t == 1 and pred == 0:
                fn += 1
            else:
                tp += 1

    mean_ms = sum(latencies) / max(len(latencies), 1)
    return {
        "val_acc": correct / max(total, 1),
        "exit_rate": early_n / max(total, 1),
        "mean_latency_ms": mean_ms,
        "confusion": [[tn, fp], [fn, tp]],
        "n_samples": total,
        "threshold": ee_threshold,
    }


def sweep_threshold_accuracy_latency(
    parts: dict,
    loader,
    device: torch.device,
    thresholds: list[float],
) -> list[dict]:
    """Run :func:`evaluate_ee_threshold_with_latency` for each threshold."""
    return [
        evaluate_ee_threshold_with_latency(parts, loader, device, t) for t in thresholds
    ]


@torch.no_grad()
def collect_stage1_neutral_confidence_stats(
    parts: dict,
    loader,
    device: torch.device,
    *,
    max_samples: int | None = None,
    n_bins: int = 40,
) -> dict:
    """
    Histogram of Stage-1 softmax probability for class 0 (neutral / clear).

    Use this to pick an exit threshold: if the 95th percentile is ~0.72, a default
    of 0.92 will yield ~0%% early exits.
    """
    for p in parts.values():
        if isinstance(p, nn.Module):
            p.eval()

    probs_clear: list[float] = []
    for imgs, _labels in loader:
        imgs = imgs.to(device)
        for i in range(imgs.size(0)):
            if max_samples is not None and len(probs_clear) >= max_samples:
                break
            x = imgs[i : i + 1]
            feat = parts["glance_backbone"](x)
            logits_ee = parts["exit1"](feat)
            p0 = float(torch.softmax(logits_ee, dim=1)[0, 0].item())
            probs_clear.append(p0)
        if max_samples is not None and len(probs_clear) >= max_samples:
            break

    if not probs_clear:
        return {"n": 0, "bins": [], "bin_edges": [], "percentiles": {}}

    import numpy as np

    arr = np.array(probs_clear, dtype=np.float64)
    hist, edges = np.histogram(arr, bins=n_bins, range=(0.0, 1.0))
    pct = {
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
    }
    return {
        "n": len(probs_clear),
        "bins": hist.astype(int).tolist(),
        "bin_edges": edges.astype(float).tolist(),
        "percentiles": pct,
    }


@torch.no_grad()
def collect_exit_by_fine_class_and_gflops(
    parts: dict,
    image_paths: list,
    transform,
    device: torch.device,
    ee_threshold: float,
    *,
    gflops_early: float,
    gflops_deep: float,
) -> tuple[dict[str, dict[str, int]], list[dict]]:
    """
    Per path: record fine class (Normal / Smoke / Fire) and exit stage (1 vs 2).

    Returns a histogram suitable for grouped bar charts and a per-sample list
    with approximate GFLOPs (from precomputed early vs deep estimates).
    """
    from PIL import Image

    from data.data_loader import fine_class_from_path
    from models.ghostnet_ee import forward_inference

    for p in parts.values():
        if isinstance(p, nn.Module):
            p.eval()

    names = {0: "Normal", 1: "Smoke", 2: "Fire"}
    hist = {names[i]: {"stage1": 0, "stage2": 0} for i in range(3)}
    per_sample: list[dict] = []

    for idx, path in enumerate(image_paths):
        p = Path(path)
        with Image.open(p) as img:
            x = transform(img.convert("RGB")).unsqueeze(0).to(device)
        _logits, _bbox, mode = forward_inference(parts, x, ee_threshold=ee_threshold)
        stage = 1 if mode == "Early Exit" else 2
        fc = fine_class_from_path(p)
        key = names[fc]
        hist[key][f"stage{stage}"] += 1
        g = gflops_early if stage == 1 else gflops_deep
        per_sample.append(
            {
                "idx": idx,
                "gflops": g,
                "stage": stage,
                "fine_class": key,
                "path": str(p),
            }
        )

    return hist, per_sample


def fire_pixel_fraction(heatmap: torch.Tensor, thresh: float = 0.5) -> float:
    """Scalar proxy for 'object size': fraction of heatmap above threshold."""
    hm = heatmap.detach().float().view(-1)
    return float((hm >= thresh).float().mean().item())


@torch.no_grad()
def evaluate_ee_parts_by_size_bin(
    parts: dict,
    loader,
    device: torch.device,
    *,
    mode: str = "focus",
) -> dict[str, dict]:
    """
    Per-bin accuracy for binary fire detection.

    ``mode``:
      - ``focus``: saliency crop + final (default EE training path)
      - ``standard``: resize full image to 224, only ``focus_backbone(glance(crop)))`` with
        crop = full image (approximates resize-to-224 deep path)
      - ``glance``: only early-exit logits (no deep path)

    Bins by saliency activation area on the full forward (``focus`` / ``standard`` use heatmap).
    """
    from models.ghostnet_ee import forward_train_both_exits, gap_flatten_features

    for p in parts.values():
        if isinstance(p, nn.Module):
            p.eval()

    fracs: list[float] = []
    correct_list: list[int] = []

    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        feat = parts["glance_backbone"](imgs)
        hm = torch.sigmoid(parts["saliency_head"](feat))
        if mode == "glance":
            logits = parts["exit1"](feat)
        elif mode == "standard":
            logits = parts["final_exit"](
                gap_flatten_features(parts["focus_backbone"](feat))
            )
        else:
            _logits_ee, logits_final, _heatmap = forward_train_both_exits(parts, imgs)
            logits = logits_final

        pred = torch.argmax(logits, dim=1)
        for i in range(imgs.size(0)):
            fr = 0.0 if mode == "glance" else fire_pixel_fraction(hm[i : i + 1])
            fracs.append(fr)
            correct_list.append(int(pred[i].item() == labels[i].item()))

    if not fracs:
        return {"small": {}, "medium": {}, "large": {}}

    xs = sorted(fracs)
    t1 = xs[len(xs) // 3]
    t2 = xs[(2 * len(xs)) // 3]

    bins = {"small": [], "medium": [], "large": []}
    for fr, ok in zip(fracs, correct_list):
        if fr <= t1:
            bins["small"].append(ok)
        elif fr <= t2:
            bins["medium"].append(ok)
        else:
            bins["large"].append(ok)

    out = {}
    for name, vals in bins.items():
        out[name] = {
            "acc": sum(vals) / max(len(vals), 1),
            "n": len(vals),
            "frac_thresholds": [t1, t2],
        }
    out["_meta"] = {"mode": mode, "note": "Bins are tertiles of saliency area proxy."}
    return out

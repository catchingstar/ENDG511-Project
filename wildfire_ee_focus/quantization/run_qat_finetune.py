"""QAT fine-tuning for deep-path EE classifier with safety-focused selection.

Outputs:
- artifacts/quantization/<run-name>/qat_best_fp32_state.pt
- artifacts/quantization/<run-name>/qat_model_int8_fx.pt
- artifacts/quantization/<run-name>/qat_summary.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from data.data_loader import default_dataset_root, make_loaders, make_subsampled_eval_loader
from models.ghostnet_ee import (
    build_active_ghost_net_parts,
    ee_parts_build_kwargs_from_config,
)


class EEDeepFullFrameWrapper(nn.Module):
    """Static deep-path graph used for QAT."""

    def __init__(self, parts: dict, *, input_size: int = 128):
        super().__init__()
        self.glance_backbone = parts["glance_backbone"]
        self.focus_backbone = parts["focus_backbone"]
        self.final_exit = parts["final_exit"]
        self.feature_adapter = self._build_feature_adapter(int(input_size))

    def _build_feature_adapter(self, input_size: int) -> nn.Module:
        # Decide adapter once (constant Python branch) so FX trace sees static graph.
        with torch.no_grad():
            dev = next(self.glance_backbone.parameters()).device
            x = torch.zeros(1, 3, int(input_size), int(input_size), device=dev)
            feat = self.glance_backbone(x)
            deep = self.focus_backbone(feat)
        if deep.ndim == 4:
            return nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(1))
        return nn.Flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.glance_backbone(x)
        deep = self.focus_backbone(feat)
        deep = self.feature_adapter(deep)
        return self.final_exit(deep)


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
    if isinstance(ckpt, dict):
        for k, m in parts.items():
            if isinstance(m, nn.Module) and k in ckpt:
                m.load_state_dict(ckpt[k], strict=True)
    for m in parts.values():
        if isinstance(m, nn.Module):
            m.to(device).eval()
    return parts, cfg


@torch.no_grad()
def _evaluate(model: nn.Module, loader, device: torch.device) -> dict:
    model.eval()
    total = 0
    correct = 0
    tn = fp = fn = tp = 0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        logits = model(imgs)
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
    fire_recall = float(tp) / float(max(tp + fn, 1))
    return {
        "top1_acc": float(correct) / float(max(total, 1)),
        "fire_recall": fire_recall,
        "fn": int(fn),
        "confusion": [[tn, fp], [fn, tp]],
        "n_samples": int(total),
    }


def _class_weights_from_loader(train_loader, device: torch.device) -> torch.Tensor | None:
    labels = getattr(train_loader.dataset, "labels", None)
    if labels is None:
        return None
    n0 = sum(1 for y in labels if int(y) == 0)
    n1 = sum(1 for y in labels if int(y) == 1)
    if n0 == 0 or n1 == 0:
        return None
    # weight minority class higher
    w0 = 0.5 / float(n0)
    w1 = 0.5 / float(n1)
    return torch.tensor([w0, w1], dtype=torch.float32, device=device)


def _set_requires_grad(module: nn.Module, enabled: bool) -> None:
    for p in module.parameters():
        p.requires_grad = bool(enabled)


def _prepare_qat_model(base_fp32: nn.Module, input_size: int) -> nn.Module:
    from torch.ao.quantization import get_default_qat_qconfig_mapping
    from torch.ao.quantization.quantize_fx import prepare_qat_fx

    model = copy.deepcopy(base_fp32).train()
    backend = "fbgemm"
    torch.backends.quantized.engine = backend
    qconfig_mapping = get_default_qat_qconfig_mapping(backend)
    ex = (torch.randn(1, 3, int(input_size), int(input_size)),)
    return prepare_qat_fx(model, qconfig_mapping, ex)


def _convert_qat_model(prepared_qat_model: nn.Module) -> nn.Module:
    from torch.ao.quantization.quantize_fx import convert_fx

    model_cpu = copy.deepcopy(prepared_qat_model).cpu().eval()
    return convert_fx(model_cpu)


def main() -> None:
    ap = argparse.ArgumentParser(description="QAT fine-tune deep path and export INT8 FX model.")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--weights-dir", type=Path, default=None)
    ap.add_argument("--source-weights", type=str, default="final_ee_model_pruned.pt")
    ap.add_argument("--run-name", type=str, default="qat_deep")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--test-fraction", type=float, default=1.0)
    ap.add_argument("--test-subset-seed", type=int, default=42)
    ap.add_argument("--fire-class-weight-mult", type=float, default=3.0)
    ap.add_argument("--freeze-backbone", action="store_true", help="Train only final_exit during QAT.")
    ap.add_argument("--early-stop-patience", type=int, default=3)
    ap.add_argument(
        "--fake-quant-start-epoch",
        type=int,
        default=2,
        help="Keep fake-quant disabled before this epoch (observers still enabled).",
    )
    ap.add_argument("--freeze-observers-epoch", type=int, default=3)
    ap.add_argument("--freeze-bn-epoch", type=int, default=3)
    ap.add_argument("--device", type=str, choices=["cpu", "cuda"], default="cuda")
    args = ap.parse_args()

    requested_device = torch.device(args.device)
    if requested_device.type == "cuda" and not torch.cuda.is_available():
        print("[qat] cuda not available; falling back to cpu")
        requested_device = torch.device("cpu")
    device = requested_device

    wdir = Path(args.weights_dir) if args.weights_dir else (_PKG / "weights")
    source_path = _resolve_checkpoint(args.source_weights, wdir)
    if not source_path.is_file():
        raise FileNotFoundError(f"Missing source checkpoint: {source_path}")

    parts, cfg = _load_parts(source_path, device=torch.device("cpu"))
    input_size = int(cfg.get("input_size", 128))
    base_model = EEDeepFullFrameWrapper(parts, input_size=input_size).eval()
    data_root = Path(args.data_root) if args.data_root else default_dataset_root()
    train_loader, val_loader, test_loader = make_loaders(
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

    out_dir = _PKG / "artifacts" / "quantization" / str(args.run_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    qat_model = _prepare_qat_model(base_model, input_size=input_size).to(device)
    if args.freeze_backbone:
        _set_requires_grad(qat_model.glance_backbone, False)
        _set_requires_grad(qat_model.focus_backbone, False)
        _set_requires_grad(qat_model.feature_adapter, False)
        _set_requires_grad(qat_model.final_exit, True)
    class_weights = _class_weights_from_loader(train_loader, device)
    if class_weights is None:
        class_weights = torch.tensor([1.0, 1.0], dtype=torch.float32, device=device)
    class_weights = class_weights.clone()
    class_weights[1] = class_weights[1] * float(args.fire_class_weight_mult)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam((p for p in qat_model.parameters() if p.requires_grad), lr=float(args.lr))

    best = {
        "epoch": 0,
        "val_fire_recall": -1.0,
        "val_fn": 10**9,
        "val_acc": 0.0,
        "state_dict": copy.deepcopy(qat_model.state_dict()),
    }
    history: list[dict] = []
    bad_epochs = 0

    print(
        "[qat] start",
        {
            "source": str(source_path.resolve()),
            "device": device.type,
            "epochs": int(args.epochs),
            "lr": float(args.lr),
            "batch_size": int(args.batch_size),
            "fire_class_weight_mult": float(args.fire_class_weight_mult),
            "freeze_backbone": bool(args.freeze_backbone),
            "early_stop_patience": int(args.early_stop_patience),
            "fake_quant_start_epoch": int(args.fake_quant_start_epoch),
        },
    )

    t0 = time.time()
    for epoch in range(1, int(args.epochs) + 1):
        qat_model.train()
        if int(args.fake_quant_start_epoch) > 1 and epoch < int(args.fake_quant_start_epoch):
            qat_model.apply(torch.ao.quantization.disable_fake_quant)
        else:
            qat_model.apply(torch.ao.quantization.enable_fake_quant)
        if int(args.freeze_observers_epoch) > 0 and epoch >= int(args.freeze_observers_epoch):
            qat_model.apply(torch.ao.quantization.disable_observer)
        if int(args.freeze_bn_epoch) > 0 and epoch >= int(args.freeze_bn_epoch):
            qat_model.apply(torch.nn.intrinsic.qat.freeze_bn_stats)
        train_loss = 0.0
        n_batches = 0
        for imgs, labels in train_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = qat_model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item())
            n_batches += 1

        val_m = _evaluate(qat_model, val_loader, device)
        test_m = _evaluate(qat_model, eval_test_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": float(train_loss / max(n_batches, 1)),
            "val_acc": float(val_m["top1_acc"]),
            "val_fire_recall": float(val_m["fire_recall"]),
            "val_fn": int(val_m["fn"]),
            "test_acc": float(test_m["top1_acc"]),
            "test_fire_recall": float(test_m["fire_recall"]),
            "test_fn": int(test_m["fn"]),
        }
        history.append(row)
        print("[qat] epoch", row)

        is_better = (
            (row["val_fire_recall"] > best["val_fire_recall"])
            or (
                row["val_fire_recall"] == best["val_fire_recall"]
                and row["val_fn"] < best["val_fn"]
            )
            or (
                row["val_fire_recall"] == best["val_fire_recall"]
                and row["val_fn"] == best["val_fn"]
                and row["val_acc"] > best["val_acc"]
            )
        )
        if is_better:
            best["epoch"] = int(epoch)
            best["val_fire_recall"] = float(row["val_fire_recall"])
            best["val_fn"] = int(row["val_fn"])
            best["val_acc"] = float(row["val_acc"])
            best["state_dict"] = copy.deepcopy(qat_model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if int(args.early_stop_patience) > 0 and bad_epochs >= int(args.early_stop_patience):
                print(
                    "[qat] early stop",
                    {"epoch": epoch, "bad_epochs": bad_epochs, "best_epoch": int(best["epoch"])},
                )
                break

    qat_model.load_state_dict(best["state_dict"], strict=True)
    best_fp32_path = out_dir / "qat_best_fp32_state.pt"
    torch.save(
        {
            "state_dict": qat_model.state_dict(),
            "source_weights": str(source_path.resolve()),
            "config": cfg,
            "best_epoch": int(best["epoch"]),
        },
        best_fp32_path,
    )

    qat_int8 = _convert_qat_model(qat_model)
    int8_path = out_dir / "qat_model_int8_fx.pt"
    torch.save(qat_int8, int8_path)

    val_int8 = _evaluate(qat_int8, val_loader, torch.device("cpu"))
    test_int8 = _evaluate(qat_int8, eval_test_loader, torch.device("cpu"))

    summary = {
        "settings": {
            "data_root": str(data_root.resolve()),
            "source_weights": str(source_path.resolve()),
            "run_name": str(args.run_name),
            "epochs": int(args.epochs),
            "lr": float(args.lr),
            "batch_size": int(args.batch_size),
            "device": device.type,
            "test_fraction": float(args.test_fraction),
            "test_subset_seed": int(args.test_subset_seed),
            "test_images_used": int(n_test_used),
            "test_images_total": int(len(test_loader.dataset)),
            "selection_rule": ["max val_fire_recall", "min val_fn", "max val_acc"],
            "elapsed_s": float(time.time() - t0),
        },
        "history": history,
        "best_fp32_qat": {
            "epoch": int(best["epoch"]),
            "val_fire_recall": float(best["val_fire_recall"]),
            "val_fn": int(best["val_fn"]),
            "val_acc": float(best["val_acc"]),
            "checkpoint": str(best_fp32_path.resolve()),
        },
        "int8_fx_eval": {
            "checkpoint": str(int8_path.resolve()),
            "val_acc": float(val_int8["top1_acc"]),
            "val_fire_recall": float(val_int8["fire_recall"]),
            "val_fn": int(val_int8["fn"]),
            "val_confusion": val_int8["confusion"],
            "test_acc": float(test_int8["top1_acc"]),
            "test_fire_recall": float(test_int8["fire_recall"]),
            "test_fn": int(test_int8["fn"]),
            "test_confusion": test_int8["confusion"],
        },
    }
    summary_path = out_dir / "qat_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[qat] complete: wrote {summary_path}")


if __name__ == "__main__":
    main()


"""Plot confusion matrices for quantization sweep model variants."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import onnxruntime as ort
import torch
import torch.nn as nn

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from data.data_loader import make_loaders, make_subsampled_eval_loader
from models.ghostnet_ee import (
    build_active_ghost_net_parts,
    ee_parts_build_kwargs_from_config,
    gap_flatten_features,
)


class EEDeepFullFrameWrapper(nn.Module):
    def __init__(self, parts: dict):
        super().__init__()
        self.glance_backbone = parts["glance_backbone"]
        self.focus_backbone = parts["focus_backbone"]
        self.final_exit = parts["final_exit"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.glance_backbone(x)
        deep = self.focus_backbone(feat)
        return self.final_exit(gap_flatten_features(deep))


def _load_summary(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_pt_model(model_path: Path, device: torch.device) -> tuple[nn.Module, bool]:
    try:
        obj = torch.load(model_path, map_location=device, weights_only=False)
    except AttributeError as exc:
        # Some checkpoints were pickled from another script's __main__ module.
        # Fall back to tensor-only loading to avoid class resolution issues.
        if "Can't get attribute" not in str(exc):
            raise
        obj = torch.load(model_path, map_location=device, weights_only=True)
    if isinstance(obj, nn.Module):
        model = obj.to(device).eval()
        use_half = "fp16" in model_path.name.lower()
        return model, use_half
    if isinstance(obj, dict):
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            obj = obj["state_dict"]
        cfg = obj.get("config") or {}
        parts = build_active_ghost_net_parts(
            num_classes=2,
            pretrained=True,
            **ee_parts_build_kwargs_from_config(cfg),
        )
        for name, module in parts.items():
            if isinstance(module, nn.Module) and name in obj:
                module.load_state_dict(obj[name], strict=True)
        model = EEDeepFullFrameWrapper(parts).to(device).eval()
        return model, False
    raise TypeError(f"Unsupported .pt object type: {type(obj)}")


@torch.no_grad()
def _evaluate_confusion(model: nn.Module, loader, device: torch.device, *, use_half: bool) -> dict:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    tn = fp = fn = tp = 0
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
    return {
        "val_loss": total_loss / max(total, 1),
        "val_acc": correct / max(total, 1),
        "confusion": [[tn, fp], [fn, tp]],
        "n_samples": total,
    }


def _plot_confusion(cm: list[list[int]], title: str, out_path: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    mat = np.array(cm, dtype=float)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(mat, interpolation="nearest", cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred clear", "Pred fire"])
    ax.set_yticklabels(["True clear", "True fire"])
    ax.set_title(title)
    for (i, j), v in np.ndenumerate(mat):
        ax.text(j, i, f"{int(v)}", ha="center", va="center")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_confusion_subplot(entries: list[dict], out_path: Path, *, split: str) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    if not entries:
        return
    n = len(entries)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.8))
    if n == 1:
        axes = [axes]
    for ax, row in zip(axes, entries):
        cm = row.get(f"{split}_confusion")
        mat = np.array(cm, dtype=float)
        im = ax.imshow(mat, interpolation="nearest", cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred clear", "Pred fire"])
        ax.set_yticklabels(["True clear", "True fire"])
        ax.set_title(str(row.get("variant", "?")))
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, f"{int(v)}", ha="center", va="center")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"Quantized model confusion ({split})")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def _evaluate_onnx_confusion(onnx_path: Path, loader) -> dict:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_input = sess.get_inputs()[0]
    input_name = onnx_input.name
    input_shape = onnx_input.shape
    static_batch_1 = bool(
        isinstance(input_shape, list)
        and len(input_shape) > 0
        and isinstance(input_shape[0], int)
        and input_shape[0] == 1
    )
    output_names = [o.name for o in sess.get_outputs()]
    total = 0
    correct = 0
    tn = fp = fn = tp = 0
    for imgs, labels in loader:
        y = labels.numpy()
        if static_batch_1 and imgs.shape[0] != 1:
            preds = []
            for k in range(imgs.shape[0]):
                inp1 = imgs[k : k + 1].numpy().astype("float32", copy=False)
                outputs = sess.run(output_names, {input_name: inp1})
                logits = outputs[-1]  # for "both" models, use deep logits as final output
                preds.append(int(logits.argmax(axis=1)[0]))
            pred = torch.tensor(preds).numpy()
        else:
            inp = imgs.numpy().astype("float32", copy=False)
            outputs = sess.run(output_names, {input_name: inp})
            logits = outputs[-1]  # for "both" models, use deep logits as final output
            pred = logits.argmax(axis=1)
        correct += int((pred == y).sum())
        total += int(y.shape[0])
        for p, t in zip(pred.tolist(), y.tolist()):
            if t == 0 and p == 0:
                tn += 1
            elif t == 0 and p == 1:
                fp += 1
            elif t == 1 and p == 0:
                fn += 1
            else:
                tp += 1
    return {
        "val_loss": None,
        "val_acc": correct / max(total, 1),
        "confusion": [[tn, fp], [fn, tp]],
        "n_samples": total,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate confusion plots for quantized variants.")
    ap.add_argument("--summary", type=Path, required=False, default=None, help="Path to quantization summary.json")
    ap.add_argument("--device", type=str, choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--out", type=Path, default=None, help="Output dir (default summary/_figures)")
    ap.add_argument(
        "--model-paths",
        type=Path,
        nargs="+",
        default=[
            # _PKG / "weights" / "final_ee_model_quantized.pt",
            _PKG / "weights" / "final_ee_model_pruned_deep_int8.onnx",
            # _PKG / "weights" / "final_ee_model_pruned.pt",
        ],
        help="Explicit model paths for subplot comparison.",
    )
    args = ap.parse_args()

    if args.summary is not None:
        summary = _load_summary(args.summary)
        settings = summary.get("settings") or {}
        rows = [r for r in (summary.get("rows") or []) if not r.get("skipped")]
        if not rows:
            raise ValueError("No non-skipped quantization rows in summary.")
        data_root = Path(settings.get("data_root"))
        batch_size = int(settings.get("batch_size", 8))
        test_fraction = float(settings.get("test_fraction", 1.0))
        test_subset_seed = int(settings.get("test_subset_seed", 42))
        out_dir = args.out if args.out is not None else args.summary.parent / "_figures"
    else:
        rows = [{"variant": p.stem, "checkpoint": str(p)} for p in args.model_paths]
        data_root = _PKG / "data" / "the_wildfire_dataset_2n_version_244"
        batch_size = 8
        test_fraction = 1.0
        test_subset_seed = 42
        out_dir = args.out if args.out is not None else _PKG / "artifacts" / "quantization" / "_figures"

    input_size = 128

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda but CUDA is not available.")

    _train_loader, val_loader, test_loader = make_loaders(
        path=data_root,
        batch_size=batch_size,
        num_workers=0,
        input_size=input_size,
    )
    eval_test_loader, _n_test_used = make_subsampled_eval_loader(
        test_loader, fraction=test_fraction, seed=test_subset_seed
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    report_rows: list[dict] = []
    total = len(rows)
    for i, row in enumerate(rows, start=1):
        variant = str(row.get("variant"))
        ckpt = Path(row.get("checkpoint", ""))
        print(f"[quantization-conf] {i}/{total} evaluating", {"variant": variant, "checkpoint": str(ckpt)})
        if not ckpt.is_file():
            report_rows.append({"variant": variant, "skipped": True, "reason": f"missing checkpoint {ckpt}"})
            continue
        suffix = ckpt.suffix.lower()

        try:
            if suffix == ".onnx":
                val_m = _evaluate_onnx_confusion(ckpt, val_loader)
                test_m = _evaluate_onnx_confusion(ckpt, eval_test_loader)
            else:
                model, use_half = _load_pt_model(ckpt, device)
                val_m = _evaluate_confusion(model, val_loader, device, use_half=use_half)
                test_m = _evaluate_confusion(model, eval_test_loader, device, use_half=use_half)
        except Exception as exc:
            report_rows.append({"variant": variant, "skipped": True, "reason": f"eval error: {exc}"})
            print(f"[quantization-conf] {i}/{total} skipped", {"variant": variant, "error": str(exc)})
            continue

        _plot_confusion(
            val_m["confusion"],
            f"{variant} - val confusion",
            out_dir / f"fig_quant_confusion_val_{variant}.png",
        )
        _plot_confusion(
            test_m["confusion"],
            f"{variant} - test confusion",
            out_dir / f"fig_quant_confusion_test_{variant}.png",
        )
        report_rows.append(
            {
                "variant": variant,
                "val_acc": float(val_m["val_acc"]),
                "test_acc": float(test_m["val_acc"]),
                "val_confusion": val_m["confusion"],
                "test_confusion": test_m["confusion"],
            }
        )
        print(
            f"[quantization-conf] {i}/{total} done",
            {
                "variant": variant,
                "val_acc": round(float(val_m["val_acc"]), 4),
                "test_acc": round(float(test_m["val_acc"]), 4),
            },
        )

    compare_rows = [r for r in report_rows if not r.get("skipped")]
    _plot_confusion_subplot(compare_rows, out_dir / "fig_quant_confusion_subplot_val.png", split="val")
    _plot_confusion_subplot(compare_rows, out_dir / "fig_quant_confusion_subplot_test.png", split="test")

    report_path = out_dir / "quantization_confusion_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"rows": report_rows}, f, indent=2)
    print(f"[quantization-conf] wrote report {report_path}")


if __name__ == "__main__":
    main()

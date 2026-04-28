"""Sweep ONNX INT8 PTQ settings and rank by fire recall/FN.

Workflow:
1) Build representative calibration samples with eval preprocessing parity.
2) Quantize a deep ONNX model with per-channel toggle sweep.
3) Evaluate confusion on val/test and rank variants by safety metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from data.data_loader import default_dataset_root, make_loaders


def _resolve_checkpoint(path_like: str | Path, weights_dir: Path) -> Path:
    p = Path(path_like)
    if p.is_absolute() and p.is_file():
        return p
    candidates = (weights_dir / p, _PKG / p, p)
    for c in candidates:
        if c.is_file():
            return c
    return weights_dir / p


def _collect_arrays(loader, max_per_class: int | None) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    class_counts = {0: 0, 1: 0}
    cap = int(max_per_class) if max_per_class is not None else None
    for imgs, labels in loader:
        if cap is None:
            xs.append(imgs.numpy().astype(np.float32, copy=False))
            ys.append(labels.numpy().astype(np.int64, copy=False))
            continue
        keep_indices: list[int] = []
        for i, y in enumerate(labels.tolist()):
            yi = int(y)
            if yi in class_counts and class_counts[yi] < cap:
                keep_indices.append(i)
                class_counts[yi] += 1
        if keep_indices:
            idx = np.array(keep_indices, dtype=np.int64)
            xs.append(imgs.numpy()[idx].astype(np.float32, copy=False))
            ys.append(labels.numpy()[idx].astype(np.int64, copy=False))
        if class_counts[0] >= cap and class_counts[1] >= cap:
            break
    if not xs:
        return np.empty((0, 3, 128, 128), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


class NpzCalibrationReader(CalibrationDataReader):
    def __init__(self, x_data: np.ndarray, input_name: str, num_steps: int):
        steps = min(int(num_steps), int(x_data.shape[0]))
        self._samples = x_data[:steps]
        self._input_name = input_name
        self._idx = 0

    def get_next(self):
        if self._idx >= self._samples.shape[0]:
            return None
        sample = self._samples[self._idx : self._idx + 1]
        self._idx += 1
        return {self._input_name: sample}


def _evaluate_onnx_confusion(
    model_path: Path, x_eval: np.ndarray, y_eval: np.ndarray
) -> tuple[list[list[int]], float, float]:
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_info = sess.get_inputs()[0]
    input_name = input_info.name
    output_names = [o.name for o in sess.get_outputs()]
    shape0 = input_info.shape[0] if isinstance(input_info.shape, list) and input_info.shape else None
    static_batch_1 = isinstance(shape0, int) and shape0 == 1

    tn = fp = fn = tp = 0
    n = int(y_eval.shape[0])
    n_correct = 0
    for i in range(n):
        x = x_eval[i : i + 1].astype(np.float32, copy=False)
        if static_batch_1:
            outputs = sess.run(output_names, {input_name: x})
            logits = outputs[-1]
        else:
            outputs = sess.run(output_names, {input_name: x})
            logits = outputs[-1]
        pred = int(np.argmax(logits, axis=1)[0])
        true = int(y_eval[i])
        n_correct += int(pred == true)
        if true == 0 and pred == 0:
            tn += 1
        elif true == 0 and pred == 1:
            fp += 1
        elif true == 1 and pred == 0:
            fn += 1
        else:
            tp += 1
    fire_recall = float(tp) / float(max(tp + fn, 1))
    acc = float(n_correct) / float(max(n, 1))
    return [[tn, fp], [fn, tp]], fire_recall, acc


def _write_ranked_table(rows: list[dict], out_csv: Path) -> None:
    ranked = sorted(
        rows,
        key=lambda r: (
            -float(r.get("test_fire_recall", 0.0)),
            int(r.get("test_fn", 10**9)),
            -float(r.get("test_acc", 0.0)),
        ),
    )
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "variant",
                "per_channel",
                "calibration_steps",
                "test_fire_recall",
                "test_fn",
                "test_acc",
                "val_fire_recall",
                "val_fn",
                "val_acc",
                "checkpoint",
            ]
        )
        for r in ranked:
            w.writerow(
                [
                    r.get("variant"),
                    r.get("per_channel"),
                    r.get("calibration_steps"),
                    r.get("test_fire_recall"),
                    r.get("test_fn"),
                    r.get("test_acc"),
                    r.get("val_fire_recall"),
                    r.get("val_fn"),
                    r.get("val_acc"),
                    r.get("checkpoint"),
                ]
            )


def _iter_per_channel(values: Iterable[str]) -> list[bool]:
    out: list[bool] = []
    for v in values:
        s = str(v).strip().lower()
        if s in {"1", "true", "t", "yes", "y", "on"}:
            out.append(True)
        elif s in {"0", "false", "f", "no", "n", "off"}:
            out.append(False)
        else:
            raise ValueError(f"Invalid per-channel value: {v}")
    # stable unique
    return list(dict.fromkeys(out))


def main() -> None:
    ap = argparse.ArgumentParser(description="Sweep ONNX PTQ configs and rank by fire recall + FN.")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--weights-dir", type=Path, default=None)
    ap.add_argument("--onnx-model", type=str, default="final_ee_model_pruned_deep.onnx")
    ap.add_argument("--run-name", type=str, default="int8_safety_sweep")
    ap.add_argument("--input-size", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-per-class-calib", type=int, default=500)
    ap.add_argument("--calibration-steps", type=int, default=500)
    ap.add_argument(
        "--per-channel",
        nargs="+",
        default=["true", "false"],
        help="Sweep values, e.g. --per-channel true false",
    )
    args = ap.parse_args()

    data_root = Path(args.data_root) if args.data_root else default_dataset_root()
    wdir = Path(args.weights_dir) if args.weights_dir else (_PKG / "weights")
    onnx_model = _resolve_checkpoint(args.onnx_model, wdir)
    if not onnx_model.is_file():
        raise FileNotFoundError(f"Missing ONNX model: {onnx_model}")

    out_dir = _PKG / "artifacts" / "quantization" / str(args.run_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, val_loader, test_loader = make_loaders(
        path=data_root,
        batch_size=int(args.batch_size),
        num_workers=0,
        input_size=int(args.input_size),
    )
    x_calib, y_calib = _collect_arrays(val_loader, max_per_class=int(args.max_per_class_calib))
    x_val, y_val = _collect_arrays(val_loader, max_per_class=None)
    x_test, y_test = _collect_arrays(test_loader, max_per_class=None)
    if x_calib.shape[0] == 0:
        raise RuntimeError("Calibration set is empty.")

    npz_path = out_dir / "calibration_eval_data.npz"
    np.savez(
        npz_path,
        x_calib=x_calib,
        y_calib=y_calib,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
        class_names=np.array(["nofire", "fire"]),
    )
    print(
        "[int8-sweep] built calibration/eval npz",
        {
            "path": str(npz_path.resolve()),
            "x_calib": tuple(x_calib.shape),
            "x_val": tuple(x_val.shape),
            "x_test": tuple(x_test.shape),
        },
    )

    per_channel_values = _iter_per_channel(args.per_channel)
    rows: list[dict] = []
    for i, per_channel in enumerate(per_channel_values, start=1):
        variant = f"onnx_int8_per_channel_{str(per_channel).lower()}"
        out_model = out_dir / f"{onnx_model.stem}_{variant}.onnx"
        print(
            f"[int8-sweep] {i}/{len(per_channel_values)} quantizing",
            {"variant": variant, "per_channel": per_channel},
        )

        sess = ort.InferenceSession(str(onnx_model), providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        reader = NpzCalibrationReader(
            x_data=x_calib,
            input_name=input_name,
            num_steps=int(args.calibration_steps),
        )
        quantize_static(
            model_input=str(onnx_model),
            model_output=str(out_model),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            per_channel=bool(per_channel),
        )

        val_cm, val_fire_recall, val_acc = _evaluate_onnx_confusion(out_model, x_val, y_val)
        test_cm, test_fire_recall, test_acc = _evaluate_onnx_confusion(out_model, x_test, y_test)
        row = {
            "variant": variant,
            "per_channel": bool(per_channel),
            "calibration_steps": int(min(int(args.calibration_steps), x_calib.shape[0])),
            "checkpoint": str(out_model.resolve()),
            "val_acc": float(val_acc),
            "test_acc": float(test_acc),
            "val_fire_recall": float(val_fire_recall),
            "test_fire_recall": float(test_fire_recall),
            "val_fn": int(val_cm[1][0]),
            "test_fn": int(test_cm[1][0]),
            "val_confusion": val_cm,
            "test_confusion": test_cm,
        }
        rows.append(row)
        print(
            f"[int8-sweep] {i}/{len(per_channel_values)} done",
            {
                "variant": variant,
                "test_fire_recall": round(float(test_fire_recall), 4),
                "test_fn": int(test_cm[1][0]),
                "test_acc": round(float(test_acc), 4),
            },
        )

    ranked = sorted(
        rows,
        key=lambda r: (-float(r["test_fire_recall"]), int(r["test_fn"]), -float(r["test_acc"])),
    )
    summary = {
        "settings": {
            "data_root": str(data_root.resolve()),
            "onnx_model": str(onnx_model.resolve()),
            "run_name": str(args.run_name),
            "input_size": int(args.input_size),
            "batch_size": int(args.batch_size),
            "max_per_class_calib": int(args.max_per_class_calib),
            "calibration_steps": int(args.calibration_steps),
            "per_channel_sweep": per_channel_values,
            "ranking_key": ["-test_fire_recall", "test_fn", "-test_acc"],
        },
        "rows": rows,
        "ranked": ranked,
        "best": ranked[0] if ranked else None,
    }
    summary_path = out_dir / "int8_fire_recall_sweep_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    _write_ranked_table(rows, out_dir / "int8_fire_recall_ranking.csv")
    print(f"[int8-sweep] wrote summary {summary_path}")
    if ranked:
        print(
            "[int8-sweep] best",
            {
                "variant": ranked[0]["variant"],
                "test_fire_recall": ranked[0]["test_fire_recall"],
                "test_fn": ranked[0]["test_fn"],
                "checkpoint": ranked[0]["checkpoint"],
            },
        )


if __name__ == "__main__":
    main()


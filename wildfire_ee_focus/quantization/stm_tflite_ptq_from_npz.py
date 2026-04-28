"""ONNX Runtime static INT8 PTQ helper using NPZ calibration data.

Intended use:
- Paste/adapt this script for STM quantization workflows.
- Uses x_test from an NPZ built from your wildfire dataset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

ROOT = Path(__file__).resolve().parents[1]  # wildfire_ee_focus
WEIGHTS_DIR = ROOT / "weights"
DATA_DIR = ROOT / "data"

# --- User-editable paths ---
ONNX_MODEL_PATH = WEIGHTS_DIR / "final_ee_model_pruned_deep.onnx"
NPZ_PATH = DATA_DIR / "quantization_test_data.npz"
OUT_ONNX_PATH = WEIGHTS_DIR / "final_ee_model_pruned_deep_int8.onnx"

# --- Quantization controls ---
NUM_CALIBRATION_STEPS = 500  # Set <= number of NPZ samples
PER_CHANNEL = True
ACTIVATION_QTYPE = QuantType.QInt8
WEIGHT_QTYPE = QuantType.QInt8


def _load_calibration_data(npz_path: Path) -> np.ndarray:
    data = np.load(npz_path)
    if "x_test" not in data:
        raise KeyError(f"Missing key 'x_test' in NPZ: {npz_path}")
    x = data["x_test"]
    if x.dtype != np.float32:
        x = x.astype(np.float32)
    if x.ndim != 4:
        raise ValueError(f"Expected x_test rank-4, got shape {x.shape}")
    return x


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


def convert_full_int8() -> None:
    x_data = _load_calibration_data(NPZ_PATH)
    if not ONNX_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Missing ONNX model: {ONNX_MODEL_PATH}")

    sess = ort.InferenceSession(str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    reader = NpzCalibrationReader(
        x_data=x_data,
        input_name=input_name,
        num_steps=NUM_CALIBRATION_STEPS,
    )
    OUT_ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    quantize_static(
        model_input=str(ONNX_MODEL_PATH),
        model_output=str(OUT_ONNX_PATH),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=ACTIVATION_QTYPE,
        weight_type=WEIGHT_QTYPE,
        per_channel=bool(PER_CHANNEL),
    )

    print(
        "[onnx-ptq] wrote",
        {
            "in_model": str(ONNX_MODEL_PATH.resolve()),
            "out_model": str(OUT_ONNX_PATH.resolve()),
            "calibration_samples_used": min(NUM_CALIBRATION_STEPS, x_data.shape[0]),
            "per_channel": bool(PER_CHANNEL),
            "activation_qtype": str(ACTIVATION_QTYPE),
            "weight_qtype": str(WEIGHT_QTYPE),
        },
    )


if __name__ == "__main__":
    convert_full_int8()

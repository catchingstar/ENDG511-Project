"""Select and export final quantized model from quantization sweep outputs."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def _pick_best_row(rows: list[dict], max_acc_drop: float) -> dict:
    valid = [r for r in rows if not r.get("skipped")]
    if not valid:
        raise ValueError("No valid quantization variants found.")
    baseline = next((r for r in valid if r.get("variant") == "fp32"), valid[0])
    base_acc = float(baseline.get("top1_acc", 0.0) or 0.0)
    eligible = []
    for r in valid:
        acc = float(r.get("top1_acc", 0.0) or 0.0)
        if (base_acc - acc) <= float(max_acc_drop):
            eligible.append(r)
    candidates = eligible if eligible else valid
    return min(candidates, key=lambda r: float(r.get("latency_ms", 1e9) or 1e9))


def main() -> None:
    ap = argparse.ArgumentParser(description="Select and export final quantized model.")
    ap.add_argument("--summary", type=Path, required=True, help="Path to quantization summary.json")
    ap.add_argument("--weights-dir", type=Path, default=None)
    ap.add_argument("--output-name", type=str, default="final_ee_model_quantized.pt")
    ap.add_argument("--max-acc-drop", type=float, default=0.02)
    ap.add_argument("--variant", type=str, default=None, help="Optional explicit variant to export")
    args = ap.parse_args()

    with open(args.summary, encoding="utf-8") as f:
        summary = json.load(f)
    rows = summary.get("rows") or []

    if args.variant:
        chosen = next((r for r in rows if r.get("variant") == args.variant and not r.get("skipped")), None)
        if chosen is None:
            raise ValueError(f"Variant not found or skipped: {args.variant}")
    else:
        chosen = _pick_best_row(rows, max_acc_drop=float(args.max_acc_drop))

    src = Path(chosen["checkpoint"])
    if not src.is_file():
        raise FileNotFoundError(f"Missing quantized model file: {src}")

    pkg_root = Path(__file__).resolve().parents[1]
    out_dir = args.weights_dir if args.weights_dir is not None else (pkg_root / "weights")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.output_name
    shutil.copy2(src, out_path)

    report = {
        "source_summary": str(args.summary.resolve()),
        "selected_variant": chosen.get("variant"),
        "source_model": str(src.resolve()),
        "exported_model": str(out_path.resolve()),
        "selection_row": chosen,
    }
    report_path = args.summary.parent / "final_selection.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[quantization] exported {out_path}")
    print(f"[quantization] selection report {report_path}")


if __name__ == "__main__":
    main()

"""Export a final pruned checkpoint from a pruning sweep summary."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def _pick_best_row(rows: list[dict], max_acc_drop: float) -> dict:
    if not rows:
        raise ValueError("No rows found in summary.")
    baseline = rows[0]
    base_acc = float(baseline.get("top1_acc", 0.0) or 0.0)
    eligible: list[dict] = []
    for r in rows[1:]:
        acc = float(r.get("top1_acc", 0.0) or 0.0)
        if (base_acc - acc) <= float(max_acc_drop):
            eligible.append(r)
    candidates = eligible if eligible else rows[1:]
    if not candidates:
        raise ValueError("No pruning iterations available. Re-run sweep with prune amounts > 0.")
    return min(candidates, key=lambda r: float(r.get("latency_ms", 1e9) or 1e9))


def main() -> None:
    ap = argparse.ArgumentParser(description="Select and export final pruned model from sweep outputs.")
    ap.add_argument("--summary", type=Path, required=True, help="Path to pruning summary.json")
    ap.add_argument("--run-dir", type=Path, required=True, help="Run directory with iter_XX_model.pt files")
    ap.add_argument("--weights-dir", type=Path, default=None, help="Output weights folder")
    ap.add_argument("--output-name", type=str, default="final_ee_model_pruned.pt")
    ap.add_argument("--max-acc-drop", type=float, default=0.02, help="Allowed top1 drop vs baseline")
    ap.add_argument("--iteration", type=int, default=None, help="Optional explicit iteration to export")
    args = ap.parse_args()

    with open(args.summary, encoding="utf-8") as f:
        summary = json.load(f)
    rows = summary.get("rows") or []
    if args.iteration is not None:
        target = next((r for r in rows if int(r.get("iteration", -1)) == int(args.iteration)), None)
        if target is None:
            raise ValueError(f"Iteration {args.iteration} not present in summary.")
    else:
        target = _pick_best_row(rows, max_acc_drop=float(args.max_acc_drop))

    iteration = int(target["iteration"])
    model_path = args.run_dir / f"iter_{iteration:02d}_model.pt"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Missing checkpoint for iteration {iteration}: {model_path}. "
            "Run sweep with --save-iter-checkpoints."
        )

    pkg_root = Path(__file__).resolve().parents[1]
    out_dir = args.weights_dir if args.weights_dir is not None else (pkg_root / "weights")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.output_name
    shutil.copy2(model_path, out_path)

    report = {
        "selected_iteration": iteration,
        "source_checkpoint": str(model_path.resolve()),
        "exported_checkpoint": str(out_path.resolve()),
        "selection_row": target,
    }
    report_path = args.run_dir / "final_selection.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[pruning] exported {out_path}")
    print(f"[pruning] selection report {report_path}")


if __name__ == "__main__":
    main()

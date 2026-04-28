"""Run the full ablation pipeline (train/eval scripts) then optional plotting."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parents[1]


def _run(mod: str, extra: list[str] | None = None) -> int:
    cmd = [sys.executable, "-m", f"experiments.{mod}", *(extra or [])]
    print("+", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(_PKG))


def main():
    ap = argparse.ArgumentParser(description="Run ablation experiments sequentially.")
    ap.add_argument("--skip-train", action="store_true", help="Only plot from existing artifacts.")
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--epochs-exit", type=int, default=5)
    ap.add_argument("--epochs-tl", type=int, default=10)
    ap.add_argument("--epochs-joint", type=int, default=8)
    ap.add_argument(
        "--saliency-alpha-grid",
        action="store_true",
        help="Also run experiments.run_saliency_alpha_ablation (long: full α×β grid).",
    )
    ap.add_argument(
        "--saliency-alpha-epochs",
        type=int,
        default=4,
        help="Epochs per grid cell when --saliency-alpha-grid is set.",
    )
    args = ap.parse_args()

    common = []
    if args.data_root:
        print("Using data root:", args.data_root)
        common += ["--data-root", args.data_root]

    if not args.skip_train:
        steps = [
            ("run_exit_depth", ["--epochs", str(args.epochs_exit), *common]),
            ("run_transfer_learning", ["--epochs", str(args.epochs_tl), *common]),
            ("run_unfreeze_blocks_ablation", [*common]),
            ("run_ee_extra_block_ablation", [*common]),
            ("run_joint_vs_sequential", ["--epochs-joint", str(args.epochs_joint), *common]),
            ("run_stage1_separation_ablation", common),
            ("run_focus_ablation", common),
            ("run_threshold_sweep", common),
            ("run_memory_profile", []),
        ]
        if args.saliency_alpha_grid:
            steps.insert(
                -2,
                (
                    "run_saliency_alpha_ablation",
                    [
                        "--epochs",
                        str(args.saliency_alpha_epochs),
                        "--plot",
                        *common,
                    ],
                ),
            )
        total = len(steps)
        for i, (mod, xs) in enumerate(steps, start=1):
            print(f"\n[ablation_suite] ========== step {i}/{total}: {mod} ==========")
            code = _run(mod, xs)
            if code != 0:
                print(f"[ablation_suite] step {mod} failed with exit code {code}")
                sys.exit(code)
            print(f"[ablation_suite] step {i}/{total} ({mod}) finished OK")

    print("\n[ablation_suite] running plot_ablations …")
    code = _run("plot_ablations", [])
    if code == 0:
        print("[ablation_suite] all steps completed.")
    sys.exit(code)


if __name__ == "__main__":
    main()

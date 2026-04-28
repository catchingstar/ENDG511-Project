"""Quick sequential runner for baseline + EE training, pruning, and plotting.

Stages:
1) train_baseline.py
2) further_baseline_training.py
3) train_early_exit.py
4) further_ee_training.py
5) train_deep_path_after_ee.py (using the further EE checkpoint)
6) optional pruning workflow (sweep -> export -> prune plots)
7) plotting scripts for baseline + EE model
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _run_step(
    step_name: str,
    script_path: Path,
    extra_args: list[str] | None = None,
    *,
    auto_yes: bool = False,
) -> None:
    cmd = [sys.executable, str(script_path)]
    if extra_args:
        cmd.extend(extra_args)
    print(f"\n=== {step_name} ===")
    print(" ".join(cmd))
    input_text = "yes\n" if auto_yes else None
    subprocess.run(cmd, check=True, input=input_text, text=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run baseline/EE training pipeline, optional pruning, and plotting scripts."
    )
    ap.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Path to wildfire_ee_focus directory.",
    )
    ap.add_argument(
        "--weights-dir",
        type=Path,
        default=None,
        help="Optional explicit weights dir passed to scripts that support it.",
    )
    ap.add_argument(
        "--base-further-name",
        type=str,
        default="base_model_further.pth",
        help="Output filename for further baseline training.",
    )
    ap.add_argument(
        "--ee-further-name",
        type=str,
        default="final_ee_model_further.pt",
        help="Output filename for further EE training.",
    )
    ap.add_argument(
        "--deep-output-name",
        type=str,
        default="final_ee_model_deep_recovered_from_further.pt",
        help="Output filename for deep-path-after-EE stage.",
    )
    ap.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip plotting scripts.",
    )
    ap.add_argument(
        "--skip-pruning",
        action="store_true",
        help="Skip pruning sweep/export/plots (enabled by default).",
    )
    ap.add_argument(
        "--pruning-run-name",
        type=str,
        default="default",
        help="Run name under artifacts/pruning/<run-name>.",
    )
    ap.add_argument(
        "--pruning-source-weights",
        type=str,
        default=None,
        help="Checkpoint to prune; defaults to --deep-output-name.",
    )
    ap.add_argument(
        "--pruning-ee-threshold",
        type=float,
        default=0.5,
        help="EE routing threshold used while scoring pruning iterations.",
    )
    ap.add_argument(
        "--prune-amounts",
        type=float,
        nargs="+",
        default=[0.10, 0.10, 0.10, 0.10],
        help="Per-iteration structured pruning amounts.",
    )
    ap.add_argument(
        "--pruning-finetune-epochs",
        type=int,
        default=2,
        help="Fine-tune epochs per prune iteration.",
    )
    ap.add_argument(
        "--pruning-finetune-lr",
        type=float,
        default=1e-5,
        help="Fine-tuning LR for pruning iterations.",
    )
    ap.add_argument(
        "--pruning-max-acc-drop",
        type=float,
        default=0.02,
        help="Allowed Top-1 drop for final pruned model selection.",
    )
    ap.add_argument(
        "--skip-quantization",
        action="store_true",
        help="Skip quantization sweep/export/plots (enabled by default).",
    )
    ap.add_argument(
        "--quantization-run-name",
        type=str,
        default="default",
        help="Run name under artifacts/quantization/<run-name>.",
    )
    ap.add_argument(
        "--quantization-source-weights",
        type=str,
        default=None,
        help="Checkpoint to quantize; defaults to pruned model if pruning ran, else --deep-output-name.",
    )
    ap.add_argument(
        "--quantization-device",
        type=str,
        choices=("cpu", "cuda"),
        default="cpu",
        help="Device for quantization sweep evaluation.",
    )
    ap.add_argument(
        "--quantization-variants",
        type=str,
        nargs="+",
        default=["fp32", "int8_dynamic_linear", "fp16"],
        help="Quantization variants passed to quantization sweep.",
    )
    ap.add_argument(
        "--quantization-max-acc-drop",
        type=float,
        default=0.02,
        help="Allowed Top-1 drop for final quantized model selection.",
    )
    args = ap.parse_args()
    run_pruning = not args.skip_pruning
    run_quantization = not args.skip_quantization

    root = args.root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Missing pipeline root directory: {root}")

    def script(name: str) -> Path:
        p = root / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing script: {p}")
        return p

    def resolve_checkpoint(name_or_path: str) -> Path:
        p = Path(name_or_path)
        if p.is_absolute():
            return p
        candidates = (
            root / "weights" / p,
            root / p,
            p,
        )
        for c in candidates:
            if c.is_file():
                return c.resolve()
        return (root / "weights" / p).resolve()

    common_wdir: list[str] = []
    if args.weights_dir is not None:
        common_wdir = ["--weights-dir", str(args.weights_dir.resolve())]

    # _run_step("Train baseline", script("train_baseline.py"))
    # _run_step(
    #     "Further baseline training",
    #     script("further_baseline_training.py"),
    #     [*common_wdir, "--output-name", args.base_further_name, "--last-blocks", "4"],
    #     auto_yes=True,
    # )
    _run_step("Train early-exit model", script("train_early_exit.py"))
    _run_step(
        "Further EE training",
        script("further_ee_training.py"),
        [
            *common_wdir,
            "--source-weights",
            "final_ee_model.pt",
            "--output-name",
            args.ee_further_name,
        ],
        auto_yes=True,
    )
    _run_step(
        "Deep-path recovery after EE (from further EE checkpoint)",
        script("train_deep_path_after_ee.py"),
        [
            *common_wdir,
            "--source-weights",
            args.ee_further_name,
            "--output-name",
            args.deep_output_name,
            "--deep-path-last-blocks",
            "4",
        ],
    )

    final_pruned_weights = root / "weights" / "final_ee_model_pruned.pt"
    if run_pruning:
        pruning_source = args.pruning_source_weights or args.deep_output_name
        pruning_run_dir = root / "artifacts" / "pruning" / args.pruning_run_name
        pruning_summary = pruning_run_dir / "summary.json"
        _run_step(
            "Pruning sweep",
            script("pruning/run_pruning_sweep.py"),
            [
                *common_wdir,
                "--source-weights",
                pruning_source,
                "--run-name",
                args.pruning_run_name,
                "--ee-threshold",
                str(args.pruning_ee_threshold),
                "--finetune-epochs-per-iter",
                str(args.pruning_finetune_epochs),
                "--finetune-lr",
                str(args.pruning_finetune_lr),
                "--prune-amounts",
                *[str(x) for x in args.prune_amounts],
                "--save-iter-checkpoints",
            ],
        )
        _run_step(
            "Export final pruned model",
            script("pruning/export_final_pruned_model.py"),
            [
                "--summary",
                str(pruning_summary.resolve()),
                "--run-dir",
                str(pruning_run_dir.resolve()),
                "--output-name",
                final_pruned_weights.name,
                "--max-acc-drop",
                str(args.pruning_max_acc_drop),
            ],
        )
        _run_step(
            "Plot pruning results",
            script("pruning/plot_pruning_results.py"),
            [
                "--summary",
                str(pruning_summary.resolve()),
                "--before-checkpoint",
                str(resolve_checkpoint(pruning_source)),
                "--after-checkpoint",
                str(final_pruned_weights.resolve()),
            ],
        )

    if run_quantization:
        default_quant_source = (
            final_pruned_weights.name if run_pruning else args.deep_output_name
        )
        quant_source = args.quantization_source_weights or default_quant_source
        quant_run_dir = root / "artifacts" / "quantization" / args.quantization_run_name
        quant_summary = quant_run_dir / "summary.json"
        final_quant_weights = root / "weights" / "final_ee_model_quantized.pt"
        _run_step(
            "Quantization sweep",
            script("quantization/run_quantization_sweep.py"),
            [
                *common_wdir,
                "--source-weights",
                quant_source,
                "--run-name",
                args.quantization_run_name,
                "--device",
                args.quantization_device,
                "--variants",
                *args.quantization_variants,
            ],
        )
        _run_step(
            "Export final quantized model",
            script("quantization/export_final_quantized_model.py"),
            [
                "--summary",
                str(quant_summary.resolve()),
                "--output-name",
                final_quant_weights.name,
                "--max-acc-drop",
                str(args.quantization_max_acc_drop),
            ],
        )
        _run_step(
            "Plot quantization results",
            script("quantization/plot_quantization_results.py"),
            [
                "--summary",
                str(quant_summary.resolve()),
            ],
        )

    if not args.skip_plots:
        _run_step(
            "Plot baseline confusion",
            script("plot_baseline_confusion.py"),
            [
                "--weights",
                str((root / "weights" / args.base_further_name).resolve()),
            ],
        )
        _run_step(
            "Plot EE model eval",
            script("plot_ee_model_eval.py"),
            [
                "--weights",
                str((root / "weights" / args.deep_output_name).resolve()),
            ],
        )
        _run_step(
            "Plot EE memory profile",
            script("plot_memory_profile.py"),
            [
                "--weights",
                str((root / "weights" / args.deep_output_name).resolve()),
            ],
        )

    print("\nPipeline finished successfully.")


if __name__ == "__main__":
    main()


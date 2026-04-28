# Wildfire Early-Exit Focus (ENDG511 IoT Project)

An edge-friendly wildfire / fire detector built around a **GhostNet** backbone with a custom **early-exit + saliency-driven "glance & focus"** architecture. The model targets always-on monitoring on resource-constrained devices (drones, IP cameras, low-power CPUs / STM32 MCUs via [ST Edge AI Cloud](https://stedgeai-dc.st.com/home)) where full-frame deep inference on every video frame is too expensive.

Course: **ENDG 511 – Internet of Things**, University of Calgary.

---

## TL;DR

- **Task:** Binary classification — `clear` (nofire) vs. `fire` — on still images and video frames.
- **Architecture:** GhostNet-100 split into a *glance backbone* + *focus backbone*, with an early-exit classifier (Stage-1) and a saliency head that crops the most informative region for the deep path (Stage-2).
- **Best accuracy:** **97.0%** test accuracy (binary), **5.0% FNR / 1.2% FPR** with deep-path-recovered EE model (`tau=0.6`, exit rate ~43%).
- **Compression:** ~10% structured pruning + INT8 dynamic quantization; ONNX export for STM32 / ST Edge AI Cloud.
- **Compared to baseline:** Plain fine-tuned GhostNet baseline gets ~42% accuracy on the same test split — the EE+focus design is what makes the model usable in this regime.

Final figures: `wildfire_ee_focus/artifacts/final_figures/`. A live demo video (annotated) lives at `wildfire_ee_focus/artifacts/inference_videos/`.

---

## Key idea: Glance & Focus with an Early Exit

Most video frames in a long wildfire monitoring stream are *clear* (no fire / no smoke). Spending a full deep forward pass on every frame is wasteful. We split the network into two stages:

1. **Glance (Stage-1, early exit):**
   - Shared `glance_backbone` runs at low resolution.
   - A lightweight `exit1` head predicts `clear` vs. `fire`.
   - A separate `saliency_head` produces a per-pixel heatmap.
   - If the early head is confident the scene is `clear` (`p_clear > tau`), we **exit early** — skipping the deep stage entirely.

2. **Focus (Stage-2, deep path):**
   - If the glance is uncertain, the saliency heatmap is thresholded to produce a crop box around the most fire-likely region.
   - The crop is re-fed through `glance_backbone -> focus_backbone -> final_exit` to produce a high-confidence prediction.

This routes "easy / boring" frames through a cheap path and reserves the deep model for ambiguous frames, while focusing it on the part of the frame that matters.

The full architecture is implemented as plain `nn.Module` parts (no custom `nn.Module` subclass) in [`wildfire_ee_focus/models/ghostnet_ee.py`](wildfire_ee_focus/models/ghostnet_ee.py).

References:
- GhostNet — Han et al., 2020. *GhostNet: More Features from Cheap Operations* — [arXiv:1911.11907](https://arxiv.org/abs/1911.11907).
- Early-exit / cascaded inference — Teerapittayanon et al., 2016. *BranchyNet* — [arXiv:1709.01686](https://arxiv.org/abs/1709.01686).
- Backbone provided by [`timm.models.ghostnet.ghostnet_100`](https://github.com/huggingface/pytorch-image-models).

---

## Repository layout

```
ENDG511 Project/
├── README.md                      <- you are here
├── weights/                       <- (optional) shared weights cache used by some scripts
└── wildfire_ee_focus/
    ├── models/                    GhostNet split + EE/saliency/focus heads
    │   ├── ghostnet_ee.py         build_active_ghost_net_parts, forward_inference, ...
    │   └── layers.py              shared building blocks
    ├── training/                  loss + trainers + hyperparameters
    │   ├── cost_functions.py      dual-exit CE + FN penalty + saliency aux loss
    │   ├── ee_hparams.py
    │   ├── trainer.py
    │   └── eval_loop.py
    ├── data/                      dataset prep + augmentations
    │   ├── data_loader.py         the_wildfire_dataset_2n_version_244 loaders
    │   ├── resize_wildfire_dataset_244.py
    │   ├── append_wildfire_smoke_to_244.py
    │   ├── append_forest_fire_dataset_to_244.py
    │   └── build_test_npz_for_quantization.py
    ├── pruning/                   structured pruning sweep + export + plots
    │   ├── run_pruning_sweep.py
    │   ├── export_final_pruned_model.py
    │   ├── plot_pruning_results.py
    │   └── README.md
    ├── quantization/              PyTorch + ONNX INT8 quantization, QAT, STM helpers
    │   ├── run_quantization_sweep.py
    │   ├── run_qat_finetune.py
    │   ├── sweep_onnx_int8_fire_recall.py
    │   ├── stm_tflite_ptq_from_npz.py
    │   ├── export_final_quantized_model.py
    │   ├── plot_quantization_results.py
    │   ├── plot_quantization_confusion.py
    │   └── README.md
    ├── experiments/               ablations (exit depth, transfer learning, joint vs. sequential, ...)
    ├── utils/                     metrics, profiling, saliency + viz helpers
    ├── artifacts/                 generated metrics + plots (per run, kept under git)
    │   ├── ablations/             one folder per ablation
    │   ├── pruning/<run>/         summary.json / metrics.csv / iter checkpoints / _figures
    │   ├── quantization/<run>/    summary.json / metrics.csv / variant checkpoints / _figures
    │   ├── final_figures/         report-quality summary figures
    │   ├── inference_videos/      annotated overlay videos
    │   └── *.json / *.png         per-stage evaluation artifacts
    ├── train_baseline.py          plain GhostNet baseline (single head)
    ├── train_early_exit.py        production EE training (sequential, dual_pool_mlp head)
    ├── further_baseline_training.py
    ├── further_ee_training.py
    ├── train_deep_path_after_ee.py
    ├── ee_branch_calibration.py   inference-time temp / clear-bias calibration
    ├── run_full_training_pipeline.py  end-to-end glue (train -> prune -> quantize -> plots)
    ├── export_ee_to_onnx.py       static ONNX export (deep / early / both heads)
    ├── inference.py               minimal single-image inference demo
    ├── run_inference.py           video overlay demo (early exit + dynamic crop)
    ├── comparision_plots.py       cross-model report plots
    ├── plot_baseline_confusion.py
    ├── plot_ee_model_eval.py
    ├── plot_ee_model_eval_calibrated.py
    ├── plot_ee_threshold_sweep_calibrated.py
    ├── plot_inference_memory_log.py
    ├── plot_memory_profile.py
    └── export_top_errors.py
```

---

## Dataset

We train on a binary version of [The Wildfire Dataset](https://www.kaggle.com/datasets/elmadafri/the-wildfire-dataset) (Kaggle, El Madafri), folded down to two classes (`fire` / `nofire`) and resized to 244×244, then augmented with:

- [Wildfire Smoke](https://www.kaggle.com/datasets/bhavik002/wildfire-smoke?select=train) (Kaggle, Bhavik002) — additional smoke positives.
- [Forest Fire and Non-Fire Dataset](https://www.kaggle.com/datasets/amerzishminha/forest-fire-and-non-fire-dataset) (Kaggle, Amerzish Minha) — additional fire positives.

Final folder layout expected by the loader (see [`wildfire_ee_focus/data/data_loader.py`](wildfire_ee_focus/data/data_loader.py)):

```
wildfire_ee_focus/data/the_wildfire_dataset_2n_version_244/
├── train/
│   ├── fire/...
│   └── nofire/...
├── val/
│   ├── fire/...
│   └── nofire/...
└── test/
    ├── fire/...
    └── nofire/...
```

Helpers to (re)build that folder:

```bash
python wildfire_ee_focus/data/resize_wildfire_dataset_244.py
python wildfire_ee_focus/data/append_wildfire_smoke_to_244.py
python wildfire_ee_focus/data/append_forest_fire_dataset_to_244.py
```

To export a calibration `.npz` (used by ONNX / TFLite INT8 PTQ):

```bash
python wildfire_ee_focus/data/build_test_npz_for_quantization.py
```

Augmentation in [`data_loader.py`](wildfire_ee_focus/data/data_loader.py) is tuned for video-like inputs: edge-biased random crops, low-light + gamma jitter, JPEG re-compression, down-up rescaling (mimics tiny distant smoke), small affine + perspective distortion, and Gaussian blur.

---

## Setup

Tested with **Python 3.11** on Windows (PowerShell) and Linux. CUDA is optional but strongly recommended for training; inference and quantization run fine on CPU.

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1            # Windows PowerShell
# source .venv/bin/activate           # Linux / macOS

pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121  # adjust to your CUDA / CPU
pip install timm numpy pandas matplotlib scikit-learn opencv-python pillow tqdm
pip install onnx onnxruntime onnxruntime-tools          # ONNX export / INT8 PTQ sweep
# optional, only if you run the STM32 / TFLite path:
pip install tensorflow
```

Sanity-check CUDA visibility:

```bash
python wildfire_ee_focus/cuda_test.py
```

---

## Quickstart

### 1. End-to-end pipeline (recommended)

[`run_full_training_pipeline.py`](wildfire_ee_focus/run_full_training_pipeline.py) chains training → pruning → quantization → plotting:

```bash
python wildfire_ee_focus/run_full_training_pipeline.py
```

By default this runs:

1. `train_early_exit.py` — production sequential EE training.
2. `further_ee_training.py` — extra epochs on the EE checkpoint.
3. `train_deep_path_after_ee.py` — recovers the deep path post-EE training.
4. Pruning sweep + final export + Pareto / sparsity / weight-hist plots.
5. Quantization sweep + final export + accuracy / latency / size plots.
6. Baseline + EE + memory profile plots.

Useful flags (see `--help`):

- `--skip-pruning`, `--skip-quantization`, `--skip-plots`
- `--prune-amounts 0.10 0.10 0.10 0.10`
- `--quantization-variants fp32 int8_dynamic_linear fp16`
- `--pruning-max-acc-drop 0.02`, `--quantization-max-acc-drop 0.02`

Outputs land in `wildfire_ee_focus/weights/` (final checkpoints) and `wildfire_ee_focus/artifacts/` (metrics + figures).

### 2. Train manually (component by component)

```bash
python wildfire_ee_focus/train_baseline.py                      # plain GhostNet baseline
python wildfire_ee_focus/train_early_exit.py                    # sequential EE training (production)
python wildfire_ee_focus/further_ee_training.py \
    --source-weights final_ee_model.pt \
    --output-name    final_ee_model_further.pt
python wildfire_ee_focus/train_deep_path_after_ee.py \
    --source-weights final_ee_model_further.pt \
    --output-name    final_ee_model_deep_recovered.pt \
    --deep-path-last-blocks 4
```

Production hyperparameters (see [`train_early_exit.py`](wildfire_ee_focus/train_early_exit.py)):

- Input size: 128 (training) / 224 (eval / video).
- Exit depth: after **inner block 4** of GhostNet's main `Sequential`.
- Loss: dual-exit CE + 10–20× FN penalty + saliency BCE (β=0.35) + α=0.3 weighting.
- Routing threshold: `tau = 0.60` (calibrated post-hoc).
- Stage-1 exit head: `dual_pool_mlp_no_norm` with hidden_dim=256.
- Class-balanced `WeightedRandomSampler` to counter natural fire/clear imbalance.

### 3. Pruning

See [`wildfire_ee_focus/pruning/README.md`](wildfire_ee_focus/pruning/README.md) for full details.

```bash
python wildfire_ee_focus/pruning/run_pruning_sweep.py \
    --source-weights final_ee_model_deep_recovered.pt \
    --run-name default \
    --prune-amounts 0.10 0.10 0.10 0.10 \
    --finetune-epochs-per-iter 2 \
    --ee-threshold 0.5 \
    --save-iter-checkpoints
python wildfire_ee_focus/pruning/export_final_pruned_model.py \
    --summary wildfire_ee_focus/artifacts/pruning/default/summary.json \
    --run-dir wildfire_ee_focus/artifacts/pruning/default \
    --output-name final_ee_model_pruned.pt \
    --max-acc-drop 0.02
python wildfire_ee_focus/pruning/plot_pruning_results.py \
    --summary wildfire_ee_focus/artifacts/pruning/default/summary.json \
    --before-checkpoint wildfire_ee_focus/weights/final_ee_model_deep_recovered.pt \
    --after-checkpoint  wildfire_ee_focus/weights/final_ee_model_pruned.pt
```

### 4. Quantization

See [`wildfire_ee_focus/quantization/README.md`](wildfire_ee_focus/quantization/README.md). Two paths:

- **PyTorch:** `int8_dynamic_linear` (CPU-only) or `fp16` (CUDA-only) via `run_quantization_sweep.py`.
- **ONNX:** static INT8 PTQ via `sweep_onnx_int8_fire_recall.py`, ranked by fire-recall safety metrics. Includes `stm_tflite_ptq_from_npz.py` as a TFLite drop-in for STM32 / ST Edge AI Cloud.
- **QAT:** quantization-aware fine-tuning via `run_qat_finetune.py` for cases where PTQ degrades fire recall too much.

### 5. ONNX export (for ST Edge AI Cloud)

```bash
python wildfire_ee_focus/export_ee_to_onnx.py \
    --weights final_ee_model_pruned.pt \
    --mode    deep            # deep | early | both
    --opset   17
```

This exports a static graph (no dynamic routing/cropping) suitable for upload to [ST Edge AI Cloud](https://stedgeai-dc.st.com/home) or for `onnxruntime` benchmarking.

### 6. Inference

Single image / tensor:

```bash
python wildfire_ee_focus/inference.py
```

Annotated video overlay (live early-exit + dynamic crop drawing):

```bash
python wildfire_ee_focus/run_inference.py
```

By default this loads `wildfire_ee_focus/weights/final_ee_model_pruned.pt` and writes annotated MP4s to `wildfire_ee_focus/artifacts/inference_videos/`. See the top of [`run_inference.py`](wildfire_ee_focus/run_inference.py) for tunable flags (`_FIRE_DECISION_THRESHOLD`, `CROP_MODE`, etc.).

---

## Results

All numbers below are on the held-out **test** split of `the_wildfire_dataset_2n_version_244` (n=1637 except where noted) and come straight from `wildfire_ee_focus/artifacts/final_figures/model_comparison_summary.json`.

| Model | Family | Accuracy | F1 (fire) | FNR | FPR | Routed exit rate | τ |
|---|---|---:|---:|---:|---:|---:|---:|
| `base_model_further` (n=402) | baseline | 0.420 | 0.546 | 0.103 | 0.882 | — | — |
| `final_ee_model` | EE | 0.935 | 0.927 | 0.127 | 0.009 | 0.510 | 0.50 |
| `final_ee_model_further` | EE | 0.951 | 0.946 | 0.084 | 0.019 | 0.471 | 0.50 |
| **`final_ee_model_further_deep_recovered`** | **EE (final)** | **0.970** | **0.968** | **0.050** | **0.012** | **0.429** | **0.60** |
| `final_ee_model_pruned` | pruned | 0.952 | — | — | — | 0.467 | — |

Compression numbers (pruned + INT8) from `artifacts/pruning/default/summary.json` and `artifacts/quantization/default/summary.json`:

| Variant | Top-1 (test) | Latency (ms, CPU) | Size (MB) | Notes |
|---|---:|---:|---:|---|
| FP32 (deep recovered) | 0.970 | ~14.99 | 15.29 | Pre-pruning baseline |
| Pruned (~10% structured) | 0.952 | ~18.96 | 15.29 | Sweep iter 1 selected |
| INT8 dynamic linear (CPU) | 0.963 | ~23.01 | 15.19 | Pruned → quantized |

> Latency on CPU is mostly bounded by per-op dispatch overhead at this model size, so dynamic INT8 doesn't help much; the wins come on hardware that natively supports INT8 SIMD (Cortex-M with CMSIS-NN, ST Neural-ART, etc.). On STM32 via ST Edge AI Cloud the ONNX INT8 deep graph fits in MCU SRAM/Flash budgets that FP32 does not.

The full set of report figures (radar plots, Pareto curves, confusion matrices, error breakdowns, τ sweeps, latency triptych, etc.) is regenerated by [`comparision_plots.py`](wildfire_ee_focus/comparision_plots.py) and lives in `wildfire_ee_focus/artifacts/final_figures/`.

---

## Ablations

Reproducible with [`experiments/run_ablation_suite.py`](wildfire_ee_focus/experiments/run_ablation_suite.py):

```bash
python -m wildfire_ee_focus.experiments.run_ablation_suite \
    --epochs-exit 5 \
    --epochs-tl   10 \
    --epochs-joint 8
```

Available ablations (each writes to `artifacts/ablations/<name>/...`):

- **`exit_depth`** — gate after inner block 2 / 4 / 6 of GhostNet.
- **`transfer_learning`** — scratch vs. ImageNet-frozen vs. ImageNet-finetune.
- **`unfreeze_blocks`** — last-N backbone blocks unfrozen (0, 1, 2, 4, 6, 10).
- **`ee_extra_block_ablation`** — extra inner blocks duplicated into the EE branch.
- **`joint_vs_sequential`** — single joint loss vs. sequential head warm-up.
- **`stage1_separation_ablation`** — separation margin / weight grid for the EE head.
- **`saliency_alpha_grid`** — α (loss weight) × saliency-β (BCE weight) grid for the saliency aux loss.
- **`focus_ablation`** — by-size bins for fire vs. clear at multiple crop policies.
- **`crop_policy_inference_ablation`** — saliency-peak crop vs. full-frame deep check.
- **`threshold_sweep`** — τ ∈ {0.0, 0.05, …, 1.0} for the routed accuracy / exit-rate / FNR curves.
- **`memory_profile`** — peak activation + checkpoint memory profile of the EE pipeline.

`experiments/plot_ablations.py` and `experiments/plot_final_report.py` collect these into figures.

---

## Reading the artifacts

A few entry points worth knowing:

- `artifacts/ee_model_eval*.json` — per-model evaluation snapshots produced by `plot_ee_model_eval*.py`.
- `artifacts/ee_threshold_sweep*.json` — full τ sweep data (routed acc, exit rate, FNR/FPR, glance-only / final-only acc).
- `artifacts/pruning/<run>/summary.json` — per-iteration pruning metrics, including layer-wise sparsity dicts.
- `artifacts/quantization/<run>/summary.json` — per-variant quantization metrics + checkpoint paths.
- `artifacts/final_figures/model_comparison_summary.{csv,json}` — the cross-model rollup used by the report.
- `artifacts/inference_videos/*_annotated.mp4` — overlay videos showing live early-exit decisions and dynamic crop boxes.

---

## Limitations & honest caveats

- **Binary only.** This is a 2-class system (`fire` / `nofire`). Smoke / heat-haze / sun-glare are folded into the same positive class as fire. Generalization to other hazards is not validated.
- **Test set is dataset-distribution.** The 97.0% number is on the held-out split of the same source datasets; real-world drone footage has additional domain shift (motion blur, lens flare, low-light dusk shots).
- **Saliency is weakly supervised.** Localization comes from a global-mean BCE + hard argmax crop, not from boxes. The crop is meaningful in practice but is not a guaranteed object detector.
- **CPU latency does not reflect MCU latency.** The pruning / INT8 wins this project targets are for STM32 / ST Edge AI Cloud deployment, not for x86 CPU; PyTorch CPU benchmarks here are mostly to verify *no regression*.
- **Baseline is intentionally a weak comparator.** The "base_model_further" baseline is a single-head GhostNet without EE / focus / saliency / per-class FN penalty — it is meant as a sanity check, not as a tuned production baseline.

---
Built on top of:

- [PyTorch](https://pytorch.org/) and [`timm`](https://github.com/huggingface/pytorch-image-models) (for `ghostnet_100`).
- The three Kaggle datasets cited in the [Dataset](#dataset) section: [The Wildfire Dataset](https://www.kaggle.com/datasets/elmadafri/the-wildfire-dataset), [Wildfire Smoke](https://www.kaggle.com/datasets/bhavik002/wildfire-smoke?select=train), and [Forest Fire and Non-Fire Dataset](https://www.kaggle.com/datasets/amerzishminha/forest-fire-and-non-fire-dataset).

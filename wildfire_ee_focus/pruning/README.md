# Pruning Workflow

This folder contains a complete pruning workflow for the EE checkpoints:

- `run_pruning_sweep.py`: iterative structured pruning + fine-tuning + metric logging.
- `export_final_pruned_model.py`: picks (or explicitly exports) the final pruned checkpoint.
- `plot_pruning_results.py`: generates pruning trade-off/diagnostic plots.

## 1) Run pruning sweep

```bash
python wildfire_ee_focus/pruning/run_pruning_sweep.py \
  --source-weights final_ee_model.pt \
  --run-name ee_pruning_sweep \
  --prune-amounts 0.10 0.10 0.10 0.10 \
  --finetune-epochs-per-iter 2 \
  --ee-threshold 0.5 \
  --save-iter-checkpoints
```

Outputs:
- `wildfire_ee_focus/artifacts/pruning/<run-name>/summary.json`
- `wildfire_ee_focus/artifacts/pruning/<run-name>/metrics.csv`
- `wildfire_ee_focus/artifacts/pruning/<run-name>/iter_XX_model.pt`

Tracked metrics per iteration:
- Top-1 accuracy
- Top-5 accuracy (`None` for binary; included for schema completeness)
- Sparsity %
- Inference latency (ms)
- Model size (MB)

## 2) Export final model

```bash
python wildfire_ee_focus/pruning/export_final_pruned_model.py \
  --summary wildfire_ee_focus/artifacts/pruning/ee_pruning_sweep/summary.json \
  --run-dir wildfire_ee_focus/artifacts/pruning/ee_pruning_sweep \
  --output-name final_ee_model_pruned.pt \
  --max-acc-drop 0.02
```

This selects the lowest-latency iteration within the allowed Top-1 drop from baseline.

## 3) Plot results

```bash
python wildfire_ee_focus/pruning/plot_pruning_results.py \
  --summary wildfire_ee_focus/artifacts/pruning/ee_pruning_sweep/summary.json \
  --before-checkpoint wildfire_ee_focus/weights/final_ee_model.pt \
  --after-checkpoint wildfire_ee_focus/weights/final_ee_model_pruned.pt
```

Generated plots:
- Pareto frontier (accuracy vs latency)
- Weight distribution histogram (before vs after)
- Layer-wise sparsity bar chart

## 4) Export to ONNX (for ST Edge AI Cloud)

Use a static graph export (recommended: deep head) before uploading:

```bash
python wildfire_ee_focus/export_ee_to_onnx.py \
  --weights wildfire_ee_focus/weights/final_ee_model_pruned.pt \
  --mode deep \
  --opset 17
```

Optional:
- `--mode early` exports only Stage-1 head logits
- `--mode both` exports both `(logits_early, logits_deep)`
- `--dynamic-batch` keeps batch dimension dynamic

# Quantization Workflow

Basic quantization workflow (similar to pruning folder):

- `run_quantization_sweep.py`: run baseline + quantized variants and log metrics.
- `export_final_quantized_model.py`: pick/export final quantized model.
- `plot_quantization_results.py`: generate tradeoff plots.

## 1) Run quantization sweep

```bash
python wildfire_ee_focus/quantization/run_quantization_sweep.py \
  --source-weights final_ee_model_pruned.pt \
  --run-name default \
  --device cpu \
  --variants fp32 int8_dynamic_linear
```

Notes:
- `int8_dynamic_linear` is CPU-only.
- `fp16` is CUDA-only.
- This basic workflow quantizes a static deep-path graph for deployment-style benchmarking.

Outputs:
- `wildfire_ee_focus/artifacts/quantization/<run-name>/summary.json`
- `wildfire_ee_focus/artifacts/quantization/<run-name>/metrics.csv`
- `wildfire_ee_focus/artifacts/quantization/<run-name>/model_<variant>.pt`

Tracked metrics:
- Top-1 accuracy
- Top-5 accuracy (`None` for binary)
- Inference latency (ms)
- Model size (MB)

## 2) Export final quantized model

```bash
python wildfire_ee_focus/quantization/export_final_quantized_model.py \
  --summary wildfire_ee_focus/artifacts/quantization/default/summary.json \
  --output-name final_ee_model_quantized.pt \
  --max-acc-drop 0.02
```

## 3) Plot quantization results

```bash
python wildfire_ee_focus/quantization/plot_quantization_results.py \
  --summary wildfire_ee_focus/artifacts/quantization/default/summary.json
```

Generated plots:
- Pareto frontier (accuracy vs latency)
- Model size + latency bars
- Accuracy bars (val/test)

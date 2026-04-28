"""Build NPZ calibration/validation data from wildfire test split.

Creates:
  - x_test: float32 tensor batch
  - y_test: int64 labels (0=nofire, 1=fire)
  - class_names: ["nofire", "fire"]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from data_loader import default_dataset_root, make_loaders


def _balanced_subset_indices(labels: list[int], max_per_class: int | None) -> list[int]:
    if max_per_class is None:
        return list(range(len(labels)))
    selected: list[int] = []
    keep = {0: 0, 1: 0}
    for i, y in enumerate(labels):
        yi = int(y)
        if yi not in keep:
            continue
        if keep[yi] < int(max_per_class):
            selected.append(i)
            keep[yi] += 1
        if keep[0] >= int(max_per_class) and keep[1] >= int(max_per_class):
            break
    return selected


def _collect(loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for imgs, labels in loader:
        xs.append(imgs.cpu().numpy().astype(np.float32, copy=False))
        ys.append(labels.cpu().numpy().astype(np.int64, copy=False))
    if not xs:
        return np.empty((0, 3, 128, 128), dtype=np.float32), np.empty((0,), dtype=np.int64)
    x_test = np.concatenate(xs, axis=0)
    y_test = np.concatenate(ys, axis=0)
    return x_test, y_test


def main() -> None:
    ap = argparse.ArgumentParser(description="Create NPZ from wildfire test split for quantization.")
    ap.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Dataset root (must be the_wildfire_dataset_2n_version_244).",
    )
    ap.add_argument(
        "--input-size",
        type=int,
        default=128,
        help="Input size used by eval preprocessing.",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size while collecting tensors into NPZ.",
    )
    ap.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Optional cap per class for a balanced NPZ subset (e.g. 500).",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .npz path (default: wildfire_ee_focus/data/quantization_val_data.npz).",
    )
    args = ap.parse_args()

    root = Path(args.data_root) if args.data_root is not None else default_dataset_root()
    _, val_loader, _ = make_loaders(
        path=root,
        batch_size=int(args.batch_size),
        num_workers=0,
        input_size=int(args.input_size),
    )

    labels = getattr(val_loader.dataset, "labels", None)
    if labels is None:
        raise RuntimeError("Expected PathDataset with labels attribute on val split.")

    indices = _balanced_subset_indices(labels, args.max_per_class)
    subset = Subset(val_loader.dataset, indices)
    subset_loader = DataLoader(
        subset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
    )
    x_val, y_val = _collect(subset_loader)
    print(x_val.shape[1:] == (3,128,128))
    print(x_val.dtype == np.float32)
    print(y_val.shape == (len(y_val),))
    print(y_val.dtype == np.int64)
    print(len(np.unique(y_val)) == 2)
    print(np.unique(y_val) == [0, 1])
    print(np.all(y_val >= 0) and np.all(y_val <= 1))
    print(np.all(y_val == 0) or np.all(y_val == 1))
    print(np.all(y_val == 0) or np.all(y_val == 1))
    print(np.all(~np.isnan(x_val)) and np.all(~np.isinf(x_val)))
    print(np.all(~np.isnan(y_val)) and np.all(~np.isinf(y_val)))
    print(np.all(np.isfinite(x_val)) and np.all(np.isfinite(y_val)))
    print(np.all(np.isfinite(x_val)) and np.all(np.isfinite(y_val)))
    out = (
        args.output
        if args.output is not None
        else Path(__file__).resolve().parent / "quantization_val_data.npz"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        x_val=x_val,
        y_val=y_val,
        class_names=np.array(["nofire", "fire"]),
    )

    n0 = int((y_val == 0).sum())
    n1 = int((y_val == 1).sum())
    print(
        "[npz] wrote",
        {
            "path": str(out.resolve()),
            "x_shape": tuple(x_val.shape),
            "y_shape": tuple(y_val.shape),
            "n_nofire": n0,
            "n_fire": n1,
            "input_size": int(args.input_size),
            "max_per_class": args.max_per_class,
        },
    )


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()

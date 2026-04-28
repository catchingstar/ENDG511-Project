"""Continue training an existing baseline GhostNet checkpoint for extra epochs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

import torch
from torch.amp import GradScaler, autocast

from data.data_loader import default_dataset_root, make_loaders
from models.ghostnet_ee import build_standard_ghostnet

DEFAULT_LAST_BLOCKS = 4
DEFAULT_NUM_WORKERS = 4


def _set_backbone_last_blocks_trainable(
    model: torch.nn.Module, *, last_n_blocks: int
) -> int:
    head = model.get_classifier() if hasattr(model, "get_classifier") else model.classifier
    head_ids = {id(p) for p in head.parameters()}
    for p in model.parameters():
        p.requires_grad = id(p) in head_ids
    if last_n_blocks <= 0:
        return 0
    blocks = getattr(model, "blocks", None)
    if not isinstance(blocks, torch.nn.Sequential):
        raise AttributeError("Model does not expose `blocks` as nn.Sequential.")
    n = min(int(last_n_blocks), len(blocks))
    for block in list(blocks.children())[-n:]:
        for p in block.parameters():
            p.requires_grad = True
    return n


def _wait_for_save_confirmation(output_path: Path) -> None:
    print(f"Training complete. Ready to save checkpoint to: {output_path}")
    while True:
        reply = input("Type 'yes' to save the model: ").strip().lower()
        if reply == "yes":
            return
        print("Checkpoint not saved. Type exactly 'yes' when you want to save.")


def further_baseline_training(
    data_root: str | Path | None = None,
    extra_epochs: int = 10,
    batch_size: int = 32,
    lr: float = 7.5e-6,
    input_size: int = 224,
    weights_dir: str | Path | None = None,
    *,
    source_weights: str | Path | None = None,
    output_name: str = "base_model_further.pth",
    pretrained: bool = True,
    last_blocks: int = DEFAULT_LAST_BLOCKS,
    num_workers: int | None = None,
) -> Path:
    """Load the current baseline checkpoint and continue full-model training."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    workers = int(DEFAULT_NUM_WORKERS if num_workers is None and device.type == "cuda" else (num_workers or 0))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    scaler = GradScaler("cuda", enabled=use_amp)
    root = Path(data_root) if data_root is not None else default_dataset_root()
    wdir = Path(weights_dir) if weights_dir is not None else _PKG / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    source_path = Path(source_weights) if source_weights is not None else wdir / "base_model.pth"
    output_path = Path(output_name)
    if not output_path.is_absolute():
        output_path = wdir / output_name

    if not source_path.is_file():
        raise FileNotFoundError(f"Missing baseline checkpoint: {source_path}")

    train_loader, _val_loader, _test_loader = make_loaders(
        path=root,
        batch_size=batch_size,
        num_workers=workers,
        input_size=input_size,
    )
    model = build_standard_ghostnet(num_classes=2, pretrained=pretrained).to(device)
    state_dict = torch.load(source_path, map_location=device, weights_only=False)
    model.load_state_dict(state_dict)
    criterion = torch.nn.CrossEntropyLoss()
    blocks_unfrozen = _set_backbone_last_blocks_trainable(
        model, last_n_blocks=int(last_blocks)
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=lr)

    print("--- Further Baseline GhostNet Training ---")
    print(
        {
            "source_weights": str(source_path.resolve()),
            "output_weights": str(output_path.resolve()),
            "extra_epochs": int(extra_epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "input_size": int(input_size),
            "last_backbone_blocks_unfrozen": int(blocks_unfrozen),
            "amp": bool(use_amp),
            "num_workers": int(workers),
        }
    )

    for epoch in range(int(extra_epochs)):
        model.train()
        running = 0.0
        n_batches = 0
        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=use_amp):
                loss = criterion(model(imgs), labels)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            running += float(loss.item())
            n_batches += 1
        avg = running / max(n_batches, 1)
        print(f"[continue] Epoch {epoch + 1}/{extra_epochs}  mean_loss={avg:.4f}")

    _wait_for_save_confirmation(output_path)
    torch.save(model.state_dict(), output_path)
    print(f"Further-trained baseline saved to {output_path}")
    return output_path


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Load the current baseline GhostNet checkpoint and train it for extra epochs."
    )
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--extra-epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--input-size", type=int, default=224)
    ap.add_argument("--weights-dir", type=str, default=None)
    ap.add_argument("--source-weights", type=str, default=None)
    ap.add_argument("--output-name", type=str, default="base_model_further.pth")
    ap.add_argument(
        "--last-blocks",
        type=int,
        default=DEFAULT_LAST_BLOCKS,
        help="Train only classifier + last N backbone blocks.",
    )
    ap.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader workers (default: 4 on CUDA, 0 on CPU).",
    )
    ap.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Build the same GhostNet architecture before loading the checkpoint.",
    )
    args = ap.parse_args()

    further_baseline_training(
        data_root=args.data_root,
        extra_epochs=args.extra_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        input_size=args.input_size,
        weights_dir=args.weights_dir,
        source_weights=args.source_weights,
        output_name=args.output_name,
        pretrained=args.pretrained,
        last_blocks=args.last_blocks,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()

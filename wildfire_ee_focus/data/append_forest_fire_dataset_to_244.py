"""Append a balanced sample from FOREST_FIRE_DATASET into the 244 dataset.

Source layout:
  data/FOREST_FIRE_DATASET/{train,test}/{fire,non fire}

Destination layout:
  data/the_wildfire_dataset_2n_version_244/{train,val,test}/{fire,nofire}

Rules:
- Source ``fire`` images are treated as positive and copied into ``fire``.
- Source ``non fire`` images are treated as negative and copied into ``nofire``.
- Files are resized to 244x244 RGB and appended into the destination tree.
- Sampling is proportional to the available eligible images in each source split.
- After sampling, files are distributed across destination ``train/val/test``
  proportionally to the existing size of each destination class tree, so ``val``
  automatically receives a share of new images.
- The transfer is strictly additive: it never deletes, moves, or overwrites
  existing destination files.
"""

from __future__ import annotations

import argparse
import random
import warnings
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_SRC_SPLITS = ("train", "test")
_DST_SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Sample:
    split: str
    src_path: Path


def _iter_images(class_dir: Path) -> list[Path]:
    if not class_dir.is_dir():
        return []
    return [
        p
        for p in class_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in _IMG_EXTS
    ]


def _collect_candidates(src_root: Path) -> tuple[dict[str, list[Sample]], dict[str, list[Sample]]]:
    positives: dict[str, list[Sample]] = {split: [] for split in _SRC_SPLITS}
    negatives: dict[str, list[Sample]] = {split: [] for split in _SRC_SPLITS}

    for split in _SRC_SPLITS:
        split_dir = src_root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing split directory: {split_dir}")

        fire_dir = split_dir / "fire"
        nofire_dir = split_dir / "non fire"
        if not fire_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {fire_dir}")
        if not nofire_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {nofire_dir}")

        positives[split].extend(
            Sample(split=split, src_path=image_path) for image_path in _iter_images(fire_dir)
        )
        negatives[split].extend(
            Sample(split=split, src_path=image_path) for image_path in _iter_images(nofire_dir)
        )

    return positives, negatives


def _shuffle_candidates(pool_by_split: dict[str, list[Sample]], *, seed: int) -> None:
    rng = random.Random(int(seed))
    for split in _SRC_SPLITS:
        rng.shuffle(pool_by_split[split])


def _proportional_targets(pool_by_split: dict[str, list[Sample]], total: int) -> dict[str, int]:
    total_available = sum(len(pool_by_split[split]) for split in _SRC_SPLITS)
    if total_available <= 0:
        counts = {split: len(pool_by_split[split]) for split in _SRC_SPLITS}
        raise ValueError(f"No eligible images found: {counts}")

    total = min(int(total), int(total_available))
    targets = {split: 0 for split in _SRC_SPLITS}
    remainders: list[tuple[float, str]] = []
    assigned = 0
    for split in _SRC_SPLITS:
        available = len(pool_by_split[split])
        exact = (float(available) / float(total_available)) * float(total)
        whole = int(exact)
        targets[split] = whole
        assigned += whole
        remainders.append((exact - whole, split))

    leftover = total - assigned
    for _fraction, split in sorted(remainders, key=lambda item: (-item[0], item[1]))[:leftover]:
        targets[split] += 1

    return targets


def _select_proportional(
    pool_by_split: dict[str, list[Sample]], total: int, *, label: str
) -> list[Sample]:
    total_available = sum(len(pool_by_split[split]) for split in _SRC_SPLITS)
    requested_total = int(total)
    actual_total = min(requested_total, total_available)
    targets = _proportional_targets(pool_by_split, actual_total)
    chosen: list[Sample] = []

    for split in _SRC_SPLITS:
        pool = pool_by_split[split]
        need = targets[split]
        if len(pool) < need:
            raise ValueError(
                f"Selection bug for {label}: split {split} needs {need}, found {len(pool)}"
            )
        chosen.extend(pool[:need])

    if len(chosen) != actual_total:
        raise RuntimeError(
            f"Selection bug for {label}: expected {actual_total}, got {len(chosen)}"
        )

    return chosen


def _destination_path(dst_root: Path, dst_split: str, class_name: str, src_name: str) -> Path:
    dst_dir = dst_root / dst_split / class_name
    dst_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(src_name).stem
    suffix = Path(src_name).suffix or ".jpg"
    candidate = dst_dir / f"forest_fire_{stem}{suffix}"
    if not candidate.exists():
        return candidate

    idx = 2
    while True:
        candidate = dst_dir / f"forest_fire_{stem}_{idx}{suffix}"
        if not candidate.exists():
            return candidate
        idx += 1


def _resize_and_save(src_path: Path, dst_path: Path, size: int) -> None:
    with Image.open(src_path) as img:
        resized = img.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
        resized.save(dst_path, quality=95)


def _destination_targets(dst_root: Path, class_name: str, total: int) -> dict[str, int]:
    counts = {
        split: len(_iter_images(dst_root / split / class_name))
        for split in _DST_SPLITS
    }
    total_existing = sum(counts.values())
    if total_existing <= 0:
        weights = {"train": 0.8, "val": 0.1, "test": 0.1}
        targets = {split: int(weights[split] * int(total)) for split in _DST_SPLITS}
    else:
        targets = {split: 0 for split in _DST_SPLITS}
        remainders: list[tuple[float, str]] = []
        assigned = 0
        for split in _DST_SPLITS:
            exact = (float(counts[split]) / float(total_existing)) * float(total)
            whole = int(exact)
            targets[split] = whole
            assigned += whole
            remainders.append((exact - whole, split))
        leftover = int(total) - assigned
        for _fraction, split in sorted(remainders, key=lambda item: (-item[0], item[1]))[:leftover]:
            targets[split] += 1

    assigned = sum(targets.values())
    if assigned < int(total):
        targets["train"] += int(total) - assigned
    return targets


def _append_samples(
    samples: list[Sample],
    dst_root: Path,
    *,
    class_name: str,
    size: int,
    seed: int,
) -> tuple[int, int, dict[str, int]]:
    written = 0
    skipped = 0
    targets = _destination_targets(dst_root, class_name, len(samples))
    rng = random.Random(int(seed))
    shuffled = list(samples)
    rng.shuffle(shuffled)
    idx = 0
    actual_by_split = {split: 0 for split in _DST_SPLITS}
    for dst_split in _DST_SPLITS:
        for sample in shuffled[idx : idx + targets[dst_split]]:
            dst_path = _destination_path(dst_root, dst_split, class_name, sample.src_path.name)
            try:
                _resize_and_save(sample.src_path, dst_path, size)
                written += 1
                actual_by_split[dst_split] += 1
            except (OSError, UnidentifiedImageError):
                skipped += 1
        idx += targets[dst_split]
    if idx < len(shuffled):
        for sample in shuffled[idx:]:
            dst_path = _destination_path(dst_root, "train", class_name, sample.src_path.name)
            try:
                _resize_and_save(sample.src_path, dst_path, size)
                written += 1
                actual_by_split["train"] += 1
            except (OSError, UnidentifiedImageError):
                skipped += 1
    return written, skipped, actual_by_split


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Append balanced FOREST_FIRE_DATASET images into the 244 wildfire dataset."
    )
    here = Path(__file__).resolve().parent
    ap.add_argument(
        "--src",
        type=Path,
        default=here / "FOREST_FIRE_DATASET",
        help="FOREST_FIRE_DATASET root with train/test splits.",
    )
    ap.add_argument(
        "--dst",
        type=Path,
        default=here / "the_wildfire_dataset_2n_version_244",
        help="Destination wildfire dataset root to append into.",
    )
    ap.add_argument(
        "--size",
        type=int,
        default=244,
        help="Square resize size.",
    )
    ap.add_argument(
        "--fire-total",
        type=int,
        default=3000,
        help="Total fire images to append across source splits.",
    )
    ap.add_argument(
        "--nofire-total",
        type=int,
        default=3000,
        help="Total non-fire images to append across source splits.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used to shuffle candidate files before sampling.",
    )
    args = ap.parse_args()

    src_root = args.src.resolve()
    dst_root = args.dst.resolve()
    size = int(args.size)
    fire_total = int(args.fire_total)
    nofire_total = int(args.nofire_total)
    seed = int(args.seed)

    if not src_root.is_dir():
        raise FileNotFoundError(f"Source root not found: {src_root}")
    if size < 8:
        raise ValueError("--size must be >= 8")
    if fire_total < 0 or nofire_total < 0:
        raise ValueError("--fire-total and --nofire-total must be >= 0")
    for split in _DST_SPLITS:
        for class_name in ("fire", "nofire"):
            class_dir = dst_root / split / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Missing destination class directory: {class_dir}")

    warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)

    positives_by_split, negatives_by_split = _collect_candidates(src_root)
    _shuffle_candidates(positives_by_split, seed=seed)
    _shuffle_candidates(negatives_by_split, seed=seed + 1)
    fire_available = sum(len(positives_by_split[split]) for split in _SRC_SPLITS)
    nofire_available = sum(len(negatives_by_split[split]) for split in _SRC_SPLITS)
    fire_total_effective = min(fire_total, fire_available)
    nofire_total_effective = min(nofire_total, nofire_available)
    selected_fire = _select_proportional(positives_by_split, fire_total, label="fire")
    selected_nofire = _select_proportional(negatives_by_split, nofire_total, label="nofire")

    dst_root.mkdir(parents=True, exist_ok=True)

    fire_written, fire_skipped, fire_by_split = _append_samples(
        selected_fire,
        dst_root,
        class_name="fire",
        size=size,
        seed=seed + 10,
    )
    nofire_written, nofire_skipped, nofire_by_split = _append_samples(
        selected_nofire,
        dst_root,
        class_name="nofire",
        size=size,
        seed=seed + 20,
    )

    print(f"Source: {src_root}")
    print(f"Destination: {dst_root}")
    print(f"Resize target: {size}x{size}")
    print(f"Shuffle seed: {seed}")
    print("Mode: additive copy only (no deletes, no moves, no overwrites)")
    print("Requested totals:")
    print(
        f"  fire requested={fire_total} actual={fire_total_effective} "
        f"targets={_proportional_targets(positives_by_split, fire_total_effective)}"
    )
    print(
        f"  nofire requested={nofire_total} actual={nofire_total_effective} "
        f"targets={_proportional_targets(negatives_by_split, nofire_total_effective)}"
    )
    print("Available candidates:")
    print("  fire=" + str({split: len(positives_by_split[split]) for split in _SRC_SPLITS}))
    print("  nofire=" + str({split: len(negatives_by_split[split]) for split in _SRC_SPLITS}))
    print("Destination write distribution:")
    print(f"  fire -> {fire_by_split}")
    print(f"  nofire -> {nofire_by_split}")
    print("Done.")
    print(f"  fire written={fire_written} skipped={fire_skipped}")
    print(f"  nofire written={nofire_written} skipped={nofire_skipped}")


if __name__ == "__main__":
    main()

"""Append a balanced sample from the wildfire smoke dataset into the 244 dataset.

Source layout:
  data/wildfire smoke/{train,val,test}

Destination layout:
  data/the_wildfire_dataset_2n_version_244/{train,val,test}/{fire,nofire}

Rules:
- Images listed in each split's ``_annotations.csv`` with class ``fire`` or ``smoke``
  are treated as positive and copied into ``fire``.
- Any image not included in that positive set is treated as negative and copied
  into ``nofire``.
- Files are resized to 244x244 RGB and appended into the destination tree.
- Sampling is proportional to the available eligible images in each split.
"""

from __future__ import annotations

import argparse
import csv
import random
import warnings
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_SPLITS = ("train", "val", "test")
_POSITIVE_CLASSES = {"fire", "smoke"}


@dataclass(frozen=True)
class Sample:
    split: str
    src_path: Path


def _iter_images(split_dir: Path) -> list[Path]:
    if not split_dir.is_dir():
        return []
    return [
        p
        for p in split_dir.iterdir()
        if p.is_file() and p.suffix.lower() in _IMG_EXTS and not p.name.startswith("_")
    ]


def _read_positive_names(csv_path: Path) -> set[str]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing annotations csv: {csv_path}")

    positive_names: set[str] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"filename", "class"}
        if not required.issubset(reader.fieldnames or set()):
            raise ValueError(f"CSV missing required columns {required}: {csv_path}")
        for row in reader:
            label = str(row["class"]).strip().lower()
            name = str(row["filename"]).strip()
            if name and label in _POSITIVE_CLASSES:
                positive_names.add(name)
    return positive_names


def _collect_candidates(src_root: Path) -> tuple[dict[str, list[Sample]], dict[str, list[Sample]]]:
    positives: dict[str, list[Sample]] = {split: [] for split in _SPLITS}
    negatives: dict[str, list[Sample]] = {split: [] for split in _SPLITS}

    for split in _SPLITS:
        split_dir = src_root / split
        positive_names = _read_positive_names(split_dir / "_annotations.csv")
        for image_path in _iter_images(split_dir):
            name = image_path.name
            if name in positive_names:
                positives[split].append(Sample(split=split, src_path=image_path))
            else:
                negatives[split].append(Sample(split=split, src_path=image_path))

    return positives, negatives


def _shuffle_candidates(pool_by_split: dict[str, list[Sample]], *, seed: int) -> None:
    rng = random.Random(int(seed))
    for split in _SPLITS:
        rng.shuffle(pool_by_split[split])


def _proportional_targets(pool_by_split: dict[str, list[Sample]], total: int) -> dict[str, int]:
    total_available = sum(len(pool_by_split[split]) for split in _SPLITS)
    if total_available <= 0:
        counts = {split: len(pool_by_split[split]) for split in _SPLITS}
        raise ValueError(f"No eligible images found: {counts}")

    total = min(int(total), int(total_available))

    targets = {split: 0 for split in _SPLITS}
    remainders: list[tuple[float, str]] = []
    assigned = 0
    for split in _SPLITS:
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
    total_available = sum(len(pool_by_split[split]) for split in _SPLITS)
    requested_total = int(total)
    actual_total = min(requested_total, total_available)
    targets = _proportional_targets(pool_by_split, actual_total)
    chosen: list[Sample] = []

    for split in _SPLITS:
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


def _destination_path(dst_root: Path, split: str, class_name: str, src_name: str) -> Path:
    dst_dir = dst_root / split / class_name
    dst_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(src_name).stem
    suffix = Path(src_name).suffix or ".jpg"
    candidate = dst_dir / f"wildfire_smoke_{stem}{suffix}"
    if not candidate.exists():
        return candidate

    idx = 2
    while True:
        candidate = dst_dir / f"wildfire_smoke_{stem}_{idx}{suffix}"
        if not candidate.exists():
            return candidate
        idx += 1


def _resize_and_save(src_path: Path, dst_path: Path, size: int) -> None:
    with Image.open(src_path) as img:
        resized = img.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
        resized.save(dst_path, quality=95)


def _append_samples(samples: list[Sample], dst_root: Path, *, class_name: str, size: int) -> tuple[int, int]:
    written = 0
    skipped = 0
    for sample in samples:
        dst_path = _destination_path(dst_root, sample.split, class_name, sample.src_path.name)
        try:
            _resize_and_save(sample.src_path, dst_path, size)
            written += 1
        except (OSError, UnidentifiedImageError):
            skipped += 1
    return written, skipped


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Append balanced wildfire smoke images into the 244 wildfire dataset."
    )
    here = Path(__file__).resolve().parent
    ap.add_argument(
        "--src",
        type=Path,
        default=here / "wildfire smoke",
        help="Wildfire smoke source root with train/val/test splits.",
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
        default=1000,
        help="Total fire/smoke images to append across all splits.",
    )
    ap.add_argument(
        "--nofire-total",
        type=int,
        default=1000,
        help="Total non-annotated images to append across all splits as nofire.",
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

    # This preprocessing runs on trusted local data and may touch large images.
    warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)

    positives_by_split, negatives_by_split = _collect_candidates(src_root)
    _shuffle_candidates(positives_by_split, seed=seed)
    _shuffle_candidates(negatives_by_split, seed=seed + 1)
    fire_available = sum(len(positives_by_split[split]) for split in _SPLITS)
    nofire_available = sum(len(negatives_by_split[split]) for split in _SPLITS)
    fire_total_effective = min(fire_total, fire_available)
    nofire_total_effective = min(nofire_total, nofire_available)
    selected_fire = _select_proportional(positives_by_split, fire_total, label="fire/smoke")
    selected_nofire = _select_proportional(negatives_by_split, nofire_total, label="nofire")

    dst_root.mkdir(parents=True, exist_ok=True)

    fire_written, fire_skipped = _append_samples(
        selected_fire,
        dst_root,
        class_name="fire",
        size=size,
    )
    nofire_written, nofire_skipped = _append_samples(
        selected_nofire,
        dst_root,
        class_name="nofire",
        size=size,
    )

    print(f"Source: {src_root}")
    print(f"Destination: {dst_root}")
    print(f"Resize target: {size}x{size}")
    print(f"Shuffle seed: {seed}")
    print("Requested totals:")
    print(
        f"  fire/smoke requested={fire_total} actual={fire_total_effective} "
        f"targets={_proportional_targets(positives_by_split, fire_total_effective)}"
    )
    print(
        f"  nofire requested={nofire_total} actual={nofire_total_effective} "
        f"targets={_proportional_targets(negatives_by_split, nofire_total_effective)}"
    )
    print("Available candidates:")
    print(
        "  fire/smoke="
        + str({split: len(positives_by_split[split]) for split in _SPLITS})
    )
    print(
        "  nofire="
        + str({split: len(negatives_by_split[split]) for split in _SPLITS})
    )
    print("Done.")
    print(f"  fire/smoke written={fire_written} skipped={fire_skipped}")
    print(f"  nofire written={nofire_written} skipped={nofire_skipped}")


if __name__ == "__main__":
    main()

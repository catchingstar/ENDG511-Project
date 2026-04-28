"""Create a resized copy of the wildfire dataset with identical structure.

Source layout (default):
  data/the_wildfire_dataset_2n_version/{train,val,test}/{fire,nofire}

Output layout (default):
  data/the_wildfire_dataset_2n_version_244/{train,val,test}/{fire,nofire}
"""

from __future__ import annotations

import argparse
import shutil
import warnings
from pathlib import Path

from PIL import Image, UnidentifiedImageError

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _list_images(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _IMG_EXTS
    )


def _resize_and_copy(
    *,
    src_root: Path,
    out_root: Path,
    output_size: int,
) -> tuple[int, int]:
    images = _list_images(src_root)
    if not images:
        raise FileNotFoundError(f"No images found under {src_root}")

    written = 0
    skipped = 0
    total = len(images)
    for i, src in enumerate(images, start=1):
        if i == 1 or i % 250 == 0 or i == total:
            print(f"Processing {i}/{total} ...")
        rel = src.relative_to(src_root)
        dst = out_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            with Image.open(src) as img:
                resized = img.convert("RGB").resize(
                    (output_size, output_size), Image.Resampling.LANCZOS
                )
                resized.save(dst, quality=95)
            written += 1
        except (OSError, UnidentifiedImageError):
            skipped += 1
    return written, skipped


def main() -> None:
    ap = argparse.ArgumentParser(description="Resize wildfire dataset to fixed square size.")
    here = Path(__file__).resolve().parent
    ap.add_argument(
        "--src",
        type=Path,
        default=here / "the_wildfire_dataset_2n_version",
        help="Source dataset root.",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=here / "the_wildfire_dataset_2n_version_244",
        help="Output dataset root.",
    )
    ap.add_argument(
        "--size",
        type=int,
        default=244,
        help="Output image size (square).",
    )
    ap.add_argument(
        "--clean-out",
        action="store_false",
        help="Delete output directory before writing.",
    )
    args = ap.parse_args()

    src = args.src.resolve()
    out = args.out.resolve()

    if not src.is_dir():
        raise FileNotFoundError(f"Source dataset root not found: {src}")
    if args.size < 8:
        raise ValueError("--size must be >= 8")

    print(f"Source: {src}")
    print(f"Output: {out}")
    print(f"Resize target: {args.size}x{args.size}")
    # This dataset contains a few very large images; suppress Pillow's
    # decompression-bomb warning for this trusted local preprocessing run.
    warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)

    if args.clean_out and out.is_dir():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    written, skipped = _resize_and_copy(src_root=src, out_root=out, output_size=int(args.size))
    print(f"Done. written={written} skipped={skipped}")


if __name__ == "__main__":
    main()

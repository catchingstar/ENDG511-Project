"""Dataset-specific loaders and shared transforms for wildfire experiments."""

from __future__ import annotations

import io
import random
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DATASET_NAME = "the_wildfire_dataset_2n_version_244"
CLASS_TO_LABEL = {"nofire": 0, "fire": 1}

__all__ = [
    "PathDataset",
    "RandomJPEGCompression",
    "default_dataset_root",
    "fine_class_from_path",
    "make_eval_transform",
    "make_jpeg_compression_transform",
    "make_loaders",
    "make_subsampled_eval_loader",
    "make_train_transform",
]


class PathDataset(Dataset):
    """Load one image at a time from a fixed path list."""

    __slots__ = ("paths", "labels", "transform")

    def __init__(self, paths: list[Path], labels: list[int], transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        path = self.paths[i]
        with Image.open(path) as img:
            return self.transform(img.convert("RGB")), self.labels[i]


class RandomJPEGCompression:
    """Re-encode an RGB PIL image as JPEG to simulate web/video compression."""

    def __init__(self, p: float = 0.12, quality_range: tuple[int, int] = (40, 85)):
        self.p = float(p)
        self.quality_range = (int(quality_range[0]), int(quality_range[1]))

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        quality = random.randint(self.quality_range[0], self.quality_range[1])
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        out = Image.open(buf).convert("RGB")
        out.load()
        return out


class EdgeBiasedResizedCrop:
    """Crop near edges/corners some of the time to preserve edge fire cases."""

    def __init__(
        self,
        *,
        size: int,
        edge_prob: float = 0.4,
        scale: tuple[float, float] = (0.9, 1.0),
        ratio: tuple[float, float] = (0.9, 1.1),
    ):
        self.size = int(size)
        self.edge_prob = float(edge_prob)
        self.scale = (float(scale[0]), float(scale[1]))
        self.ratio = (float(ratio[0]), float(ratio[1]))
        self.center_crop = T.RandomResizedCrop(
            size=(self.size, self.size),
            scale=self.scale,
            ratio=self.ratio,
        )
        self.edge_crop = T.RandomResizedCrop(
            size=(self.size, self.size),
            scale=self.scale,
            ratio=self.ratio,
        )

    def _edge_like_crop(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        area = float(w * h)
        target_area = random.uniform(self.scale[0], self.scale[1]) * area
        aspect_ratio = random.uniform(self.ratio[0], self.ratio[1])

        crop_w = int(round((target_area * aspect_ratio) ** 0.5))
        crop_h = int(round((target_area / max(aspect_ratio, 1e-8)) ** 0.5))
        crop_w = max(1, min(crop_w, w))
        crop_h = max(1, min(crop_h, h))
        if crop_w >= w and crop_h >= h:
            return T.functional.resize(
                img, (self.size, self.size), interpolation=T.InterpolationMode.BILINEAR
            )

        max_i = max(0, h - crop_h)
        max_j = max(0, w - crop_w)

        top_choices = [0, max_i]
        left_choices = [0, max_j]
        if max_i > 0:
            top_choices.append(random.randint(0, max_i))
        if max_j > 0:
            left_choices.append(random.randint(0, max_j))

        i = random.choice(top_choices)
        j = random.choice(left_choices)
        return T.functional.resized_crop(
            img,
            top=i,
            left=j,
            height=crop_h,
            width=crop_w,
            size=(self.size, self.size),
            interpolation=T.InterpolationMode.BILINEAR,
        )

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.edge_prob:
            return self._edge_like_crop(img)
        return self.center_crop(img)


class RandomDownUpScale:
    """Downscale then upscale to mimic tiny distant smoke/fire details."""

    def __init__(self, p: float = 0.3, downscale_range: tuple[float, float] = (0.45, 0.8)):
        self.p = float(p)
        self.downscale_range = (float(downscale_range[0]), float(downscale_range[1]))

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        w, h = img.size
        if w <= 4 or h <= 4:
            return img
        sf = random.uniform(self.downscale_range[0], self.downscale_range[1])
        nw = max(4, int(round(w * sf)))
        nh = max(4, int(round(h * sf)))
        interp_down = random.choice([T.InterpolationMode.BILINEAR, T.InterpolationMode.BICUBIC])
        interp_up = random.choice([T.InterpolationMode.BILINEAR, T.InterpolationMode.BICUBIC])
        out = T.functional.resize(img, (nh, nw), interpolation=interp_down)
        out = T.functional.resize(out, (h, w), interpolation=interp_up)
        return out


class RandomLowLight:
    """Darken images to improve robustness to dusk/night/underexposed footage."""

    def __init__(
        self,
        p: float = 0.35,
        brightness_range: tuple[float, float] = (0.35, 0.75),
        gamma_range: tuple[float, float] = (1.1, 1.8),
    ):
        self.p = float(p)
        self.brightness_range = (float(brightness_range[0]), float(brightness_range[1]))
        self.gamma_range = (float(gamma_range[0]), float(gamma_range[1]))

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        b = random.uniform(self.brightness_range[0], self.brightness_range[1])
        g = random.uniform(self.gamma_range[0], self.gamma_range[1])
        out = T.functional.adjust_brightness(img, b)
        out = T.functional.adjust_gamma(out, gamma=g, gain=1.0)
        return out


def fine_class_from_path(path: Path) -> int:
    """3-way report label: 0 clear, 1 smoke, 2 fire/other hazard."""
    blob = str(path).lower()
    if "nofire" in blob:
        return 0
    if "smoke" in blob:
        return 1
    return 2


def make_jpeg_compression_transform(
    *,
    p: float = 0.12,
    quality_range: tuple[int, int] = (40, 85),
) -> RandomJPEGCompression:
    return RandomJPEGCompression(p=p, quality_range=quality_range)


def default_dataset_root(path: str | Path | None = None) -> Path:
    root = Path(path).resolve() if path is not None else Path(__file__).resolve().parent / DATASET_NAME
    if root.name.lower() != DATASET_NAME:
        raise ValueError(f"This loader only supports `{DATASET_NAME}`, got: {root}")
    for split in ("train", "val", "test"):
        split_dir = root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing split directory: {split_dir}")
        for class_name in CLASS_TO_LABEL:
            class_dir = split_dir / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Missing class directory: {class_dir}")
    return root


def make_train_transform(*, input_size: int = 224) -> T.Compose:
    """Shared offline train transform with mild video-robust augmentation."""
    return T.Compose(
        [
            EdgeBiasedResizedCrop(
                size=input_size,
                edge_prob=0.4,
                scale=(0.95, 1.0),
                ratio=(0.9, 1.1),
            ),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomAffine(
                degrees=0,
                translate=(0.06, 0.06),
                scale=(0.92, 1.08),
            ),
            T.RandomRotation(
                degrees=6,
            ),
            T.RandomPerspective(distortion_scale=0.05, p=0.04),
            RandomLowLight(p=0.35, brightness_range=(0.35, 0.75), gamma_range=(1.1, 1.8)),
            T.ColorJitter(brightness=0.15, contrast=0.2, saturation=0.15, hue=0.02),
            T.RandomAutocontrast(p=0.15),
            RandomDownUpScale(p=0.25, downscale_range=(0.5, 0.9)),
            make_jpeg_compression_transform(p=0.08, quality_range=(55, 90)),
            T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.08),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def make_eval_transform(*, input_size: int = 224) -> T.Compose:
    """Deterministic eval transform shared by val/test/calibration plots."""
    return T.Compose(
        [
            T.Resize((input_size, input_size), interpolation=T.InterpolationMode.BILINEAR),
            # make_jpeg_compression_transform(p=1.0, quality_range=(92, 92)),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def make_loaders(
    path: str | Path | None = None,
    *,
    batch_size: int = 8,
    num_workers: int = 0,
    input_size: int = 224,
    train_transform=None,
    eval_transform=None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    root = default_dataset_root(path)
    train_transform = train_transform or make_train_transform(input_size=input_size)
    eval_transform = eval_transform or make_eval_transform(input_size=input_size)

    split_samples: dict[str, tuple[list[Path], list[int]]] = {}
    for split in ("train", "val", "test"):
        paths: list[Path] = []
        labels: list[int] = []
        for class_name, label in CLASS_TO_LABEL.items():
            class_dir = root / split / class_name
            class_paths = sorted(
                p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
            if not class_paths:
                raise FileNotFoundError(f"No images found under {class_dir}")
            paths.extend(class_paths)
            labels.extend([label] * len(class_paths))
        split_samples[split] = (paths, labels)

    train_ds = PathDataset(*split_samples["train"], train_transform)
    val_ds = PathDataset(*split_samples["val"], eval_transform)
    test_ds = PathDataset(*split_samples["test"], eval_transform)
    train_labels = split_samples["train"][1]
    class_counts: dict[int, int] = {}
    for y in train_labels:
        class_counts[y] = class_counts.get(y, 0) + 1
    sample_weights = [1.0 / float(class_counts[y]) for y in train_labels]
    train_sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True, 
    )

    return (
        DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=False,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=False,
            persistent_workers=False,
        ),
        DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=False,
            persistent_workers=False,
        ),
        DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=False,
            persistent_workers=False,
        ),
    )


def make_subsampled_eval_loader(
    loader: DataLoader,
    *,
    fraction: float = 1.0,
    seed: int = 42,
) -> tuple[DataLoader, int]:
    """
    Return a deterministic subset eval loader at ``fraction`` of dataset size.

    Keeps batch size/worker/pinning settings from the source loader.
    """
    if fraction >= 1.0:
        return loader, len(loader.dataset)
    if fraction <= 0.0:
        raise ValueError("fraction must be > 0.")
    n_total = len(loader.dataset)
    n_keep = max(1, int(round(float(fraction) * float(n_total))))
    g = torch.Generator()
    g.manual_seed(int(seed))
    perm = torch.randperm(n_total, generator=g).tolist()
    idx = perm[:n_keep]
    subset = Subset(loader.dataset, idx)
    sub_loader = DataLoader(
        subset,
        batch_size=loader.batch_size,
        shuffle=False,
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
        persistent_workers=loader.persistent_workers,
    )
    return sub_loader, n_keep

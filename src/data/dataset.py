"""
dataset.py

PyTorch dataset over the MVTec AD index (`src/data/mvtec_index.py`).

Preprocessing follows the PatchCore protocol: resize to `resize` x `resize`,
centre-crop to `crop` x `crop`, ImageNet normalisation. Grayscale categories
(`screw`) are replicated to three channels for the ImageNet backbone. Masks get
the same geometric transform with nearest-neighbour resampling.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data.mvtec_index import build_category_index

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _resize_crop(im: Image.Image, resize: int, crop: int, resample) -> Image.Image:
    im = im.resize((resize, resize), resample)
    off = (resize - crop) // 2
    return im.crop((off, off, off + crop, off + crop))


def load_image(path: str, resize: int = 256, crop: int = 224) -> torch.Tensor:
    """Image -> normalised float tensor [3, crop, crop]."""
    with Image.open(path) as im:
        im = _resize_crop(im.convert("RGB"), resize, crop, Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def load_mask(path: str | None, resize: int = 256, crop: int = 224) -> torch.Tensor:
    """Mask -> binary float tensor [1, crop, crop]; all zeros when `path` is None."""
    if path is None or (isinstance(path, float) and np.isnan(path)):
        return torch.zeros(1, crop, crop)
    with Image.open(path) as m:
        m = _resize_crop(m.convert("L"), resize, crop, Image.NEAREST)
        arr = (np.asarray(m) > 127).astype(np.float32)
    return torch.from_numpy(arr)[None]


def denormalize(img: torch.Tensor) -> np.ndarray:
    """Normalised tensor [3, H, W] -> uint8-range float array [H, W, 3] in [0, 1]."""
    arr = img.detach().cpu().numpy().transpose(1, 2, 0)
    return np.clip(arr * IMAGENET_STD + IMAGENET_MEAN, 0.0, 1.0)


class MVTecDataset(Dataset):
    """One split of one MVTec AD category.

    Each item is a dict with keys: image [3,H,W], mask [1,H,W], label (0/1),
    defect_type (str), image_path (str), idx (int).
    """

    def __init__(
        self,
        root: str | Path,
        category: str,
        split: str = "train",
        resize: int = 256,
        crop: int = 224,
        index: pd.DataFrame | None = None,
        subset: Sequence[int] | None = None,
    ):
        if split not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")
        full = index if index is not None else build_category_index(root, category)
        df = full[(full["category"] == category) & (full["split"] == split)]
        df = df.reset_index(drop=True)
        if subset is not None:
            df = df.iloc[list(subset)].reset_index(drop=True)
        self.df = df
        self.category, self.split = category, split
        self.resize, self.crop = resize, crop

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        r = self.df.iloc[i]
        return {
            "image": load_image(r["image_path"], self.resize, self.crop),
            "mask": load_mask(r["mask_path"], self.resize, self.crop),
            "label": int(r["label"]),
            "defect_type": r["defect_type"],
            "image_path": r["image_path"],
            "idx": i,
        }

    @property
    def labels(self) -> np.ndarray:
        return self.df["label"].to_numpy()

    @property
    def defect_types(self) -> np.ndarray:
        return self.df["defect_type"].to_numpy()


def make_loader(ds: Dataset, batch_size: int = 16, num_workers: int = 0) -> DataLoader:
    """Deterministic (unshuffled) loader; PatchCore/PaDiM need no shuffling."""
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

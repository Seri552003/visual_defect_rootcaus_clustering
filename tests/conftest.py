"""Shared fixtures: a tiny synthetic dataset laid out exactly like MVTec AD."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

# category -> (n_train_good, n_test_good, {defect_type: n_images}, image mode)
SYNTHETIC_SPEC = {
    "screw": (4, 2, {"scratch_head": 2, "thread_top": 3}, "L"),
    "tile": (3, 2, {"crack": 2, "oil": 1}, "RGB"),
}
IMG_SIZE = 32


def _write_image(path: Path, mode: str, rng: np.random.Generator) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    shape = (IMG_SIZE, IMG_SIZE) if mode == "L" else (IMG_SIZE, IMG_SIZE, 3)
    Image.fromarray(rng.integers(0, 256, size=shape, dtype=np.uint8), mode=mode).save(path)


def _write_mask(path: Path, n_blobs: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    for b in range(n_blobs):
        y = 2 + 10 * b
        mask[y : y + 4, 4:12] = 255  # 4x8 = 32 px per blob
    Image.fromarray(mask, mode="L").save(path)


def make_fake_mvtec(root: Path, spec: dict = SYNTHETIC_SPEC) -> Path:
    rng = np.random.default_rng(0)
    for cat, (n_train, n_test_good, defects, mode) in spec.items():
        base = root / cat
        for i in range(n_train):
            _write_image(base / "train" / "good" / f"{i:03d}.png", mode, rng)
        for i in range(n_test_good):
            _write_image(base / "test" / "good" / f"{i:03d}.png", mode, rng)
        for dtype, n in defects.items():
            for i in range(n):
                _write_image(base / "test" / dtype / f"{i:03d}.png", mode, rng)
                _write_mask(base / "ground_truth" / dtype / f"{i:03d}_mask.png", n_blobs=1 + i % 2)
    return root


@pytest.fixture
def fake_mvtec(tmp_path: Path) -> Path:
    return make_fake_mvtec(tmp_path / "mvtec_ad")


# --------------------------------------------------------------------------- #
# Structured synthetic data for end-to-end pipeline tests: defects are visible
# and each subtype has a distinct appearance, so detection and clustering have
# real signal to find.
# --------------------------------------------------------------------------- #
def _normal_texture(size: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size] / size
    base = 0.5 + 0.15 * np.sin(8 * np.pi * xx) * np.cos(6 * np.pi * yy)
    img = base[..., None] + rng.normal(0, 0.02, (size, size, 3))
    return np.clip(img, 0, 1)


def _defect(kind: str, size: int, rng: np.random.Generator):
    img = _normal_texture(size, rng)
    mask = np.zeros((size, size), bool)
    cy, cx = rng.integers(size // 4, 3 * size // 4, 2)
    yy, xx = np.mgrid[0:size, 0:size]
    if kind == "spot":  # bright disc
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 < (size // 8) ** 2
        img[mask] = [1.0, 1.0, 1.0]
    elif kind == "scratch":  # dark horizontal line
        mask[cy : cy + 3, size // 6 : 5 * size // 6] = True
        img[mask] = [0.0, 0.0, 0.0]
    elif kind == "stain":  # red square
        r = size // 8
        mask[cy - r : cy + r, cx - r : cx + r] = True
        img[mask] = [0.9, 0.1, 0.1]
    return img, mask


def make_structured_mvtec(
    root: Path,
    categories=("cat_a", "cat_b", "cat_c"),
    kinds=("spot", "scratch", "stain"),
    n_train: int = 12,
    n_good: int = 6,
    n_per_type: int = 6,
    size: int = 64,
    seed: int = 0,
) -> Path:
    rng = np.random.default_rng(seed)

    def save(arr, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(path)

    for cat in categories:
        base = root / cat
        for i in range(n_train):
            save(_normal_texture(size, rng), base / "train" / "good" / f"{i:03d}.png")
        for i in range(n_good):
            save(_normal_texture(size, rng), base / "test" / "good" / f"{i:03d}.png")
        for kind in kinds:
            for i in range(n_per_type):
                img, mask = _defect(kind, size, rng)
                save(img, base / "test" / kind / f"{i:03d}.png")
                m = (mask * 255).astype(np.uint8)
                p = base / "ground_truth" / kind / f"{i:03d}_mask.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(m).save(p)
    return root

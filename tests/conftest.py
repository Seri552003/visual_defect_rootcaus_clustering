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

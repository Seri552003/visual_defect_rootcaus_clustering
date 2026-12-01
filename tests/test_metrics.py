"""Tests for detection metrics and threshold / operating-point analysis."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import aupro, image_auroc, pixel_auroc
from src.evaluation.threshold_analysis import (
    calibrate_on_normals,
    confusion_at,
    f1_optimal_point,
    pool_operating_points,
    pr_curve,
    select_operating_point,
)


def test_image_auroc_perfect_and_inverted():
    y = np.array([0, 0, 1, 1])
    assert image_auroc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert image_auroc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert np.isnan(image_auroc(np.zeros(3), np.arange(3)))


def test_pixel_auroc():
    masks = np.zeros((2, 8, 8), bool)
    masks[0, 2:4, 2:4] = True
    maps = masks.astype(np.float32) + 0.01 * np.random.default_rng(0).random(masks.shape)
    assert pixel_auroc(masks, maps) == 1.0
    assert np.isnan(pixel_auroc(np.zeros((1, 4, 4), bool), np.zeros((1, 4, 4))))


def test_aupro_perfect_and_chance():
    masks = np.zeros((4, 32, 32), bool)
    masks[0, 2:6, 2:6] = True  # small region
    masks[1, 10:30, 10:30] = True  # large region
    perfect = masks.astype(np.float32)
    assert aupro(masks, perfect) == pytest.approx(1.0, abs=1e-3)
    rng = np.random.default_rng(0)
    big = np.zeros((8, 64, 64), bool)
    big[:4, 10:30, 10:30] = True
    rand = rng.random(big.shape).astype(np.float32)
    # random scores: PRO ~= FPR, so normalised area up to FPR 0.3 ~= 0.15
    assert aupro(big, rand) == pytest.approx(0.15, abs=0.02)


def test_aupro_weights_regions_equally():
    """Missing a small region costs as much PRO as missing a large one."""
    rng = np.random.default_rng(0)
    masks = np.zeros((2, 64, 64), bool)
    masks[0, 0:10, 0:10] = True  # 100 px, missed (random low scores)
    masks[1, 0:30, 0:30] = True  # 900 px, detected
    maps = rng.random(masks.shape).astype(np.float32) * 0.5
    maps[1][masks[1]] = 1.0
    # PRO(f) = (1 + f) / 2  ->  normalised area over [0, 0.3] = 0.575 (vs 1.0 if both found)
    assert aupro(masks, maps) == pytest.approx(0.575, abs=0.02)
    assert pixel_auroc(masks, maps) > 0.9  # pixel AUROC, area-weighted, barely notices it


def test_operating_point_respects_fpr_budget():
    rng = np.random.default_rng(0)
    labels = np.r_[np.zeros(200), np.ones(100)].astype(int)
    scores = np.r_[rng.normal(0, 1, 200), rng.normal(2, 1, 100)]
    op = select_operating_point(labels, scores, 0.05)
    assert op.fpr <= 0.05 + 1e-9
    assert 0.5 < op.recall < 1.0
    # a looser budget can only increase recall
    assert select_operating_point(labels, scores, 0.2).recall >= op.recall
    assert op.tp + op.fn == 100 and op.fp + op.tn == 200


def test_confusion_and_pool():
    labels = np.array([0, 0, 1, 1])
    op = confusion_at(labels, np.array([0.1, 0.6, 0.4, 0.9]), 0.5)
    assert (op.tp, op.fp, op.tn, op.fn) == (1, 1, 1, 1)
    assert op.recall == 0.5 and op.fpr == 0.5 and op.precision == 0.5
    pooled = pool_operating_points([op, confusion_at(labels, np.array([0, 0, 1, 1]), 0.5)])
    assert (pooled.tp, pooled.fp, pooled.tn, pooled.fn) == (3, 1, 3, 1)
    assert pooled.recall == 0.75


def test_select_operating_point_when_nothing_fits_budget():
    labels = np.array([0, 1, 0, 1])
    scores = np.array([0.9, 0.9, 0.9, 0.9])  # ties: any positive threshold flags a good part
    op = select_operating_point(labels, scores, 0.0)
    assert op.fp == 0 and op.tp == 0


def test_calibrate_on_normals():
    normals = np.arange(100, dtype=float)
    t = calibrate_on_normals(normals, 0.05)
    assert t == 95.0
    assert np.mean(normals >= t) <= 0.05 + 0.01
    with pytest.raises(ValueError):
        calibrate_on_normals(np.array([]), 0.05)


def test_pr_curve_and_f1():
    labels = np.array([0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.3, 0.2, 0.8, 0.9])
    pr = pr_curve(labels, scores)
    assert 0 < pr["average_precision"] <= 1
    assert f1_optimal_point(labels, scores).f1 >= 0.8

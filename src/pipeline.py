"""
pipeline.py

Shared plumbing for the experiment entry points: fit a detector for one
category, score its test split and a held-out calibration split of defect-free
training images, and cache both `Prediction`s to disk so clustering, transfer
and reporting never re-run the backbone.

Cache layout: results/cache/<method>/<category>/{test,calib}.npz
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from src.data.dataset import MVTecDataset, make_loader
from src.data.mvtec_index import build_category_index
from src.models.anomaly_detector import Prediction, build_detector
from src.utils.seed import set_seed


def cache_dir(cfg: dict, category: str | None = None) -> Path:
    category = category or cfg["category"]
    return Path(cfg["paths"]["cache"]) / cfg["model"]["method"] / category


def split_train_normals(n: int, calibration_fraction: float, seed: int) -> tuple[list, list]:
    """Seeded split of train/good indices into (memory-bank fit, threshold calibration)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_cal = int(round(n * calibration_fraction))
    if calibration_fraction > 0:
        n_cal = max(1, min(n_cal, n - 1))
    return sorted(perm[n_cal:].tolist()), sorted(perm[:n_cal].tolist())


def run_detection(
    cfg: dict,
    force: bool = False,
    device: str | None = None,
    verbose: bool = True,
) -> tuple[Prediction, Prediction]:
    """Fit + score one category (cached). Returns (test_prediction, calibration_prediction)."""
    category = cfg["category"]
    out = cache_dir(cfg)
    test_path, calib_path = out / "test.npz", out / "calib.npz"
    if not force and test_path.exists() and calib_path.exists():
        try:
            return Prediction.load(test_path), Prediction.load(calib_path)
        except Exception as err:  # unreadable cache (e.g. from an older interrupted run)
            print(f"[{category}] cached predictions unreadable ({err}); recomputing")

    set_seed(cfg.get("seed", 42))
    dcfg = cfg["data"]
    index = build_category_index(dcfg["root"], category)
    n_train = int(((index["category"] == category) & (index["split"] == "train")).sum())
    frac = cfg.get("evaluation", {}).get("calibration_fraction", 0.1)
    fit_idx, cal_idx = split_train_normals(n_train, frac, cfg.get("seed", 42))

    kw = dict(root=dcfg["root"], category=category, resize=dcfg["resize"], crop=dcfg["crop"],
              index=index)  # fmt: skip
    bs, nw = dcfg.get("batch_size", 16), dcfg.get("num_workers", 0)
    fit_loader = make_loader(MVTecDataset(split="train", subset=fit_idx, **kw), bs, nw)
    cal_loader = make_loader(MVTecDataset(split="train", subset=cal_idx, **kw), bs, nw)
    test_loader = make_loader(MVTecDataset(split="test", **kw), bs, nw)

    t0 = time.time()
    detector = build_detector(cfg, device=device)
    detector.fit(fit_loader, verbose=verbose)
    t_fit = time.time() - t0
    test_pred = detector.predict(test_loader, verbose=verbose)
    calib_pred = detector.predict(cal_loader, verbose=verbose)
    t_total = time.time() - t0

    test_pred.save(test_path)
    calib_pred.save(calib_path)
    with open(out / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "category": category,
                "method": cfg["model"]["method"],
                "backbone": cfg["model"]["backbone"],
                "n_fit_normals": len(fit_idx),
                "n_calibration_normals": len(cal_idx),
                "n_test": int(len(test_pred.labels)),
                "fit_seconds": round(t_fit, 1),
                "total_seconds": round(t_total, 1),
                "device": str(detector.device),
                "memory_bank_size": (
                    int(detector.memory_bank.shape[0])
                    if getattr(detector, "memory_bank", None) is not None
                    else None
                ),
            },
            f,
            indent=2,
        )
    return test_pred, calib_pred

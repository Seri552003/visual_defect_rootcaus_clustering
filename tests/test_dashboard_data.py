"""Unit tests for the dashboard exporter helpers."""

from __future__ import annotations

import math

import numpy as np

from src.dashboard_data import _clean, relative_image_name


def test_relative_image_name_handles_both_separators():
    win = r"C:\Users\me\data\mvtec_ad\screw\test\scratch_head\003.png"
    posix = "/home/me/data/mvtec_ad/screw/test/scratch_head/003.png"
    assert relative_image_name(win) == "screw/test/scratch_head/003.png"
    assert relative_image_name(posix) == "screw/test/scratch_head/003.png"


def test_clean_makes_json_safe():
    out = _clean({"a": np.float32(0.5), "b": [np.int64(3), float("nan"), math.inf], 1: None})
    assert out == {"a": 0.5, "b": [3, None, None], "1": None}
    assert type(out["a"]) is float and type(out["b"][0]) is int

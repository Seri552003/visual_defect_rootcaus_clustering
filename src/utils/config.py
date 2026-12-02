"""YAML config loading with single-parent inheritance (`inherit: base_config.yaml`)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into a copy of `base`."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path, overrides: dict | None = None) -> dict[str, Any]:
    """Load a YAML config, resolving `inherit:` relative to the file's directory."""
    path = Path(path)
    if not path.exists() and (CONFIG_DIR / path).exists():
        path = CONFIG_DIR / path
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = deep_merge(load_config(path.parent / parent), cfg)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def category_config(category: str, overrides: dict | None = None) -> dict[str, Any]:
    """Config for one category (`configs/patchcore_<category>.yaml`, else the base config)."""
    path = CONFIG_DIR / f"patchcore_{category}.yaml"
    cfg = load_config(path if path.exists() else CONFIG_DIR / "base_config.yaml", overrides)
    cfg["category"] = category
    return cfg

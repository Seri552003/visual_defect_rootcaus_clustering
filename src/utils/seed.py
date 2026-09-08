"""
seed.py

Global reproducibility helper. Call set_seed() once at the top of any
script/notebook before touching numpy, torch, or Python's random module.
"""

import os
import random

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Seed python, numpy, and torch (if installed) for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # Favor reproducibility over raw speed for benchmark runs.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


if __name__ == "__main__":
    set_seed(42)
    print("Seed set to 42 (python, numpy, torch if available).")

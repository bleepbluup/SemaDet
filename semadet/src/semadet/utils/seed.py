"""Centralized reproducibility helpers."""
from __future__ import annotations

import random

import numpy as np


def set_global_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and (if installed) PyTorch RNGs.

    Called at the start of every CLI script so that dataset generation,
    feature fitting and model training are reproducible given the same
    ``--seed`` argument.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

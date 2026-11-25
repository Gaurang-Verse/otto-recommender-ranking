"""Reproducible random seeding across stdlib ``random`` and numpy."""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Set process-wide seeds. Library/thread nondeterminism may still cause tiny drift;
    this is documented in EVAL.md."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

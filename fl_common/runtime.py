"""Seeding, device selection and round counts."""
import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def rounds(n: int) -> int:
    """Number of epochs / global rounds to run.

    Returns ``n`` unless ``CFL_MAX_ROUNDS`` is set, in which case the smaller of the two.
    Used for quick smoke runs (``CFL_MAX_ROUNDS=2``); the published experiments use ``n``.
    """
    cap = os.environ.get("CFL_MAX_ROUNDS")
    return min(n, int(cap)) if cap else n


def log_round(i: int, total: int, every: int = 10) -> bool:
    """Whether to print progress for round ``i`` (0-based): the first, every ``every``-th and the last."""
    return i == 0 or (i + 1) % every == 0 or i == total - 1

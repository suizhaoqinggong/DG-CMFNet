"""Global random seed management for reproducibility."""

import random

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    """Set global random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic algorithms can hurt performance; enable only if needed.
    # torch.use_deterministic_algorithms(True, warn_only=True)

"""Shared logging and random-seed helpers."""

import logging
import random
from pathlib import Path


def configure_logging(level: str = "INFO", log_file: Path | None = None):
    logger = logging.getLogger("review_risk")
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    handlers = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def seed_everything(seed: int, include_ml: bool = False):
    """ML imports are opt-in. Does not promise bitwise reproducibility.

    Set PYTHONHASHSEED before starting Python if hash order matters.
    """
    random.seed(seed)
    if include_ml:
        import numpy as np
        import torch

        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

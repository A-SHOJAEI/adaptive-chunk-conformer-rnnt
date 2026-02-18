from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch


def set_reproducibility(cfg: dict[str, Any]) -> None:
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    os.environ["PYTHONHASHSEED"] = str(seed)

    if cfg.get("deterministic_algorithms", False):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
        torch.use_deterministic_algorithms(True, warn_only=True)

    torch.backends.cudnn.deterministic = bool(cfg.get("cudnn_deterministic", True))
    torch.backends.cudnn.benchmark = bool(cfg.get("cudnn_benchmark", False))


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

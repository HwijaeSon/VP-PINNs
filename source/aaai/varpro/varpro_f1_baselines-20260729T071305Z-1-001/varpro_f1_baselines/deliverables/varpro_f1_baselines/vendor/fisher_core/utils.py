from __future__ import annotations

from pathlib import Path
import json
import math
import random
import time
from typing import Any, Dict

import numpy as np
import torch

Tensor = torch.Tensor


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_dtype(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "float64":
        return torch.float64
    raise ValueError(f"Unsupported dtype: {name}")


def relative_l2(pred: Tensor, truth: Tensor) -> Tensor:
    denom = torch.linalg.vector_norm(truth).clamp_min(1.0e-12)
    return torch.linalg.vector_norm(pred - truth) / denom


def inverse_softplus(value: float) -> float:
    if value <= 0:
        raise ValueError("inverse_softplus requires a strictly positive value")
    if value > 20:
        return value
    return math.log(math.expm1(value))


def save_json(payload: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class WallTimer:
    def __enter__(self) -> "WallTimer":
        self.start = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.elapsed = time.perf_counter() - self.start

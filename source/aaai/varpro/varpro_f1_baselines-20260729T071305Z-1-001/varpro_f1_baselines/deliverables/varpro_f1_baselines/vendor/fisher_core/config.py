from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Tuple
import json

import torch


@dataclass
class DataConfig:
    seed: int = 1234
    nx: int = 65
    ny: int = 65
    t_final: float = 1.0
    dt: float = 2.0e-3
    n_saved_times: int = 101
    diffusion: float = 1.0e-2
    n_observations: int = 1200
    observation_noise: float = 0.01

    # The truth is generated in the same positive basis used in training.
    n_basis_x: int = 12
    n_basis_y: int = 12
    rbf_width_scale: float = 1.35
    reaction_floor: float = 0.5

    output_path: str = "outputs/data/fisher_kpp_data.npz"


@dataclass
class TrainConfig:
    seed: int = 1234
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: str = "float32"

    # Shared state network for all methods.
    hidden_dims: Tuple[int, ...] = (3, 64, 64, 64, 64, 1)
    epochs: int = 20_000
    learning_rate_state: float = 1.0e-3
    learning_rate_coeff: float = 5.0e-3
    min_learning_rate: float = 1.0e-5

    # Fixed training sets, shared across methods.
    n_pde: int = 4096
    n_ic: int = 1024
    n_bc: int = 1024
    max_observations: int = 1200

    # Loss weights.
    weight_pde: float = 1.0
    weight_obs: float = 20.0
    weight_ic: float = 10.0
    weight_bc: float = 1.0
    smoothness_lambda: float = 1.0e-5

    # Positive fixed basis for r(x,y).
    n_basis_x: int = 12
    n_basis_y: int = 12
    rbf_width_scale: float = 1.35
    reaction_floor: float = 0.5
    initial_reaction: float = 1.0

    # H-PINN and VP-PINN use the same data/IC/BC state warm-up.
    # H-PINN then switches to joint gradient training; VP-PINN switches to NNLS.
    staged_warmup_fraction: float = 0.25

    # VP-PINN CPU NNLS settings.
    nnls_maxiter_factor: int = 20
    vp_solve_every: int = 1

    # Diagnostics and output.
    log_every: int = 100
    print_every: int = 500
    checkpoint_every: int = 5000
    eval_grid_size: int = 81
    output_dir: str = "outputs"

    # Quick verification mode.
    smoke_test: bool = False

    def apply_smoke_test(self) -> "TrainConfig":
        if not self.smoke_test:
            return self
        self.device = "cpu"
        self.hidden_dims = (3, 16, 16, 1)
        self.epochs = 8
        self.n_pde = 64
        self.n_ic = 32
        self.n_bc = 32
        self.max_observations = 64
        self.n_basis_x = 4
        self.n_basis_y = 4
        self.eval_grid_size = 21
        self.log_every = 1
        self.print_every = 1
        self.checkpoint_every = 1000
        return self

    @property
    def staged_warmup_epochs(self) -> int:
        return max(1, int(round(self.epochs * self.staged_warmup_fraction)))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict
import json
import math

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized

from .basis import PositivePartitionRBF2D, make_truth_coefficients
from .config import DataConfig


def initial_condition_numpy(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (
        0.035
        + 0.26 * np.exp(-((x - 0.24) ** 2 + (y - 0.30) ** 2) / 0.018)
        + 0.10 * np.exp(-((x - 0.72) ** 2 + (y - 0.75) ** 2) / 0.028)
    )


def _neumann_laplacian_1d(n: int, h: float) -> sparse.csr_matrix:
    main = -2.0 * np.ones(n)
    off = np.ones(n - 1)
    mat = sparse.diags([off, main, off], [-1, 0, 1], format="lil")
    # Ghost-point reflection: u_{-1}=u_1 and u_n=u_{n-2}.
    mat[0, 0] = -2.0
    mat[0, 1] = 2.0
    mat[-1, -1] = -2.0
    mat[-1, -2] = 2.0
    return (mat.tocsr() / h**2).astype(np.float64)


def solve_fisher_kpp(config: DataConfig) -> Dict[str, np.ndarray]:
    if config.n_saved_times < 2:
        raise ValueError("n_saved_times must be at least 2")
    n_steps_float = config.t_final / config.dt
    n_steps = int(round(n_steps_float))
    if not np.isclose(n_steps * config.dt, config.t_final):
        raise ValueError("t_final must be divisible by dt")

    save_steps = np.linspace(0, n_steps, config.n_saved_times, dtype=int)
    if len(np.unique(save_steps)) != config.n_saved_times:
        raise ValueError("n_saved_times exceeds the available time steps")

    x = np.linspace(0.0, 1.0, config.nx)
    y = np.linspace(0.0, 1.0, config.ny)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    xy = np.column_stack([xx.reshape(-1), yy.reshape(-1)])

    basis = PositivePartitionRBF2D(
        config.n_basis_x,
        config.n_basis_y,
        config.rbf_width_scale,
    )
    c_true = make_truth_coefficients(basis)
    phi = basis.numpy(xy)
    r_true_flat = config.reaction_floor + phi @ c_true
    r_true = r_true_flat.reshape(config.ny, config.nx)

    dx = x[1] - x[0]
    dy = y[1] - y[0]
    lx = _neumann_laplacian_1d(config.nx, dx)
    ly = _neumann_laplacian_1d(config.ny, dy)
    lap = sparse.kron(sparse.eye(config.ny), lx) + sparse.kron(ly, sparse.eye(config.nx))

    identity = sparse.eye(config.nx * config.ny, format="csc")
    implicit_matrix = (identity - config.dt * config.diffusion * lap).tocsc()
    implicit_solve = factorized(implicit_matrix)

    u = initial_condition_numpy(xx, yy).reshape(-1).astype(np.float64)
    snapshots = np.empty((config.n_saved_times, config.ny, config.nx), dtype=np.float64)
    snapshots[0] = u.reshape(config.ny, config.nx)

    next_save = 1
    for step in range(1, n_steps + 1):
        reaction = r_true_flat * u * (1.0 - u)
        u = implicit_solve(u + config.dt * reaction)
        # Numerical safety only; the selected step size should keep the solve in range.
        if not np.all(np.isfinite(u)):
            raise FloatingPointError(f"Non-finite solution at time step {step}")

        if next_save < config.n_saved_times and step == save_steps[next_save]:
            snapshots[next_save] = u.reshape(config.ny, config.nx)
            next_save += 1

    times = save_steps.astype(np.float64) * config.dt
    return {
        "x": x,
        "y": y,
        "t": times,
        "u": snapshots,
        "r_true": r_true,
        "c_true": c_true,
        "basis_centers": basis.centers.detach().cpu().numpy(),
    }


def sample_observations(
    arrays: Dict[str, np.ndarray],
    config: DataConfig,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(config.seed)
    u = arrays["u"]
    t = arrays["t"]
    x = arrays["x"]
    y = arrays["y"]

    # Exclude t=0 because initial-condition points are supplied separately.
    nt, ny, nx = u.shape
    candidate_count = (nt - 1) * ny * nx
    if config.n_observations > candidate_count:
        raise ValueError("n_observations exceeds the available space-time points")

    flat_ids = rng.choice(candidate_count, size=config.n_observations, replace=False)
    local_t = flat_ids // (ny * nx)
    spatial = flat_ids % (ny * nx)
    iy = spatial // nx
    ix = spatial % nx
    it = local_t + 1

    clean = u[it, iy, ix]
    sigma = config.observation_noise * np.std(clean)
    noisy = clean + sigma * rng.standard_normal(clean.shape)

    return {
        "obs_t": t[it],
        "obs_x": x[ix],
        "obs_y": y[iy],
        "obs_u_clean": clean,
        "obs_u": noisy,
        "noise_std": np.asarray(sigma, dtype=np.float64),
    }


def generate_dataset(config: DataConfig) -> Path:
    arrays = solve_fisher_kpp(config)
    arrays.update(sample_observations(arrays, config))
    arrays["config_json"] = np.asarray(json.dumps(asdict(config)))

    output = Path(config.output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    return output


def load_dataset(path: str | Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}

"""Matched VarPro-F1 baseline for inverse Darcy permeability estimation."""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import math

import numpy as np
import torch

from common import (
    mse,
    random_feature_jet,
    random_feature_values,
    random_output_initialization,
    relative_l2,
    run_nonlinear_least_squares,
    save_result_bundle,
    solve_linear_augmented,
    solve_nnls_augmented,
)


def rbf_basis_with_grad(
    xy: np.ndarray,
    n_x: int,
    n_y: int,
    width_scale: float,
):
    gx = np.linspace(0.0, 1.0, n_x)
    gy = np.linspace(0.0, 1.0, n_y)
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    centers = np.column_stack([xx.reshape(-1), yy.reshape(-1)])
    sigma_x = width_scale / (n_x - 1)
    sigma_y = width_scale / (n_y - 1)
    dx = xy[:, 0:1] - centers[:, 0][None, :]
    dy = xy[:, 1:2] - centers[:, 1][None, :]
    raw = np.exp(-0.5 * ((dx / sigma_x) ** 2 + (dy / sigma_y) ** 2))
    raw_x = -(dx / sigma_x**2) * raw
    raw_y = -(dy / sigma_y**2) * raw
    denominator = np.maximum(raw.sum(axis=1, keepdims=True), 1.0e-12)
    denominator_x = raw_x.sum(axis=1, keepdims=True)
    denominator_y = raw_y.sum(axis=1, keepdims=True)
    phi = raw / denominator
    phi_x = (raw_x * denominator - raw * denominator_x) / denominator**2
    phi_y = (raw_y * denominator - raw * denominator_y) / denominator**2
    return phi, phi_x, phi_y, centers


def truth_coefficients(centers: np.ndarray) -> np.ndarray:
    x = centers[:, 0]
    y = centers[:, 1]
    return (
        0.6
        + 2.4 * np.exp(-((x - 0.32) ** 2 + (y - 0.35) ** 2) / 0.035)
        + 1.5 * np.exp(-((x - 0.75) ** 2 + (y - 0.68) ** 2) / 0.050)
    )


def exact_state_and_derivatives(xy: np.ndarray):
    x = xy[:, 0]
    y = xy[:, 1]
    u = np.sin(math.pi * x) * np.sin(math.pi * y)
    u_x = math.pi * np.cos(math.pi * x) * np.sin(math.pi * y)
    u_y = math.pi * np.sin(math.pi * x) * np.cos(math.pi * y)
    laplace_u = -2.0 * math.pi**2 * u
    return u, u_x, u_y, laplace_u


def run(
    *,
    output_dir: str = "outputs/varpro_f1/darcy/seed_42",
    seed: int = 42,
    projection_solver: str = "lstsq",
    smoke_test: bool = False,
    max_nfev: int | None = None,
    verbose: int = 2,
):
    if projection_solver not in {"lstsq", "nnls"}:
        raise ValueError("projection_solver must be 'lstsq' or 'nnls'")
    # Values are copied from the active configuration in vp_darcy(42).ipynb.
    config = {
        "seed": seed,
        "reference_device": "cuda:6",
        "dtype": "float32",
        "hidden_dims": (2, 64, 64, 64, 64, 1),
        "epochs": 400_000,
        "learning_rate": 1.0e-3,
        "n_pde": 4096,
        "n_obs": 256,
        "observation_noise": 0.0,
        "n_basis_x": 8,
        "n_basis_y": 8,
        "rbf_width_scale": 1.5,
        "kappa_floor": 0.5,
        "weight_pde": 1.0,
        "weight_obs": 100.0,
        "ridge": 0.0,
        "nnls_maxiter": None,
        "eval_grid_size": 101,
    }
    if smoke_test:
        config.update({
            "hidden_dims": (2, 16, 16, 1),
            "n_pde": 128,
            "n_obs": 32,
            "n_basis_x": 4,
            "n_basis_y": 4,
            "eval_grid_size": 31,
        })

    seed = int(config["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    dtype = torch.float32
    eps = 1.0e-4
    xy_pde_t = eps + (1.0 - 2.0 * eps) * torch.rand(
        int(config["n_pde"]),
        2,
        dtype=dtype,
    )
    xy_obs_t = torch.rand(int(config["n_obs"]), 2, dtype=dtype)
    xy_pde = xy_pde_t.double().numpy()
    xy_obs = xy_obs_t.double().numpy()

    phi, phi_x, phi_y, centers = rbf_basis_with_grad(
        xy_pde,
        int(config["n_basis_x"]),
        int(config["n_basis_y"]),
        float(config["rbf_width_scale"]),
    )
    c_true = truth_coefficients(centers)
    u_true_pde, u_true_x, u_true_y, u_true_laplace = exact_state_and_derivatives(xy_pde)
    kappa_true = float(config["kappa_floor"]) + phi @ c_true
    kappa_true_x = phi_x @ c_true
    kappa_true_y = phi_y @ c_true
    source = -(
        kappa_true * u_true_laplace
        + kappa_true_x * u_true_x
        + kappa_true_y * u_true_y
    )

    _, state_first, state_second = random_feature_jet(
        xy_pde,
        config["hidden_dims"],
        seed,
        hard_dirichlet_2d=True,
    )
    u_x_features = state_first[:, :, 0]
    u_y_features = state_first[:, :, 1]
    laplace_features = state_second[:, :, 0] + state_second[:, :, 1]
    obs_features = random_feature_values(
        xy_obs,
        config["hidden_dims"],
        seed,
        hard_dirichlet_2d=True,
    )
    obs_target = exact_state_and_derivatives(xy_obs)[0]

    weight_pde = float(config["weight_pde"])
    pde_scale = math.sqrt(weight_pde / len(xy_pde))
    obs_scale = math.sqrt(float(config["weight_obs"]) / len(xy_obs))
    latest_coefficients = np.zeros(phi.shape[1], dtype=np.float64)

    def project(beta: np.ndarray):
        nonlocal latest_coefficients
        u_x = u_x_features @ beta
        u_y = u_y_features @ beta
        laplace_u = laplace_features @ beta
        design = (
            phi * laplace_u[:, None]
            + phi_x * u_x[:, None]
            + phi_y * u_y[:, None]
        )
        target = -float(config["kappa_floor"]) * laplace_u - source
        if projection_solver == "nnls":
            coefficients, augmented_design, augmented_target = solve_nnls_augmented(
                pde_scale * design,
                pde_scale * target,
                ridge=float(config["ridge"]),
                maxiter=(
                    20 * design.shape[1]
                    if config["nnls_maxiter"] is None
                    else int(config["nnls_maxiter"])
                ),
            )
        else:
            coefficients, augmented_design, augmented_target = solve_linear_augmented(
                pde_scale * design,
                pde_scale * target,
                ridge=float(config["ridge"]),
            )
        latest_coefficients = coefficients
        return coefficients, augmented_design, augmented_target

    def residual(beta: np.ndarray) -> np.ndarray:
        coefficients, augmented_design, augmented_target = project(beta)
        pde_residual = augmented_design @ coefficients - augmented_target
        observation_residual = obs_scale * (obs_features @ beta - obs_target)
        return np.concatenate([pde_residual, observation_residual])

    beta0 = random_output_initialization(config["hidden_dims"], seed)
    beta, solver = run_nonlinear_least_squares(
        residual,
        beta0,
        max_nfev=int(config["epochs"]) if max_nfev is None else max_nfev,
        verbose=verbose,
    )
    coefficients, _, _ = project(beta)

    n_eval = int(config["eval_grid_size"])
    axis = np.linspace(0.0, 1.0, n_eval)
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    xy_eval = np.column_stack([xx.reshape(-1), yy.reshape(-1)])
    state_eval = random_feature_values(
        xy_eval,
        config["hidden_dims"],
        seed,
        hard_dirichlet_2d=True,
    )
    u_prediction = state_eval @ beta
    u_truth = exact_state_and_derivatives(xy_eval)[0]
    phi_eval, _, _, _ = rbf_basis_with_grad(
        xy_eval,
        int(config["n_basis_x"]),
        int(config["n_basis_y"]),
        float(config["rbf_width_scale"]),
    )
    k_prediction = float(config["kappa_floor"]) + phi_eval @ coefficients
    k_truth = float(config["kappa_floor"]) + phi_eval @ c_true

    metrics = {
        "method": (
            "VarPro-F1"
            if projection_solver == "lstsq"
            else "VarPro-F1 (NNLS)"
        ),
        "err_u": relative_l2(u_prediction, u_truth),
        "err_k": relative_l2(k_prediction, k_truth),
        "mse_u": mse(u_prediction, u_truth),
        "mse_k": mse(k_prediction, k_truth),
    }
    hyperparameters = dict(config)
    hyperparameters.update({
        "state_representation": (
            "single-domain frozen random-weight tanh network with the original "
            "hard Dirichlet envelope"
        ),
        "state_output_dimension": int(len(beta)),
        "outer_solver": "scipy.optimize.least_squares",
        "inverse_projection_solver": projection_solver,
        "max_nfev": int(config["epochs"]) if max_nfev is None else int(max_nfev),
        "note": (
            "The learning rate is retained for audit but is not used by the "
            "VarPro-F1 NLLSQ outer solve."
        ),
    })
    return save_result_bundle(
        output_dir,
        benchmark="darcy_permeability",
        metrics=metrics,
        hyperparameters=hyperparameters,
        solver=solver,
        beta=beta,
        coefficients=coefficients,
        predictions={
            "xy": xy_eval,
            "u_prediction": u_prediction,
            "u_truth": u_truth,
            "k_prediction": k_prediction,
            "k_truth": k_truth,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--projection-solver",
        choices=("lstsq", "nnls"),
        default="lstsq",
    )
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-nfev", type=int)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    output = run(
        output_dir=(
            args.output_dir
            or f"outputs/varpro_f1/darcy/seed_{args.seed}"
        ),
        seed=args.seed,
        projection_solver=args.projection_solver,
        smoke_test=args.smoke_test,
        max_nfev=args.max_nfev,
        verbose=0 if args.quiet else 2,
    )
    print(f"Saved: {Path(output).resolve()}")


if __name__ == "__main__":
    main()

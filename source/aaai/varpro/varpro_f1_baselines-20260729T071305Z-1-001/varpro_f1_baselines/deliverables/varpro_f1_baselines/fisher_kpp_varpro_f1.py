"""Matched VarPro-F1 baseline for inverse Fisher--KPP reaction recovery."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import argparse
import math

import numpy as np
import torch

from common import (
    mse,
    random_feature_jet,
    random_feature_values,
    relative_l2,
    run_nonlinear_least_squares,
    save_result_bundle,
    solve_linear_augmented,
    solve_nnls_augmented,
)
from vendor.fisher_core.basis import build_first_difference_matrix
from vendor.fisher_core.config import DataConfig, TrainConfig
from vendor.fisher_core.data import generate_dataset
from vendor.fisher_core.training import FisherKPPBenchmark


def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().double().numpy()


def run(
    *,
    output_dir: str = "outputs/varpro_f1/fisher_kpp/seed_43",
    seed: int = 43,
    projection_solver: str = "lstsq",
    smoke_test: bool = False,
    max_nfev: int | None = None,
    verbose: int = 2,
):
    if projection_solver not in {"lstsq", "nnls"}:
        raise ValueError("projection_solver must be 'lstsq' or 'nnls'")
    # Values are copied from the active 8x8, seed-43 notebook cell. DataConfig
    # intentionally retains its original seed=1234, exactly as in that cell.
    output = Path(output_dir)
    data_config = DataConfig(
        n_basis_x=8,
        n_basis_y=8,
        output_path=str(output / "data" / "fisher_kpp_data.npz"),
    )
    train_config = TrainConfig(
        seed=seed,
        device="cpu",
        epochs=400_000,
        n_basis_x=8,
        n_basis_y=8,
        weight_obs=100.0,
        weight_ic=100.0,
        weight_bc=100.0,
        staged_warmup_fraction=0.25,
        vp_solve_every=1,
        output_dir=str(output),
    )

    if smoke_test:
        data_config.nx = 17
        data_config.ny = 17
        data_config.n_saved_times = 11
        data_config.n_observations = 100
        data_config.n_basis_x = 4
        data_config.n_basis_y = 4
        train_config.smoke_test = True
        train_config.apply_smoke_test()

    np.random.seed(train_config.seed)
    torch.manual_seed(train_config.seed)
    data_path = generate_dataset(data_config)
    benchmark = FisherKPPBenchmark(data_path, train_config)
    points = benchmark.training_points

    pde = _to_numpy(points["pde"])
    ic = _to_numpy(points["ic"])
    bc = _to_numpy(points["bc"])
    obs = _to_numpy(points["obs"])
    ic_target = _to_numpy(points["ic_u"]).reshape(-1)
    obs_target = _to_numpy(points["obs_u"]).reshape(-1)
    bc_axis = points["bc_axis"].detach().cpu().numpy()

    input_scale = (2.0 / benchmark.t_final, 2.0, 2.0)
    input_shift = (-1.0, -1.0, -1.0)
    pde_features, pde_first, pde_second = random_feature_jet(
        pde,
        train_config.hidden_dims,
        train_config.seed,
        input_scale=input_scale,
        input_shift=input_shift,
    )
    ic_features = random_feature_values(
        ic,
        train_config.hidden_dims,
        train_config.seed,
        input_scale=input_scale,
        input_shift=input_shift,
    )
    _, bc_first, _ = random_feature_jet(
        bc,
        train_config.hidden_dims,
        train_config.seed,
        input_scale=input_scale,
        input_shift=input_shift,
    )
    bc_operator = np.where(
        (bc_axis == 1).reshape(-1, 1),
        bc_first[:, :, 1],
        bc_first[:, :, 2],
    )
    obs_features = random_feature_values(
        obs,
        train_config.hidden_dims,
        train_config.seed,
        input_scale=input_scale,
        input_shift=input_shift,
    )

    # The attached Fisher implementation explicitly uses a data/IC/BC warm-up.
    # Its exact least-squares endpoint supplies the VarPro-F1 initial beta.
    warmup_operator = np.vstack([
        math.sqrt(train_config.weight_obs / len(obs)) * obs_features,
        math.sqrt(train_config.weight_ic / len(ic)) * ic_features,
        math.sqrt(train_config.weight_bc / len(bc)) * bc_operator,
    ])
    warmup_target = np.concatenate([
        math.sqrt(train_config.weight_obs / len(obs)) * obs_target,
        math.sqrt(train_config.weight_ic / len(ic)) * ic_target,
        np.zeros(len(bc), dtype=np.float64),
    ])
    beta0 = np.linalg.lstsq(warmup_operator, warmup_target, rcond=None)[0]

    phi_pde = benchmark.basis.numpy(pde[:, 1:3])
    smooth_matrix = build_first_difference_matrix(
        train_config.n_basis_x,
        train_config.n_basis_y,
    ).toarray().astype(np.float64)
    pde_scale = math.sqrt(train_config.weight_pde / len(pde))
    obs_scale = math.sqrt(train_config.weight_obs / len(obs))
    ic_scale = math.sqrt(train_config.weight_ic / len(ic))
    bc_scale = math.sqrt(train_config.weight_bc / len(bc))
    latest_coefficients = np.zeros(phi_pde.shape[1], dtype=np.float64)

    def project(beta: np.ndarray):
        nonlocal latest_coefficients
        state = pde_features @ beta
        growth = state * (1.0 - state)
        time_derivative = pde_first[:, :, 0] @ beta
        laplacian = (
            pde_second[:, :, 1] + pde_second[:, :, 2]
        ) @ beta
        target = (
            time_derivative
            - benchmark.diffusion * laplacian
            - train_config.reaction_floor * growth
        )
        design = phi_pde * growth[:, None]
        if projection_solver == "nnls":
            coefficients, augmented_design, augmented_target = solve_nnls_augmented(
                pde_scale * design,
                pde_scale * target,
                regularizer=smooth_matrix,
                regularizer_weight=train_config.smoothness_lambda,
                maxiter=train_config.nnls_maxiter_factor * design.shape[1],
            )
        else:
            coefficients, augmented_design, augmented_target = solve_linear_augmented(
                pde_scale * design,
                pde_scale * target,
                regularizer=smooth_matrix,
                regularizer_weight=train_config.smoothness_lambda,
            )
        latest_coefficients = coefficients
        return coefficients, augmented_design, augmented_target

    def residual(beta: np.ndarray) -> np.ndarray:
        coefficients, augmented_design, augmented_target = project(beta)
        pde_residual = augmented_design @ coefficients - augmented_target
        observation_residual = obs_scale * (obs_features @ beta - obs_target)
        initial_residual = ic_scale * (ic_features @ beta - ic_target)
        boundary_residual = bc_scale * (bc_operator @ beta)
        return np.concatenate([
            pde_residual,
            observation_residual,
            initial_residual,
            boundary_residual,
        ])

    beta, solver = run_nonlinear_least_squares(
        residual,
        beta0,
        max_nfev=(
            train_config.epochs
            if max_nfev is None
            else int(max_nfev)
        ),
        verbose=verbose,
    )
    coefficients, _, _ = project(beta)

    state_eval_txy = _to_numpy(benchmark.state_eval_txy)
    state_eval_features = random_feature_values(
        state_eval_txy,
        train_config.hidden_dims,
        train_config.seed,
        input_scale=input_scale,
        input_shift=input_shift,
    )
    u_prediction = state_eval_features @ beta
    u_truth = _to_numpy(benchmark.state_true_eval).reshape(-1)
    reaction_xy = _to_numpy(benchmark.eval_xy)
    reaction_design = benchmark.basis.numpy(reaction_xy)
    r_prediction = train_config.reaction_floor + reaction_design @ coefficients
    r_truth = _to_numpy(benchmark.r_true_eval).reshape(-1)

    metrics = {
        "method": (
            "VarPro-F1"
            if projection_solver == "lstsq"
            else "VarPro-F1 (NNLS)"
        ),
        "err_u": relative_l2(u_prediction, u_truth),
        "err_r": relative_l2(r_prediction, r_truth),
        "mse_u": mse(u_prediction, u_truth),
        "mse_r": mse(r_prediction, r_truth),
    }
    hyperparameters = {
        "data": asdict(data_config),
        "training": asdict(train_config),
        "reference_device": "cuda:0",
        "execution_device": "cpu",
        "state_representation": (
            "single-domain frozen random-weight tanh network with linear readout"
        ),
        "state_output_dimension": int(len(beta)),
        "outer_solver": "scipy.optimize.least_squares",
        "inverse_projection_solver": projection_solver,
        "max_nfev": (
            train_config.epochs
            if max_nfev is None
            else int(max_nfev)
        ),
        "initialization": (
            "exact weighted least-squares endpoint of the attached "
            "data/IC/BC warm-up objective"
        ),
        "note": (
            "Learning rates, warm-up fraction, and vp_solve_every are retained "
            "for audit. VarPro-F1 uses an NLLSQ outer solve and projects the "
            "reaction coefficients at every residual evaluation."
        ),
    }
    return save_result_bundle(
        output_dir,
        benchmark="fisher_kpp_reaction",
        metrics=metrics,
        hyperparameters=hyperparameters,
        solver=solver,
        beta=beta,
        coefficients=coefficients,
        predictions={
            "state_txy": state_eval_txy,
            "u_prediction": u_prediction,
            "u_truth": u_truth,
            "reaction_xy": reaction_xy,
            "r_prediction": r_prediction,
            "r_truth": r_truth,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
    )
    parser.add_argument("--seed", type=int, default=43)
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
            or f"outputs/varpro_f1/fisher_kpp/seed_{args.seed}"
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

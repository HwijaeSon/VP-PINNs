"""Matched VarPro-F1 baseline for the parabolic inverse-source benchmark."""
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
    ridge_coefficient_map,
    run_nonlinear_least_squares,
    save_result_bundle,
)
from vendor import parabolic_core as original


def run(
    *,
    output_dir: str = "outputs/varpro_f1/parabolic/seed_42",
    seed: int = 42,
    smoke_test: bool = False,
    max_nfev: int | None = None,
    verbose: int = 2,
):
    # Values are copied from vp_parabolic_fixed_basis_5.ipynb.
    config = original.VPConfig(
        seed=seed,
        epochs=400_000,
        lr_u=1.0e-4,
        lr_source_vanilla=1.0e-4,
        n_pde=2048,
        n_ic=512,
        n_bc=1024,
        use_full_observation=True,
        ridge=1.0e-6,
        log_every=25,
        print_every=500,
        plot_every=5000,
        checkpoint_every=5000,
        output_dir="vp_parabolic_results",
        smoke_test=smoke_test,
    )
    max_mode = 5
    if smoke_test:
        config.apply_smoke_test()
        max_mode = 2

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = torch.device("cpu")
    data = original.make_problem_data(config, device)
    train = original.build_training_sets(config, data, device)
    basis = original.SineTensorBasis(max_mode=max_mode).to(dtype=torch.float32)

    pde = train["pde"].cpu().numpy()
    phi_u, dphi_u, d2phi_u = random_feature_jet(
        pde,
        config.hidden_dims_u,
        config.seed,
    )
    state_operator = (
        dphi_u[:, :, 0]
        - d2phi_u[:, :, 1]
        - d2phi_u[:, :, 2]
    )
    with torch.no_grad():
        pde_tensor = train["pde"].to(dtype=torch.float32)
        source_design = (
            original.exact_solution_g(pde_tensor[:, 0]).reshape(-1, 1)
            * basis(pde_tensor[:, 1:3])
        ).cpu().double().numpy()

    coefficient_map = ridge_coefficient_map(
        source_design,
        state_operator,
        config.ridge,
    )
    projected_operator = state_operator - source_design @ coefficient_map

    ic_features = random_feature_values(
        train["ic"].cpu().numpy(),
        config.hidden_dims_u,
        config.seed,
    )
    bc_features = random_feature_values(
        train["bc"].cpu().numpy(),
        config.hidden_dims_u,
        config.seed,
    )
    obs_features = random_feature_values(
        train["obs"].cpu().numpy(),
        config.hidden_dims_u,
        config.seed,
    )
    obs_target = train["u_obs"].cpu().double().numpy().reshape(-1)

    jacobian_blocks = [
        math.sqrt(config.weight_pde / len(pde)) * projected_operator,
        math.sqrt(config.weight_pde * config.ridge) * coefficient_map,
        math.sqrt(config.weight_ic / len(ic_features)) * ic_features,
        math.sqrt(config.weight_bc / len(bc_features)) * bc_features,
        math.sqrt(config.weight_obs / len(obs_features)) * obs_features,
    ]
    jacobian = np.vstack(jacobian_blocks)
    target = np.concatenate([
        np.zeros(jacobian_blocks[0].shape[0]),
        np.zeros(jacobian_blocks[1].shape[0]),
        np.zeros(jacobian_blocks[2].shape[0]),
        np.zeros(jacobian_blocks[3].shape[0]),
        math.sqrt(config.weight_obs / len(obs_features)) * obs_target,
    ])

    def residual(beta: np.ndarray) -> np.ndarray:
        return jacobian @ beta - target

    beta0 = np.zeros(phi_u.shape[1], dtype=np.float64)
    beta, solver = run_nonlinear_least_squares(
        residual,
        beta0,
        jacobian=jacobian,
        max_nfev=config.epochs if max_nfev is None else max_nfev,
        verbose=verbose,
    )
    coefficients = coefficient_map @ beta

    all_txy = data["all_txy"].cpu().numpy()
    state_eval_features = random_feature_values(
        all_txy,
        config.hidden_dims_u,
        config.seed,
    )
    u_prediction = state_eval_features @ beta
    u_truth = data["u_exact_all"].cpu().double().numpy().reshape(-1)

    xy_eval_tensor = data["xy_eval"].to(dtype=torch.float32)
    with torch.no_grad():
        source_eval = basis(xy_eval_tensor).cpu().double().numpy()
    f_prediction = source_eval @ coefficients
    f_truth = data["f_exact_xy"].cpu().double().numpy().reshape(-1)

    final_count = config.nx * config.ny
    metrics = {
        "method": "VarPro-F1",
        "err_u": relative_l2(u_prediction, u_truth),
        "err_u_final": relative_l2(
            u_prediction[-final_count:],
            u_truth[-final_count:],
        ),
        "err_f": relative_l2(f_prediction, f_truth),
        "mse_u": mse(u_prediction, u_truth),
        "mse_f": mse(f_prediction, f_truth),
    }
    hyperparameters = asdict(config)
    hyperparameters.update({
        "source_max_mode": max_mode,
        "state_representation": "single-domain frozen random-weight tanh network",
        "state_output_dimension": int(len(beta)),
        "outer_solver": "scipy.optimize.least_squares",
        "max_nfev": config.epochs if max_nfev is None else int(max_nfev),
        "note": "Learning rates are retained for audit but are not used by VarPro-F1 NLLSQ.",
    })
    return save_result_bundle(
        output_dir,
        benchmark="parabolic_inverse_source",
        metrics=metrics,
        hyperparameters=hyperparameters,
        solver=solver,
        beta=beta,
        coefficients=coefficients,
        predictions={
            "u_prediction": u_prediction,
            "u_truth": u_truth,
            "f_prediction": f_prediction,
            "f_truth": f_truth,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-nfev", type=int)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    output = run(
        output_dir=(
            args.output_dir
            or f"outputs/varpro_f1/parabolic/seed_{args.seed}"
        ),
        seed=args.seed,
        smoke_test=args.smoke_test,
        max_nfev=args.max_nfev,
        verbose=0 if args.quiet else 2,
    )
    print(f"Saved: {Path(output).resolve()}")


if __name__ == "__main__":
    main()

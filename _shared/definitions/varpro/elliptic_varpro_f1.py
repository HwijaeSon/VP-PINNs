"""Matched VarPro-F1 baseline for the elliptic inverse-source benchmark."""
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
from vendor import elliptic_core as original


def run(
    *,
    output_dir: str = "outputs/varpro_f1/elliptic/seed_42",
    seed: int = 42,
    smoke_test: bool = False,
    max_nfev: int | None = None,
    verbose: int = 2,
):
    # Values are copied from vp_elliptic_48basis(42)_obs_neu_k50.ipynb.
    config = original.EllipticVPConfig(
        seed=seed,
        nx=100,
        ny=100,
        weight_pde=1.0,
        weight_bc=1.0,
        weight_obs=100.0,
        hidden_dims_u=(2, 20, 20, 20, 20, 1),
        epochs=400_000,
        lr_u=1.0e-4,
        lr_source_vanilla=1.0e-4,
        n_pde=4096,
        n_bc=1024,
        use_full_observation=True,
        obs_x0=0.25,
        obs_x1=0.75,
        obs_y0=0.50,
        obs_y1=0.75,
        ridge=1.0e-6,
        log_every=25,
        print_every=500,
        plot_every=5000,
        checkpoint_every=5000,
        output_dir="vp_elliptic_42_k50_noise0",
        dtype="float32",
        smoke_test=smoke_test,
    )
    max_mode = 48
    observation_noise = 0.0
    reference_adam_per_ls = 50
    if smoke_test:
        config.apply_smoke_test()
        max_mode = 4

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = torch.device("cpu")
    data = original.make_problem_data(config, device)
    train = original.build_training_sets(config, data, device)
    # The corrected Table 1 comparison uses clean observations. Keep the
    # original corruption formula available, disabled by observation_noise=0.
    if observation_noise > 0.0:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(config.seed)
        scale = train["u_obs"].abs().max()
        noise = torch.randn(
            train["u_obs"].shape,
            generator=generator,
            dtype=train["u_obs"].dtype,
        )
        train["u_obs"] = (
            train["u_obs"] + observation_noise * scale * noise
        ).detach()

    basis = original.SineTensorBasis(max_mode=max_mode).to(dtype=torch.float32)
    pde = train["pde"].cpu().numpy()
    phi_u, dphi_u, d2phi_u = random_feature_jet(
        pde,
        config.hidden_dims_u,
        config.seed,
    )
    x = pde[:, 0]
    y = pde[:, 1]
    coefficient = np.exp(-30.0 * ((x - 0.5) ** 2 + (y - 0.5) ** 2))
    coefficient_x = -60.0 * (x - 0.5) * coefficient
    coefficient_y = -60.0 * (y - 0.5) * coefficient
    state_operator = (
        -coefficient[:, None] * (d2phi_u[:, :, 0] + d2phi_u[:, :, 1])
        -coefficient_x[:, None] * dphi_u[:, :, 0]
        -coefficient_y[:, None] * dphi_u[:, :, 1]
        + coefficient[:, None] * phi_u
    )

    with torch.no_grad():
        source_design = basis(
            train["pde"].to(dtype=torch.float32)
        ).cpu().double().numpy()
    coefficient_map = ridge_coefficient_map(
        source_design,
        state_operator,
        config.ridge,
    )
    projected_operator = state_operator - source_design @ coefficient_map

    _, bc_first, _ = random_feature_jet(
        train["bc"].cpu().numpy(),
        config.hidden_dims_u,
        config.seed,
    )
    normals = train["normals"].cpu().double().numpy()
    boundary_operator = (
        bc_first[:, :, 0] * normals[:, 0:1]
        + bc_first[:, :, 1] * normals[:, 1:2]
    )
    boundary_target = train["u_bc_flux"].cpu().double().numpy().reshape(-1)

    obs_features = random_feature_values(
        train["obs"].cpu().numpy(),
        config.hidden_dims_u,
        config.seed,
    )
    obs_target = train["u_obs"].cpu().double().numpy().reshape(-1)

    jacobian_blocks = [
        math.sqrt(config.weight_pde / len(pde)) * projected_operator,
        math.sqrt(config.weight_pde * config.ridge) * coefficient_map,
        math.sqrt(config.weight_bc / len(boundary_operator)) * boundary_operator,
        math.sqrt(config.weight_obs / len(obs_features)) * obs_features,
    ]
    jacobian = np.vstack(jacobian_blocks)
    target = np.concatenate([
        np.zeros(jacobian_blocks[0].shape[0]),
        np.zeros(jacobian_blocks[1].shape[0]),
        math.sqrt(config.weight_bc / len(boundary_operator)) * boundary_target,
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

    all_xy = data["all_xy"].cpu().numpy()
    state_eval_features = random_feature_values(
        all_xy,
        config.hidden_dims_u,
        config.seed,
    )
    u_prediction = state_eval_features @ beta
    u_truth = data["u_exact_all"].cpu().double().numpy().reshape(-1)
    with torch.no_grad():
        source_eval = basis(
            data["xy_eval"].to(dtype=torch.float32)
        ).cpu().double().numpy()
    f_prediction = source_eval @ coefficients
    f_truth = data["f_exact_xy"].cpu().double().numpy().reshape(-1)

    metrics = {
        "method": "VarPro-F1",
        "err_u": relative_l2(u_prediction, u_truth),
        "err_f": relative_l2(f_prediction, f_truth),
        "mse_u": mse(u_prediction, u_truth),
        "mse_f": mse(f_prediction, f_truth),
    }
    hyperparameters = asdict(config)
    hyperparameters.update({
        "source_max_mode": max_mode,
        "observation_noise": observation_noise,
        "reference_adam_per_ls": reference_adam_per_ls,
        "state_representation": "single-domain frozen random-weight tanh network",
        "state_output_dimension": int(len(beta)),
        "outer_solver": "scipy.optimize.least_squares",
        "max_nfev": config.epochs if max_nfev is None else int(max_nfev),
        "note": (
            "K and learning rates are retained for audit. They do not apply to "
            "the NLLSQ outer solve used by VarPro-F1."
        ),
    })
    return save_result_bundle(
        output_dir,
        benchmark="elliptic_inverse_source",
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
            or f"outputs/varpro_f1/elliptic/seed_{args.seed}"
        ),
        seed=args.seed,
        smoke_test=args.smoke_test,
        max_nfev=args.max_nfev,
        verbose=0 if args.quiet else 2,
    )
    print(f"Saved: {Path(output).resolve()}")


if __name__ == "__main__":
    main()

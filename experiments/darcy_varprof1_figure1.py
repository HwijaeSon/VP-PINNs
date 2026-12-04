#!/usr/bin/env python3
"""One native Darcy VarPro-F1 rerun with shared validation-loss evaluation.

The frozen target, native solver/settings, and seed 100 are retained. Historical
Table 1 artifacts are read-only. This adapter does not launch or resume a queue.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import scipy
import torch
from threadpoolctl import threadpool_limits

from darcy_runner import Target, grid, load_notebook
from rebuttal_varpro import ROOT, VENDOR, load_module

VERSION = "darcy_varprof1_figure1_v1_portable"
FREEZE = ROOT / "configs/frozen_targets.json"
DEFAULT_OUTPUT = ROOT / "outputs/figure1/darcy_varprof1_seed100"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def array_digest(value):
    value = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str(value.dtype).encode())
    h.update(str(value.shape).encode())
    h.update(value.tobytes())
    return h.hexdigest()


def evaluate_native_bundle(module, bundle, truth):
    """Validate reconstruction from saved native weights without optimizing."""
    from common import random_feature_values, relative_l2

    metrics = json.loads((bundle / "metrics.json").read_text())
    config = metrics["hyperparameters"]
    beta = np.load(bundle / "state_output_coefficients.npy")
    coeff = np.load(bundle / "inverse_coefficients.npy")
    with np.load(bundle / "predictions.npz") as saved:
        xy = saved["xy"]
        features = random_feature_values(xy, config["hidden_dims"], config["seed"],
                                         hard_dirichlet_2d=True)
        phi, _, _, _ = module.rbf_basis_with_grad(
            xy, config["n_basis_x"], config["n_basis_y"], config["rbf_width_scale"])
        up = features @ beta
        kp = config["kappa_floor"] + phi @ coeff
        ut = module.exact_state_and_derivatives(xy)[0]
        kt = truth(torch.as_tensor(xy, dtype=torch.float64))[0].numpy().ravel()
        for name, actual in (("u_prediction", up), ("k_prediction", kp),
                             ("u_truth", ut), ("k_truth", kt)):
            np.testing.assert_allclose(actual, saved[name], rtol=1e-11, atol=1e-12)
        eu = relative_l2(up, ut)
        ek = relative_l2(kp, kt)
        np.testing.assert_allclose([eu, ek], [metrics["err_u"], metrics["err_k"]],
                                   rtol=1e-11, atol=1e-14)
    return metrics, beta, coeff, {"saved_predictions_reproduced": True,
        "saved_metric_reproduction": {"err_u": eu, "err_target": ek}}


def common_validation(module, beta, coeff, config, truth, native):
    """Use the same grid coordinates/references as the Darcy accuracy adapters."""
    from common import random_feature_jet, random_feature_values

    # The original neural adapters form these common grids and references in
    # float32. Retain their coordinates, then evaluate native VarPro in float64.
    pde_t = grid(41, torch.float32, "cpu", midpoint=True)
    state_t = grid(101, torch.float32, "cpu")
    with torch.no_grad():
        _, ux_true, uy_true, lap_true = native.exact_state_derivatives(pde_t)
        kt, kxt, kyt = truth(pde_t)
        forcing_t = -(kt * lap_true + kxt * ux_true + kyt * uy_true)
        clean_state_t = native.exact_state(state_t)
    pde = pde_t.double().numpy()
    state = state_t.double().numpy()
    forcing = forcing_t.double().numpy().ravel()
    clean_state = clean_state_t.double().numpy().ravel()
    _, first, second = random_feature_jet(
        pde, config["hidden_dims"], config["seed"], hard_dirichlet_2d=True)
    ux = first[:, :, 0] @ beta
    uy = first[:, :, 1] @ beta
    lap = (second[:, :, 0] + second[:, :, 1]) @ beta
    phi, phix, phiy, _ = module.rbf_basis_with_grad(
        pde, config["n_basis_x"], config["n_basis_y"], config["rbf_width_scale"])
    kappa = config["kappa_floor"] + phi @ coeff
    kx, ky = phix @ coeff, phiy @ coeff
    pde_residual = -(kappa * lap + kx * ux + ky * uy) - forcing
    prediction = random_feature_values(
        state, config["hidden_dims"], config["seed"], hard_dirichlet_2d=True) @ beta
    state_residual = prediction - clean_state
    components = {"pde": float(np.mean(pde_residual**2)),
                  "obs": float(np.mean(state_residual**2))}
    arrays = dict(pde_xy=pde, pde_reference_forcing=forcing,
        pde_residual=pde_residual, pde_predicted_kappa=kappa,
        state_xy=state, state_prediction=prediction, state_truth=clean_state,
        state_residual=state_residual)
    return components, arrays


def run(output, frozen_target=FREEZE, reference=None):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Output must be new and empty; historical results are preserved")
    frozen = json.loads(frozen_target.read_text())
    assert frozen["darcy"]["target"] == "analytic"
    assert frozen["do_not_reselect_from_validation"] is True
    protected_paths = [frozen_target]
    reference_manifest = reference_summary = None
    if reference is not None:
        reference_manifest = json.loads((reference / "manifest.json").read_text())
        reference_summary = json.loads((reference / "summary.json").read_text())
        assert reference_summary["completed"] and reference_summary["seed"] == 100
        assert reference_summary["max_nfev"] == 400000
        assert digest(frozen_target) == reference_manifest["frozen_target_sha256"]
        protected_paths += sorted(p for p in reference.rglob("*") if p.is_file())
    before = {str(p): digest(p) for p in protected_paths}
    # Export adapters have portability-only changes; record their current hashes
    # below instead of requiring a historical workstation's adapter hash.
    native, notebook = load_notebook("vp")
    truth = Target(native, "analytic", 0., 3.)
    assert json.loads(json.dumps(truth.metadata())) == frozen["darcy"]["target_spec"]
    args = SimpleNamespace(problem="darcy", target="analytic", seed=100,
                           noise=0., n_observations=256)
    module, source = load_module(args)
    old_metrics = old_beta = old_coeff = old_check = old_components = None
    if reference is not None:
        old_metrics, old_beta, old_coeff, old_check = evaluate_native_bundle(
            module, reference / "native", truth)
        old_components, _ = common_validation(module, old_beta, old_coeff,
                                              old_metrics["hyperparameters"], truth, native)
    output.mkdir(parents=True, exist_ok=True)
    identity = dict(problem="darcy", method="varprof1", target="analytic", seed=100,
        algorithm_version=VERSION, execution_device="cpu", cpu_threads=1,
        target_spec=frozen["darcy"]["target_spec"], frozen_target_sha256=digest(frozen_target),
        max_nfev=400000, projection_solver="lstsq", noise=0., n_observations=256,
        training_run_count=1,
        reference_summary=str(reference / "summary.json") if reference is not None else None,
        historical_comparison_available=reference is not None)
    manifest = {**identity, "started_at": stamp(), "adapter_sha256": digest(__file__),
        "source_sha256": {str(p.relative_to(ROOT)): digest(p)
            for p in (source, VENDOR / "common.py", notebook,
                      ROOT / "experiments/rebuttal_varpro.py", ROOT / "experiments/darcy_runner.py")},
        "historical_artifacts_before": before, "historical_weights_validation": old_check,
        "historical_common_validation_components": old_components,
        "versions": {"python": sys.version, "numpy": np.__version__,
                     "scipy": scipy.__version__, "torch": torch.__version__},
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "training_protocol": "Existing target-only AST replacement; native run, unconstrained LS projection, SciPy default tolerances and 2-point Jacobian, no budget callback or profiling",
        "evaluation_protocol": "Unweighted PDE MSE on fixed41x41 midpoint grid + clean state MSE on fixed101x101 grid; no coefficient penalty; analytic target and forcing",
        "evaluation_precision": "Shared neural-adapter grid coordinates and reference values generated in float32; native VarPro frozen-feature/derivative/basis calculations evaluated in float64"}
    write_json(output / "manifest.json", manifest)
    write_json(output / "progress.json", {"status": "running", "started_at": stamp()})
    print(json.dumps({"status": "running", **identity}), flush=True)
    start = time.perf_counter()
    # This is the single authorized full run. Native stopping may occur well
    # before the cap. No timing study or additional optimizer run is performed.
    module.run(output_dir=str(output / "native"), seed=100, max_nfev=400000,
               projection_solver="lstsq", smoke_test=False, verbose=0)
    metrics, beta, coeff, check = evaluate_native_bundle(module, output / "native", truth)
    if old_metrics is not None:
        assert metrics["hyperparameters"] == old_metrics["hyperparameters"]
    components, arrays = common_validation(module, beta, coeff,
                                           metrics["hyperparameters"], truth, native)
    np.savez_compressed(output / "common_validation.npz", **arrays)
    comparison = None if reference is None else dict(
        state_coefficients_max_abs_difference=float(np.max(np.abs(beta - old_beta))),
        inverse_coefficients_max_abs_difference=float(np.max(np.abs(coeff - old_coeff))),
        err_u_difference=metrics["err_u"] - reference_summary["err_u"],
        err_target_difference=metrics["err_k"] - reference_summary["err_target"],
        common_validation_component_difference={k: components[k] - old_components[k] for k in components})
    after = {str(p): digest(p) for p in protected_paths}
    assert before == after, "A protected historical artifact changed"
    summary = {**identity, "completed": True, "run_kind": "full_original_budget",
        "is_complete_original_budget": True, "epochs": None,
        "err_u": metrics["err_u"], "err_target": metrics["err_k"],
        "err_target_reference": "Native101x101 uniform grid against analytic frozen permeability",
        "common_validation_pde_mse": components["pde"],
        "common_validation_observation_mse": components["obs"],
        "common_validation_components": components,
        "common_loss_unweighted": sum(components.values()),
        "common_validation_loss_unweighted": sum(components.values()),
        "common_loss": sum(components.values()),
        "common_loss_weights": {"pde": 1., "obs": 1.},
        "common_loss_definition": manifest["evaluation_protocol"],
        "validation_array_sha256": {k: array_digest(v) for k, v in arrays.items()},
        "nfev": metrics["solver"]["nfev"], "njev": metrics["solver"]["njev"],
        "solver_success": metrics["solver"]["success"],
        "solver_message": metrics["solver"]["message"],
        "native_solver_summary": metrics["solver"], "native_hyperparameters": metrics["hyperparameters"],
        "same_run_loss_and_target": True, "native_weights_validation": check,
        "historical_seed100_comparison": comparison,
        "wall_seconds_including_validation": time.perf_counter() - start,
        "finished_at": stamp()}
    write_json(output / "summary.json", summary)
    write_json(output / "preservation_validation.json", {
        "historical_artifacts_unchanged": True, "verified_file_count": len(before),
        "historical_artifacts_after": after})
    manifest["outputs_sha256"] = {str(p.relative_to(output)): digest(p)
        for p in sorted(output.rglob("*")) if p.is_file() and p.name not in ("manifest.json", "progress.json")}
    manifest["status"] = "completed"
    write_json(output / "manifest.json", manifest)
    write_json(output / "progress.json", {"status": "completed", "finished_at": stamp(),
                                          "err_target": summary["err_target"],
                                          "common_loss_unweighted": summary["common_loss_unweighted"]})
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--frozen-target", type=Path, default=FREEZE)
    p.add_argument("--reference", type=Path,
                   help="Optional original run directory including manifest, summary and native arrays")
    args = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args.output, args.frozen_target, args.reference)


if __name__ == "__main__":
    main()

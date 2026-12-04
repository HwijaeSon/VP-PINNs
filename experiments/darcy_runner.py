#!/usr/bin/env python3
"""Run the supplied Darcy notebooks with a replacement manufactured target.

Original files are never edited. Definitions are loaded from their code cells;
only the ground-truth permeability, its forcing, and truth evaluation are
replaced. Original training functions and original active configurations are
used. --epochs is an explicitly labeled timing/development probe.
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import types

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/darcy_mpl")
import numpy as np
import torch
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "source/aaai/darcy"
FILES = {
    "vp": "vp_darcy(42).ipynb",
    "vanilla": "darcy_baseline_vpdata(42).ipynb",
    "100vanilla": "darcy_baseline_vpdata(42).ipynb",
    "hpinn": "darcy_baseline_vpdata(42).ipynb",
    "multiadam": "multiadam_darcy_vp_output_cleared.ipynb",
    "bpn": "bpn_darcy_final.ipynb",
}

# Shared physical target definitions, independent of every fitted basis.
# Entries are (center_x, center_y, amplitude, squared_width_x, squared_width_y).
ANALYTIC_TARGETS = {
    "analytic": ((0.32, 0.35, 0.75, 0.10, 0.13), (0.73, 0.68, 0.55, 0.12, 0.10)),
    "analytic_broad": ((0.32, 0.35, 0.75, 0.14, 0.182), (0.73, 0.68, 0.55, 0.168, 0.14)),
    "analytic_shifted": ((0.38, 0.29, 0.75, 0.10, 0.13), (0.67, 0.74, 0.55, 0.12, 0.10)),
}


def load_notebook(method: str):
    path = SOURCES / FILES[method]
    notebook = json.loads(path.read_text())
    source = "\n\n".join(
        "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
    )
    source = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith(("!", "%")))
    tree = ast.parse(source)
    # Avoid notebook entry points, including BPN's unguarded training call.
    tree.body = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))
                 or (isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) for t in n.targets))]
    module = types.ModuleType("darcy_original_" + method)
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module, path


class Target:
    """Analytic replacement, identical for every method and basis size."""
    def __init__(self, module, name="analytic", amplitude=0.0, frequency=3.0):
        self.module, self.name = module, name
        self.amplitude, self.frequency = amplitude, frequency
        self._cache = {}

    def __call__(self, xy, basis=None, coeff_true=None, kappa_floor=0.5):
        x, y = xy[:, 0:1], xy[:, 1:2]
        if self.name in {"rbf_sine", "original"}:
            key = (str(xy.device), str(xy.dtype))
            if key not in self._cache:
                ref = self.module.PositivePartitionRBF2D(8, 8, 1.5).to(xy)
                coef = self.module.make_true_coefficients(ref, xy.device, xy.dtype).detach()
                self._cache[key] = (ref, coef)
            ref, coef = self._cache[key]
            phi, px, py = ref.forward_with_grad(xy)
            k, kx, ky = 0.5 + phi @ coef, px @ coef, py @ coef
        elif self.name in ANALYTIC_TARGETS:
            k, kx, ky = torch.full_like(x, 1.1), torch.zeros_like(x), torch.zeros_like(x)
            for cx, cy, height, wx, wy in ANALYTIC_TARGETS[self.name]:
                bump = height * torch.exp(-(x-cx).square()/wx-(y-cy).square()/wy)
                k, kx, ky = k+bump, kx-2*(x-cx)/wx*bump, ky-2*(y-cy)/wy*bump
        elif self.name in {"gaussian", "gaussian_wide"}:
            # Continuous counterpart of the original coefficient generating
            # function; its definition has no dependence on the fitted basis.
            widths = (0.035, 0.050) if self.name == "gaussian" else (0.10, 0.12)
            k, kx, ky = torch.full_like(x, 1.1), torch.zeros_like(x), torch.zeros_like(x)
            for cx, cy, height, width in zip((0.32, 0.75), (0.35, 0.68), (2.4, 1.5), widths):
                bump = height * torch.exp(-((x - cx).square() + (y - cy).square()) / width)
                k, kx, ky = k + bump, kx - 2 * (x - cx) / width * bump, ky - 2 * (y - cy) / width * bump
        else:
            raise ValueError(self.name)
        if self.name != "original":
            w = 2 * math.pi * self.frequency
            k = k + self.amplitude * torch.sin(w*x) * torch.sin(w*y)
            kx = kx + self.amplitude*w * torch.cos(w*x) * torch.sin(w*y)
            ky = ky + self.amplitude*w * torch.sin(w*x) * torch.cos(w*y)
        return k, kx, ky

    def metadata(self):
        bumps = ANALYTIC_TARGETS.get(self.name)
        analytic_formula = None if bumps is None else "1.1" + "".join(
            f"+{height}*exp(-(x-{cx})^2/{wx}-(y-{cy})^2/{wy})" for cx,cy,height,wx,wy in bumps)
        return {"name": self.name, "amplitude": self.amplitude, "frequency_cycles": self.frequency,
                "common_truth_reference_basis": "8x8, width_scale=1.5" if self.name in {"rbf_sine", "original"} else None,
                "sine": "amplitude*sin(2*pi*frequency*x)*sin(2*pi*frequency*y)",
                "analytic_formula": analytic_formula,
                "analytic_bumps": bumps,
                "gaussian_formula": "1.1+2.4*exp(-((x-.32)^2+(y-.35)^2)/w1)+1.5*exp(-((x-.75)^2+(y-.68)^2)/w2)" if self.name.startswith("gaussian") else None,
                "gaussian_widths": ([0.035,0.050] if self.name == "gaussian" else [0.10,0.12]) if self.name.startswith("gaussian") else None,
                "state": "sin(pi*x)*sin(pi*y)", "forcing": "-(kappa*laplacian(u)+grad(kappa).grad(u))"}


def grid(n, dtype=torch.float64, device="cpu", midpoint=False):
    axis = (torch.arange(n, dtype=dtype, device=device)+0.5)/n if midpoint else torch.linspace(0, 1, n, dtype=dtype, device=device)
    xx, yy = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((xx.flatten(), yy.flatten()), 1)


def approximation_report(module, target, n_basis=8, nfit=101, ncheck=151):
    with torch.no_grad():
        basis = module.PositivePartitionRBF2D(n_basis, n_basis, 1.5).double()
        xy = grid(nfit)
        phi = basis(xy).numpy()
        truth = target(xy)[0].numpy().ravel()
        c_ls, _, rank, singular = np.linalg.lstsq(phi, truth-0.5, rcond=None)
        c_nnls, _ = nnls(phi, truth-0.5, maxiter=10000)
        check = grid(ncheck, midpoint=True)
        pc = basis(check).numpy()
        kc = target(check)[0].numpy().ravel()
        result = {"basis": f"{n_basis}x{n_basis}", "fit_grid": nfit, "independent_midpoint_grid": ncheck,
                  "unconstrained_relative_l2_fit": float(np.linalg.norm(0.5+phi@c_ls-truth)/np.linalg.norm(truth)),
                  "nnls_relative_l2_fit": float(np.linalg.norm(0.5+phi@c_nnls-truth)/np.linalg.norm(truth)),
                  "unconstrained_relative_l2_check": float(np.linalg.norm(0.5+pc@c_ls-kc)/np.linalg.norm(kc)),
                  "nnls_relative_l2_check": float(np.linalg.norm(0.5+pc@c_nnls-kc)/np.linalg.norm(kc)),
                  "target_min_check": float(kc.min()), "target_max_check": float(kc.max()),
                  "matrix_rank": int(rank), "condition_number": float(singular[0]/singular[-1]),
                  "ls_coeff_min": float(c_ls.min()), "nnls_coeff_min": float(c_nnls.min()),
                  "interpretation": "Discrete quadrature estimates of best approximation; independent-grid residual verifies mismatch beyond fitting nodes."}
        return result


def patch_truth(module, target, method):
    module.exact_permeability_and_grad = target

    def forcing(xy, basis, coeff_true, kappa_floor):
        _, ux, uy, lap = module.exact_state_derivatives(xy)
        k, kx, ky = target(xy)
        return -(k*lap + kx*ux + ky*uy)

    module.exact_forcing = forcing
    if method == "bpn":
        original_setup = module.setup
        def setup(config):
            data, basis, model, coeff_true = original_setup(config)
            data["kappa_true_eval"] = target(data["xy_eval"])[0].detach()
            return data, basis, model, coeff_true
        module.setup = setup
        return

    @torch.no_grad()
    def evaluate(*args):
        if method in {"vanilla", "100vanilla", "hpinn"}:
            model, field, coeff_true, basis, config = args
        else:
            model, basis, coeff, coeff_true, config = args
        n = config.eval_grid_size
        xy = grid(n, coeff_true.dtype, config.device)
        up, ut = model(xy), module.exact_state(xy)
        kp = field.value_only(xy) if method in {"vanilla", "100vanilla", "hpinn"} else config.kappa_floor + basis(xy) @ coeff
        kt = target(xy)[0]
        ru, rk = module.relative_l2(up, ut), module.relative_l2(kp, kt)
        if method in {"vanilla", "100vanilla", "hpinn"}:
            return {"rel_u": float(ru), "rel_kappa": float(rk), "err_u": float((up-ut).square().mean()),
                    "err_k": float((kp-kt).square().mean()),
                    "_fields": tuple(a.reshape(n,n).cpu().numpy() for a in (up,ut,kp,kt))}
        return {"u_pred": up.reshape(n,n).cpu(), "u_true": ut.reshape(n,n).cpu(),
                "kappa_pred": kp.reshape(n,n).cpu(), "kappa_true": kt.reshape(n,n).cpu(),
                "rel_u": ru.cpu(), "rel_kappa": rk.cpu()}
    module.evaluate = evaluate


def write_json(path, data):
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def run_varpro(args, target, report):
    """Original VarPro-F1 script, with its four truth assignments replaced."""
    path = next((ROOT/"source/aaai/varpro").rglob("darcy_varpro_f1.py"))
    sys.path.insert(0, str(path.parent))
    tree = ast.parse(path.read_text())
    class ReplaceTruth(ast.NodeTransformer):
        def visit_Assign(self, node):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                indices = {"kappa_true": 0, "kappa_true_x": 1, "kappa_true_y": 2, "k_truth": 0}
                if name in indices:
                    xy = "xy_eval" if name == "k_truth" else "xy_pde"
                    node.value = ast.parse(f"replacement_truth({xy})[{indices[name]}]", mode="eval").body
            return self.generic_visit(node)
    tree = ast.fix_missing_locations(ReplaceTruth().visit(tree))
    module = types.ModuleType("darcy_original_varpro")
    module.__file__ = str(path)
    def replacement_truth(xy):
        with torch.no_grad():
            return tuple(v.numpy().ravel() for v in target(torch.as_tensor(xy, dtype=torch.float64)))
    module.replacement_truth = replacement_truth
    exec(compile(tree, str(path), "exec"), module.__dict__)
    manifest = {"method": "varpro", "source": str(path.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "target": target.metadata(),
        "run_kind": "full_original_budget" if args.epochs is None else "development_probe",
        "max_nfev": 400000 if args.epochs is None else args.epochs,
        "projection_solver": args.projection_solver,
        "note": "Original CPU SciPy nonlinear least squares and frozen features; its max_nfev is not Adam updates."}
    write_json(args.output/"run_manifest.json", manifest)
    start = time.monotonic()
    module.run(output_dir=str(args.output), seed=args.seed, max_nfev=args.epochs,
               projection_solver=args.projection_solver, verbose=1)
    metrics = json.loads((args.output/"metrics.json").read_text())
    solver = metrics["solver"]
    summary = {"problem": "darcy", "method": "varpro", "seed": args.seed,
        "target": target.metadata(), "err_u": metrics["err_u"], "err_target": metrics["err_k"],
        "epochs": manifest["max_nfev"], "wall_seconds": time.monotonic()-start,
        "run_kind": manifest["run_kind"], "completed": True, "approximation": report,
        "iteration_units": "SciPy least_squares function evaluations (nfev); epochs denotes the budget cap only",
        "max_nfev": manifest["max_nfev"], "nfev": solver["nfev"], "njev": solver["njev"],
        "solver_status": solver["status"], "solver_success": solver["success"], "solver_message": solver["message"]}
    write_json(args.output/"summary.json", summary)
    print("FINAL", json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=list(FILES)+["varpro"], default="vp")
    parser.add_argument("--target", choices=list(ANALYTIC_TARGETS)+["rbf_sine", "gaussian", "gaussian_wide", "original"], default="analytic")
    parser.add_argument("--amplitude", type=float, default=0.0)
    parser.add_argument("--frequency", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", "--output-dir", dest="output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, help="Development/timing probe only; default preserves all 400000 original updates")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--no-plots", action="store_true", help="Disable output images only; training is unchanged")
    parser.add_argument("--projection-solver", choices=["lstsq", "nnls"], default="lstsq", help="Original VarPro-F1 defaults to lstsq")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(args.threads)
    module, source_path = load_notebook("vp" if args.method == "varpro" else args.method)
    target = Target(module, args.target, args.amplitude, args.frequency)
    args.output.mkdir(parents=True, exist_ok=True)
    n_basis = 12 if args.method == "bpn" else 8
    report = approximation_report(module, target, n_basis)
    write_json(args.output / "target.json", {**target.metadata(), "approximation": report})
    print("TARGET", json.dumps(report), flush=True)
    if args.report_only:
        return
    if args.method == "varpro":
        run_varpro(args, target, report)
        return
    patch_truth(module, target, args.method)
    from tqdm.auto import trange
    module.trange = lambda *a, **kw: trange(*a, **{**kw, "mininterval": 30})
    common = dict(seed=args.seed, device=args.device, output_dir=str(args.output))
    if args.method == "bpn":
        config, bpn = module.DarcyConfig(**common), module.BPNConfig()
        if args.epochs is not None:
            # Probe has full model/data but shortened warmup/outer loop.
            bpn.warmup_epochs = min(5000, max(1, args.epochs-50))
            bpn.outer_iters = max(1, (args.epochs-bpn.warmup_epochs)//50)
        configs = {"problem": dataclasses.asdict(config), "bpn": dataclasses.asdict(bpn)}
    else:
        cls = module.BaselineConfig if args.method in {"vanilla", "100vanilla", "hpinn"} else module.DarcyVPConfig if args.method == "vp" else module.DarcyMultiAdamConfig
        config = cls(**common, n_basis_x=8, n_basis_y=8)
        if args.method in {"vanilla", "100vanilla", "hpinn"}:
            config.method, config.kappa_mode = args.method, "nn"
        if args.epochs is not None:
            config.epochs = args.epochs
            if args.method == "hpinn" and args.epochs % config.k_outer:
                raise ValueError("hPINN probe epochs must be divisible by original 20 outer rounds")
        if args.no_plots:
            config.plot_every = 0
        configs = dataclasses.asdict(config)
    metadata = {"method": args.method, "source": str(source_path.relative_to(ROOT)),
                "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "target": target.metadata(), "configuration": configs,
                "run_kind": "full_original_budget" if args.epochs is None else "development_probe",
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "training_code": "Original notebook definitions, no optimizer/network/sampling changes",
                "known_original_differences": ["BPN uses 12x12 basis; VP and MultiAdam active configurations use 8x8.",
                    "NN baselines reset the seed before model construction; VP initializes after sampling.",
                    "Original NN baseline logs evaluate before optimizer.step; final_metrics evaluates after final step."]}
    write_json(args.output / "run_manifest.json", metadata)
    start = time.monotonic()
    latest = {}
    def save_sampling(data):
        arrays = {key: value.detach().cpu().numpy() for key,value in data.items() if key in {"xy_pde","source_pde","xy_obs","u_obs"}}
        np.savez_compressed(args.output/"training_data.npz", **arrays)
        write_json(args.output/"sampling_fingerprints.json", {key: hashlib.sha256(value.tobytes()).hexdigest() for key,value in arrays.items()})
    if hasattr(module, "sample_training_data"):
        original_sample = module.sample_training_data
        def sample_training_data(*a, **kw):
            data = original_sample(*a, **kw)
            save_sampling(data)
            return data
        module.sample_training_data = sample_training_data
    elif args.method == "bpn":
        original_setup = module.setup
        def setup(config):
            result = original_setup(config)
            save_sampling(result[0])
            return result
        module.setup = setup
        original_evaluate = module.evaluate
        calls = [0]
        def bpn_evaluate(*a, **kw):
            metrics = original_evaluate(*a, **kw)
            calls[0] += 1
            write_json(args.output/"status.json", {"epoch": bpn.warmup_epochs + min(calls[0], bpn.outer_iters)*bpn.finetune_epochs,
                "rel_u": metrics["rel_u"], "rel_kappa": metrics["rel_kappa"], "elapsed_seconds": time.monotonic()-start})
            return metrics
        module.evaluate = bpn_evaluate
    if args.method in {"vanilla", "100vanilla", "hpinn"}:
        original_log = module.log_step
        def log_step(logs, *a, **kw):
            old = len(logs["epoch"])
            original_log(logs, *a, **kw)
            if len(logs["epoch"]) != old:
                write_json(args.output/"logs.json", logs)
                write_json(args.output/"status.json", {"epoch": logs["epoch"][-1], "rel_u": logs["rel_u"][-1],
                    "rel_kappa": logs["rel_kappa"][-1], "elapsed_seconds": time.monotonic()-start})
        module.log_step = log_step
        original_build = module.build_models
        def build_models(config, basis):
            result = original_build(config, basis)
            latest.update(model=result[0], field=result[1], basis=basis)
            return result
        module.build_models = build_models
        logs = module.run_one(config)
        coeff_true = module.make_true_coefficients(latest["basis"], config.device, module.torch_dtype(config.dtype))
        final = module.evaluate(latest["model"], latest["field"], coeff_true, latest["basis"], config)
        fields = final.pop("_fields")
        np.savez_compressed(args.output/"predictions.npz", u_prediction=fields[0], u_truth=fields[1], k_prediction=fields[2], k_truth=fields[3])
    elif args.method == "bpn":
        logs, model, basis, coeff, coeff_true, data = module.train_bpn(config, bpn, verbose=True)
        final = module.evaluate(model, basis, coeff, data, config)
        with torch.no_grad():
            np.savez_compressed(args.output/"predictions.npz", xy=data["xy_eval"].cpu(),
                u_prediction=model(data["xy_eval"]).cpu(), u_truth=data["u_true_eval"].cpu(),
                k_prediction=(config.kappa_floor+basis(data["xy_eval"])@coeff).cpu(), k_truth=data["kappa_true_eval"].cpu())
    else:
        logs, model, basis, coeff, coeff_true = module.train(config)
        metrics = module.evaluate(model, basis, coeff, coeff_true, config)
        final = {"rel_u": float(metrics["rel_u"]), "rel_kappa": float(metrics["rel_kappa"])}
        np.savez_compressed(args.output/"predictions.npz", **{k: v.numpy() for k,v in metrics.items() if v.ndim > 0})
    final = {k: float(v) for k,v in final.items()}
    final.update(elapsed_seconds=time.monotonic()-start, completed=True, method=args.method,
                 run_kind=metadata["run_kind"], approximation=report)
    write_json(args.output/"logs.json", logs)
    write_json(args.output/"final_metrics.json", final)
    write_json(args.output/"summary.json", {"problem": "darcy", "method": args.method, "seed": args.seed,
        "target": target.metadata(), "err_u": final["rel_u"], "err_target": final["rel_kappa"],
        "epochs": config.epochs if args.method != "bpn" else bpn.warmup_epochs+bpn.finetune_epochs*bpn.outer_iters,
        "wall_seconds": final["elapsed_seconds"], "run_kind": metadata["run_kind"], "completed": True,
        "approximation": report})
    print("FINAL", json.dumps(final), flush=True)


if __name__ == "__main__":
    raise SystemExit("This legacy module is an import-only source adapter. Use the benchmark launcher or rebuttal_darcy.py for the frozen paper targets.")

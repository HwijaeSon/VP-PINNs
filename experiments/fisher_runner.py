#!/usr/bin/env python3
"""Out-of-span Fisher experiments using the supplied, unchanged training routines.

Only the assignment of the true reaction field is replaced in memory. The source
files are never edited. Probe stops preserve the original 400k learning schedule.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
import uuid
from dataclasses import asdict

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source/aaai/fisher"
sys.path.insert(0, str(SOURCE))
import numpy as np
import torch
from scipy.optimize import nnls
from fisher_core import basis as fb, data as fd, training as ft
from fisher_core.config import DataConfig, TrainConfig

CANDIDATES = {
    "analytic_wide": {"family": "analytic_wide", "offset": 1.1, "width_factor": 1.0,
        "components": [[.75,.32,.35,.10,.13],[.55,.73,.68,.12,.10]]},
    "analytic_wider": {"family": "analytic_wide", "offset": 1.1, "width_factor": 1.25,
        "components": [[.75,.32,.35,.10,.13],[.55,.73,.68,.12,.10]]},
    "analytic_narrower": {"family": "analytic_wide", "offset": 1.1, "width_factor": .85,
        "components": [[.75,.32,.35,.10,.13],[.55,.73,.68,.12,.10]]},
    "analytic_broad": {"family": "analytic_wide", "offset": 1.1, "width_factor": 1.4,
        "components": [[.75,.32,.35,.10,.13],[.55,.73,.68,.12,.10]]},
    "analytic_shifted": {"family": "analytic_wide", "offset": 1.1, "width_factor": 1.0,
        "components": [[.75,.38,.29,.10,.13],[.55,.67,.74,.12,.10]]},
    "sine005": {"family": "original_plus_sine", "amplitude": 0.05, "frequency": 3},
    "sine001": {"family": "original_plus_sine", "amplitude": 0.01, "frequency": 3},
    "sine010": {"family": "original_plus_sine", "amplitude": 0.10, "frequency": 3},
    "sine002": {"family": "original_plus_sine", "amplitude": 0.02, "frequency": 3},
    "sine003": {"family": "original_plus_sine", "amplitude": 0.03, "frequency": 3},
    "three_gaussian_broad": {"family": "analytic_gaussians", "width_factor": 3.0},
    "analytic_medium": {"family": "analytic_gaussians", "width_factor": 2.0},
    "analytic_original": {"family": "analytic_gaussians", "width_factor": 1.0},
    "original": {"family": "original"},
}


def target_reaction(xy, candidate):
    spec = CANDIDATES[candidate]
    xy = np.asarray(xy)
    x, y = xy[:, 0], xy[:, 1]
    if spec["family"] == "analytic_wide":
        w=spec["width_factor"]
        return spec["offset"]+sum(a*np.exp(-((x-cx)**2/(sx*w)+(y-cy)**2/(sy*w)))
            for a,cx,cy,sx,sy in spec["components"])
    if spec["family"] == "analytic_gaussians":
        w = spec["width_factor"]
        return (1.05 + 2.2 * np.exp(-((x-.30)**2+(y-.34)**2)/(.030*w))
                + 1.7 * np.exp(-((x-.73)**2+(y-.67)**2)/(.045*w))
                + .8 * np.exp(-((x-.55)**2+(y-.24)**2)/(.020*w)))
    basis = fb.PositivePartitionRBF2D(8, 8, 1.35)
    original = .5 + basis.numpy(xy) @ fb.make_truth_coefficients(basis)
    if spec["family"] == "original":
        return original
    return original + spec["amplitude"] * np.sin(2*np.pi*spec["frequency"]*x) * np.sin(2*np.pi*spec["frequency"]*y)


def replace_target(function, assignment, expression, extra_globals):
    """Replace one target-field assignment, retaining every other original AST node."""
    tree = ast.parse(inspect.getsource(function))
    replaced = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == assignment for t in node.targets):
            node.value = ast.parse(expression, mode="eval").body
            replaced += 1
    if replaced != 1:
        raise RuntimeError(f"Expected one {assignment} assignment; got {replaced}")
    namespace = {**function.__globals__, **extra_globals}
    exec(compile(ast.fix_missing_locations(tree), str(SOURCE / "fisher_core/data.py"), "exec"), namespace)
    return namespace[function.__name__]


def approximation_diagnostics(candidate, out):
    out.mkdir(parents=True, exist_ok=True)
    basis = fb.PositivePartitionRBF2D(8,8,1.35)
    z = np.linspace(0,1,129)
    xx, yy = np.meshgrid(z,z,indexing="xy")
    fit_xy = np.column_stack((xx.ravel(),yy.ravel()))
    # Offset grid is disjoint from fitting grid, including its boundary points.
    z2 = (np.arange(128)+.5)/128
    x2,y2=np.meshgrid(z2,z2,indexing="xy")
    test_xy=np.column_stack((x2.ravel(),y2.ravel()))
    phi=basis.numpy(fit_xy); ptest=basis.numpy(test_xy)
    truth=target_reaction(fit_xy,candidate); ttest=target_reaction(test_xy,candidate)
    c_ls,_,rank,sing=np.linalg.lstsq(phi,truth-.5,rcond=None)
    c_nnls,_=nnls(phi,truth-.5,maxiter=20*64)
    def rel(a,b): return float(np.linalg.norm(a-b)/np.linalg.norm(b))
    diagnostics={"candidate":candidate,"definition":CANDIDATES[candidate],
        "fit_grid":129,"heldout_offset_grid":128,"basis_shape":[8,8],
        "width_scale":1.35,"reaction_floor":.5,"rank":int(rank),
        "condition_number":float(sing[0]/sing[-1]),"min_truth":float(truth.min()),"max_truth":float(truth.max()),
        "ls_fit_relative_l2":rel(.5+phi@c_ls,truth),
        "nnls_fit_relative_l2":rel(.5+phi@c_nnls,truth),
        "ls_heldout_relative_l2":rel(.5+ptest@c_ls,ttest),
        "nnls_heldout_relative_l2":rel(.5+ptest@c_nnls,ttest),
        "note":"Projection uses no regularization. Held-out residual is empirical approximation error, not a continuous-domain proof."}
    (out/"approximation.json").write_text(json.dumps(diagnostics,indent=2))
    np.savez_compressed(out/"projection.npz",xy=test_xy,truth=ttest,ls_prediction=.5+ptest@c_ls,nnls_prediction=.5+ptest@c_nnls,ls_coeff=c_ls,nnls_coeff=c_nnls)
    return diagnostics


def generate_target_data(candidate,out):
    out.mkdir(parents=True,exist_ok=True)
    path=out/"data.npz"
    if path.exists():
        with np.load(path) as data:
            if str(data["target_candidate"].item())!=candidate:
                raise RuntimeError("Existing dataset target mismatch")
        return path
    cfg=DataConfig(n_basis_x=8,n_basis_y=8,output_path=str(path))
    solver=replace_target(fd.solve_fisher_kpp,"r_true_flat","target_function(xy)",
        {"target_function":lambda xy:target_reaction(xy,candidate)})
    arrays=solver(cfg)
    arrays.update(fd.sample_observations(arrays,cfg))
    arrays["config_json"]=np.asarray(json.dumps(asdict(cfg)))
    arrays["target_candidate"]=np.asarray(candidate)
    arrays["target_definition_json"]=np.asarray(json.dumps(CANDIDATES[candidate]))
    arrays["c_true_role"]=np.asarray("Original in-span reference coefficients only; NOT exact coefficients of modified target")
    # Separate sandbox processes can share PID 2; UUID avoids collisions.
    temporary=out/f"data.{uuid.uuid4().hex}.npz"
    np.savez_compressed(temporary,**arrays)
    temporary.replace(path)
    return path


class QuietProgress:
    def __init__(self, iterable):self.iterable=iterable
    def __iter__(self):return iter(self.iterable)
    def set_postfix(self,**kwargs):pass


def run_core(args,data_path):
    if args.method in ('vanilla','vanilla100','hpinn'):
        raise ValueError('The supplied Fisher core vanilla/hpinn labels are RBF coefficient models, not the required MLP vanilla/AL baselines. Use corrected Fisher adapters with the frozen analytic_shifted target; historical RBF results are preserved separately.')
    weights={"vanilla":1.,"hpinn":1.,"vp":100.,"vanilla100":100.}
    core="vanilla" if args.method=="vanilla100" else args.method
    out=args.output/args.candidate/f"seed_{args.seed}"/args.method
    cfg=TrainConfig(seed=args.seed,device=args.device,epochs=args.epochs,
        n_basis_x=8,n_basis_y=8,weight_obs=weights[args.method],weight_ic=weights[args.method],weight_bc=weights[args.method],
        staged_warmup_fraction=.25,vp_solve_every=1,output_dir=str(out))
    benchmark=ft.FisherKPPBenchmark(data_path,cfg)
    shared=benchmark.make_shared_initialization()
    out.mkdir(parents=True,exist_ok=True)
    torch.save(shared["state_dict"],out/"shared_state_init.pt")
    full_stop=args.stop_after or args.epochs
    ft.trange=lambda start,stop,**kw: QuietProgress(range(start,min(stop,full_stop+1)))
    manifest={"target_candidate":args.candidate,"target":CANDIDATES[args.candidate],"method_label":args.method,
        "core_method":core,"training_config":asdict(cfg),"stop_after":args.stop_after,
        "run_type":"timing_probe" if args.stop_after else ("full_original_budget" if args.epochs==400000 else "exploratory_short_budget"),
        "source_sha256":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE/"fisher_core").glob("*.py")},
        "data_sha256":hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "source_caveat":"The supplied Fisher core vanilla and hpinn use positive RBF coefficients, not a separate reaction MLP. Their original source behavior is preserved.",
        "only_scientific_change":"true reaction field; reference states and observations regenerated by unchanged numerical forward solver and observation sampler"}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    start=time.perf_counter()
    result=ft.train_method(benchmark,core,shared)
    elapsed=time.perf_counter()-start
    with torch.no_grad():
        pred=benchmark.reaction_from_coeff(benchmark.eval_xy,result["coeff"])
        upred=result["model"](benchmark.state_eval_txy)
    np.savez_compressed(out/"predictions.npz",reaction_xy=benchmark.eval_xy.cpu().numpy(),reaction_truth=benchmark.r_true_eval.cpu().numpy(),reaction_pred=pred.cpu().numpy(),state_txy=benchmark.state_eval_txy.cpu().numpy(),state_truth=benchmark.state_true_eval.cpu().numpy(),state_pred=upred.cpu().numpy())
    summary={**result["metrics"],"method":args.method,"completed_epochs":full_stop,"planned_epochs":args.epochs,"end_to_end_seconds":elapsed,"seconds_per_epoch":elapsed/full_stop,"is_complete_original_budget":full_stop==400000,"candidate":args.candidate,"seed":args.seed,"problem":"fisher","target":args.candidate,"err_u":result["metrics"]["state_final_rel_l2"],"err_target":result["metrics"]["reaction_rel_l2"],"epochs":full_stop,"wall_seconds":elapsed}
    analytic_truth=target_reaction(benchmark.eval_xy.cpu().double().numpy(),args.candidate)
    summary["err_target_analytic"]=float(np.linalg.norm(pred.cpu().numpy().ravel()-analytic_truth)/np.linalg.norm(analytic_truth))
    summary["err_target_reference"]="Original benchmark interpolated finite-difference reaction field"
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate",choices=CANDIDATES,default="analytic_wide")
    p.add_argument("--method",choices=["vp","vanilla","vanilla100","hpinn","multiadam","varprof1","bpn"],default="vp")
    p.add_argument("--seed",type=int,default=None,help="Original defaults: core/VarPro43, MultiAdam1234, BPN42")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--epochs",type=int,default=400000)
    p.add_argument("--stop-after",type=int,help="Timing probe only: retains original full-budget scheduler and warmup")
    p.add_argument("--output","--output-dir",type=Path,default=ROOT/"experiments/results/fisher")
    p.add_argument("--prepare-only",action="store_true")
    p.add_argument("--diagnose-all",action="store_true")
    p.add_argument("--audit-existing",action="store_true",help="Add analytic target diagnostics to completed core summaries")
    p.add_argument("--cpu-threads",type=int,default=1)
    args=p.parse_args()
    torch.set_num_threads(args.cpu_threads)
    if args.audit_existing:
        for summary_path in args.output.glob("*/seed_*/*/summary.json"):
            predictions=summary_path.with_name("predictions.npz")
            if not predictions.exists():continue
            summary=json.loads(summary_path.read_text())
            with np.load(predictions) as a:
                if "reaction_pred" not in a:continue
                truth=target_reaction(a["reaction_xy"].astype(np.float64),summary["target"])
                summary["err_target_analytic"]=float(np.linalg.norm(a["reaction_pred"].ravel()-truth)/np.linalg.norm(truth))
            summary["err_target_reference"]="Original benchmark interpolated finite-difference reaction field"
            summary_path.write_text(json.dumps(summary,indent=2))
            print(str(summary_path),flush=True)
        return
    if args.diagnose_all:
        for name in CANDIDATES:
            print(json.dumps(approximation_diagnostics(name,args.output/name)),flush=True)
        return
    candidate_dir=args.output/args.candidate
    if not (candidate_dir/"approximation.json").exists():
        print(json.dumps(approximation_diagnostics(args.candidate,candidate_dir)),flush=True)
    data_path=generate_target_data(args.candidate,candidate_dir)
    if args.prepare_only:
        print(str(data_path),flush=True);return
    if args.method=="multiadam":
        from fisher_baselines import run_multiadam
        run_multiadam(args,data_path,ROOT,SOURCE,QuietProgress)
    elif args.method=="varprof1":
        from fisher_baselines import run_varpro
        run_varpro(args,data_path,ROOT)
    elif args.method=="bpn":
        from fisher_baselines import run_bpn
        run_bpn(args,data_path,ROOT,SOURCE,QuietProgress,target_reaction,replace_target)
    else:
        args.seed=43 if args.seed is None else args.seed
        run_core(args,data_path)

if __name__ == "__main__":
    raise SystemExit("This legacy module is an import-only source adapter. Use the benchmark launcher or rebuttal_fisher.py for the frozen paper targets.")

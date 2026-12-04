#!/usr/bin/env python3
"""Matched Darcy controls and one-factor basis/regularization ablations.

Uses original notebook model, derivative, sampling and projection definitions.
VP and Basis-PINN share the same state initialization, data, basis, nonnegative
coefficient domain, weighted objective and constant Adam state schedule.
The sole algorithmic difference is exact NNLS versus projected-Adam coefficients.
Original sources are never edited. No experiment is launched on import.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from scipy.linalg import svdvals
from scipy.optimize import nnls
import torch
from torch import nn

from darcy_runner import ROOT, ANALYTIC_TARGETS, Target, grid, load_notebook, write_json


class TensorBSpline(nn.Module):
    """Nonnegative clamped uniform cubic tensor B-splines on [0,1]^2."""
    def __init__(self, n: int, degree: int = 3):
        super().__init__()
        if n <= degree:
            raise ValueError("B-spline basis size must exceed its degree")
        self.n, self.degree = n, degree
        knots = torch.cat((torch.zeros(degree+1), torch.arange(1,n-degree)/(n-degree), torch.ones(degree+1)))
        self.register_buffer("knots", knots)
        centers = torch.stack([knots[i+1:i+degree+1].mean() for i in range(n)])
        xx, yy = torch.meshgrid(centers, centers, indexing="ij")
        self.register_buffer("centers", torch.stack((xx.flatten(), yy.flatten()),1))

    @property
    def output_dim(self):
        return self.n*self.n

    def axis_with_grad(self, x):
        t = self.knots.to(x)
        values = ((x >= t[:-1]) & (x < t[1:])).to(x.dtype)
        # Include the closed right boundary using the interior limiting basis.
        values[:,self.n-1] += (x[:,0] == t[-1]).to(x.dtype)
        lower = None
        for p in range(1,self.degree+1):
            count = len(t)-p-1
            left = t[p:p+count]-t[:count]
            right = t[p+1:p+1+count]-t[1:1+count]
            a = torch.where(left>0, (x-t[:count])/left.clamp_min(torch.finfo(x.dtype).tiny), 0)
            b = torch.where(right>0, (t[p+1:p+1+count]-x)/right.clamp_min(torch.finfo(x.dtype).tiny), 0)
            if p == self.degree:
                lower = values
            values = a*values[:,:count] + b*values[:,1:count+1]
        left = t[self.degree:self.degree+self.n]-t[:self.n]
        right = t[self.degree+1:self.degree+1+self.n]-t[1:1+self.n]
        dl = torch.where(left>0, self.degree/left.clamp_min(torch.finfo(x.dtype).tiny), 0)
        dr = torch.where(right>0, self.degree/right.clamp_min(torch.finfo(x.dtype).tiny), 0)
        derivative = lower[:,:self.n]*dl-lower[:,1:self.n+1]*dr
        return values, derivative

    def forward_with_grad(self, xy):
        bx, dx = self.axis_with_grad(xy[:,0:1])
        by, dy = self.axis_with_grad(xy[:,1:2])
        return tuple(v.reshape(len(xy),-1) for v in
            (bx[:,:,None]*by[:,None,:],dx[:,:,None]*by[:,None,:],bx[:,:,None]*dy[:,None,:]))

    def forward(self, xy):
        return self.forward_with_grad(xy)[0]


class NullTiming:
    def phase(self, *args): return nullcontext()
    def cpu_compute(self, *args): return nullcontext()
    def transfer(self, *args): return nullcontext()


TIMING_METADATA_FIELDS=("timing_version","cpu_clock","cpu_clock_scope",
    "cpu_secondary_clocks_role","cpu_clock_limitation")
TIMING_DIAGNOSTIC_TOTAL_FIELDS=("cpu_numeric_process_seconds_diagnostic",
    "cpu_numeric_thread_seconds_diagnostic")
TIMING_DIAGNOSTIC_SCOPE_FIELDS=("cpu_scopes_process_seconds_diagnostic",
    "cpu_scopes_thread_seconds_diagnostic")


def timing_metadata(windows):
    """Keep both CPU clock readings without changing the charged compute sum."""
    result={}
    for key in TIMING_METADATA_FIELDS:
        values=sorted({window.get(key) or "unknown_legacy" for window in windows})
        result[key]=values[0] if len(values)==1 else "mixed" if values else "unknown_legacy"
        if len(values)>1:result[key+"_values"]=values
    for key in TIMING_DIAGNOSTIC_TOTAL_FIELDS:
        values=[window.get(key) for window in windows]
        result[key]=sum(values) if values and all(isinstance(value,(int,float)) for value in values) else None
    for key in TIMING_DIAGNOSTIC_SCOPE_FIELDS:
        scopes=[window.get(key) for window in windows]
        result[key]=({name:sum(scope.get(name,0.) for scope in scopes)
            for name in sorted(set().union(*(scope.keys() for scope in scopes)))}
            if scopes and all(isinstance(scope,dict) for scope in scopes) else None)
    return result


def solve_coefficients(A, d, ridge, timing):
    """Same original SciPy NNLS; CPU arithmetic and copies are separate."""
    with timing.transfer("nnls_d2h"):
        ac, dc = A.detach().cpu(), d.detach().cpu()
    with timing.cpu_compute("nnls"):
        aa = ac.double().numpy()
        dd = dc.double().numpy().reshape(-1)
        q = aa.shape[1]
        if ridge:
            aa = np.vstack((aa, math.sqrt(ridge)*np.eye(q)))
            dd = np.concatenate((dd,np.zeros(q)))
        cc, _ = nnls(aa,dd,maxiter=20*q)
        result = torch.as_tensor(cc,dtype=A.dtype).reshape(q,1)
    with timing.transfer("nnls_h2d"):
        result = result.to(A.device)
    return result


def diagnostics(A, d, c, ridge, condition=False):
    aa = A.detach().cpu().double().numpy()
    dd = d.detach().cpu().double().numpy().ravel()
    cc = c.detach().cpu().double().numpy().ravel()
    gradient = aa.T@(aa@cc-dd)+ridge*cc
    projected = np.minimum(cc,gradient)
    scale = max(np.linalg.norm(aa.T@dd),1e-30)
    result = {"kkt_projected_gradient":float(np.linalg.norm(projected)),
        "kkt_relative":float(np.linalg.norm(projected)/scale),
        "active_coefficients":int(np.sum(cc<=1e-8)),
        "active_threshold":1e-8,"coefficient_min":float(cc.min()),"coefficient_max":float(cc.max()),
        "dual_violation":float(max(0,-gradient.min())),
        "complementarity_max":float(np.max(np.abs(cc*gradient)))}
    if condition:
        ss = svdvals(aa)
        squared = ss*ss+ridge
        # JSON-safe: a null condition explicitly means singular/nonfinite.
        ratio = lambda x,y:float(x/y) if y>0 and np.isfinite(x/y) else None
        result.update(condition_A=ratio(ss[0],ss[-1]),
            condition_augmented_A=ratio(math.sqrt(squared[0]),math.sqrt(squared[-1])),
            condition_regularized_gram=ratio(squared[0],squared[-1]),
            singular_value_max=float(ss[0]),singular_value_min=float(ss[-1]),
            numerical_rank=int(np.sum(ss>max(aa.shape)*np.finfo(float).eps*ss[0])))
    return result


def basis_oracle(basis, target, floor=0.5, return_coefficients=False):
    """Independent-grid LS/NNLS approximation, never used to train."""
    device = next(basis.buffers()).device
    dtype = next(basis.buffers()).dtype
    # A separate float64 basis preserves the actual float32 knot/center values.
    import copy
    precise = copy.deepcopy(basis).cpu().double()
    with torch.no_grad():
        xy = grid(101)
        p = precise(xy).numpy()
        truth = target(xy)[0].numpy().ravel()
        c_ls,_,rank,_ = np.linalg.lstsq(p,truth-floor,rcond=None)
        c_nn,_ = nnls(p,truth-floor,maxiter=10000)
        test = grid(151,midpoint=True)
        pt = precise(test).numpy(); kt=target(test)[0].numpy().ravel()
        relative = lambda c:float(np.linalg.norm(floor+pt@c-kt)/np.linalg.norm(kt))
        result = {"fit_grid":101,"check_midpoint_grid":151,"dtype":"float64",
            "unconstrained_relative_l2_check":relative(c_ls),"nnls_relative_l2_check":relative(c_nn),
            "rank":int(rank),"target_min":float(kt.min()),"target_max":float(kt.max())}
    return (result,{"ls":c_ls,"nnls":c_nn}) if return_coefficients else result


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method",choices=["vp","basis_pinn","vanilla100","vanilla","hpinn","multiadam","bpn"],required=True)
    p.add_argument("--source-protocol",action="store_true",help="Use original notebook initialization for NN baselines; keeps existing matched vanilla100 protocol distinct")
    p.add_argument("--target",choices=list(ANALYTIC_TARGETS)+["rbf_sine","gaussian","gaussian_wide"])
    p.add_argument("--amplitude",type=float)
    p.add_argument("--frequency",type=float)
    p.add_argument("--frozen-target",type=Path,default=ROOT/"configs/frozen_targets.json")
    p.add_argument("--smoke-test",action="store_true",help="CPU-only development check; defaults to4 full-size updates")
    p.add_argument("--seed",type=int,default=100)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--basis-family",choices=["rbf","bspline"],default="rbf")
    p.add_argument("--basis-size",type=int,choices=[4,8,12],default=8)
    p.add_argument("--ridge",type=float,default=0)
    p.add_argument("--n-obs",type=int,default=256)
    p.add_argument("--noise",type=float,default=0)
    p.add_argument("--epochs",type=int,default=400000)
    p.add_argument("--output-dir","--output",dest="output_dir",type=Path,required=True)
    p.add_argument("--log-every",type=int,default=1000)
    p.add_argument("--condition-every",type=int,default=5000)
    p.add_argument("--checkpoint-every",type=int,default=5000)
    p.add_argument("--checkpoint-milestones",default="100000,400000")
    p.add_argument("--profile-steps",type=int,default=10)
    p.add_argument("--profile-warmup",type=int,default=3)
    p.add_argument("--profile-after",type=int,default=100)
    p.add_argument("--profile-every",type=int,default=100000)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--resume","--resume-checkpoint",dest="resume",type=Path)
    p.add_argument("--profile-only",action="store_true")
    p.add_argument("--profile-label",default="steady")
    p.add_argument("--profile-wall-steps",type=int,default=10)
    p.add_argument("--profile-memory-steps",type=int,default=1)
    p.add_argument("--max-compute-seconds",type=float,help="Separate matched-resource-budget experiment; all updates profiled, no uncharged warmup")
    p.add_argument("--measure-full-compute",action="store_true",help="Measure every update of the full iteration-budget reference")
    p.add_argument("--compute-budget-from-summary",type=Path,help="Match the fully measured vanilla100 reference for this seed and frozen target")
    p.add_argument("--budget-profile-block","--compute-block-steps",dest="budget_profile_block",type=int,default=50)
    p.add_argument("--max-steps",type=int,help="Optional hard cap for a compute-budget run; otherwise constant Adam may extend beyond400000 updates")
    a=p.parse_args(argv)
    if a.smoke_test:
        a.device="cpu"
        if a.epochs==400000:a.epochs=4
        if a.method=="hpinn" and a.epochs<20:a.epochs=20
    if a.ridge<0 or a.noise<0 or a.n_obs<=0 or a.epochs<=0:
        p.error("ridge/noise must be nonnegative and counts positive")
    if a.method in {"vanilla100","vanilla","hpinn","multiadam","bpn"} and a.ridge:
        p.error("Nonzero coefficient ridge applies only to the shared basis objective")
    if a.profile_only and (a.resume is None or a.profile_steps<1):
        p.error("--profile-only requires --resume-checkpoint and positive --profile-steps")
    if a.max_compute_seconds is not None and a.max_compute_seconds<=0:
        p.error("--max-compute-seconds must be positive")
    if not 1<=a.budget_profile_block<=256:
        p.error("--compute-block-steps must be between1 and256")
    if sum((a.profile_only,a.measure_full_compute,a.compute_budget_from_summary is not None,a.max_compute_seconds is not None))>1:
        p.error("Choose one profile-only, full-compute reference, summary budget, or explicit budget mode")
    if (a.measure_full_compute or a.compute_budget_from_summary is not None) and a.resume is not None:
        p.error("Full-compute reference and matched-summary runs start from fresh initialization")
    if a.measure_full_compute and not a.smoke_test and (a.epochs!=400000 or a.max_steps not in (None,400000)):
        p.error("The production full-compute reference must cover exactly400000 updates")
    if a.compute_budget_from_summary is not None:
        reference=json.loads(a.compute_budget_from_summary.read_text())
        if reference.get("problem")!="darcy" or reference.get("method")!="vanilla100" or reference.get("seed")!=a.seed:
            p.error("Compute reference must be the Darcy vanilla100 run for the same seed")
        if reference.get("compute_coverage")!="all_training_updates" or not reference.get("profile_valid") or not reference.get("completed"):
            p.error("Compute reference must be completed and every training update must be validly measured")
        if not a.smoke_test and (reference.get("epochs")!=400000 or reference.get("run_kind")!="full_original_budget"):
            p.error("A development or partial reference cannot set the production compute budget")
        a.max_compute_seconds=float(reference["compute_only_seconds"])
        if not math.isfinite(a.max_compute_seconds) or a.max_compute_seconds<=0:p.error("Invalid reference compute budget")
        if a.source_protocol and reference.get("source_protocol") is not True:
            p.error("Source-protocol comparisons require a source-protocol vanilla100 reference")
    return a


def registered_target_spec(name,amplitude=0,frequency=3):
    """JSON-normalized registry entry for the shared frozen-target file."""
    return json.loads(json.dumps(Target(None,name,amplitude,frequency).metadata()))


def resolve_target(a):
    if a.smoke_test:
        a.target=a.target or "analytic"
        a.amplitude=0 if a.amplitude is None else a.amplitude
        a.frequency=3 if a.frequency is None else a.frequency
        return {"smoke_only":True}
    if a.frozen_target is None:
        raise ValueError("Non-smoke runs require --frozen-target after target search completes")
    frozen=json.loads(a.frozen_target.read_text());entry=frozen.get("darcy",frozen)
    name=entry["target"];spec=entry["target_spec"]
    if a.target is not None and a.target!=name:raise ValueError("Target differs from frozen Darcy target")
    amplitude=spec["amplitude"];frequency=spec["frequency_cycles"]
    if a.amplitude is not None and a.amplitude!=amplitude:raise ValueError("Amplitude differs from frozen target")
    if a.frequency is not None and a.frequency!=frequency:raise ValueError("Frequency differs from frozen target")
    if spec!=registered_target_spec(name,amplitude,frequency):raise ValueError("Frozen target formula differs from current Darcy registry")
    if frozen.get("do_not_reselect_from_validation") is not True:raise ValueError("Freeze must state do_not_reselect_from_validation=true")
    a.target,a.amplitude,a.frequency=name,amplitude,frequency
    return {"path":str(a.frozen_target),"sha256":hashlib.sha256(a.frozen_target.read_bytes()).hexdigest(),
        "frozen_at":frozen.get("frozen_at"),"validation_seeds":frozen.get("validation_seeds"),"do_not_reselect_from_validation":True}


def build_stepper(a):
    """Build a reproducible runtime with step/evaluate/load/save/finalize methods.

    Calling step(timing, iteration) performs exactly one update. A stepper may
    load its own full checkpoint or an original VP checkpoint containing the
    model, coeff and optimizer keys. Timing windows must avoid diagnostic work;
    this stepper suppresses it for non-null timing hooks automatically.
    """
    if a.method in {"vanilla","hpinn","multiadam","bpn"} or (a.method=="vanilla100" and getattr(a,"source_protocol",False)):
        from darcy_native_methods import build_native_stepper
        return build_native_stepper(a)
    setup_wall_start=time.perf_counter();setup_cpu_start=time.process_time()
    freeze=resolve_target(a)
    torch.set_num_threads(a.threads)
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    m,source=load_notebook("vp")
    target=Target(m,a.target,a.amplitude,a.frequency)
    if a.compute_budget_from_summary is not None:
        reference=json.loads(a.compute_budget_from_summary.read_text())
        if reference["target"]!=registered_target_spec(a.target,a.amplitude,a.frequency):
            raise ValueError("Compute reference target differs from the frozen target")
        if not a.smoke_test and reference.get("freeze",{}).get("sha256")!=freeze["sha256"]:
            raise ValueError("Compute reference uses a different frozen-target record")
    m.exact_permeability_and_grad=target
    config=m.DarcyVPConfig(seed=a.seed,device=a.device,n_basis_x=a.basis_size,n_basis_y=a.basis_size,
        epochs=a.epochs,ridge=a.ridge,n_obs=a.n_obs,observation_noise=a.noise,output_dir=str(out))
    m.set_seed(a.seed)
    dtype=m.torch_dtype(config.dtype)
    basis=(m.PositivePartitionRBF2D(a.basis_size,a.basis_size,config.rbf_width_scale)
        if a.basis_family=="rbf" else TensorBSpline(a.basis_size)).to(device=a.device,dtype=dtype)
    dummy_true=torch.zeros(basis.output_dim,1,device=a.device,dtype=dtype)
    # Default VP initialization is retained across observation/noise ablations.
    initialization_config=dataclasses.replace(config,n_obs=256,observation_noise=0)
    default_data=m.sample_training_data(initialization_config,basis,dummy_true,dtype)
    model=m.HardDirichletState(config.hidden_dims).to(device=a.device,dtype=dtype)
    initial_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    state_hash=hashlib.sha256(b"".join(v.numpy().tobytes() for v in initial_state.values())).hexdigest()
    torch.save(initial_state,out/"initial_state.pt")
    if a.n_obs==256 and a.noise==0:
        data=default_data
    else:
        with torch.random.fork_rng(devices=[torch.device(a.device).index or 0] if torch.device(a.device).type=="cuda" else []):
            m.set_seed(a.seed)
            data=m.sample_training_data(config,basis,dummy_true,dtype)
    np.savez_compressed(out/"training_data.npz",**{k:v.detach().cpu().numpy() for k,v in data.items()})
    fingerprints={k:hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest() for k,v in data.items()}
    optimizer=torch.optim.Adam(model.parameters(),lr=config.learning_rate)
    field=None
    if a.method=="vanilla100":
        bm,_=load_notebook("vanilla")
        field=bm.KappaField("nn",config.hidden_dims,basis,config.kappa_floor).to(device=a.device,dtype=dtype)
        coefficient_optimizer=torch.optim.Adam(field.parameters(),lr=config.learning_rate)
        coeff=None
    else:
        coeff=nn.Parameter(torch.zeros(basis.output_dim,1,device=a.device,dtype=dtype),requires_grad=a.method=="basis_pinn")
        coefficient_optimizer=torch.optim.Adam([coeff],lr=config.learning_rate) if a.method=="basis_pinn" else None
    oracle,oracle_coefficients=basis_oracle(basis,target,return_coefficients=True)
    with torch.no_grad():
        _,true_ux,true_uy,true_lap=m.exact_state_derivatives(data["xy_pde"])
        true_A,true_d=m.build_darcy_projection_system(data["xy_pde"],true_ux,true_uy,true_lap,data["source_pde"],
            basis,config.kappa_floor,config.weight_pde)
        true_coefficient=solve_coefficients(true_A,true_d,config.ridge,NullTiming())
        true_test=grid(151,dtype,a.device,midpoint=True)
        true_prediction=config.kappa_floor+basis(true_test)@true_coefficient
        true_target=target(true_test)[0]
        oracle["true_state_nnls_relative_l2_check"]=float(m.relative_l2(true_prediction,true_target))
        oracle["true_state_pde_mse"]=float((true_A@true_coefficient-true_d).square().sum()/config.weight_pde)
        oracle["true_state_ridge"]=config.ridge
        oracle["true_state_assembly_dtype"]=config.dtype
        oracle["true_state_diagnostics"]=diagnostics(true_A,true_d,true_coefficient,config.ridge,True)
        np.savez_compressed(out/"oracle_coefficients.npz",**oracle_coefficients,true_state_nnls=true_coefficient.cpu().numpy())
    manifest={"problem":"darcy","method":a.method,"seed":a.seed,"target":target.metadata(),
        "source_protocol":bool(getattr(a,"source_protocol",False)),
        "configuration":dataclasses.asdict(config),"basis_family":a.basis_family,"basis_size":a.basis_size,
        "basis_dimension":basis.output_dim,"basis_degree":3 if a.basis_family=="bspline" else None,
        "objective":"mean(PDE_residual^2)+100*mean(observation_residual^2)+ridge*sum(coeff^2)",
        "ridge":a.ridge,"coefficient_optimizer":"projected Adam lr=1e-3, betas=(.9,.999),eps=1e-8" if a.method=="basis_pinn" else a.method,
        "state_initialization_sha256":state_hash,"sampling_fingerprints":fingerprints,
        "initialization_reference":{"n_obs":256,"noise":0,"order":"seed, original PDE/observation sampling, original state constructor"},
        "source":str(source),"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
        "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "target_registry_sha256":hashlib.sha256(Path(__file__).with_name("darcy_runner.py").read_bytes()).hexdigest(),
        "timing_utility_sha256":hashlib.sha256(Path(__file__).with_name("rebuttal_timing.py").read_bytes()).hexdigest(),
        "run_kind":"compute_profile" if a.profile_only else "matched_compute_budget" if a.max_compute_seconds is not None else "development_probe" if a.smoke_test else "full_original_budget" if a.epochs==400000 else "development_probe",
        "freeze":freeze,"checkpoint_milestones":[int(v) for v in a.checkpoint_milestones.split(",") if v],
        "compute_budget_from_summary":None if a.compute_budget_from_summary is None else str(a.compute_budget_from_summary),
        "measure_full_compute":a.measure_full_compute,
        "approximation":oracle,"timing_policy":"CUDA kernel union plus CPU numerical compute; transfers and diagnostics excluded; sampled real updates count within budget"}
    write_json(out/"manifest.json",manifest)
    write_json(out/"config.json",manifest)
    print("CONFIG",json.dumps({k:manifest[k] for k in ["method","seed","basis_family","basis_size","ridge","approximation"]}),flush=True)
    validation_xy=grid(41,dtype,a.device,midpoint=True)
    validation_source=m.exact_forcing(validation_xy,basis,dummy_true,config.kappa_floor).detach()
    eval_xy=grid(101,dtype,a.device)
    eval_true=target(eval_xy)[0].detach()
    eval_u=m.exact_state(eval_xy).detach()
    start=time.perf_counter();logs=[];timings=[]
    active_previous=None;active_switches=0;active_changed_steps=0;active_transitions=0
    last={}
    runtime=SimpleNamespace(start_iteration=0,args=a,model=model,basis=basis,field=field,manifest=manifest,
        data=data,target=target,config=config,optimizer=optimizer,coefficient_optimizer=coefficient_optimizer,output_dir=out,
        suppress_diagnostics=False)

    def current_metrics():
        with torch.no_grad():
            up=model(eval_xy)
            kp=field.value_only(eval_xy) if field is not None else config.kappa_floor+basis(eval_xy)@coeff
            result={"err_u":float(m.relative_l2(up,eval_u)),"err_target":float(m.relative_l2(kp,eval_true))}
        with torch.enable_grad():
            xy=validation_xy.detach().clone().requires_grad_(True)
            _,ux,uy,lap=m.state_derivatives(model,xy)
            if field is not None:
                k,kx,ky=field.value_and_grad(xy)
                r=-(k*lap+kx*ux+ky*uy)-validation_source
            else:
                av,dv=m.build_darcy_projection_system(xy,ux,uy,lap,validation_source,basis,config.kappa_floor,1)
                r=(av@coeff-dv)*math.sqrt(len(xy))
            pde=float(r.detach().square().mean())
        obs=float((up-eval_u).square().mean())
        result.update(common_validation_pde_mse=pde,common_validation_observation_mse=obs,
            common_loss=pde+100*obs,common_loss_unweighted=pde+obs,
            common_loss_definition="PDE MSE on fixed41x41 midpoint grid +100*clean state MSE on fixed101x101 grid; no ridge")
        return result

    def save_model(path,epoch):
        torch.save({"epoch":epoch,"model":model.state_dict(),"coeff":None if coeff is None else coeff.detach().cpu(),
            "field":None if field is None else field.state_dict(),"basis":basis.state_dict(),
            "optimizer":optimizer.state_dict(),"coefficient_optimizer":None if coefficient_optimizer is None else coefficient_optimizer.state_dict(),
            "manifest":manifest,"tracking":{"active_previous":active_previous,"active_switches":active_switches,
                "active_changed_steps":active_changed_steps,"active_transitions":active_transitions}},path)

    def load_checkpoint(path,require_optimizer=True):
        nonlocal coeff,active_previous,active_switches,active_changed_steps,active_transitions
        checkpoint=torch.load(path,map_location=a.device,weights_only=False)
        previous=checkpoint.get("manifest",{})
        for key,value in (("method",a.method),("basis_family",a.basis_family),("basis_size",a.basis_size),("ridge",a.ridge)):
            if key in previous and previous[key]!=value:
                raise ValueError(f"Checkpoint {key}={previous[key]} differs from requested {value}")
        previous_config=previous.get("configuration",checkpoint.get("config",{}))
        for key,value in (("seed",a.seed),("n_obs",a.n_obs),("observation_noise",a.noise),("ridge",a.ridge),
                          ("n_basis_x",a.basis_size),("n_basis_y",a.basis_size)):
            if key in previous_config and previous_config[key]!=value:
                raise ValueError(f"Checkpoint {key}={previous_config[key]} differs from requested {value}")
        previous_target=previous.get("target")
        if previous_target is None and Path(path).parent.joinpath("target.json").exists():
            previous_target=json.loads(Path(path).parent.joinpath("target.json").read_text())
        if previous_target is not None:
            for key,value in (("name",a.target),("amplitude",a.amplitude),("frequency_cycles",a.frequency)):
                if key in previous_target and previous_target[key]!=value:
                    raise ValueError(f"Checkpoint target {key} does not match requested target")
        else:
            manifest["resume_target_metadata_unavailable"]=True
        if require_optimizer and "optimizer" not in checkpoint:
            raise ValueError("Full-state resume requires an optimizer-bearing checkpoint")
        model.load_state_dict(checkpoint["model"])
        if field is not None:
            field.load_state_dict(checkpoint["field"])
        elif a.method=="basis_pinn":
            with torch.no_grad():coeff.copy_(checkpoint["coeff"].to(device=a.device,dtype=dtype))
        else:
            coeff=checkpoint["coeff"].to(device=a.device,dtype=dtype)
        if "optimizer" in checkpoint:optimizer.load_state_dict(checkpoint["optimizer"])
        if coefficient_optimizer is not None:
            saved=checkpoint.get("coefficient_optimizer")
            if saved is None and require_optimizer:raise ValueError("Missing coefficient optimizer for exact resume")
            if saved is not None:coefficient_optimizer.load_state_dict(saved)
        tracking=checkpoint.get("tracking",{})
        active_previous=tracking.get("active_previous")
        active_switches=tracking.get("active_switches",0)
        active_changed_steps=tracking.get("active_changed_steps",0)
        active_transitions=tracking.get("active_transitions",0)
        runtime.start_iteration=int(checkpoint.get("epoch",0))
        manifest["resume_checkpoint"]=str(path)
        manifest["resume_iteration"]=runtime.start_iteration
        return runtime.start_iteration

    def step(timing,iteration):
        nonlocal coeff,active_previous,active_switches,active_changed_steps,active_transitions
        epoch=iteration+1
        numeric_phase=timing.cpu_compute if torch.device(a.device).type=="cpu" else timing.phase
        with numeric_phase("assemble"):
            optimizer.zero_grad(set_to_none=True)
            if coefficient_optimizer is not None:coefficient_optimizer.zero_grad(set_to_none=True)
            xy=data["xy_pde"].detach().clone().requires_grad_(True)
            _,ux,uy,lap=m.state_derivatives(model,xy)
            if field is None:
                A,d=m.build_darcy_projection_system(xy,ux,uy,lap,data["source_pde"],basis,config.kappa_floor,config.weight_pde)
            else:
                k,kx,ky=field.value_and_grad(xy)
                scaled_residual=math.sqrt(config.weight_pde/len(xy))*(-(k*lap+kx*ux+ky*uy)-data["source_pde"])
        if a.method=="vp":
            coeff=solve_coefficients(A,d,config.ridge,timing)
        with numeric_phase("objective_backward_optimizer"):
            if field is None:scaled_residual=A@coeff-d
            loss_pde=scaled_residual.square().sum()
            loss_obs=(model(data["xy_obs"])-data["u_obs"]).square().mean()
            regularizer=config.ridge*coeff.square().sum() if coeff is not None else torch.zeros((),device=a.device)
            loss=loss_pde+config.weight_obs*loss_obs+regularizer
            loss.backward();optimizer.step()
            if coefficient_optimizer is not None:coefficient_optimizer.step()
            if a.method=="basis_pinn":
                with torch.no_grad():coeff.clamp_(min=0)
        # Diagnostics are deliberately outside timed training phases.
        if coeff is not None:
            active=coeff.detach().cpu().numpy().ravel()<=1e-8
            if active_previous is not None:
                changed=int(np.count_nonzero(active!=active_previous))
                active_switches+=changed;active_changed_steps+=int(changed>0)
                active_transitions+=1
            active_previous=active.copy()
        should_log=epoch==1 or epoch%a.log_every==0 or epoch==a.epochs
        should_condition=field is None and (epoch==1 or epoch%a.condition_every==0 or epoch==a.epochs)
        # Raw CUDA traces see every kernel, even outside annotations. Therefore
        # all GPU diagnostics are suppressed for measured/warmup profiling calls.
        diagnostics_allowed=(isinstance(timing,NullTiming) or type(timing).__name__=="NullTiming") and not runtime.suppress_diagnostics
        if diagnostics_allowed and (should_log or should_condition):
            row={"epoch":epoch,"wall_seconds":time.perf_counter()-start,
                "training_pde_loss_pre_update":float(loss_pde.detach()),"training_obs_loss_pre_update":float(loss_obs.detach()),
                "training_objective_pre_update":float(loss.detach()),"active_switches_cumulative":active_switches,
                "active_changed_steps_cumulative":active_changed_steps,**current_metrics()}
            if coeff is not None:
                row.update(diagnostics(A,d,coeff,config.ridge,should_condition))
                row["diagnostic_state"]="pre-state-update A; current coefficient (VP exact solve, Basis-PINN post-coefficient-update)"
                row["active_mask"]=active.tolist()
            logs.append(row);last.update(row)
            write_json(out/"logs.json",logs);write_json(out/"status.json",row)
            print("PROGRESS",json.dumps({k:row[k] for k in ["epoch","err_u","err_target","common_loss"]}),flush=True)
        if diagnostics_allowed and a.checkpoint_every>0 and epoch%a.checkpoint_every==0:
            save_model(out/"checkpoint.pt",epoch)
        if diagnostics_allowed and epoch in manifest["checkpoint_milestones"]:
            save_model(out/f"checkpoint_{epoch}.pt",epoch)

    def finalize(epochs,timing_windows=None):
        windows=[] if timing_windows is None else timing_windows
        final=current_metrics()
        if coeff is not None:
            with torch.enable_grad():
                xy=data["xy_pde"].detach().clone().requires_grad_(True)
                _,ux,uy,lap=m.state_derivatives(model,xy)
                final_A,final_d=m.build_darcy_projection_system(xy,ux,uy,lap,data["source_pde"],basis,config.kappa_floor,config.weight_pde)
            final["final_coefficient_diagnostics"]=diagnostics(final_A,final_d,coeff,config.ridge,True)
            final["final_diagnostic_state"]="final state and saved coefficients; VP coefficient predates final state update as in original algorithm"
        with torch.no_grad():
            up=model(eval_xy);kp=field.value_only(eval_xy) if field is not None else config.kappa_floor+basis(eval_xy)@coeff
            np.savez_compressed(out/"predictions.npz",xy=eval_xy.cpu(),u_prediction=up.cpu(),u_truth=eval_u.cpu(),k_prediction=kp.cpu(),k_truth=eval_true.cpu())
        save_model(out/"final_model.pt",epochs)
        summary={"problem":"darcy","method":a.method,"seed":a.seed,"target":target.metadata(),
            "source_protocol":bool(getattr(a,"source_protocol",False)),
            "epochs":epochs,"maximum_epochs":a.epochs,"wall_seconds":time.perf_counter()-start,"completed":True,"run_kind":manifest["run_kind"],
            "basis_family":a.basis_family,"basis_size":a.basis_size,"basis_dimension":basis.output_dim,"ridge":a.ridge,
            "n_obs":a.n_obs,"observation_noise":a.noise,"approximation":oracle,"state_initialization_sha256":state_hash,
            "active_switches":active_switches,"active_changed_steps":active_changed_steps,
            "active_transition_count":active_transitions,"active_switch_frequency":active_changed_steps/max(active_transitions,1),
            "timing_windows":windows,**final}
        summary.update(freeze=freeze,extends_original_iteration_budget=epochs>400000,
            schedule_after_400000="same original constant Adam learning_rate=1e-3; no schedule change",
            setup_wall_seconds=runtime.setup_wall_seconds,setup_cpu_process_seconds=runtime.setup_cpu_process_seconds,
            setup_timing_note="One-time loading,data,model,oracle setup; reported separately and not charged as training-update compute")
        if windows:
            total_seconds=sum(t["compute_only_seconds"] for t in windows)
            total_steps=sum(t["measured_steps"] for t in windows)
            summary.update(timing_metadata(windows))
            summary.update(profiled_compute_only_seconds=total_seconds,profiled_training_steps=total_steps,
                mean_profiled_compute_seconds_per_step=total_seconds/total_steps,
                estimated_full_compute_only_seconds=epochs*total_seconds/total_steps)
            if a.max_compute_seconds is not None:
                summary.update(compute_budget_seconds=a.max_compute_seconds,actual_compute_only_seconds=total_seconds,
                    budget_reached=total_seconds>=a.max_compute_seconds,
                    compute_budget_overshoot_seconds=max(0,total_seconds-a.max_compute_seconds),
                    budget_stopping_resolution_steps=a.budget_profile_block)
            if a.max_compute_seconds is not None or a.measure_full_compute:
                summary.update(compute_only_seconds=total_seconds,compute_coverage="all_training_updates",
                    profile_valid=all(t["profile_valid"] for t in windows) and total_steps==epochs-runtime.start_iteration,
                    cpu_numeric_seconds=sum(t["cpu_numeric_seconds"] for t in windows),
                    gpu_kernel_seconds=sum(t["gpu_kernel_seconds"] for t in windows),
                    compute_budget_from_summary=None if a.compute_budget_from_summary is None else str(a.compute_budget_from_summary))
        if not all(math.isfinite(summary[k]) for k in ["err_u","err_target","common_loss"]):
            raise RuntimeError("Nonfinite final metrics; completion summary will not be published")
        write_json(out/"summary.json",summary)
        print("FINAL",json.dumps(summary),flush=True)
        return summary

    runtime.step=step;runtime.train_one_step=step;runtime.evaluate=current_metrics
    runtime.save_checkpoint=save_model;runtime.load_checkpoint=load_checkpoint;runtime.finalize=finalize
    runtime.get_coefficients=lambda:coeff
    if a.resume is not None:load_checkpoint(a.resume)
    runtime.setup_wall_seconds=time.perf_counter()-setup_wall_start
    runtime.setup_cpu_process_seconds=time.process_time()-setup_cpu_start
    manifest.update(setup_wall_seconds=runtime.setup_wall_seconds,setup_cpu_process_seconds=runtime.setup_cpu_process_seconds)
    write_json(out/"manifest.json",manifest);write_json(out/"config.json",manifest)
    return runtime


def run(a):
    runtime=build_stepper(a)
    if a.profile_only:
        from rebuttal_timing import profile_steps,benchmark_wall_steps,measure_memory_steps
        initial_metrics=runtime.evaluate();start_iteration=runtime.start_iteration
        runtime.suppress_diagnostics=True
        wall=memory=None
        # Memory comes before the profiler so process-lifetime RSS does not
        # inherit the profiler's trace/export high-water mark.
        if a.profile_memory_steps>0:
            runtime.load_checkpoint(a.resume)
            memory=measure_memory_steps(runtime.step,device=a.device,warmup_steps=a.profile_warmup,
                measured_steps=a.profile_memory_steps,start_iteration=start_iteration,label=a.profile_label)
            write_json(a.output_dir/"memory_profile.json",memory)
        if a.profile_wall_steps>0:
            runtime.load_checkpoint(a.resume)
            wall=benchmark_wall_steps(runtime.step,device=a.device,warmup_steps=a.profile_warmup,
                measured_steps=a.profile_wall_steps,start_iteration=start_iteration,label=a.profile_label)
            write_json(a.output_dir/"wall_profile.json",wall)
        runtime.load_checkpoint(a.resume)
        compute=profile_steps(runtime.step,device=a.device,warmup_steps=a.profile_warmup,
            measured_steps=a.profile_steps,start_iteration=start_iteration,label=a.profile_label,output_dir=a.output_dir/"compute")
        summary={"problem":"darcy","method":a.method,"seed":a.seed,"target":runtime.target.metadata(),
            "run_kind":"compute_profile","completed":True,"profile_valid":compute["profile_valid"],
            "source_protocol":runtime.manifest.get("source_protocol",False),
            "epoch_definition":runtime.manifest.get("epoch_definition","one state-network update"),
            "epochs":start_iteration,"checkpoint":str(a.resume),"freeze":runtime.manifest["freeze"],
            "compute_profile":compute,"wall_profile":wall,"memory_profile":memory,
            "per_step_compute_only_seconds":compute["per_step_compute_only_seconds"],
            "compute_only_seconds":compute["compute_only_seconds"],
            "wall_seconds":None if wall is None else wall["wall_seconds"],**initial_metrics}
        summary.update(setup_wall_seconds=runtime.setup_wall_seconds,setup_cpu_process_seconds=runtime.setup_cpu_process_seconds)
        summary.update(timing_metadata([compute]))
        write_json(a.output_dir/"summary.json",summary)
        print("FINAL",json.dumps(summary),flush=True)
        return summary
    iteration=runtime.start_iteration;timings=[];charged_compute=0
    budgeted=a.max_compute_seconds is not None
    limit=a.max_steps if a.max_steps is not None else math.inf if budgeted else a.epochs
    while iteration<limit:
        profile_here=(a.profile_steps>0 and a.profile_every>0 and iteration>=a.profile_after and
            (iteration-a.profile_after)%a.profile_every==0 and
            iteration+a.profile_warmup+a.profile_steps<=a.epochs)
        if budgeted or a.measure_full_compute or profile_here:
            from rebuttal_timing import profile_steps
            profile_all=budgeted or a.measure_full_compute
            measured=min(a.budget_profile_block,limit-iteration) if profile_all else a.profile_steps
            if profile_all:
                next_marks=[v for v in runtime.manifest["checkpoint_milestones"] if iteration<v<=iteration+measured]
                if next_marks:measured=min(next_marks)-iteration
            runtime.suppress_diagnostics=True
            result=profile_steps(runtime.step,device=a.device,warmup_steps=0 if profile_all else a.profile_warmup,
                measured_steps=measured,start_iteration=iteration,label=f"epoch_{iteration}",output_dir=a.output_dir/"timing"/f"epoch_{iteration}")
            runtime.suppress_diagnostics=False
            compact={key:result[key] for key in ("run_kind","profile_valid","label","start_iteration","warmup_steps","measured_steps","consumed_steps",
                "compute_only_seconds","per_step_compute_only_seconds","cpu_numeric_seconds","gpu_kernel_seconds","cpu_scopes_seconds")}
            compact.update(timing_metadata([result]))
            timings.append(compact);iteration+=result["consumed_steps"];charged_compute+=result["compute_only_seconds"]
            with (a.output_dir/"timing_windows.jsonl").open("a") as file:file.write(json.dumps(compact)+"\n")
            status={"epoch":iteration,"compute_only_seconds":charged_compute}
            if iteration%a.log_every==0 or iteration>=limit:status.update(runtime.evaluate())
            write_json(a.output_dir/"status.json",status)
            if iteration in runtime.manifest["checkpoint_milestones"]:
                runtime.save_checkpoint(a.output_dir/f"checkpoint_{iteration}.pt",iteration)
            if budgeted and charged_compute>=a.max_compute_seconds:break
        else:
            runtime.step(NullTiming(),iteration);iteration+=1
    return runtime.finalize(iteration,timings)


def main():
    run(parse_args())


if __name__=="__main__":
    main()

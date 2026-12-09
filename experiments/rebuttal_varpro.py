#!/usr/bin/env python3
"""Frozen-target VarPro-F1 accuracy and measured CPU compute-budget experiments.

The supplied SciPy solver and stopping tolerances are retained. All nonlinear
solver work (including finite-difference residuals and trust-region algebra) is
charged with a single-thread CPU clock. Dataset/feature preparation and final
evaluation/IO are outside this scope. A SciPy outer iteration is NOT a PINN
epoch; that distinction is recorded in every artifact.
"""
from __future__ import annotations
import argparse
import ast
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import types

import numpy as np
import torch
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits
from cosine_basis import CosineTensorBasis, cosine_metadata

ROOT=Path(__file__).resolve().parents[1]
VENDOR=next((ROOT/'source/aaai/varpro').rglob('fisher_kpp_varpro_f1.py')).parent
VERSION='varpro_compute_v1'


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


class MeasuredSolver:
    def __init__(self,budget=None):
        self.budget=budget;self.record={}

    def __call__(self,residual,beta0,*,jacobian=None,max_nfev,verbose=0):
        import common
        residual_calls=0;iterations=0;callback_times=[]
        def fun(x):
            nonlocal residual_calls
            residual_calls+=1
            return residual(x)
        if isinstance(jacobian,np.ndarray):
            constant=np.asarray(jacobian,dtype=np.float64)
            jac=lambda x:constant
        else:jac='2-point' if jacobian is None else jacobian
        start=time.process_time_ns();wall=time.perf_counter()
        def callback(intermediate_result):
            nonlocal iterations
            iterations+=1
            consumed=(time.process_time_ns()-start)*1e-9
            callback_times.append(consumed)
            if self.budget is not None and consumed>=self.budget:raise StopIteration
        result=least_squares(fun,np.asarray(beta0,dtype=np.float64).reshape(-1),
            jac=jac,max_nfev=int(max_nfev),verbose=0,callback=callback)
        consumed=(time.process_time_ns()-start)*1e-9
        elapsed=time.perf_counter()-wall
        converged=bool(result.success)
        reached=self.budget is not None and consumed>=self.budget
        self.record=dict(compute_only_seconds=consumed,cpu_numeric_seconds=consumed,
            gpu_kernel_seconds=0.,gpu_transfer_seconds=0.,timing_version='cpu_thread_v2',
            cpu_clock='process_time_ns',profile_valid=True,measured_steps=iterations,
            outer_iterations=iterations,residual_calls_including_finite_difference=residual_calls,
            nfev=int(result.nfev),njev=None if result.njev is None else int(result.njev),
            per_step_compute_only_seconds=consumed/max(1,iterations),
            iteration_units='SciPy outer iteration (includes numerical Jacobian and trust-region work); not an Adam epoch',
            compute_coverage='entire_nonlinear_solver',unmeasured_warmup_updates=0,
            compute_budget_seconds=self.budget,budget_reached=reached,
            solver_converged_before_budget=bool(self.budget is not None and not reached and converged),
            budget_termination='budget_reached' if reached else 'solver_converged' if converged else 'evaluation_cap',
            budget_overshoot_seconds=max(0.,consumed-self.budget) if self.budget is not None else None,
            budget_stopping_resolution='one SciPy outer iteration; all initial residual/Jacobian work charged',
            solver_status=int(result.status),solver_success=converged,
            solver_message=str(result.message),solver_wall_seconds=elapsed,
            compute_scope='Nonlinear optimization only; setup/features, evaluation, IO and transfers excluded',
            callback_compute_seconds=callback_times)
        summary=common.SolverSummary(success=converged,status=int(result.status),
            message=str(result.message),cost=float(result.cost),optimality=float(result.optimality),
            nfev=int(result.nfev),njev=None if result.njev is None else int(result.njev),elapsed_seconds=elapsed)
        return result.x,summary


def load_module(args):
    if getattr(args,'basis_family','sine')=='cosine' and args.problem!='elliptic':
        raise ValueError('The cosine target dictionary is supported only for Elliptic')
    sys.path.insert(0,str(VENDOR))
    filename={'fisher':'fisher_kpp','darcy':'darcy','parabolic':'parabolic','elliptic':'elliptic'}[args.problem]+'_varpro_f1.py'
    path=VENDOR/filename;tree=ast.parse(path.read_text())
    # Elliptic uses clean observations; the corrected native script has
    # observation_noise=0. Do not rewrite its sampler or add corruption.
    replacement=None
    if args.problem=='darcy':
        from darcy_runner import load_notebook,Target
        native,_=load_notebook('vp');target=Target(native,args.target,0.,3.)
        def replacement(xy):
            with torch.no_grad():return tuple(v.numpy().ravel() for v in target(torch.as_tensor(xy,dtype=torch.float64)))
        count=0
        for node in ast.walk(tree):
            if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
                name=node.targets[0].id;indices={'kappa_true':0,'kappa_true_x':1,'kappa_true_y':2,'k_truth':0}
                if name in indices:
                    xy='xy_eval' if name=='k_truth' else 'xy_pde'
                    node.value=ast.parse(f'_replacement_truth({xy})[{indices[name]}]',mode='eval').body;count+=1
        if count!=4:raise ValueError('Unexpected native Darcy truth assignments')
    module=types.ModuleType('rebuttal_varpro_'+args.problem);module.__file__=str(path)
    module._replacement_truth=replacement
    exec(compile(ast.fix_missing_locations(tree),str(path),'exec'),module.__dict__)
    if args.problem=='fisher':
        from rebuttal_fisher import dataset
        data_args=types.SimpleNamespace(target=args.target,noise=args.noise,data_root=args.data_root)
        data_path=dataset(data_args);module.generate_dataset=lambda config:data_path
        old_cls=module.TrainConfig
        def train_config(*a,**kw):
            kw['max_observations']=args.n_observations or 1200
            return old_cls(*a,**kw)
        module.TrainConfig=train_config
    elif args.problem=='elliptic':
        core=module.original
        if not hasattr(core,'_native_sine_basis'):
            core._native_sine_basis=core.SineTensorBasis
        core.SineTensorBasis=(CosineTensorBasis if getattr(args,'basis_family','sine')=='cosine'
                              else core._native_sine_basis)
    elif args.problem=='parabolic':
        core=module.original;old_build=core.build_training_sets
        def build(cfg,data,device):
            cfg.use_full_observation=args.n_observations is None;cfg.n_obs=args.n_observations or 1024
            train=old_build(cfg,data,device)
            if args.noise:
                g=torch.Generator(device=device).manual_seed(args.seed+100000)
                clean=train['u_obs'];train['u_obs']=clean+args.noise*clean.abs().max()*torch.randn(clean.shape,device=device,generator=g)
            return train
        core.build_training_sets=build
    return module,path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--problem',required=True,choices=['darcy','fisher','parabolic','elliptic'])
    p.add_argument('--method',default='varprof1',choices=['varprof1'])
    p.add_argument('--target',required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--frozen-target',type=Path,default=ROOT/'configs/frozen_targets.json')
    p.add_argument('--noise',type=float,default=0.);p.add_argument('--n-observations',type=int)
    p.add_argument('--basis-family',choices=['sine','cosine'],default='sine')
    p.add_argument('--data-root',type=Path,default=ROOT/'datasets/fisher')
    p.add_argument('--device',default='cpu',choices=['cpu'])
    p.add_argument('--profile-only',action='store_true');p.add_argument('--measure-full-compute',action='store_true')
    p.add_argument('--compute-budget-from-summary',type=Path);p.add_argument('--max-compute-seconds',type=float)
    p.add_argument('--smoke-test',action='store_true');p.add_argument('--max-nfev',type=int,default=400000)
    args=p.parse_args()
    if args.basis_family=='cosine' and args.problem!='elliptic':
        p.error('The cosine target dictionary is supported only for Elliptic')
    if sum((args.profile_only,args.measure_full_compute,args.compute_budget_from_summary is not None,args.max_compute_seconds is not None))>1:p.error('Choose one compute mode')
    if args.max_nfev!=400000 and not args.smoke_test:p.error('Nonstandard cap requires --smoke-test')
    if args.problem in ('darcy','fisher') and not args.smoke_test:
        if not args.frozen_target:p.error('Frozen target required')
        freeze=json.loads(args.frozen_target.read_text())
        if freeze[args.problem]['target']!=args.target or not freeze.get('do_not_reselect_from_validation'):p.error('Target differs from freeze')
        if args.problem=='darcy':
            from rebuttal_darcy import registered_target_spec
            expected_spec=registered_target_spec(args.target)
        else:
            from fisher_runner import CANDIDATES
            expected_spec=CANDIDATES[args.target]
        if freeze[args.problem]['target_spec']!=expected_spec:p.error('Frozen target formula mismatch')
    if args.problem in ('parabolic','elliptic') and args.target!='original':p.error('Source problems retain original truth')
    if args.problem=='elliptic' and (args.noise!=0. or args.n_observations is not None):
        p.error('Corrected Elliptic VarPro uses clean observations and all observations; pass --noise 0 without --n-observations')
    if args.problem=='darcy' and (args.noise!=0 or args.n_observations not in (None,256)):p.error('Darcy VarPro robustness not in this protocol')
    if args.compute_budget_from_summary:
        ref=json.loads(args.compute_budget_from_summary.read_text())
        if not ref.get('profile_valid') or not ref.get('is_complete_original_budget'):p.error('Reference must be valid full measured training')
        expected_method='vanilla100' if args.problem in ('darcy','fisher') else 'vanilla_weighted'
        if ref.get('method')!=expected_method or ref.get('compute_coverage')!='all_training_updates':p.error('Reference must measure every weighted Vanilla update')
        if args.problem=='darcy' and ref.get('source_protocol') is not True:p.error('Darcy reference must use native weighted Vanilla')
        ref_target=ref.get('target')
        if isinstance(ref_target,dict):ref_target=ref_target.get('name')
        if ref.get('problem')!=args.problem or ref.get('seed')!=args.seed or ref_target!=args.target:p.error('Reference condition mismatch')
        if ref.get('noise',ref.get('observation_noise',0.))!=args.noise:p.error('Reference noise mismatch')
        ref_n=ref.get('n_observations',ref.get('n_obs'))
        if args.n_observations is not None and ref_n!=args.n_observations:p.error('Reference observation count mismatch')
        recorded_freeze=ref.get('frozen_target_sha256',ref.get('freeze',{}).get('sha256'))
        if recorded_freeze and recorded_freeze!=hashlib.sha256(args.frozen_target.read_bytes()).hexdigest():p.error('Reference frozen-target checksum mismatch')
        args.max_compute_seconds=ref['compute_only_seconds']
    if args.max_compute_seconds is not None and args.max_compute_seconds<=0:p.error('Positive budget required')
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'summary.json').exists():raise FileExistsError('Refusing to overwrite a result')
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        module,path=load_module(args)
        # Accuracy runs retain the supplied solver, without a profiling callback.
        measured = args.profile_only or args.measure_full_compute or args.max_compute_seconds is not None
        solver=MeasuredSolver(args.max_compute_seconds) if measured else None
        if solver is not None:
            module.run_nonlinear_least_squares=solver
        start=time.perf_counter()
        kwargs=dict(output_dir=str(args.output/'native'),seed=args.seed,max_nfev=args.max_nfev,verbose=0,smoke_test=args.smoke_test)
        if args.problem in ('darcy','fisher'):kwargs['projection_solver']='lstsq'
        module.run(**kwargs)
        elapsed=time.perf_counter()-start
    metrics=json.loads((args.output/'native/metrics.json').read_text())
    basis_metadata={}
    if args.problem=='elliptic':
        hp=metrics['hyperparameters'];size=int(hp['source_max_mode'])
        basis_metadata=dict(basis_family=args.basis_family,basis_size=size,
            native_basis_family=args.basis_family,native_basis_size=size,
            native_basis_dimension=size*size,alpha=float(hp['ridge']))
        if args.basis_family=='cosine':
            basis_metadata.update(cosine_metadata(size))
            hp.update(source_basis_family='tensor_cosine',source_mode_count_per_axis=size,
                source_minimum_mode=0,source_maximum_mode=size-1,
                source_basis_normalization='none',source_basis_dimension=size*size)
            write(args.output/'native/metrics.json',metrics)
    error_key={'fisher':'err_r','darcy':'err_k','elliptic':'err_f','parabolic':'err_f'}[args.problem]
    kind='cpu_smoke' if args.smoke_test else 'compute_profile' if args.profile_only else 'matched_compute_budget' if args.max_compute_seconds is not None else 'full_original_budget'
    algorithm_version='elliptic_varpro_noise0_v2' if args.problem=='elliptic' else VERSION
    summary=dict(problem=args.problem,method='varprof1',target=args.target,seed=args.seed,
        err_u=metrics['err_u'],err_target=metrics[error_key],noise=args.noise,n_observations=args.n_observations,
        epochs=None,max_nfev=args.max_nfev,run_kind=kind,
        is_complete_original_budget=not args.smoke_test and args.max_compute_seconds is None,
        completed=True,algorithm_version=algorithm_version,execution_device='cpu',wall_seconds=elapsed,
        **(solver.record if solver is not None else {'timing_enabled': False, 'native_solver_summary': metrics['solver']}))
    summary['frozen_target_sha256']=hashlib.sha256(args.frozen_target.read_bytes()).hexdigest() if args.frozen_target else None
    if args.problem=='elliptic':
        summary['observation_noise_protocol']='Corrected Table 1 protocol: clean observations (noise=0); native sampler unchanged'
        summary['native_objective']=metrics['solver']['cost']
        summary['native_objective_definition']='SciPy cost=0.5*||residual||^2: weighted PDE/Neumann-BC/observation MSEs plus weight_pde*ridge*||coefficients||^2, all multiplied by 0.5'
    if args.smoke_test:summary['is_complete_original_budget']=False
    summary.update(basis_metadata)
    manifest=dict(problem=args.problem,method='varprof1',target=args.target,seed=args.seed,algorithm_version=algorithm_version,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (path,VENDOR/'common.py')},
        frozen_target_sha256=hashlib.sha256(args.frozen_target.read_bytes()).hexdigest() if args.frozen_target else None,
        args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        setup_scope='Feature construction and one-time factorization excluded from optimization compute; total wall includes these and IO.',
        solver_stopping='Original tolerances retained; converged solution may use less than available common budget. No dummy updates charged.')
    manifest.update(basis_metadata)
    write(args.output/'manifest.json',manifest);write(args.output/'summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Frozen-target Fisher validation/ablations. Full runs require a frozen-target JSON.

Defaults retain the supplied 400k schedules, 8x8 RBF,1% noise,1200 observations,
alpha1e-5. No full run is launched by importing this module. CPU smoke is explicit.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import fcntl
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import types
import uuid
import numpy as np
import torch
from fisher_runner import ROOT,SOURCE,CANDIDATES,target_reaction,replace_target,fd,ft,fb,DataConfig,TrainConfig,QuietProgress
from fisher_rebuttal_support import (TensorBSpline2D,TrainingHook,instrument_benchmark,training_generator,
    common_objective,approximation_floor)

CORE={'vp':'vp','basis_pinn':'hpinn','vanilla100':'vanilla','vanilla':'vanilla','hpinn':'hpinn'}
ALL_METHODS=tuple(CORE)+('multiadam','bpn','varprof1')


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def tensor_fingerprint(values):
    h=hashlib.sha256()
    for key in sorted(values):
        h.update(key.encode());h.update(values[key].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def write_json(path,payload):
    Path(path).write_text(json.dumps(payload,indent=2,allow_nan=True))


def resolve_target(args):
    if args.smoke_test:
        args.target=args.target or 'analytic_wide';return {'smoke_only':True}
    if args.frozen_target is None:raise ValueError('Full validation requires --frozen-target; target selection must finish before new seeds are evaluated.')
    freeze=json.loads(args.frozen_target.read_text());entry=freeze.get('fisher',freeze)
    target=entry['target']
    if target=='analytic':target='analytic_wide'
    if args.target is not None and args.target!=target:raise ValueError('Target differs from frozen Fisher target')
    if entry.get('target_spec')!=CANDIDATES[target]:raise ValueError('Frozen target formula differs from current registered formula')
    if freeze.get('do_not_reselect_from_validation') is not True:raise ValueError('Freeze must state do_not_reselect_from_validation=true')
    args.target=target
    return {'path':str(args.frozen_target),'sha256':digest(args.frozen_target),'frozen_at':freeze.get('frozen_at'),
        'validation_seeds':freeze.get('validation_seeds'),'do_not_reselect_from_validation':True}


def dataset(args):
    # Retain the1200-observation parent pool. Sparsity changes only the original
    # benchmark max_observations subsampling; the noise scale uses the same pool.
    folder=args.data_root/args.target/f'noise_{args.noise:g}'
    folder.mkdir(parents=True,exist_ok=True);path=folder/'data.npz'
    with (folder/'data.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():
            with np.load(path) as a:
                spec=json.loads(str(a['target_definition_json'].item()))
                cfg=json.loads(str(a['config_json'].item()))
                if spec!=CANDIDATES[args.target] or cfg['observation_noise']!=args.noise:
                    raise ValueError('Cached Fisher data do not match target/noise')
            return path
        cfg=DataConfig(n_basis_x=8,n_basis_y=8,observation_noise=args.noise,output_path=str(path))
        solve=replace_target(fd.solve_fisher_kpp,'r_true_flat','target_function(xy)',
            {'target_function':lambda xy:target_reaction(xy,args.target)})
        arrays=solve(cfg);arrays.update(fd.sample_observations(arrays,cfg))
        arrays.update(config_json=np.asarray(json.dumps(asdict(cfg))),target_candidate=np.asarray(args.target),
            target_definition_json=np.asarray(json.dumps(CANDIDATES[args.target])),
            c_true_role=np.asarray('Original-reference coefficients only; not exact modified-target coefficients'))
        tmp=folder/f'data.{uuid.uuid4().hex}.npz';np.savez_compressed(tmp,**arrays);tmp.replace(path)
    return path


def config(args,output,*,reference=False):
    weight=1. if args.method in ('vanilla','hpinn') and not reference else 100.
    return TrainConfig(seed=args.seed,device=args.device,epochs=args.epochs,
        n_basis_x=args.basis_size,n_basis_y=args.basis_size,max_observations=args.n_observations,
        weight_obs=weight,weight_ic=weight,weight_bc=weight,smoothness_lambda=args.alpha,
        staged_warmup_fraction=.25,vp_solve_every=1,output_dir=str(output))


def make_benchmark(args,path,output,*,reference=False):
    b=ft.FisherKPPBenchmark(path,config(args,output,reference=reference))
    if args.basis_family=='bspline':b.basis=TensorBSpline2D(args.basis_size).to(device=b.device,dtype=b.dtype)
    return b


def prepare_core(args,path):
    if args.method in ('vanilla','vanilla100','hpinn'):
        raise ValueError('Fisher vanilla/weighted and hPINN require corrected independent target-MLP adapters; the historical basis-core labels are disabled. Basis-PINN retains its explicit matched path.')
    b=make_benchmark(args,path,args.output/'native')
    shared=b.make_shared_initialization()
    hook=TrainingHook(b,diagnostic_every=args.diagnostic_every,time_budget=args.wall_seconds,
        max_steps=args.max_steps,output_dir=args.output,resume_checkpoint=args.resume_checkpoint)
    if args.max_compute_seconds:hook.iteration_limit=args.max_steps or 10**12
    hook.initial_state_sha256=tensor_fingerprint(shared['state_dict'])
    hook.training_points_sha256=tensor_fingerprint(b.training_points)
    write_json(args.output/'initialization_fingerprint.json',{'state_sha256':hook.initial_state_sha256,
        'training_points_sha256':hook.training_points_sha256,'coefficient_offset':shared['coefficient_offset']})
    hook.experiment_metadata={'target':args.target,'seed':args.seed,'method':args.method,'basis_family':args.basis_family,'basis_size':args.basis_size,
        'alpha':args.alpha,'noise':args.noise,'n_observations':args.n_observations,
        'frozen_target_sha256':digest(args.frozen_target) if args.frozen_target else None}
    instrument_benchmark(b,hook)
    generator=training_generator(b,CORE[args.method],shared,hook,matched_basis=args.method=='basis_pinn')
    return b,shared,hook,generator


def finish_core(args,path,b,hook,result,elapsed):
    # Actual final coefficients after projected-Adam update; original VP retains
    # its native pre-state-update conditional solve, as in the supplied code.
    model=result['model'];coeff=hook.latest_module().detach() if hook.latest_module is not None else hook.latest_coeff
    torch.save({'model_state':model.state_dict(),'coeff':coeff.cpu(),'config':asdict(b.config),
        'basis_family':args.basis_family,'method':args.method,'epoch':hook.steps},args.output/'final_model.pt')
    with torch.no_grad():
        r=b.reaction_from_coeff(b.eval_xy,coeff).cpu().numpy();u=model(b.state_eval_txy).cpu().numpy()
    truth=target_reaction(b.eval_xy.cpu().double().numpy(),args.target)
    metrics=b.evaluate(model,coeff)
    common=common_objective(model,lambda xy:b.reaction_from_coeff(xy,coeff),b)
    native_losses=b.joint_losses(model,coeff)
    native={k:float(v.detach().cpu()) for k,v in native_losses.items()}
    hook.latest_coeff=coeff;hook.latest_phase='posthoc_final';hook.sample_diagnostics()
    diagnostics=hook.payload();last_diagnostic=diagnostics['condition_samples'][-1] if diagnostics['condition_samples'] else {}
    np.savez_compressed(args.output/'predictions.npz',reaction_xy=b.eval_xy.cpu().numpy(),reaction_truth=b.r_true_eval.cpu().numpy(),
        reaction_analytic_truth=truth,reaction_pred=r,state_txy=b.state_eval_txy.cpu().numpy(),state_truth=b.state_true_eval.cpu().numpy(),state_pred=u)
    floor_basis=(fb.PositivePartitionRBF2D(args.basis_size,args.basis_size,1.35) if args.basis_family=='rbf' else TensorBSpline2D(args.basis_size))
    floor=approximation_floor(floor_basis,args.target)
    summary={'problem':'fisher','method':args.method,'target':args.target,'seed':args.seed,'epochs':hook.steps,
        'planned_epochs':args.epochs,'wall_seconds':elapsed,'initial_state_sha256':hook.initial_state_sha256,
        'training_points_sha256':hook.training_points_sha256,'noise':args.noise,'n_observations':args.n_observations,
        'basis_family':args.basis_family,'basis_size':args.basis_size,'alpha':args.alpha,
        'err_u':metrics['state_final_rel_l2'],'err_target':metrics['reaction_rel_l2'],
        'err_target_analytic':float(np.linalg.norm(r.ravel()-truth)/np.linalg.norm(truth)),
        'own_loss_components':native,'own_loss':float(b.total_loss(native_losses).detach().cpu()),
        'approximation':floor,'nnls_solve_count':diagnostics['nnls_solve_count'],
        'nnls_kkt_max':diagnostics['nnls_kkt_max'] if diagnostics['nnls_solve_count'] else None,
        'nnls_kkt_mean':diagnostics['nnls_kkt_mean'] if diagnostics['nnls_solve_count'] else None,
        'active_set_flip_rate':diagnostics['active_set_flip_events']/max(1,diagnostics['nnls_solve_count']-1) if diagnostics['nnls_solve_count'] else None,
        'final_active_fraction':float((coeff.cpu().numpy()<=hook.active_tol).mean()),
        'final_condition_design':last_diagnostic.get('condition_design'),
        'final_condition_augmented':last_diagnostic.get('condition_augmented'),
        'final_conditional_kkt':last_diagnostic.get('kkt_latest_design'),
        'is_complete_original_budget':hook.steps==400000 and args.epochs==400000 and not args.smoke_test and not args.max_compute_seconds and not args.wall_seconds,
        'run_type':'cpu_smoke' if args.smoke_test else 'matched_compute' if args.max_compute_seconds else 'compute_reference' if args.measure_full_compute else 'matched_wall_budget' if args.wall_seconds else 'frozen_target_validation',
        'run_kind':'compute_reference' if args.measure_full_compute else 'matched_compute_budget' if args.max_compute_seconds else 'cpu_smoke' if args.smoke_test else 'full' if hook.steps==400000 and args.epochs==400000 and not args.wall_seconds else 'partial_training',
        'frozen_target_sha256':digest(args.frozen_target) if args.frozen_target else None,
        'phase_steps':hook.phase_steps,
        'final_coefficients_convention':'VP native last conditional solve before final state update; Adam methods use final updated coefficients',**common}
    validation=clean_validation_benchmark(args,path)
    clean=common_objective(model,lambda xy:b.reaction_from_coeff(xy,coeff),validation)
    summary['training_common_loss']=common['common_loss'];summary['training_common_loss_components']=common['common_loss_components']
    summary.update(validation_fields(clean,validation))
    write_json(args.output/'diagnostics.json',hook.payload());write_json(args.output/'summary.json',summary)
    return summary


def run_core(args,path):
    if args.method in ('vanilla','vanilla100'):
        from fisher_mlp_baseline import run
        return run(args,path)
    if args.method=='hpinn':
        from fisher_extra_baselines import run
        return run(args,path)
    if args.measure_full_compute or args.max_compute_seconds:return run_compute(args,path)
    b,shared,hook,generator=prepare_core(args,path)
    torch.save(shared['state_dict'],args.output/'shared_initialization.pt')
    start=time.perf_counter()
    while True:
        try:next(generator)
        except StopIteration as done:result=done.value;break
    return finish_core(args,path,b,hook,result,time.perf_counter()-start)


def original_extra(args,path):
    if args.method in ('multiadam','bpn'):
        from fisher_extra_baselines import run
        return run(args,path)
    if (args.noise,args.n_observations,args.basis_size,args.basis_family,args.alpha)!=(.01,1200,8,'rbf',1e-5):
        raise ValueError('Original extra baselines retain original configs; use core methods for controlled ablations.')
    if args.wall_seconds or args.max_steps or args.resume_checkpoint or args.measure_full_compute or args.max_compute_seconds:
        raise ValueError('Extra baseline time-budget/resume hooks must be explicitly implemented, not approximated by epochs.')
    from fisher_baselines import run_multiadam,run_bpn,run_varpro,notebook_module
    old=types.SimpleNamespace(candidate=args.target,seed=args.seed,device=args.device,epochs=args.epochs,
        stop_after=None,output=args.output/'native')
    if args.smoke_test and args.method=='bpn':
        m=notebook_module(SOURCE/'bpn_fisher_final.ipynb','fisher_rebuttal_bpn_smoke')
        m.CONFIG.seed=args.seed;m.BPN.warmup_epochs=1;m.BPN.outer_iters=1;m.BPN.finetune_epochs=1
        m.make_problem_data=replace_target(m.make_problem_data,'r_true','target_function(xy)',{'target_function':lambda xy:target_reaction(xy,args.target)})
        m.trange=lambda *a,**kw:QuietProgress(range(*a))
        start=time.perf_counter();features=m.FEATURES()
        logs,model,coeff,data=m.train_bpn(m.CONFIG,m.BPN,features,device=torch.device('cpu'),monitor=None)
        native=old.output/args.target/f'seed_{args.seed}'/'bpn';native.mkdir(parents=True,exist_ok=True)
        torch.save({'model':model.state_dict(),'coeff':coeff.cpu(),'logs':logs},native/'checkpoint.pt')
        metric=m.evaluate(model,features,coeff,data,m.CONFIG)
        write_json(native/'summary.json',{'problem':'fisher','method':'bpn','seed':args.seed,'target':args.target,
            'epochs':2,'err_u':metric['err_u'],'err_target':metric['err_r'],'wall_seconds':time.perf_counter()-start,
            'is_complete_original_budget':False,'run_type':'cpu_smoke','bpn_smoke_config':asdict(m.BPN)})
    elif args.method=='multiadam':run_multiadam(old,path,ROOT,SOURCE,QuietProgress)
    elif args.method=='bpn':run_bpn(old,path,ROOT,SOURCE,QuietProgress,target_reaction,replace_target)
    else:run_varpro(old,path,ROOT)
    bundle=old.output/args.target/f'seed_{args.seed}'/args.method
    summary=json.loads((bundle/'summary.json').read_text())
    b=make_benchmark(args,path,args.output/'common_evaluation',reference=True)
    if args.method=='multiadam':
        m=notebook_module(SOURCE/'fisher_multiadam_final.ipynb','fisher_rebuttal_multiadam_eval')
        saved=torch.load(bundle/'final_checkpoint.pt',map_location=b.device,weights_only=False)
        mu=m.StateMLP((3,64,64,64,64,1),b.t_final).to(b.device)
        mr=m.ReactionMLP((2,64,64,64,64,1),.5,1.).to(b.device)
        mu.load_state_dict(saved['model_u']);mr.load_state_dict(saved['model_r'])
        reaction=mr
        common=common_objective(mu,reaction,b)
        torch.save(saved,args.output/'final_model.pt')
    elif args.method=='bpn':
        m=notebook_module(SOURCE/'bpn_fisher_final.ipynb','fisher_rebuttal_bpn_eval')
        saved=torch.load(bundle/'checkpoint.pt',map_location=b.device,weights_only=False)
        mu=m.MLP((3,64,64,64,64,1)).to(b.device);mu.load_state_dict(saved['model'])
        basis=m.PositivePartitionRBF2D(12,12,1.35).to(b.device);c=saved['coeff'].to(b.device)
        reaction=lambda xy:.5+basis(xy)@c
        common=common_objective(mu,reaction,b)
        torch.save({'model_state':saved['model'],'coeff':saved['coeff'],'config':asdict(m.CONFIG)},args.output/'final_model.pt')
    else:
        common=varpro_common(bundle,b)
        torch.save({'state_output_coefficients':np.load(bundle/'state_output_coefficients.npy'),
            'inverse_coefficients':np.load(bundle/'inverse_coefficients.npy'),'seed':args.seed,
            'architecture':b.config.hidden_dims},args.output/'final_model.pt')
    clean_b=clean_validation_benchmark(args,path)
    if args.method=='varprof1':
        clean=varpro_common(bundle,clean_b,model_seed=args.seed)
        with np.load(bundle/'predictions.npz') as a:
            np.savez_compressed(args.output/'predictions.npz',**{k:a[k] for k in a.files})
    else:
        clean=common_objective(mu,reaction,clean_b)
        with torch.no_grad():
            rp=reaction(b.eval_xy).cpu().numpy();up=mu(b.state_eval_txy).cpu().numpy()
        np.savez_compressed(args.output/'predictions.npz',reaction_xy=b.eval_xy.cpu().numpy(),reaction_pred=rp,
            reaction_truth=b.r_true_eval.cpu().numpy(),state_txy=b.state_eval_txy.cpu().numpy(),state_pred=up,state_truth=b.state_true_eval.cpu().numpy())
    summary.update(common)
    summary['training_common_loss']=common['common_loss'];summary['training_common_loss_components']=common['common_loss_components']
    summary.update(validation_fields(clean,clean_b))
    summary.update(native_basis_size=12 if args.method=='bpn' else 8 if args.method=='varprof1' else None,
        basis_size=12 if args.method=='bpn' else 8 if args.method=='varprof1' else None,
        basis_family='neural_network' if args.method=='multiadam' else 'rbf',common_reference_basis_size=args.basis_size)
    summary.update(target=args.target,noise=args.noise,n_observations=args.n_observations,
        native_bundle=str(bundle),run_type='cpu_smoke' if args.smoke_test else 'frozen_target_validation',
        run_kind='cpu_smoke' if args.smoke_test else 'full',frozen_target_sha256=digest(args.frozen_target) if args.frozen_target else None)
    write_json(args.output/'summary.json',summary)
    return summary


def varpro_common(bundle,b,model_seed=None):
    vendor=next((ROOT/'source/aaai/varpro').rglob('fisher_kpp_varpro_f1.py')).parent
    sys.path.insert(0,str(vendor))
    from common import random_feature_jet,random_feature_values
    beta=np.load(bundle/'state_output_coefficients.npy');coeff=np.load(bundle/'inverse_coefficients.npy')
    model_seed=b.config.seed if model_seed is None else model_seed
    def arr(x):return x.detach().cpu().double().numpy()
    opts=dict(input_scale=(2./b.t_final,2.,2.),input_shift=(-1.,-1.,-1.))
    def features(x):return random_feature_values(arr(x),b.config.hidden_dims,model_seed,**opts)
    p=b.training_points;pde=arr(p['pde'])
    value,first,second=random_feature_jet(pde,b.config.hidden_dims,model_seed,**opts)
    u=value@beta;r=.5+b.basis.numpy(pde[:,1:])@coeff
    residual=first[:,:,0]@beta-b.diffusion*((second[:,:,1]+second[:,:,2])@beta)-r*u*(1-u)
    _,first_bc,_=random_feature_jet(arr(p['bc']),b.config.hidden_dims,model_seed,**opts)
    nd=np.where(arr(p['bc_axis']).reshape(-1,1)==1,first_bc[:,:,1],first_bc[:,:,2])@beta
    losses={'pde':float(np.mean(residual**2)),'obs':float(np.mean((features(p['obs'])@beta-arr(p['obs_u']).ravel())**2)),
        'ic':float(np.mean((features(p['ic'])@beta-arr(p['ic_u']).ravel())**2)),'bc':float(np.mean(nd**2))}
    return {'common_loss':losses['pde']+100*(losses['obs']+losses['ic']+losses['bc']),
        'common_loss_components':losses,'common_loss_weights':{'pde':1.,'obs':100.,'ic':100.,'bc':100.},
        'common_loss_note':'Same core collocation/data objective; raw random-feature linear readout derivatives evaluated analytically; no coefficient-specific penalty.'}


def profile_core(args,path):
    if args.method in ('vanilla','vanilla100'):
        from fisher_mlp_baseline import profile
        return profile(args,path)
    if args.method in ('hpinn','multiadam','bpn'):
        from fisher_extra_baselines import profile
        return profile(args,path)
    if args.method not in CORE:raise ValueError('Use original-extra profile adapters for non-core algorithms')
    from rebuttal_timing import profile_steps,benchmark_wall_steps,measure_memory_steps
    import gc
    def independent_probe(probe):
        benchmark,shared,probe_hook,probe_generator=prepare_core(args,path)
        probe_hook.measurement_mode=True
        if args.profile_warmup+args.profile_steps > args.epochs-probe_hook.start_epoch+1:
            raise ValueError('Profile consumes more steps than remain in original schedule')
        def step(timing,iteration):
            probe_hook.timing=timing;return next(probe_generator)
        return probe(step,device=args.device,warmup_steps=args.profile_warmup,
            measured_steps=args.profile_steps,start_iteration=probe_hook.steps,label=args.profile_label)
    # Memory is measured before any profiler can inflate the process lifetime
    # high-water mark. Every probe independently restores the same checkpoint.
    memory=independent_probe(measure_memory_steps)
    gc.collect()
    if torch.device(args.device).type=='cuda':torch.cuda.empty_cache()
    wall=independent_probe(benchmark_wall_steps)
    gc.collect()
    if torch.device(args.device).type=='cuda':torch.cuda.empty_cache()
    b,shared,hook,generator=prepare_core(args,path)
    # Initialization was primed outside measured steps; no free training update.
    hook.measurement_mode=True
    if args.profile_warmup+args.profile_steps > args.epochs-hook.start_epoch+1:
        raise ValueError('Profile consumes more steps than remain in original schedule')
    def step(timing,iteration):
        hook.timing=timing;return next(generator)
    result=profile_steps(step,device=args.device,warmup_steps=args.profile_warmup,
        measured_steps=args.profile_steps,start_iteration=hook.steps,label=args.profile_label,output_dir=args.output)
    hook.measurement_mode=False
    coeff=hook.latest_module().detach() if hook.latest_module is not None else hook.latest_coeff
    metrics=b.evaluate(hook.latest_model,coeff)
    result.update(problem='fisher',method=args.method,seed=args.seed,target=args.target,
        err_u=metrics['state_final_rel_l2'],err_target=metrics['reaction_rel_l2'],epochs_consumed=hook.steps-hook.start_epoch+1,
        frozen_target_sha256=digest(args.frozen_target) if args.frozen_target else None,
        unprofiled_memory=memory,unprofiled_wall=wall,
        probe_restoration='Memory, wall and compute probes each restore the same checkpoint or initialization. Memory probe precedes profiler setup.',
        excluded_transfer_conversion_note='Host conversion internal to the original H2D as_tensor call is excluded with transfer; no source transfer-path changes.')
    write_json(args.output/'summary.json',result)
    write_json(args.output/'profile_context.json',{'checkpoint':str(args.resume_checkpoint) if args.resume_checkpoint else None,
        'model_state':'checkpoint' if args.resume_checkpoint else 'initialization','training_config':asdict(b.config),
        'method':args.method,'profile_label':args.profile_label,'final_profiled_epoch':hook.steps})
    return result


def clean_validation_benchmark(args,path):
    """A fixed clean physical objective, independent of training seed/noise/count."""
    folder=args.data_root/args.target/'clean_validation';folder.mkdir(parents=True,exist_ok=True)
    destination=folder/'data.npz'
    with (folder/'data.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not destination.exists():
            arrays=fd.load_dataset(path)
            nt,ny,nx=arrays['u'].shape
            it=np.searchsorted(arrays['t'],arrays['obs_t']);ix=np.searchsorted(arrays['x'],arrays['obs_x']);iy=np.searchsorted(arrays['y'],arrays['obs_y'])
            excluded=(it-1)*ny*nx+iy*nx+ix
            available=np.setdiff1d(np.arange((nt-1)*ny*nx),excluded,assume_unique=False)
            selected=np.random.default_rng(20261026).choice(available,size=1200,replace=False)
            it=selected//(ny*nx)+1;spatial=selected%(ny*nx);iy=spatial//nx;ix=spatial%nx
            clean=arrays['u'][it,iy,ix]
            arrays.update(obs_t=arrays['t'][it],obs_x=arrays['x'][ix],obs_y=arrays['y'][iy],
                obs_u=clean,obs_u_clean=clean,noise_std=np.asarray(0.))
            cfg=json.loads(str(arrays['config_json'].item()));cfg.update(seed=20261026,observation_noise=0.,output_path=str(destination))
            arrays['config_json']=np.asarray(json.dumps(cfg));arrays['evaluation_only']=np.asarray(True)
            temporary=folder/f'data.{uuid.uuid4().hex}.npz';np.savez_compressed(temporary,**arrays);temporary.replace(destination)
    cfg=config(args,args.output/'clean_validation',reference=True);cfg.seed=271828;cfg.max_observations=1200
    return ft.FisherKPPBenchmark(destination,cfg)


def validation_fields(common,benchmark):
    h=hashlib.sha256()
    for key in sorted(benchmark.training_points):h.update(benchmark.training_points[key].detach().cpu().numpy().tobytes())
    return {'common_loss':common['common_loss'],'common_loss_components':common['common_loss_components'],
        'common_loss_weights':common['common_loss_weights'],'common_loss_note':'Fixed clean shared validation objective; training objective retained separately.',
        'common_validation_loss':common['common_loss'],
        'common_validation_components':common['common_loss_components'],
        'common_validation_weights':common['common_loss_weights'],
        'common_validation_points_sha256':h.hexdigest(),
        'common_validation_protocol':'Fixed collocation seed271828;1200 noiseless FD observations with seed20261026 excluding the canonical1200 training-observation pool. Same across all training seeds/noise/sparsity. Original BPN sampler can overlap by chance.'}


def run_compute(args,path):
    from rebuttal_timing import profile_steps,NullTiming,cpu_clock_metadata
    if args.resume_checkpoint:raise ValueError('Matched compute and full references must start fresh; checkpoint profiles use --profile-only')
    if args.measure_full_compute and (args.resume_checkpoint or args.max_steps):raise ValueError('Full compute reference must start fresh and account every original update')
    if args.measure_full_compute and args.max_compute_seconds:raise ValueError('Choose either full reference measurement or a matched compute budget')
    b,shared,hook,generator=prepare_core(args,path)
    torch.save(shared['state_dict'],args.output/'shared_initialization.pt')
    start=time.perf_counter();initial_epoch=hook.steps
    totals={'compute_only_seconds':0.,'gpu_kernel_seconds':0.,'cpu_numeric_seconds':0.,
        'cpu_numeric_process_seconds_diagnostic':0.,'cpu_numeric_thread_seconds_diagnostic':0.}
    clock_metadata=cpu_clock_metadata(args.device)
    scope_totals={key:{} for key in ('cpu_scopes_seconds','cpu_scopes_process_seconds_diagnostic','cpu_scopes_thread_seconds_diagnostic')}
    blocks=[];valid=True;hook.measurement_mode=True
    limit=args.epochs if args.measure_full_compute else (args.max_steps or 10**12)
    while hook.steps<limit:
        count=min(args.compute_block_steps,limit-hook.steps);before=hook.steps
        def step(timing,iteration):hook.timing=timing;return next(generator)
        record=profile_steps(step,device=args.device,warmup_steps=0,measured_steps=count,start_iteration=before,label='budget_block')
        valid=valid and record['profile_valid']
        if not record['profile_valid']:raise RuntimeError('Invalid compute profile; cannot account a matched budget')
        for key in totals:totals[key]+=record[key]
        for field,accumulated in scope_totals.items():
            for name,value in record[field].items():accumulated[name]=accumulated.get(name,0.)+value
        blocks.append({'first_epoch':before+1,'last_epoch':hook.steps,
            'measured_steps':record['measured_steps'],'profile_valid':record['profile_valid'],
            'label':record['label'],'per_step_compute_only_seconds':record['per_step_compute_only_seconds'],
            'timing_version':record['timing_version'],'cpu_clock':record['cpu_clock'],
            **{key:record[key] for key in totals},'cpu_scopes_seconds':record['cpu_scopes_seconds'],
            'cpu_scopes_process_seconds_diagnostic':record['cpu_scopes_process_seconds_diagnostic'],
            'cpu_scopes_thread_seconds_diagnostic':record['cpu_scopes_thread_seconds_diagnostic']})
        write_json(args.output/'compute_progress.json',{'epochs':hook.steps,'initial_epoch':initial_epoch,**totals,
            **clock_metadata,
            'target_compute_seconds':args.max_compute_seconds,'profile_valid':valid,'blocks_completed':len(blocks)})
        if args.max_compute_seconds and totals['compute_only_seconds']>=args.max_compute_seconds:break
    hook.stop_requested=True;hook.measurement_mode=False;hook.timing=NullTiming()
    try:next(generator)
    except StopIteration as done:result=done.value
    else:raise RuntimeError('Training generator failed to honor budget stop')
    elapsed=time.perf_counter()-start
    summary=finish_core(args,path,b,hook,result,elapsed)
    summary.update(totals);summary.update(scope_totals);summary.update(clock_metadata);summary.update(profile_valid=valid,compute_block_steps=args.compute_block_steps,
        compute_blocks=len(blocks),target_compute_seconds=args.max_compute_seconds,
        budget_overshoot_seconds=max(0.,totals['compute_only_seconds']-(args.max_compute_seconds or totals['compute_only_seconds'])),
        budget_reached=(totals['compute_only_seconds']>=args.max_compute_seconds) if args.max_compute_seconds else True,
        compute_budget_reference=str(args.compute_budget_from_summary) if args.compute_budget_from_summary else None,
        profiled_updates=hook.steps-initial_epoch,unmeasured_warmup_updates=0,
        schedule_extension_updates=max(0,hook.steps-args.epochs),
        schedule_extension_policy='Original400k phase boundaries and cosine schedule retained; continued updates use its final learning-rate floor.',
        compute_coverage='all_training_updates',frozen_target_sha256=digest(args.frozen_target) if args.frozen_target else None,
        excluded_transfer_conversion_note='Any host conversion internal to the original torch.as_tensor H2D call remains inside its excluded transfer scope; original transfer behavior preserved.',
        compute_metric_definition=record['metric_definition'])
    write_json(args.output/'compute_blocks.json',blocks);write_json(args.output/'summary.json',summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',choices=CANDIDATES)
    p.add_argument('--frozen-target',type=Path,default=ROOT/'configs/frozen_targets.json')
    p.add_argument('--method',choices=ALL_METHODS,default='vp')
    p.add_argument('--seed',type=int,default=100)
    p.add_argument('--noise',type=float,choices=[0.,.01,.05,.1],default=.01)
    p.add_argument('--n-observations','--nobs',type=int,choices=[300,600,1200],default=1200)
    p.add_argument('--basis-size',type=int,choices=[4,8,12],default=8)
    p.add_argument('--basis-family',choices=['rbf','bspline'],default='rbf')
    p.add_argument('--alpha',type=float,choices=[0.,1e-7,1e-5,1e-3],default=1e-5)
    p.add_argument('--epochs',type=int,default=400000)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--data-root',type=Path,default=ROOT/'datasets/fisher')
    p.add_argument('--diagnostic-every',type=int,default=1000)
    p.add_argument('--max-steps',type=int,help='Explicit cutoff/extension; preserves the400k schedule, then its floor')
    p.add_argument('--wall-seconds',type=float,help='Wall-budget experiment; not a compute-only budget')
    p.add_argument('--max-compute-seconds',type=float)
    p.add_argument('--compute-block-steps',type=int,default=100)
    p.add_argument('--measure-full-compute',action='store_true',help='Measure every original-budget update, no free warmup updates')
    p.add_argument('--compute-budget-from-summary',type=Path,help='Use reference summary compute_only_seconds as the matched budget')
    p.add_argument('--resume-checkpoint',type=Path,help='Warmup-end checkpoint with optimizer state; resume source phase transition')
    p.add_argument('--smoke-test',action='store_true',help='CPU only; defaults to4 full-size updates and never counts as validation')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--profile-only',action='store_true')
    p.add_argument('--profile-warmup',type=int,default=3)
    p.add_argument('--profile-steps',type=int,default=10)
    p.add_argument('--profile-label',default='steady')
    args=p.parse_args();torch.set_num_threads(1)
    if args.smoke_test:
        args.device='cpu'
        if args.epochs==400000:args.epochs=4
        args.diagnostic_every=1
    if args.compute_budget_from_summary:
        reference=json.loads(args.compute_budget_from_summary.read_text())
        if not reference.get('profile_valid'):raise ValueError('Reference compute profile is invalid')
        args.max_compute_seconds=float(reference['compute_only_seconds'])
    if args.max_compute_seconds is not None and (not math.isfinite(args.max_compute_seconds) or args.max_compute_seconds<=0):raise ValueError('Compute budget must be finite and positive')
    if args.wall_seconds and (args.max_compute_seconds or args.measure_full_compute):raise ValueError('Wall and compute budgets are distinct experiments')
    if not 1<=args.compute_block_steps<=256:raise ValueError('Profiler block size must be1..256')
    freeze=resolve_target(args)
    if args.compute_budget_from_summary:
        if reference.get('problem')!='fisher' or reference.get('method')!='vanilla100' or reference.get('seed')!=args.seed or reference.get('target')!=args.target:
            raise ValueError('Compute reference must be Fisher vanilla100 with the same seed and frozen target')
        if not args.smoke_test:
            if reference.get('epochs')!=400000 or not reference.get('is_complete_original_budget') or reference.get('compute_coverage')!='all_training_updates':
                raise ValueError('Compute reference must cover all400000 original baseline updates')
            if reference.get('frozen_target_sha256')!=digest(args.frozen_target):raise ValueError('Compute reference frozen-target checksum mismatch')
        for key,value in [('noise',args.noise),('n_observations',args.n_observations),('basis_size',args.basis_size),('basis_family',args.basis_family),('alpha',args.alpha)]:
            if reference.get(key)!=value:raise ValueError('Compute reference experimental condition mismatch: '+key)
    args.output.mkdir(parents=True,exist_ok=True)
    path=dataset(args)
    if args.method in ('hpinn','multiadam','bpn'):
        import fisher_extra_baselines as extra
        if (args.output/'summary.json').exists():
            raise FileExistsError('Historical results are preserved; use a distinct output for new algorithm/cost runs')
        adapted=extra.defaults(args)
        extra.resolve_reference(adapted)
        if args.prepare_only:
            runtime=extra.prepare(adapted,path)
            summary=extra.manifest(adapted,path,runtime)
            write_json(args.output/'manifest.json',summary)
        elif args.profile_only:summary=extra.profile(adapted,path)
        else:summary=extra.run(adapted,path)
        print(json.dumps(summary,indent=2,default=str),flush=True)
        return
    if args.method in ('vanilla','vanilla100'):
        import fisher_mlp_baseline as corrected
        if (args.output/'summary.json').exists():
            raise FileExistsError('Historical Fisher results are preserved; corrected target-MLP runs require a distinct output directory')
        corrected_args=corrected.defaults(args)
        corrected.check_target(corrected_args)
        if args.prepare_only:
            stepper=corrected.prepare(corrected_args,path)
            summary=corrected.manifest(corrected_args,path,stepper)
            corrected.write_json(args.output/'manifest.json',summary)
        elif args.profile_only:
            summary=corrected.profile(corrected_args,path)
        else:
            summary=corrected.run(corrected_args,path)
        print(json.dumps(summary,indent=2,default=str),flush=True)
        return
    manifest={'problem':'fisher','method':args.method,'target':args.target,'target_spec':CANDIDATES[args.target],
        'seed':args.seed,'noise':args.noise,'n_observations':args.n_observations,'basis_size':args.basis_size,
        'basis_family':args.basis_family,'alpha':args.alpha,'epochs':args.epochs,'device':args.device,'freeze':freeze,
        'dataset_path':str(path),'dataset_sha256':digest(path),'data_seed':1234,
        'training_config':asdict(config(args,args.output/'native')) if args.method in CORE else 'Preserve original extra baseline config; see native manifest',
        'source_sha256':{str(q.relative_to(ROOT)):digest(q) for q in (SOURCE/'fisher_core').glob('*.py')},
        'matched_basis_control':args.method=='basis_pinn','matched_control_definition':'Same VP state init, warmup, weights, schedule, basis, regularizer, data; positive coefficients use direct Adam then clamp instead of NNLS',
        'sparsity_protocol':'Original benchmark subsampling from fixed1200 noisy observation pool',
        'run_type':'cpu_smoke' if args.smoke_test else 'frozen_target_validation','no_target_reselection':True}
    write_json(args.output/'manifest.json',manifest)
    if args.prepare_only:print(json.dumps(manifest,indent=2));return
    if args.profile_only:summary=profile_core(args,path)
    elif args.method in CORE:summary=run_core(args,path)
    else:summary=original_extra(args,path)
    print(json.dumps(summary,indent=2,default=str),flush=True)

if __name__=='__main__':main()

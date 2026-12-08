#!/usr/bin/env python3
"""Auditable Fisher hPINN(AL), supplied MultiAdam and supplied BPN steppers.

Only the frozen out-of-span analytic_shifted target is accepted. The hPINN AL
protocol is explicitly borrowed from the supplied time-dependent parabolic
baseline because no Fisher AL implementation/settings were supplied. MultiAdam
and BPN retain their supplied optimizers, losses, representations and schedules.
"""
from __future__ import annotations
import argparse
import copy
from dataclasses import asdict
import gc
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

import fisher_mlp_baseline as mlp
import rebuttal_fisher as shared
from fisher_baselines import notebook_module
from fisher_runner import ROOT,SOURCE,CANDIDATES,target_reaction,replace_target,ft
from fisher_core.models import state_derivatives
from rebuttal_timing import NullTiming,profile_steps,cpu_clock_metadata

VERSIONS={'hpinn':'fisher_hpinn_al_v1','multiadam':'fisher_multiadam_timed_v1','bpn':'fisher_bpn_basis8_v2'}
HPINN_ORIGIN={'notebook':str(ROOT/'source/aaai/parabolic/parabolic_comparison_4loss_42__vpmatched.ipynb'),
 'outer_rounds':40,'mu_initial':.1,'mu_multiplier':1.2,
 'assumption':'Fisher AL code and AL hyperparameters were not supplied. The time-dependent parabolic AL objective and40-round/.1/1.2 schedule are borrowed once without performance tuning; Fisher MLPs/data/loss normalization/LRs and400k budget are retained. This is a corrected documented baseline, not reproduction of an unavailable historical Fisher AL run.',
 'objective':'mu*(L_pde+L_obs)+L_ic+L_bc+mean(lambda_obs*observation_residual)',
 'dual_update':'At each new round: lambda += 2*mu_previous*observation_residual; mu *= 1.2',
 'schedule':'Joint training from update1, no staged data warmup; source Fisher vanilla400k cosine state/target schedule; after400k keep final LR and final AL multipliers.'}


def defaults(args):
    a=mlp.defaults(args)
    for k,v in {'development_small':False,'checkpoint_every':5000}.items():
        if not hasattr(a,k):setattr(a,k,v)
    return a


def check(args):
    if args.method not in VERSIONS:raise ValueError('Expected hpinn, multiadam or bpn')
    proxy=copy.copy(args);proxy.method='vanilla'
    mlp.check_target(proxy)
    mlp.check_modes(args)
    if args.noise not in (0.,.01,.05,.1) or args.n_observations not in (300,600,1200):
        raise ValueError('Use the registered Fisher noise and observation-count conditions')
    if args.development_small and not args.smoke_test:raise ValueError('Reduced CPU fixtures are not scientific configurations')


def scope(timing,device,name):
    return timing.cpu_compute(name+'_cpu') if device.type=='cpu' else timing.phase(name)


class Checkpoints:
    def identity(self):
        a=self.args
        return {'problem':'fisher','method':a.method,'seed':a.seed,'target':a.target,
            'algorithm_version':VERSIONS[a.method],'representation_version':VERSIONS[a.method],
            'noise':a.noise,'n_observations':a.n_observations,'planned_epochs':a.epochs,
            'training_points_sha256':self.training_points_sha256,
            'frozen_target_sha256':mlp.digest(a.frozen_target) if a.frozen_target else None,
            'native_config':self.native_config,'development_small':a.development_small}
    def save_checkpoint(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        value={'identity':self.identity(),'epoch':self.steps,'model_u':self.model_u.state_dict(),
            'initial_state_sha256':self.initial_state_sha256,'initial_target_sha256':self.initial_target_sha256,
            'cpu_rng_state':torch.random.get_rng_state(),**self.optimizer_payload()}
        temporary=path.with_name(path.name+'.tmp');torch.save(value,temporary);temporary.replace(path)
    def load_checkpoint(self,path):
        d=torch.load(path,map_location=self.device,weights_only=False)
        if d.get('identity')!=self.identity():raise ValueError('Checkpoint algorithm, target, seed, data or settings differ')
        self.model_u.load_state_dict(d['model_u']);self.restore_optimizers(d);self.steps=int(d['epoch'])
        torch.random.set_rng_state(d['cpu_rng_state'].cpu())
    def metrics(self):
        return mlp.FisherMLPStepper.metrics(self)
    def after_initialize(self):
        self.initial_state_sha256=shared.tensor_fingerprint(self.model_u.state_dict())
        target=self.coeff if self.args.method=='bpn' else self.model_r.state_dict()
        self.initial_target_sha256=shared.tensor_fingerprint({'coeff':target} if torch.is_tensor(target) else target)
        self.steps=0;self.last_total=torch.tensor(0.,device=self.device);self.last_losses={}
        if self.args.resume_checkpoint:self.load_checkpoint(self.args.resume_checkpoint)


class HPINNStepper(Checkpoints):
    def __init__(self,args,path):
        self.args=defaults(args);a=self.args
        proxy=copy.copy(a);proxy.method='vanilla';proxy.resume_checkpoint=None
        native=mlp.prepare(proxy,path)
        self.benchmark=native.benchmark;self.config=native.config;self.device=self.benchmark.device
        self.model_u=native.model_u;self.model_r=native.model_r
        self.optimizer=native.optimizer;self.scheduler=native.scheduler
        self.training_points_sha256=native.training_points_sha256
        self.lambda_obs=torch.zeros_like(self.benchmark.training_points['obs_u'])
        self.mu=.1;self.round=0;self.round_length=max(1,a.epochs//40)
        self.native_config={'fisher':asdict(self.config),'hpinn':HPINN_ORIGIN,'target_seed':a.target_seed}
        self.native_config['fisher'].pop('output_dir',None)
        self.after_initialize()
    def losses(self):
        b=self.benchmark;p=b.training_points
        x=p['pde'].detach().clone().requires_grad_(True)
        u,ut,_,_,uxx,uyy=state_derivatives(self.model_u,x)
        residual=ut-b.diffusion*(uxx+uyy)-self.model_r(x[:,1:3])*u*(1-u)
        self.obs_residual=self.model_u(p['obs'])-p['obs_u']
        ic=self.model_u(p['ic'])-p['ic_u']
        bc=p['bc'].detach().clone().requires_grad_(True);bc_u=self.model_u(bc)
        grad=torch.autograd.grad(bc_u,bc,torch.ones_like(bc_u),create_graph=True,retain_graph=True)[0]
        normal=torch.where((p['bc_axis']==1).reshape(-1,1),grad[:,1:2],grad[:,2:3])
        return {'pde':residual.square().mean(),'obs':self.obs_residual.square().mean(),
                'ic':ic.square().mean(),'bc':normal.square().mean(),
                'observation_lagrangian':(self.lambda_obs*self.obs_residual).mean()}
    def total_loss(self,L):
        return self.mu*(L['pde']+L['obs'])+L['ic']+L['bc']+L['observation_lagrangian']
    def step(self,timing=None,iteration=None):
        timing=timing or NullTiming()
        with scope(timing,self.device,'al_dual_update'):
            current=min(39,self.steps//self.round_length)
            if current>self.round:
                with torch.no_grad():
                    p=self.benchmark.training_points
                    self.lambda_obs.add_(2*self.mu*(self.model_u(p['obs'])-p['obs_u']))
                self.mu*=1.2;self.round=current
        with scope(timing,self.device,'forward'):
            self.optimizer.zero_grad(set_to_none=True);L=self.losses();total=self.total_loss(L)
        with scope(timing,self.device,'backward'):total.backward()
        with scope(timing,self.device,'optimizer'):
            self.optimizer.step();self.scheduler.step()
        self.last_losses={k:v.detach() for k,v in L.items()};self.last_total=total.detach();self.steps+=1
        return self.steps
    def optimizer_payload(self):
        return {'model_r':self.model_r.state_dict(),'optimizer':self.optimizer.state_dict(),
            'scheduler':{'step_index':self.scheduler.step_index,'initial_lrs':self.scheduler.initial_lrs},
            'lambda_obs':self.lambda_obs,'mu':self.mu,'al_round':self.round}
    def restore_optimizers(self,d):
        self.model_r.load_state_dict(d['model_r']);self.optimizer.load_state_dict(d['optimizer'])
        for k,v in d['scheduler'].items():setattr(self.scheduler,k,v)
        self.lambda_obs=d['lambda_obs'].to(self.device);self.mu=d['mu'];self.round=d['al_round']


class MultiAdamStepper(Checkpoints):
    def __init__(self,args,path):
        self.args=defaults(args);a=self.args;self.device=torch.device(a.device)
        self.mod=notebook_module(SOURCE/'fisher_multiadam_final.ipynb','fisher_timed_multiadam')
        m=self.mod
        cfg=m.Config(seed=a.seed,data_path=str(path),device=a.device,epochs=a.epochs,
            optimizer_u='multiadam',lr_u=3e-4,lr_r=1e-3,group_mode='3group',max_observations=a.n_observations,
            output_dir=str(a.output))
        if a.development_small:
            cfg.n_pde=32;cfg.n_ic=16;cfg.n_bc=16;cfg.max_observations=16
            cfg.hidden_dims_u=(3,16,16,1);cfg.hidden_dims_r=(2,16,16,1)
        m.set_seed(cfg.seed);dtype=torch.float64 if cfg.dtype=='float64' else torch.float32;torch.set_default_dtype(dtype)
        self.problem=m.FisherProblem(cfg,self.device,dtype)
        self.model_u=m.StateMLP(cfg.hidden_dims_u,self.problem.t_final).to(self.device,dtype)
        self.model_r=m.ReactionMLP(cfg.hidden_dims_r,cfg.reaction_floor,cfg.initial_reaction).to(self.device,dtype)
        self.params_u=list(self.model_u.parameters());self.params_r=list(self.model_r.parameters())
        self.opt_u=m.MultiAdam(self.params_u,n_groups=3,lr=cfg.lr_u,betas=cfg.betas,eps=cfg.eps)
        self.opt_r=torch.optim.Adam(self.params_r,lr=cfg.lr_r)
        self.native=cfg;self.native_config=asdict(cfg);self.native_config.pop('output_dir',None)
        self.benchmark=shared.make_benchmark(a,path,a.output/'evaluation');self.config=self.benchmark.config
        mlp.check_dataset(self.benchmark,a)
        self.training_points_sha256=shared.tensor_fingerprint(self.problem.pts)
        self.after_initialize()
    def losses(self):return self.mod.compute_losses(self.model_u,self.model_r,self.problem)
    def total_loss(self,L):
        c=self.native
        return c.weight_pde*L['pde']+c.weight_ic*L['ic']+c.weight_bc*L['bc']+c.weight_obs*L['obs']
    def step(self,timing=None,iteration=None):
        timing=timing or NullTiming();c=self.native
        with scope(timing,self.device,'forward'):
            L=self.losses();groups=[c.weight_pde*L['pde'],c.weight_ic*L['ic']+c.weight_bc*L['bc'],c.weight_obs*L['obs']]
        with scope(timing,self.device,'gradients'):
            gr=torch.autograd.grad(c.weight_pde*L['pde'],self.params_r,retain_graph=True,allow_unused=True)
            gu=self.opt_u.compute_grads(groups)
        with scope(timing,self.device,'optimizers'):
            self.opt_r.zero_grad(set_to_none=False)
            for p,g in zip(self.params_r,gr):p.grad=g.clone() if g is not None else torch.zeros_like(p)
            self.opt_r.step();self.opt_u.apply_grads(gu)
        self.last_losses={k:v.detach() for k,v in L.items()};self.last_total=sum(groups).detach();self.steps+=1
        return self.steps
    def optimizer_payload(self):return {'model_r':self.model_r.state_dict(),'opt_r':self.opt_r.state_dict(),'opt_u':self.opt_u.state()}
    def restore_optimizers(self,d):
        self.model_r.load_state_dict(d['model_r']);self.opt_r.load_state_dict(d['opt_r']);self.opt_u.load(d['opt_u'])


class BPNStepper(Checkpoints):
    """One state update; include the outer hypergradient at each block boundary."""
    def __init__(self,args,path):
        self.args=defaults(args);a=self.args;self.device=torch.device(a.device)
        m=notebook_module(SOURCE/'bpn_fisher_final.ipynb','fisher_timed_bpn');self.mod=m
        c=copy.deepcopy(m.CONFIG);c.seed=a.seed;c.obs_noise=a.noise;c.n_obs=a.n_observations
        bp=copy.deepcopy(m.BPN)
        if a.development_small:
            c.n_pde=32;c.n_ic=16;c.n_bc=16;c.n_obs=16;c.hidden_dims_u=(3,16,16,1)
            bp.warmup_epochs=2;bp.finetune_epochs=2;bp.outer_iters=max(1,(a.epochs-2)//2)
            bp.broyden_iters=2;bp.broyden_rank=2
        self.native=c;self.bpn=bp
        m.make_problem_data=replace_target(m.make_problem_data,'r_true','target_function(xy)',
            {'target_function':lambda xy:target_reaction(xy,a.target)})
        self.data,self.train,self.features,self.model_u,dtype=m.setup(c,m.FEATURES(),self.device)
        self.coeff=torch.nn.Parameter(bp.c_init_const*torch.ones(self.features.output_dim,1,device=self.device,dtype=dtype))
        self.opt_u=torch.optim.Adam(self.model_u.parameters(),lr=c.lr_u)
        self.opt_c=torch.optim.Adam([self.coeff],lr=bp.lr_c) if bp.outer_optimizer=='adam' else torch.optim.SGD([self.coeff],lr=bp.lr_c)
        self.native_config={'config':asdict(c),'bpn':asdict(bp)}
        self.training_points_sha256=shared.tensor_fingerprint(self.train)
        self.benchmark=shared.make_benchmark(a,path,a.output/'evaluation');self.config=self.benchmark.config
        mlp.check_dataset(self.benchmark,a);self.outer_updates=0;self.hypergradient_calls=0
        self.after_initialize()
    def model_r(self,xy):return self.native.reaction_floor+self.features(xy)@self.coeff
    def losses(self):
        energy,parts=self.mod.inner_objective(self.model_u,self.train,self.features,self.coeff.detach(),self.native,self.bpn.inner_tikhonov)
        outer,obs=self.mod.outer_objective(self.model_u,self.train,self.coeff,self.native,self.bpn.alpha_c)
        return {**parts,'obs':obs,'target_ridge':.5*self.bpn.alpha_c*self.coeff.square().sum()}
    def total_loss(self,L):
        c=self.native
        return c.weight_pde*L['pde']+c.weight_ic*L['ic']+c.weight_bc*L['bc']+c.weight_obs*L['obs']+L['target_ridge']
    def step(self,timing=None,iteration=None):
        timing=timing or NullTiming();m=self.mod;bp=self.bpn;c=self.native
        if self.steps>=bp.warmup_epochs and (self.steps-bp.warmup_epochs)%bp.finetune_epochs==0:
            with scope(timing,self.device,'bilevel_hypergradient'):
                hyper,diagnostics=m.hypergradient(self.model_u,self.train,self.features,self.coeff,c,bp)
                self.opt_c.zero_grad(set_to_none=True);self.coeff.grad=hyper.clone()
                if c.grad_clip_source is not None:torch.nn.utils.clip_grad_norm_([self.coeff],c.grad_clip_source)
                self.opt_c.step()
            self.outer_updates+=1;self.hypergradient_calls+=1
        with scope(timing,self.device,'inner_forward'):
            self.opt_u.zero_grad(set_to_none=True)
            energy,parts=m.inner_objective(self.model_u,self.train,self.features,self.coeff.detach(),c,bp.inner_tikhonov)
        with scope(timing,self.device,'inner_backward'):energy.backward()
        with scope(timing,self.device,'inner_optimizer'):
            if c.grad_clip_u is not None:torch.nn.utils.clip_grad_norm_(self.model_u.parameters(),c.grad_clip_u)
            self.opt_u.step()
        self.last_total=energy.detach();self.last_losses={k:v.detach() for k,v in parts.items()};self.steps+=1
        return self.steps
    def optimizer_payload(self):
        return {'coeff':self.coeff.detach(),'opt_u':self.opt_u.state_dict(),'opt_c':self.opt_c.state_dict(),
            'outer_updates':self.outer_updates,'hypergradient_calls':self.hypergradient_calls}
    def restore_optimizers(self,d):
        with torch.no_grad():self.coeff.copy_(d['coeff'])
        self.opt_u.load_state_dict(d['opt_u']);self.opt_c.load_state_dict(d['opt_c'])
        self.outer_updates=d['outer_updates'];self.hypergradient_calls=d['hypergradient_calls']


def prepare(args,path):
    args=defaults(args);check(args)
    return {'hpinn':HPINNStepper,'multiadam':MultiAdamStepper,'bpn':BPNStepper}[args.method](args,path)


def extra_metadata(args,s):
    result={'algorithm_version':VERSIONS[args.method],'representation_version':VERSIONS[args.method],
        'target_representation':'basis' if args.method=='bpn' else 'mlp',
        'target_regularization':'coefficient_l2_alpha1e-5' if args.method=='bpn' else 'none',
        'target_architecture':None if args.method=='bpn' else list(s.native.hidden_dims_r) if args.method=='multiadam' else list(mlp.REACTION_DIMS),
        'basis_regularization_applied':args.method=='bpn','nnls_solve_count':0,
        'iteration_units':'one state-network Adam update; BPN outer hypergradient/target update included at its original boundary' if args.method=='bpn' else 'one joint state/target update',
        'schedule_extension_policy':'After original400k schedule, hPINN keeps final LR and AL state; MultiAdam keeps original constant LR; BPN continues original outer/inner pattern.',
        'phase_steps':{'joint':s.steps},'algorithm':'augmented_lagrangian' if args.method=='hpinn' else args.method}
    if args.method=='hpinn':
        result.update(hpinn_protocol_origin=HPINN_ORIGIN,hpinn_protocol_assumption=HPINN_ORIGIN['assumption'],
            final_mu=s.mu,final_al_round=s.round,final_multiplier_mean_abs=float(s.lambda_obs.abs().mean()))
    if args.method=='bpn':
        result.update(native_basis_size=s.native.n_basis,outer_updates=s.outer_updates,hypergradient_calls=s.hypergradient_calls,
            phase_steps={'warmup':min(s.steps,s.bpn.warmup_epochs),'inner':max(0,s.steps-s.bpn.warmup_epochs)},
            accuracy_reuse_note='BPN reconstruction basis matched to VP/Basis at8x8; original frozen target/data/network/optimizers/hypergradient and5000+7900*50 schedule preserved; inherited tensor-grid sampling quirk retained.',
            native_config=s.native_config)
    if args.method=='multiadam':result['accuracy_reuse_note']='Supplied MLP MultiAdam3group LR0.0003 plus reaction Adam LR0.001, weights20/10/1, source initialization/sampling retained.'
    return result


def manifest(args,path,s):
    sources=[SOURCE/'fisher_multiadam_final.ipynb' if args.method=='multiadam' else SOURCE/'bpn_fisher_final.ipynb' if args.method=='bpn' else Path(HPINN_ORIGIN['notebook'])]
    points=s.train if args.method=='bpn' else s.problem.pts if args.method=='multiadam' else s.benchmark.training_points
    obs_values=points['u_obs' if args.method=='bpn' else 'obs_u']
    obs_protocol={
        'requested_noise':args.noise,'requested_observations':args.n_observations,
        'actual_native_observations':len(points['obs']),
        'observation_tensors_sha256':shared.tensor_fingerprint({'coordinates':points['obs'],'values':obs_values}),
        'sampler':'Original BPN tensor-grid sampler, seed+101; noise RNG seed+202' if args.method=='bpn' else 'Original Fisher continuous collocation and shared cached1200-observation pool; seed+100 subsampling',
        'noise_application':'Native config.obs_noise * selected clean-observation std * fixed Gaussian draw' if args.method=='bpn' else 'Canonical cached dataset regenerated at requested observation_noise; native sampler selects requested count',
        'native_config_fields':{'obs_noise':s.native.obs_noise,'n_obs':s.native.n_obs} if args.method=='bpn' else {'max_observations':s.native.max_observations if args.method=='multiadam' else s.config.max_observations},
        'source_patch':'Only make_problem_data r_true assignment replaced with analytic_shifted; native sampler and noise generator unchanged' if args.method=='bpn' else 'No native operator/sampler patch; target-dependent shared FD dataset substituted',
        'baseline_specific_note':'Original BPN tensor-grid ordering and sample-dependent noise normalization are preserved; this is not a perfectly matched sampler across methods.' if args.method=='bpn' else 'Same observations as the corresponding shared Fisher benchmark condition.'}
    return {**s.identity(),**extra_metadata(args,s),'target_spec':CANDIDATES[args.target],
        'dataset_path':str(path),'dataset_sha256':mlp.digest(path),'native_config':s.native_config,
        'observation_protocol':obs_protocol,
        'source_sha256':{str(p):mlp.digest(p) for p in sources},'adapter_sha256':mlp.digest(__file__),
        'initial_state_sha256':s.initial_state_sha256,'initial_target_sha256':s.initial_target_sha256,
        'basis_family':args.basis_family,'basis_size':args.basis_size,'alpha':args.alpha,
        'comparison_reference_note':'Basis/alpha fields identify VP comparison condition; supplied extra-baseline native configuration is recorded separately.',
        'target_frozen':True,'no_target_reselection':True,'cpu_development_only':args.smoke_test}


def resolve_reference(args):
    if args.compute_budget_from_summary:
        proxy=copy.copy(args);proxy.method='vanilla100'
        mlp.resolve_compute_reference(proxy);args.max_compute_seconds=proxy.max_compute_seconds
    check(args)


def run(args,path):
    args=defaults(args);resolve_reference(args);args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'summary.json').exists():raise FileExistsError('Completed results are preserved; choose a new output')
    s=prepare(args,path);mlp.write_json(args.output/'manifest.json',manifest(args,path,s))
    if s.steps==0:s.save_checkpoint(args.output/'profile_checkpoint_0.pt')
    start=time.perf_counter();compute=args.measure_full_compute or args.max_compute_seconds is not None
    totals={k:0. for k in ('compute_only_seconds','gpu_kernel_seconds','cpu_numeric_seconds',
        'cpu_numeric_process_seconds_diagnostic','cpu_numeric_thread_seconds_diagnostic')}
    scopes={k:{} for k in ('cpu_scopes_seconds','cpu_scopes_process_seconds_diagnostic','cpu_scopes_thread_seconds_diagnostic')}
    blocks=[]
    limit=(args.max_steps or 10**12) if args.max_compute_seconds is not None else min(args.epochs,args.max_steps or args.epochs)
    while s.steps<limit:
        before=s.steps
        if compute:
            n=min(args.compute_block_steps,limit-s.steps)
            rec=profile_steps(s.step,device=args.device,warmup_steps=0,measured_steps=n,start_iteration=before,label='budget_block')
            if not rec['profile_valid']:raise RuntimeError('Invalid compute profile')
            for k in totals:totals[k]+=rec[k]
            for field,values in scopes.items():
                for k,v in rec[field].items():values[k]=values.get(k,0.)+v
            blocks.append({'first_epoch':before+1,'last_epoch':s.steps,'measured_steps':n,'profile_valid':True,
                **{k:rec[k] for k in totals},**{k:rec[k] for k in scopes}})
            mlp.write_json(args.output/'compute_progress.json',{'epochs':s.steps,**totals,**cpu_clock_metadata(args.device),
                'target_compute_seconds':args.max_compute_seconds,'profile_valid':True,'blocks_completed':len(blocks)})
        else:s.step()
        milestones=(1000,5000,100000,args.epochs)
        if s.steps in milestones:s.save_checkpoint(args.output/f'profile_checkpoint_{s.steps}.pt')
        if before//args.checkpoint_every!=s.steps//args.checkpoint_every:s.save_checkpoint(args.output/'checkpoint_latest.pt')
        if before//1000!=s.steps//1000:
            progress={'epochs':s.steps,'planned_epochs':args.epochs,'algorithm_version':VERSIONS[args.method],
                'last_update_loss':float(s.last_total.cpu())}
            mlp.write_json(args.output/'progress.json',progress);print(json.dumps(progress),flush=True)
        if args.max_compute_seconds is not None and totals['compute_only_seconds']>=args.max_compute_seconds:break
        if args.wall_seconds is not None and time.perf_counter()-start>=args.wall_seconds:break
    extra=extra_metadata(args,s)
    if compute:
        mlp.write_json(args.output/'compute_blocks.json',blocks)
        extra.update(totals);extra.update(scopes);extra.update(cpu_clock_metadata(args.device))
        extra.update(profile_valid=True,profiled_updates=s.steps,compute_coverage='all_training_updates',unmeasured_warmup_updates=0,
            target_compute_seconds=args.max_compute_seconds,budget_reached=args.max_compute_seconds is None or totals['compute_only_seconds']>=args.max_compute_seconds,
            budget_overshoot_seconds=max(0.,totals['compute_only_seconds']-(args.max_compute_seconds or totals['compute_only_seconds'])),
            compute_block_steps=args.compute_block_steps,compute_blocks=len(blocks),
            compute_budget_reference=str(args.compute_budget_from_summary) if args.compute_budget_from_summary else None,
            compute_metric_definition=rec['metric_definition'])
    return mlp.finish(args,path,s,time.perf_counter()-start,extra)


def profile(args,path):
    from rebuttal_timing import measure_memory_steps,benchmark_wall_steps
    args=defaults(args);args.profile_only=True;resolve_reference(args);args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'summary.json').exists():raise FileExistsError('Completed results are preserved')
    def probe(fn):
        s=prepare(args,path)
        if s.steps+args.profile_warmup+args.profile_steps>args.epochs:raise ValueError('Profile exceeds original schedule')
        start_steps=s.steps
        if args.method=='bpn' and args.profile_label=='steady' and s.steps+args.profile_warmup<s.bpn.warmup_epochs:
            raise ValueError('A BPN steady profile requires a checkpoint after its5000-update warmup (2 in small CPU fixture)')
        if args.method=='bpn' and s.steps+args.profile_warmup>=s.bpn.warmup_epochs:
            q=s.bpn.finetune_epochs
            if (s.steps+args.profile_warmup-s.bpn.warmup_epochs)%q or args.profile_steps%q:
                raise ValueError('BPN steady profile must begin at an outer boundary and include complete50-update cycles (2 in small CPU fixture)')
        r=fn(s.step,device=args.device,warmup_steps=args.profile_warmup,measured_steps=args.profile_steps,
             start_iteration=s.steps,label=args.profile_label)
        if args.method=='bpn':
            q=s.bpn.finetune_epochs
            def calls_at(n):return max(0,(n-s.bpn.warmup_epochs+q-1)//q)
            r.update(measured_state_updates=args.profile_steps,
                measured_outer_hypergradient_calls=calls_at(s.steps)-calls_at(start_steps+args.profile_warmup),
                native_state_updates_per_outer=q,native_outer_cost_included=True)
        return r,s
    memory,s=probe(measure_memory_steps);del s;gc.collect()
    if torch.device(args.device).type=='cuda':torch.cuda.empty_cache()
    wall,s=probe(benchmark_wall_steps);del s;gc.collect()
    if torch.device(args.device).type=='cuda':torch.cuda.empty_cache()
    record,s=probe(profile_steps);record.update(s.identity());record.update(s.metrics());record.update(extra_metadata(args,s))
    record.update(unprofiled_memory=memory,unprofiled_wall=wall,
        basis_family=args.basis_family,basis_size=args.basis_size,alpha=args.alpha,
        per_epoch_compute_only_seconds=record['per_step_compute_only_seconds'],
        profile_iteration_definition=extra_metadata(args,s)['iteration_units'])
    mlp.write_json(args.output/'manifest.json',manifest(args,path,s));mlp.write_json(args.output/'summary.json',record)
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=list(VERSIONS),required=True)
    p.add_argument('--target',choices=['analytic_shifted'],default='analytic_shifted')
    p.add_argument('--frozen-target',type=Path,default=ROOT/'configs/frozen_targets.json');p.add_argument('--seed',type=int,default=100)
    p.add_argument('--device',default='cuda:0');p.add_argument('--epochs',type=int,default=400000)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--data-root',type=Path,default=ROOT/'datasets/fisher')
    p.add_argument('--noise',type=float,default=.01);p.add_argument('--n-observations',type=int,default=1200)
    p.add_argument('--basis-size',type=int,default=8);p.add_argument('--basis-family',default='rbf');p.add_argument('--alpha',type=float,default=1e-5)
    p.add_argument('--max-steps',type=int);p.add_argument('--wall-seconds',type=float);p.add_argument('--resume-checkpoint',type=Path)
    p.add_argument('--measure-full-compute',action='store_true');p.add_argument('--max-compute-seconds',type=float)
    p.add_argument('--compute-budget-from-summary',type=Path);p.add_argument('--compute-block-steps',type=int,default=100)
    p.add_argument('--profile-only',action='store_true');p.add_argument('--profile-warmup',type=int,default=0)
    p.add_argument('--profile-steps',type=int,default=50);p.add_argument('--profile-label',default='steady')
    p.add_argument('--smoke-test',action='store_true');p.add_argument('--development-small',action='store_true')
    p.add_argument('--prepare-only',action='store_true');p.add_argument('--diagnostic-every',type=int,default=1000)
    args=defaults(p.parse_args());torch.set_num_threads(1)
    if args.smoke_test:
        args.device='cpu'
        if args.epochs==400000:args.epochs=6
    resolve_reference(args);args.output.mkdir(parents=True,exist_ok=True);path=shared.dataset(args)
    if args.prepare_only:
        s=prepare(args,path);result=manifest(args,path,s);mlp.write_json(args.output/'manifest.json',result)
    elif args.profile_only:result=profile(args,path)
    else:result=run(args,path)
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)


if __name__=='__main__':main()

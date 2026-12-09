#!/usr/bin/env python3
"""Rebuttal controls and elliptic robustness, using the supplied PDE operators.

Parabolic/elliptic targets are unchanged. Darcy/Fisher selected targets are
handled by their separate runners. This module exposes a numerical step for
transfer-excluding profiling and matched-compute experiments.
"""
from __future__ import annotations
import argparse
import ast
import contextlib
from dataclasses import asdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from cosine_basis import CosineTensorBasis, cosine_metadata

ROOT=Path(__file__).resolve().parents[1]


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def load_core(problem):
    path=ROOT/'source/aaai'/problem/('vp_elliptic_core.py' if problem=='elliptic' else 'vp_pinn_core (3).py')
    spec=importlib.util.spec_from_file_location('rebuttal_original_'+problem,path)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    return mod,path


def original_nn(problem):
    name='elliptic_5loss_comparison(42)_4096.ipynb' if problem=='elliptic' else 'parabolic_comparison_4loss_42__vpmatched.ipynb'
    path=ROOT/'source/aaai'/problem/name
    source='\n'.join(''.join(c['source']) for c in json.loads(path.read_text())['cells'] if c['cell_type']=='code')
    source='\n'.join(line for line in source.splitlines() if not line.lstrip().startswith(('!','%')))
    tree=ast.parse(source);body=[];dims=None
    for node in tree.body:
        if isinstance(node,ast.ClassDef) and node.name=='Model':body.append(node)
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='HIDDEN_DIMS_F' for t in node.targets):
            dims=ast.literal_eval(node.value)
    namespace={'torch':torch,'nn':torch.nn,'np':np}
    exec(compile(ast.Module(body=body,type_ignores=[]),str(path),'exec'),namespace)
    return namespace['Model'],dims,path


class NullTiming:
    def phase(self,*args):return contextlib.nullcontext()
    def cpu_compute(self,*args):return contextlib.nullcontext()
    def transfer(self,*args):return contextlib.nullcontext()


def make_source_training_data(core,cfg,data,device,seed,noise):
    """Shared native sampling plus fixed observation-noise protocol.

    cfg.use_full_observation/cfg.n_obs select the observation subset. The
    dedicated noise generator cannot shift either neural-network initialization.
    """
    train=core.build_training_sets(cfg,data,device)
    generator=torch.Generator(device=device).manual_seed(seed+100000)
    clean=train['u_obs'];noise_sigma=noise*float(clean.abs().max())
    if noise:
        train['u_obs']=clean+torch.randn(clean.shape,device=device,generator=generator)*noise_sigma
    return train,noise_sigma


class SourceStepper:
    def __init__(self,args):
        self.args=args;self.core,self.source_path=load_core(args.problem);m=self.core
        self.device=torch.device(args.device)
        cls=m.EllipticVPConfig if args.problem=='elliptic' else m.VPConfig
        self.cfg=cls(seed=args.seed,epochs=400000,output_dir=str(args.output),
            use_full_observation=args.n_observations is None,
            n_obs=args.n_observations or 1024,ridge=args.alpha,
            plot_every=0,checkpoint_every=0,log_every=5000)
        m.set_seed(args.seed);torch.set_default_dtype(torch.float32)
        self.data=m.make_problem_data(self.cfg,self.device)
        self.train,self.noise_sigma=make_source_training_data(m,self.cfg,self.data,self.device,args.seed,args.noise)
        if args.basis_family=='cosine' and args.problem!='elliptic':
            raise ValueError('The cosine target dictionary is supported only for Elliptic')
        basis_class=CosineTensorBasis if args.basis_family=='cosine' else m.SineTensorBasis
        self.basis=basis_class(args.basis_size).to(self.device)
        if args.basis_family=='rbf':
            sys.path.insert(0,str(ROOT/'source/aaai/fisher'))
            from fisher_core.basis import PositivePartitionRBF2D
            self.basis=PositivePartitionRBF2D(args.basis_size,args.basis_size,1.35).to(self.device)
        self.model=m.MLP(self.cfg.hidden_dims_u).to(self.device)
        self.nn=None;self.nn_source=None
        if args.method=='vanilla_weighted':
            model_class,dims,self.nn_source=original_nn(args.problem)
            # Original NN baseline explicitly reseeds before creating both nets.
            torch.manual_seed(args.seed)
            self.model=model_class(hidden_dims=list(self.cfg.hidden_dims_u)).to(self.device)
            self.nn=model_class(hidden_dims=dims).to(self.device)
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=self.cfg.lr_u)
        self.design=m.source_design(self.basis,self.train['pde']).detach() if self.nn is None else None
        self.projector=m.RidgeProjector(self.design,self.cfg.ridge) if self.design is not None else None
        self.coeff=torch.zeros(self.basis.output_dim,1,device=self.device)
        self.coeff_optimizer=None
        if args.method=='basis_pinn':
            self.coeff=torch.nn.Parameter(self.coeff)
            self.coeff_optimizer=torch.optim.Adam([self.coeff],lr=self.cfg.lr_source_vanilla)
        elif self.nn is not None:
            self.coeff_optimizer=torch.optim.Adam(self.nn.parameters(),lr=self.cfg.lr_source_vanilla)
        self.epoch=0
        self.initial_state_hash=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in self.model.state_dict().values())).hexdigest()
        self.last_losses={}
        validation_cfg=cls(seed=1701,epochs=400000,use_full_observation=True)
        self.validation=m.build_training_sets(validation_cfg,self.data,self.device)

    def operator(self,points):
        if self.args.problem=='elliptic':return self.core.state_operator(self.model,points,self.core.exact_coefficient)[1]
        return self.core.state_operator(self.model,points)[1]

    def field(self,xy):
        return self.nn(xy) if self.nn is not None else self.basis(xy)@self.coeff

    def loss_terms(self,train,solve=False):
        m=self.core;points=train['pde'].detach().clone().requires_grad_(True)
        d=self.operator(points)
        if solve:
            with torch.no_grad():self.coeff=self.projector.solve(d.detach()).detach()
            if self.args.problem=='elliptic':
                # The active elliptic notebook recomputes the state after LS.
                d=self.operator(train['pde'].detach().clone().requires_grad_(True))
        if self.nn is not None:
            xy=points if self.args.problem=='elliptic' else points[:,1:]
            pred=self.nn(xy)
            if self.args.problem=='parabolic':pred=pred*m.exact_solution_g(points[:,0:1])
            pde=.5*(d-pred).square().mean();reg=pde.new_zeros(())
        else:
            if train is self.train:
                _,pde,reg=self.projector.objective(d,self.coeff)
            else:
                design=m.source_design(self.basis,points)
                pde=.5*(d-design@self.coeff).square().mean()
                reg=.5*self.cfg.ridge*self.coeff.square().sum()
        obs=.5*(self.model(train['obs'])-train['u_obs']).square().mean()
        if self.args.problem=='elliptic':
            bc=train['bc'].detach().clone().requires_grad_(True);u=self.model(bc)
            grad=torch.autograd.grad(u,bc,torch.ones_like(u),create_graph=True)[0]
            boundary=.5*((grad*train['normals']).sum(1,keepdim=True)-train['u_bc_flux']).square().mean()
            initial=pde.new_zeros(())
        else:
            boundary=.5*self.model(train['bc']).square().mean();initial=.5*self.model(train['ic']).square().mean()
        total=self.cfg.weight_pde*(pde+reg)+self.cfg.weight_bc*boundary+self.cfg.weight_obs*obs
        if self.args.problem=='parabolic':total=total+self.cfg.weight_ic*initial
        # The original elliptic NN baseline uses MSE rather than half-MSE.
        if self.nn is not None and self.args.problem=='elliptic':total=2*total
        return total,{'pde':pde,'boundary':boundary,'initial':initial,'observation':obs,'regularization':reg}

    def step(self,timing=None,iteration=None):
        timing=timing or NullTiming()
        with timing.cpu_compute('cpu_training_update') if self.device.type=='cpu' else contextlib.nullcontext():
            self._step(timing)

    def _step(self,timing):
        self.optimizer.zero_grad(set_to_none=True)
        if self.coeff_optimizer:self.coeff_optimizer.zero_grad(set_to_none=True)
        with timing.phase('assembly_forward_solve'):
            total,terms=self.loss_terms(self.train,solve=self.args.method=='vp')
        with timing.phase('backward_optimizer'):
            total.backward();self.optimizer.step()
            if self.coeff_optimizer:self.coeff_optimizer.step()
        self.epoch+=1;self.last_losses={'total':total.detach(),**{k:v.detach() for k,v in terms.items()}}

    def evaluate(self):
        m=self.core
        with torch.no_grad():
            if self.args.problem=='elliptic':
                state_xy=self.data['all_xy'];target_xy=state_xy
                u=self.data['u_exact_all'];f=self.data['f_exact_xy']
            else:
                state_xy=self.data['all_txy'];target_xy=self.data['xy_eval']
                u=self.data['u_exact_all'];f=self.data['f_exact_xy']
            up=self.model(state_xy);fp=self.field(target_xy)
            errors={'err_u':float(torch.linalg.vector_norm(up-u)/torch.linalg.vector_norm(u)),
                'err_target':float(torch.linalg.vector_norm(fp-f)/torch.linalg.vector_norm(f))}
        # Shared post-hoc objective excludes representation-specific penalties.
        with torch.enable_grad():
            total,terms=self.loss_terms(self.train,solve=False)
            _,terms=self.loss_terms(self.validation,solve=False)
            common=self.cfg.weight_pde*terms['pde']+self.cfg.weight_bc*terms['boundary']+self.cfg.weight_obs*terms['observation']
            if self.args.problem=='parabolic':common+=self.cfg.weight_ic*terms['initial']
            errors.update(common_loss=float(common.detach()),native_objective=float(total.detach()),
                common_loss_components={k:float(v.detach()) for k,v in terms.items() if k!='regularization'},
                common_loss_domain='fixed seed1701 clean validation collocation/data across all seeds and methods; fixed post-hoc weights, regularization excluded')
        return errors

    def checkpoint(self,path):
        torch.save({'epoch':self.epoch,'model':self.model.state_dict(),'coeff':self.coeff.detach().cpu(),
            'nn':self.nn.state_dict() if self.nn is not None else None,'optimizer':self.optimizer.state_dict(),
            'coeff_optimizer':self.coeff_optimizer.state_dict() if self.coeff_optimizer else None,
            'training_data':{k:v.detach().cpu() for k,v in self.train.items()},
            'validation_data':{k:v.detach().cpu() for k,v in self.validation.items()},
            'args':vars(self.args),'config':asdict(self.cfg)},path)

    def protocol_metadata(self):
        if self.nn is None and self.args.basis_family=='cosine':
            return cosine_metadata(self.basis.max_mode)
        return {}

    def load_checkpoint(self,path):
        ck=torch.load(path,map_location=self.device,weights_only=False)
        for key in ('problem','method','seed','basis_size','basis_family','alpha','noise','n_observations'):
            if ck['args'].get(key)!=getattr(self.args,key):raise ValueError('Checkpoint configuration differs: '+key)
        self.model.load_state_dict(ck['model'])
        if 'training_data' in ck:
            self.train={k:v.to(self.device) for k,v in ck['training_data'].items()}
            if self.nn is None:
                self.design=self.core.source_design(self.basis,self.train['pde']).detach()
                self.projector=self.core.RidgeProjector(self.design,self.cfg.ridge)
        if 'validation_data' in ck:self.validation={k:v.to(self.device) for k,v in ck['validation_data'].items()}
        with torch.no_grad():self.coeff.copy_(ck['coeff'].to(self.device))
        if self.nn is not None:self.nn.load_state_dict(ck['nn'])
        self.optimizer.load_state_dict(ck['optimizer'])
        if self.coeff_optimizer:self.coeff_optimizer.load_state_dict(ck['coeff_optimizer'])
        self.epoch=ck['epoch']


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--problem',choices=['elliptic','parabolic'],required=True)
    p.add_argument('--method',choices=['vp','basis_pinn','vanilla_weighted','vanilla','hpinn','multiadam','bpn'],required=True)
    p.add_argument('--seed',type=int,default=100);p.add_argument('--device',default='cuda:0')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--target',default='original')
    p.add_argument('--basis-size',type=int);p.add_argument('--basis-family',choices=['sine','cosine','rbf'],default='sine')
    p.add_argument('--alpha',type=float,default=1e-6);p.add_argument('--noise',type=float,default=0.)
    p.add_argument('--n-observations',type=int);p.add_argument('--frozen-target',type=Path,default=ROOT/'configs/frozen_targets.json')
    p.add_argument('--resume-checkpoint',type=Path);p.add_argument('--profile-only',action='store_true')
    p.add_argument('--profile-steps',type=int,default=20);p.add_argument('--profile-warmup',type=int,default=3)
    p.add_argument('--measure-full-compute',action='store_true')
    p.add_argument('--max-compute-seconds',type=float);p.add_argument('--compute-budget-from-summary',type=Path)
    p.add_argument('--compute-block-steps',type=int,default=50)
    p.add_argument('--bpn-basis-size',type=int,default=5,
        help='Native BPN modes per axis (5 for both source benchmarks)')
    p.add_argument('--smoke-steps',type=int);return p


def main():
    args=parser().parse_args();torch.set_num_threads(1)
    if args.basis_family=='cosine' and args.problem!='elliptic':
        raise ValueError('The cosine target dictionary is supported only for Elliptic')
    if not args.smoke_steps and (not args.frozen_target or not args.frozen_target.exists()):
        raise RuntimeError('Full rebuttal runs require the target-freeze manifest created after Fisher search.')
    args.basis_size=args.basis_size or (48 if args.problem=='elliptic' else 5)
    args.output.mkdir(parents=True,exist_ok=True)
    if args.method in ('vanilla','hpinn','multiadam','bpn'):
        from rebuttal_source_baselines import make_extended_stepper
        stepper=make_extended_stepper(args)
    else:stepper=SourceStepper(args)
    if args.method=='bpn' and args.profile_only:
        # A native outer solve occurs once per50 state updates. Measure whole
        # cycles so a short window cannot omit or over-weight hypergradients.
        requested=args.profile_steps;cycle=stepper.bpn.finetune_epochs
        args.profile_steps=((requested+cycle-1)//cycle)*cycle
        args.profile_requested_steps=requested
    manifest={'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        'config':asdict(stepper.cfg),'source_sha256':hashlib.sha256(stepper.source_path.read_bytes()).hexdigest(),
        'initial_state_sha256':stepper.initial_state_hash,'noise_definition':'Gaussian sigma=noise*max(abs(clean observation)), preserving original elliptic noise convention',
        'control':'Basis-PINN and VP share state initialization, data, fixed basis, constraints, objective and 400k state updates; coefficient optimization differs.'}
    manifest.update(n_observations=len(stepper.train['obs']),basis_size=args.basis_size,
        basis_family=args.basis_family,alpha=args.alpha,noise=args.noise,
        training_data_sha256=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for k,v in sorted(stepper.train.items()))).hexdigest())
    if hasattr(stepper,'protocol_metadata'):manifest.update(stepper.protocol_metadata())
    write(args.output/'manifest.json',manifest)
    if args.resume_checkpoint:stepper.load_checkpoint(args.resume_checkpoint)
    if (not args.profile_only and stepper.epoch>0 and
            (args.measure_full_compute or args.max_compute_seconds is not None or args.compute_budget_from_summary)):
        raise ValueError('Compute-accounted training must start at epoch0; this checkpoint does not carry prior measured compute and would give uncharged training')
    logs=[];start=time.perf_counter();initial=stepper.evaluate();count=args.smoke_steps or 400000
    if args.compute_budget_from_summary:
        reference=json.loads(args.compute_budget_from_summary.read_text())
        if (not reference.get('is_complete_original_budget') or not reference.get('profile_valid')
            or reference.get('compute_coverage')!='all_training_updates'
            or reference.get('problem')!=args.problem or reference.get('seed')!=args.seed
            or reference.get('method')!='vanilla_weighted'):
            raise ValueError('Compute reference must be the valid same-problem/seed400k weighted baseline')
        args.max_compute_seconds=reference['compute_only_seconds']
    if args.profile_only:
        if not args.resume_checkpoint:raise ValueError('Isolated profile requires a checkpoint')
        from rebuttal_timing import profile_steps, benchmark_wall_steps, measure_memory_steps
        reference_epoch=stepper.epoch
        memory=measure_memory_steps(stepper.step,device=args.device,measured_steps=1,start_iteration=stepper.epoch)
        stepper.load_checkpoint(args.resume_checkpoint)
        wall=benchmark_wall_steps(stepper.step,device=args.device,warmup_steps=3,
            measured_steps=args.profile_steps,start_iteration=stepper.epoch)
        stepper.load_checkpoint(args.resume_checkpoint)
        profile=profile_steps(stepper.step,device=args.device,warmup_steps=args.profile_warmup,
            measured_steps=args.profile_steps,start_iteration=stepper.epoch,output_dir=args.output,retain_trace=True)
        write(args.output/'summary.json',{'problem':args.problem,'method':args.method,'seed':args.seed,
            'target':'original','run_kind':'compute_profile','reference_epoch':reference_epoch,
            **initial,**profile,'unprofiled_wall':wall,'unprofiled_memory':memory,
            **(stepper.protocol_metadata() if hasattr(stepper,'protocol_metadata') else {}),
            'scope':'training updates; one-time basis/design/Gram setup excluded'})
        return
    stepper.checkpoint(args.output/'checkpoint_0.pt')
    compute=0.;blocks=[];profiled=args.measure_full_compute or args.max_compute_seconds is not None
    while (compute<args.max_compute_seconds if args.max_compute_seconds is not None else stepper.epoch<count):
        if profiled:
            from rebuttal_timing import profile_steps
            n=args.compute_block_steps
            if args.max_compute_seconds is None:n=min(n,count-stepper.epoch)
            p=profile_steps(stepper.step,device=args.device,warmup_steps=0,measured_steps=n,start_iteration=stepper.epoch)
            if not p['profile_valid']:raise RuntimeError('Native compute profiling failed; refusing estimated times')
            compute+=p['compute_only_seconds']
            compact={'epoch':stepper.epoch,**{k:p[k] for k in ('profile_valid','compute_only_seconds','per_step_compute_only_seconds',
                'gpu_kernel_seconds','cpu_numeric_seconds','cpu_scopes_seconds','consumed_steps','measured_steps','warmup_steps',
                'timing_version','cpu_clock','cpu_clock_scope','cpu_secondary_clocks_role',
                'cpu_numeric_process_seconds_diagnostic','cpu_numeric_thread_seconds_diagnostic')}}
            blocks.append(compact)
            with (args.output/'compute_blocks.jsonl').open('a') as stream:stream.write(json.dumps(compact)+'\n')
        else:stepper.step()
        if stepper.epoch==1 or stepper.epoch%5000==0 or stepper.epoch==count:
            row={'epoch':stepper.epoch,**stepper.evaluate(),'wall_seconds':time.perf_counter()-start,'compute_only_seconds':compute if profiled else None};logs.append(row)
            write(args.output/'status.json',row);write(args.output/'logs.json',logs)
            print(json.dumps(row),flush=True)
        if stepper.epoch in (1000,5000,100000,200000,300000,400000):stepper.checkpoint(args.output/f'checkpoint_{stepper.epoch}.pt')
    stepper.checkpoint(args.output/'checkpoint.pt')
    final={'problem':args.problem,'method':args.method,'seed':args.seed,'target':'original',
        'noise':args.noise,'n_observations':len(stepper.train['obs']),'basis_size':args.basis_size,'basis_family':args.basis_family,'alpha':args.alpha,
        'epochs':stepper.epoch,'is_complete_original_budget':stepper.epoch==400000 and args.max_compute_seconds is None,'run_kind':'matched_compute_budget' if args.max_compute_seconds is not None else 'full_original_budget' if count==400000 else 'development_probe',
        'wall_seconds':time.perf_counter()-start,**stepper.evaluate(),'initial_common_loss':initial['common_loss']}
    if profiled:final.update(compute_only_seconds=compute,compute_budget_seconds=args.max_compute_seconds,
        profile_valid=all(p['profile_valid'] for p in blocks),compute_coverage='all_training_updates',
        timing_version=blocks[0]['timing_version'],cpu_clock=blocks[0]['cpu_clock'],cpu_clock_scope=blocks[0]['cpu_clock_scope'],
        cpu_numeric_seconds=sum(p['cpu_numeric_seconds'] for p in blocks),gpu_kernel_seconds=sum(p['gpu_kernel_seconds'] for p in blocks),
        cpu_numeric_process_seconds_diagnostic=sum(p['cpu_numeric_process_seconds_diagnostic'] for p in blocks),
        cpu_numeric_thread_seconds_diagnostic=sum(p['cpu_numeric_thread_seconds_diagnostic'] for p in blocks),
        budget_reached=compute>=args.max_compute_seconds if args.max_compute_seconds is not None else None,
        compute_budget_overshoot_seconds=compute-args.max_compute_seconds if args.max_compute_seconds is not None else None,
        compute_scope='actual GPU kernel union + explicit CPU numerics for all training updates; transfers and one-time setup excluded',
        extended_beyond_original_updates=stepper.epoch>400000)
    final['common_loss_final_over_initial']=final['common_loss']/initial['common_loss']
    if hasattr(stepper,'protocol_metadata'):final.update(stepper.protocol_metadata())
    write(args.output/'summary.json',final)


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Correct Fisher vanilla baselines: independent state and reaction MLPs.

Only the out-of-span frozen ``analytic_shifted`` target is accepted. The supplied
state network, observations, collocation sampler, Adam defaults, loss weights,
learning rates and full 400000-update cosine schedule are retained. The reaction
network mirrors the supplied MultiAdam ReactionMLP; no coefficient smoothness
penalty or coefficient solve is used. Original supplied sources are never edited.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import rebuttal_fisher as existing
from fisher_runner import ROOT, SOURCE, CANDIDATES, TrainConfig, ft, target_reaction
from fisher_core.models import state_derivatives
from fisher_rebuttal_support import common_objective
from rebuttal_timing import NullTiming, cpu_clock_metadata, profile_steps

REPRESENTATION_VERSION = 'fisher_mlp_v1'
REACTION_DIMS = (2, 64, 64, 64, 64, 1)
TARGET_SEED_OFFSET = 1000003
ALLOWED_TARGET = 'analytic_shifted'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def defaults(args):
    """Accept the existing rebuttal runner's Namespace without modifying it."""
    values = dict(target=ALLOWED_TARGET, frozen_target=None, method='vanilla100',
        seed=100, target_seed=None, device='cuda:0', epochs=400000,
        noise=.01, n_observations=1200, basis_size=8, basis_family='rbf', alpha=1e-5,
        output=ROOT/'outputs/fisher_mlp', data_root=ROOT/'datasets/fisher',
        smoke_test=False, max_steps=None, wall_seconds=None, resume_checkpoint=None,
        measure_full_compute=False, max_compute_seconds=None, compute_block_steps=100,
        compute_budget_from_summary=None, profile_only=False, profile_warmup=3,
        profile_steps=10, profile_label='steady', prepare_only=False)
    values.update(vars(args))
    for key in ('output', 'data_root', 'frozen_target', 'resume_checkpoint', 'compute_budget_from_summary'):
        if values[key] is not None:
            values[key] = Path(values[key])
    if values['target_seed'] is None:
        values['target_seed'] = values['seed'] + TARGET_SEED_OFFSET
    return SimpleNamespace(**values)


def check_target(args):
    if args.target != ALLOWED_TARGET:
        raise ValueError('Corrected Fisher comparisons are restricted to the frozen out-of-span analytic_shifted target')
    if args.method not in ('vanilla', 'vanilla100'):
        raise ValueError('This adapter implements only vanilla and vanilla100')
    if args.frozen_target is not None:
        payload = json.loads(args.frozen_target.read_text())
        entry = payload.get('fisher', payload)
        if entry.get('target') != ALLOWED_TARGET or entry.get('target_spec') != CANDIDATES[ALLOWED_TARGET]:
            raise ValueError('Frozen Fisher target or formula does not match analytic_shifted')
        if payload.get('do_not_reselect_from_validation') is not True:
            raise ValueError('The frozen target must prohibit reselection on validation seeds')
    elif not args.smoke_test:
        raise ValueError('Scientific runs require --frozen-target')
    if not args.smoke_test and args.epochs != 400000:
        raise ValueError('Scientific comparisons retain the original 400000-update schedule')


def check_dataset(benchmark, args):
    raw = benchmark.data.get('target_definition_json')
    if raw is None or json.loads(str(raw.item())) != CANDIDATES[ALLOWED_TARGET]:
        raise ValueError('Dataset must explicitly contain the frozen out-of-span analytic_shifted target; original in-span data are prohibited')
    cfg = json.loads(str(benchmark.data['config_json'].item()))
    if cfg.get('observation_noise') != args.noise:
        raise ValueError('Dataset observation noise differs from the requested condition')


def resolve_compute_reference(args):
    if args.compute_budget_from_summary is None:
        return
    ref=json.loads(args.compute_budget_from_summary.read_text())
    if ref.get('representation_version')!=REPRESENTATION_VERSION or ref.get('method')!='vanilla100':
        raise ValueError('Compute reference must be the corrected vanilla100 target-MLP baseline')
    for key,value in [('problem','fisher'),('target',args.target),('seed',args.seed),
                      ('noise',args.noise),('n_observations',args.n_observations)]:
        if ref.get(key)!=value:
            raise ValueError('Compute reference mismatch: '+key)
    if not ref.get('profile_valid') or ref.get('compute_coverage')!='all_training_updates':
        raise ValueError('Reference does not validly measure every training update')
    if not args.smoke_test and (not ref.get('is_complete_original_budget') or ref.get('epochs')!=400000
            or ref.get('frozen_target_sha256')!=digest(args.frozen_target)):
        raise ValueError('Reference must cover400k updates on the same frozen target')
    args.max_compute_seconds=float(ref['compute_only_seconds'])


def check_modes(args):
    if args.epochs<1:
        raise ValueError('epochs must be positive')
    if args.max_steps is not None and args.max_steps<1:
        raise ValueError('max-steps must be positive')
    if not 1<=args.compute_block_steps<=256:
        raise ValueError('Compute blocks must contain1..256 updates')
    for name in ('wall_seconds','max_compute_seconds'):
        value=getattr(args,name)
        if value is not None and (not math.isfinite(value) or value<=0):
            raise ValueError(name+' must be finite and positive')
    compute=args.measure_full_compute or args.max_compute_seconds is not None
    if args.wall_seconds is not None and compute:
        raise ValueError('Wall and compute budgets are distinct modes')
    if args.measure_full_compute and args.max_compute_seconds is not None:
        raise ValueError('Full reference and matched compute are distinct modes')
    if args.profile_only and (compute or args.wall_seconds is not None):
        raise ValueError('A profiling window and a training budget are distinct modes')
    if compute and args.resume_checkpoint:
        raise ValueError('Compute references and matched budgets start fresh and account every update')
    if args.measure_full_compute and args.max_steps is not None:
        raise ValueError('A full compute reference must measure every configured training update')


class ReactionMLP(nn.Module):
    """Same architecture, normalization and initialization as supplied MultiAdam.

    The final bias centers the initial reaction near initial_reaction; Xavier
    final weights mean the initial field is not an exactly constant function.
    """
    def __init__(self, dims=REACTION_DIMS, reaction_floor=.5, initial_reaction=1.):
        super().__init__()
        if tuple(dims)[0] != 2 or tuple(dims)[-1] != 1:
            raise ValueError('ReactionMLP maps two coordinates to one reaction value')
        self.floor = float(reaction_floor)
        self.layers = nn.ModuleList(nn.Linear(dims[i], dims[i+1]) for i in range(len(dims)-1))
        self.act = nn.Tanh()
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        target = max(float(initial_reaction)-self.floor, 1e-3)
        nn.init.constant_(self.layers[-1].bias, float(np.log(np.expm1(target))))

    def forward(self, xy):
        z = 2.0*xy-1.0
        for layer in self.layers[:-1]:
            z = self.act(layer(z))
        return self.floor + F.softplus(self.layers[-1](z))


class FisherMLPStepper:
    """One exact joint Adam update per step; IO and evaluation stay outside it."""
    def __init__(self, benchmark, args, shared=None):
        self.args = defaults(args)
        check_target(self.args)
        self.benchmark = benchmark
        check_dataset(benchmark, self.args)
        self.config = benchmark.config
        if self.config.smoothness_lambda != 0:
            # The benchmark still supplies the source sampler/evaluation grids;
            # none of its coefficient-specific losses are used by this stepper.
            self.config.smoothness_lambda = 0.
        shared = shared or benchmark.make_shared_initialization()
        self.initial_state_sha256 = existing.tensor_fingerprint(shared['state_dict'])
        self.training_points_sha256 = existing.tensor_fingerprint(benchmark.training_points)
        self.model_u = benchmark._new_model(shared)
        # Construct on CPU with a separate stream. Seeding the CPU generator
        # directly avoids changing unrelated CUDA generator states.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.args.target_seed)
            self.model_r = ReactionMLP(REACTION_DIMS, self.config.reaction_floor,
                                      self.config.initial_reaction)
        self.model_r.to(device=benchmark.device, dtype=benchmark.dtype)
        self.initial_target_sha256 = existing.tensor_fingerprint(self.model_r.state_dict())
        self.optimizer = torch.optim.Adam([
            {'params': self.model_u.parameters(), 'lr': self.config.learning_rate_state},
            {'params': self.model_r.parameters(), 'lr': self.config.learning_rate_coeff},
        ])
        self.scheduler = ft.CosineFloorScheduler(self.optimizer, self.config.epochs,
                                                 self.config.min_learning_rate)
        optimized = [p for group in self.optimizer.param_groups for p in group['params']]
        expected = list(self.model_u.parameters()) + list(self.model_r.parameters())
        if len({id(p) for p in optimized}) != len(expected) or {id(p) for p in optimized} != {id(p) for p in expected}:
            raise RuntimeError('Each state/target MLP parameter must occur in Adam exactly once')
        self.steps = 0
        self.last_losses = {}
        self.last_total = None
        self.nnls_solve_count = 0
        if self.args.resume_checkpoint:
            self.load_checkpoint(self.args.resume_checkpoint)

    def losses(self):
        b = self.benchmark
        pde = b.training_points['pde'].detach().clone().requires_grad_(True)
        u, ut, _, _, uxx, uyy = state_derivatives(self.model_u, pde)
        r = self.model_r(pde[:, 1:3])
        residual = ut - b.diffusion*(uxx+uyy) - r*u*(1.0-u)
        losses = b.data_losses(self.model_u)
        losses['pde'] = residual.square().mean()
        return losses

    def total_loss(self, losses):
        c = self.config
        return (c.weight_pde*losses['pde'] + c.weight_obs*losses['obs']
                + c.weight_ic*losses['ic'] + c.weight_bc*losses['bc'])

    def step(self, timing=None, iteration=None):
        timing = timing or NullTiming()
        def scope(name):
            return timing.cpu_compute(name+'_cpu') if self.benchmark.device.type == 'cpu' else timing.phase(name)
        with scope('zero_grad'):
            self.optimizer.zero_grad(set_to_none=True)
        with scope('forward'):
            losses = self.losses()
            total = self.total_loss(losses)
        with scope('backward'):
            total.backward()
        with scope('optimizer'):
            self.optimizer.step()
            self.scheduler.step()
        self.steps += 1
        self.last_losses = {key: value.detach() for key, value in losses.items()}
        self.last_total = total.detach()
        return self.steps

    def identity(self):
        a = self.args
        return dict(problem='fisher', method=a.method, seed=a.seed, target=a.target,
            representation_version=REPRESENTATION_VERSION, target_seed=a.target_seed,
            target_spec=CANDIDATES[a.target], noise=a.noise, n_observations=a.n_observations,
            training_points_sha256=self.training_points_sha256,
            planned_epochs=self.config.epochs,
            learning_rate_state=self.config.learning_rate_state,
            learning_rate_target=self.config.learning_rate_coeff,
            min_learning_rate=self.config.min_learning_rate,
            loss_weights={'pde':self.config.weight_pde,'obs':self.config.weight_obs,
                          'ic':self.config.weight_ic,'bc':self.config.weight_bc},
            frozen_target_sha256=digest(a.frozen_target) if a.frozen_target else None)

    def save_checkpoint(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        value = {'representation_version':REPRESENTATION_VERSION, 'epoch':self.steps,
            'phase':'joint', 'model_u':self.model_u.state_dict(), 'model_r':self.model_r.state_dict(),
            'optimizer':self.optimizer.state_dict(),
            'scheduler':{'step_index':self.scheduler.step_index,'initial_lrs':self.scheduler.initial_lrs,
                         'total_steps':self.scheduler.total_steps,'min_lr':self.scheduler.min_lr},
            'config':asdict(self.config),'identity':self.identity(),
            'initial_state_sha256':self.initial_state_sha256,'initial_target_sha256':self.initial_target_sha256,
            'cpu_rng_state':torch.random.get_rng_state()}
        temporary = path.with_name(path.name+'.tmp')
        torch.save(value, temporary)
        temporary.replace(path)

    def load_checkpoint(self, path):
        saved = torch.load(path, map_location=self.benchmark.device, weights_only=False)
        if saved.get('representation_version') != REPRESENTATION_VERSION:
            raise ValueError('Cannot resume a basis checkpoint as a corrected target-MLP model')
        if saved.get('identity') != self.identity():
            raise ValueError('Checkpoint target, method, seed, data, optimizer or schedule does not match')
        self.model_u.load_state_dict(saved['model_u'])
        self.model_r.load_state_dict(saved['model_r'])
        self.optimizer.load_state_dict(saved['optimizer'])
        for key, value in saved['scheduler'].items():
            setattr(self.scheduler, key, value)
        self.steps = int(saved['epoch'])
        if self.steps != self.scheduler.step_index:
            raise ValueError('Checkpoint update count and scheduler position disagree')
        torch.random.set_rng_state(saved['cpu_rng_state'].cpu())

    def metrics(self):
        b = self.benchmark
        with torch.no_grad():
            reaction = self.model_r(b.eval_xy)
            state = self.model_u(b.state_eval_txy)
            err_r = float(torch.linalg.vector_norm(reaction-b.r_true_eval)/torch.linalg.vector_norm(b.r_true_eval))
            err_u = float(torch.linalg.vector_norm(state-b.state_true_eval)/torch.linalg.vector_norm(b.state_true_eval))
        truth = target_reaction(b.eval_xy.cpu().double().numpy(), self.args.target)
        pred = reaction.cpu().numpy().ravel()
        return {'err_u':err_u,'err_target':err_r,
            'err_target_analytic':float(np.linalg.norm(pred-truth)/np.linalg.norm(truth)),
            'reaction_min':float(reaction.min()),'reaction_max':float(reaction.max())}


def prepare(args, path):
    args = defaults(args)
    check_target(args)
    cfg = existing.config(args, args.output/'native')
    cfg.smoothness_lambda = 0.
    b = ft.FisherKPPBenchmark(path, cfg)
    return FisherMLPStepper(b, args)


def manifest(args, path, stepper):
    return {**stepper.identity(), 'device':args.device,'epochs':args.epochs,
        'dataset_path':str(path),'dataset_sha256':digest(path),
        'training_config':asdict(stepper.config), 'target_architecture':list(REACTION_DIMS),
        'target_representation':'mlp', 'target_regularization':'none',
        'basis_regularization_applied':False, 'nnls_used':False,
        'architecture_source':str(SOURCE/'fisher_multiadam_final.ipynb'),
        'architecture_source_sha256':digest(SOURCE/'fisher_multiadam_final.ipynb'),
        'architecture_choice':'Supplied positive ReactionMLP, same dimensions, tanh, coordinate normalization, Xavier weights and inverse-softplus output bias; only original vanilla target block is corrected.',
        'target_rng_policy':f'Independent CPU generator seed=training seed+{TARGET_SEED_OFFSET}; constructor restores CPU RNG. State initialization remains exactly the supplied shared initialization.',
        'target_initialization_note':'Output bias centers r near1.0; Xavier output weights mean r is not exactly constant.',
        'optimizer_choice':'Original vanilla joint Adam defaults and learning rates: state0.001,target0.005; no warmup, original400k cosine schedule.',
        'comparison_reference_basis_family':args.basis_family,'comparison_reference_basis_size':args.basis_size,
        'comparison_reference_alpha':args.alpha,
        'comparison_reference_note':'Basis/alpha fields identify the VP comparison condition; the MLP never uses the basis or its regularizer.',
        'source_sha256':{str(p.relative_to(ROOT)):digest(p) for p in (SOURCE/'fisher_core').glob('*.py')},
        'adapter_sha256':digest(__file__),'initial_state_sha256':stepper.initial_state_sha256,
        'initial_target_sha256':stepper.initial_target_sha256,
        'parameter_counts':{'state':sum(p.numel() for p in stepper.model_u.parameters()),
                            'target':sum(p.numel() for p in stepper.model_r.parameters())},
        'run_type':'cpu_smoke' if args.smoke_test else 'corrected_frozen_target_validation',
        'no_target_reselection':True}


def finish(args, path, stepper, elapsed, extra=None):
    b = stepper.benchmark
    metrics = stepper.metrics()
    own = stepper.losses()
    training_common = common_objective(stepper.model_u, stepper.model_r, b)
    clean_benchmark = existing.clean_validation_benchmark(args, path)
    clean = common_objective(stepper.model_u, stepper.model_r, clean_benchmark)
    with torch.no_grad():
        r = stepper.model_r(b.eval_xy).cpu().numpy()
        u = stepper.model_u(b.state_eval_txy).cpu().numpy()
    truth = target_reaction(b.eval_xy.cpu().double().numpy(), args.target)
    np.savez_compressed(args.output/'predictions.npz',reaction_xy=b.eval_xy.cpu().numpy(),
        reaction_truth=b.r_true_eval.cpu().numpy(),reaction_analytic_truth=truth,reaction_pred=r,
        state_txy=b.state_eval_txy.cpu().numpy(),state_truth=b.state_true_eval.cpu().numpy(),state_pred=u)
    stepper.save_checkpoint(args.output/'final_model.pt')
    stepper.save_checkpoint(args.output/f'profile_checkpoint_{stepper.steps}.pt')
    full = (stepper.steps == 400000 and args.epochs == 400000 and not args.smoke_test
            and args.max_compute_seconds is None and args.wall_seconds is None)
    kind = ('cpu_smoke' if args.smoke_test else 'matched_compute_budget' if args.max_compute_seconds is not None
            else 'compute_reference' if args.measure_full_compute else 'full' if full else 'partial_training')
    summary = {**stepper.identity(), **metrics, 'epochs':stepper.steps,'completed_epochs':stepper.steps,
        'wall_seconds':elapsed,'run_type':'cpu_smoke' if args.smoke_test else 'corrected_frozen_target_validation',
        'run_kind':kind,'is_complete_original_budget':full,'full_original_budget':full,
        'target_representation':'mlp','target_architecture':list(REACTION_DIMS),
        'target_regularization':'none','basis_regularization_applied':False,'nnls_solve_count':0,
        'basis_family':args.basis_family,'basis_size':args.basis_size,'alpha':args.alpha,
        'comparison_reference_note':'Basis and alpha identify the comparison condition; target MLP has no basis or coefficient penalty.',
        'own_loss_components':{k:float(v.detach().cpu()) for k,v in own.items()},
        'own_loss':float(stepper.total_loss(own).detach().cpu()),
        'training_common_loss':training_common['common_loss'],
        'training_common_loss_components':training_common['common_loss_components'],
        'initial_state_sha256':stepper.initial_state_sha256,'initial_target_sha256':stepper.initial_target_sha256,
        'phase_steps':{'joint':stepper.steps},'err_target_reference':'Original benchmark interpolated finite-difference reaction field',
        **existing.validation_fields(clean, clean_benchmark)}
    if extra:
        summary.update(extra)
    for key in ('err_u','err_target','err_target_analytic','own_loss','common_loss'):
        if not math.isfinite(summary[key]):
            raise RuntimeError('Nonfinite final metric: '+key)
    write_json(args.output/'summary.json',summary)
    return summary


def _save_progress(args, stepper, previous):
    if stepper.steps in (1000,100000,args.epochs):
        stepper.save_checkpoint(args.output/f'profile_checkpoint_{stepper.steps}.pt')
    if previous//5000 != stepper.steps//5000:
        stepper.save_checkpoint(args.output/'checkpoint_latest.pt')
    if previous//1000 != stepper.steps//1000:
        value={'epochs':stepper.steps,'planned_epochs':args.epochs,'representation_version':REPRESENTATION_VERSION,
               'own_loss':float(stepper.last_total.cpu())}
        write_json(args.output/'progress.json',value)
        print(json.dumps(value),flush=True)


def run(args, path):
    args = defaults(args)
    check_target(args)
    resolve_compute_reference(args)
    check_modes(args)
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'summary.json').exists():
        raise FileExistsError('Existing result is preserved; corrected runs and resumes require a distinct output directory')
    stepper = prepare(args,path)
    write_json(args.output/'manifest.json',manifest(args,path,stepper))
    if stepper.steps == 0:
        stepper.save_checkpoint(args.output/'profile_checkpoint_0.pt')
    start = time.perf_counter()
    if args.measure_full_compute or args.max_compute_seconds is not None:
        if args.resume_checkpoint or (args.measure_full_compute and args.max_steps is not None):
            raise ValueError('Compute references and matched budgets start fresh and account every update')
        if args.measure_full_compute and args.max_compute_seconds is not None:
            raise ValueError('Full reference and matched compute are distinct modes')
        totals={key:0. for key in ('compute_only_seconds','gpu_kernel_seconds','cpu_numeric_seconds',
            'cpu_numeric_process_seconds_diagnostic','cpu_numeric_thread_seconds_diagnostic')}
        scopes={key:{} for key in ('cpu_scopes_seconds','cpu_scopes_process_seconds_diagnostic','cpu_scopes_thread_seconds_diagnostic')}
        blocks=[]
        limit=args.epochs if args.measure_full_compute else (args.max_steps or 10**12)
        while stepper.steps < limit:
            before=stepper.steps
            count=min(args.compute_block_steps,limit-before)
            record=profile_steps(stepper.step,device=args.device,warmup_steps=0,measured_steps=count,
                                 start_iteration=before,label='budget_block')
            if not record['profile_valid']:
                raise RuntimeError('Invalid native compute profile')
            for key in totals:
                totals[key]+=record[key]
            for field,accumulated in scopes.items():
                for name,value in record[field].items():
                    accumulated[name]=accumulated.get(name,0.)+value
            blocks.append({'first_epoch':before+1,'last_epoch':stepper.steps,'measured_steps':count,
                'profile_valid':True,**{k:record[k] for k in totals},**{k:record[k] for k in scopes},
                'timing_version':record['timing_version'],'cpu_clock':record['cpu_clock']})
            _save_progress(args,stepper,before)
            write_json(args.output/'compute_progress.json',{'epochs':stepper.steps,**totals,
                **cpu_clock_metadata(args.device),'target_compute_seconds':args.max_compute_seconds,
                'profile_valid':True,'blocks_completed':len(blocks)})
            if args.max_compute_seconds is not None and totals['compute_only_seconds']>=args.max_compute_seconds:
                break
        write_json(args.output/'compute_blocks.json',blocks)
        extra={**totals,**scopes,**cpu_clock_metadata(args.device),'profile_valid':True,
            'profiled_updates':stepper.steps,'unmeasured_warmup_updates':0,'compute_coverage':'all_training_updates',
            'compute_block_steps':args.compute_block_steps,'compute_blocks':len(blocks),
            'target_compute_seconds':args.max_compute_seconds,
            'budget_reached':args.max_compute_seconds is None or totals['compute_only_seconds']>=args.max_compute_seconds,
            'budget_overshoot_seconds':max(0.,totals['compute_only_seconds']-(args.max_compute_seconds or totals['compute_only_seconds'])),
            'compute_budget_reference':str(args.compute_budget_from_summary) if args.compute_budget_from_summary else None,
            'schedule_extension_updates':max(0,stepper.steps-args.epochs),
            'schedule_extension_policy':'Original400k cosine schedule; extended updates retain its final learning-rate floor.',
            'compute_metric_definition':record['metric_definition']}
    else:
        limit=min(args.epochs,args.max_steps) if args.max_steps is not None else args.epochs
        while stepper.steps<limit:
            before=stepper.steps
            stepper.step()
            _save_progress(args,stepper,before)
            if args.wall_seconds is not None and time.perf_counter()-start>=args.wall_seconds:
                break
        extra={}
    return finish(args,path,stepper,time.perf_counter()-start,extra)


def profile(args, path):
    from rebuttal_timing import benchmark_wall_steps,measure_memory_steps
    args=defaults(args)
    args.profile_only=True
    check_target(args)
    resolve_compute_reference(args)
    check_modes(args)
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'summary.json').exists():
        raise FileExistsError('Existing result is preserved; choose a distinct profiling output directory')
    def independent(probe):
        s=prepare(args,path)
        if s.steps+args.profile_warmup+args.profile_steps>args.epochs:
            raise ValueError('Profile would exceed the configured schedule')
        result=probe(s.step,device=args.device,warmup_steps=args.profile_warmup,
            measured_steps=args.profile_steps,start_iteration=s.steps,label=args.profile_label)
        return result,s
    memory,s=independent(measure_memory_steps)
    del s;gc.collect()
    if torch.device(args.device).type=='cuda':torch.cuda.empty_cache()
    wall,s=independent(benchmark_wall_steps)
    del s;gc.collect()
    if torch.device(args.device).type=='cuda':torch.cuda.empty_cache()
    record,s=independent(profile_steps)
    record.update(s.identity());record.update(s.metrics())
    record.update(epochs_consumed=record['consumed_steps'],unprofiled_memory=memory,
        unprofiled_wall=wall,target_representation='mlp',
        target_regularization='none',basis_regularization_applied=False,nnls_solve_count=0,
        probe_restoration='Memory, wall and compute probes independently restore identical initialization/checkpoint; memory precedes profiler setup.',
        basis_family=args.basis_family,basis_size=args.basis_size,alpha=args.alpha)
    write_json(args.output/'manifest.json',manifest(args,path,s))
    write_json(args.output/'summary.json',record)
    write_json(args.output/'profile_context.json',{'checkpoint':str(args.resume_checkpoint) if args.resume_checkpoint else None,
        'training_config':asdict(s.config),'profile_label':args.profile_label,'final_profiled_epoch':s.steps,
        'representation_version':REPRESENTATION_VERSION})
    return record


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=['vanilla','vanilla100'],default='vanilla100')
    p.add_argument('--target',choices=[ALLOWED_TARGET],default=ALLOWED_TARGET)
    p.add_argument('--frozen-target',type=Path,default=ROOT/'configs/frozen_targets.json')
    p.add_argument('--seed',type=int,default=100)
    p.add_argument('--target-seed',type=int)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--epochs',type=int,default=400000)
    p.add_argument('--noise',type=float,choices=[0.,.01,.05,.1],default=.01)
    p.add_argument('--n-observations','--nobs',type=int,choices=[300,600,1200],default=1200)
    p.add_argument('--basis-size',type=int,choices=[4,8,12],default=8)
    p.add_argument('--basis-family',choices=['rbf','bspline'],default='rbf')
    p.add_argument('--alpha',type=float,choices=[0.,1e-7,1e-5,1e-3],default=1e-5)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--data-root',type=Path,default=ROOT/'datasets/fisher')
    p.add_argument('--max-steps',type=int)
    p.add_argument('--wall-seconds',type=float)
    p.add_argument('--resume-checkpoint',type=Path)
    p.add_argument('--measure-full-compute',action='store_true')
    p.add_argument('--max-compute-seconds',type=float)
    p.add_argument('--compute-budget-from-summary',type=Path)
    p.add_argument('--compute-block-steps',type=int,default=100)
    p.add_argument('--profile-only',action='store_true')
    p.add_argument('--profile-warmup',type=int,default=3)
    p.add_argument('--profile-steps',type=int,default=10)
    p.add_argument('--profile-label',default='steady')
    p.add_argument('--diagnostic-every',type=int,default=1000,
                   help='Compatibility with the rebuttal CLI; coefficient diagnostics do not apply to an MLP')
    p.add_argument('--smoke-test',action='store_true')
    p.add_argument('--prepare-only',action='store_true')
    args=defaults(p.parse_args())
    if args.smoke_test:
        args.device='cpu'
        if args.epochs==400000:args.epochs=4
    check_target(args)
    resolve_compute_reference(args)
    check_modes(args)
    return args


def main():
    args=parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'summary.json').exists():
        raise FileExistsError('Existing completed/probe result is preserved; choose a distinct output')
    path=existing.dataset(args)
    if args.prepare_only:
        s=prepare(args,path)
        result=manifest(args,path,s)
        write_json(args.output/'manifest.json',result)
    elif args.profile_only:
        result=profile(args,path)
    else:
        result=run(args,path)
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)


if __name__=='__main__':
    main()

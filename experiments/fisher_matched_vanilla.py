#!/usr/bin/env python3
"""Fisher VP-PINN and Basis-PINN under the final Table 1 protocol.

Generate the frozen analytic_shifted dataset and seeded state initialization
locally. Both methods use unit loss weights, no warmup or coefficient penalty,
and the same 400000-update cosine schedule as the corrected Vanilla baseline.
VP solves nonnegative least squares each update; Basis uses projected Adam.
No completed private experiment or external workspace is required.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time
from types import SimpleNamespace

import numpy as np
import scipy
import torch

import rebuttal_fisher as existing
from fisher_mlp_baseline import check_dataset, write_json
from fisher_rebuttal_support import common_objective
from fisher_runner import ROOT, SOURCE, CANDIDATES, DataConfig, TrainConfig, ft, target_reaction

VERSION = 'fisher_matched_vanilla_portable_v1'
FREEZE = ROOT/'configs/frozen_targets.json'
PLANNED_EPOCHS = 400000
LOG_EVERY = 1000
CHECKPOINT_EVERY = 5000


@dataclass
class MatchedConfig(TrainConfig):
    @property
    def staged_warmup_epochs(self):
        return 0


def stamp():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def scientific_config(config):
    return {k:v for k,v in asdict(config).items() if k not in ('device', 'output_dir')}


def source_hashes():
    paths = list((SOURCE/'fisher_core').glob('*.py')) + [
        ROOT/'experiments/fisher_runner.py', ROOT/'experiments/rebuttal_fisher.py',
        ROOT/'experiments/fisher_mlp_baseline.py', ROOT/'experiments/fisher_rebuttal_support.py',
        Path(__file__).resolve()]
    return {str(p.relative_to(ROOT)):existing.digest(p) for p in sorted(paths)}


def capture_rng(device):
    return {'python':random.getstate(), 'numpy':np.random.get_state(),
        'torch_cpu':torch.random.get_rng_state(),
        'torch_cuda':torch.cuda.get_rng_state_all() if device.type == 'cuda' else None}


def restore_rng(state, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.random.set_rng_state(state['torch_cpu'].cpu())
    if device.type == 'cuda':
        require(state['torch_cuda'] is not None, 'CUDA resume requires saved CUDA RNG states')
        torch.cuda.set_rng_state_all([s.cpu() for s in state['torch_cuda']])
    else:
        require(state['torch_cuda'] is None, 'Cross-device resume is prohibited')


def write_history(path, rows):
    if not rows:
        return
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def prepare(args):
    require(args.method in ('vp', 'basis_pinn'), 'Unsupported method')
    require(args.seed >= 0, 'Seed must be nonnegative')
    freeze = Path(args.frozen_target)
    frozen = json.loads(freeze.read_text())
    require(frozen['fisher']['target'] == 'analytic_shifted' and
            frozen['fisher']['target_spec'] == CANDIDATES['analytic_shifted'] and
            frozen['do_not_reselect_from_validation'] is True, 'Frozen target mismatch')
    data_args = SimpleNamespace(data_root=Path(args.data_root), target='analytic_shifted', noise=.01)
    path = existing.dataset(data_args)
    cfg = MatchedConfig(seed=args.seed, device=args.device, dtype='float32',
        hidden_dims=(3,64,64,64,64,1), epochs=PLANNED_EPOCHS,
        learning_rate_state=.001, learning_rate_coeff=.005, min_learning_rate=.00001,
        n_pde=4096, n_ic=1024, n_bc=1024, max_observations=1200,
        weight_pde=1., weight_obs=1., weight_ic=1., weight_bc=1.,
        smoothness_lambda=0., n_basis_x=8, n_basis_y=8, rbf_width_scale=1.35,
        reaction_floor=.5, initial_reaction=1., staged_warmup_fraction=0.,
        nnls_maxiter_factor=20, vp_solve_every=1, log_every=100,
        print_every=500, checkpoint_every=5000, eval_grid_size=81,
        output_dir=str(args.output), smoke_test=False)
    b = ft.FisherKPPBenchmark(path, cfg)
    check_dataset(b, SimpleNamespace(noise=.01))
    # The cache location may differ, but its forward problem and observation
    # protocol must retain the paper settings, including the fixed data seed.
    cached_config = json.loads(str(b.data['config_json'].item()))
    expected_data = asdict(DataConfig(n_basis_x=8, n_basis_y=8, observation_noise=.01))
    require({k:v for k,v in cached_config.items() if k != 'output_path'} ==
            {k:v for k,v in expected_data.items() if k != 'output_path'},
            'Cached dataset has different forward-solver or observation settings')
    shared = b.make_shared_initialization()
    state_hash = existing.tensor_fingerprint(shared['state_dict'])
    points_hash = existing.tensor_fingerprint(b.training_points)
    hashes = source_hashes()
    identity = canonical(dict(problem='fisher', method=args.method, seed=args.seed,
        target='analytic_shifted', target_spec=CANDIDATES['analytic_shifted'],
        frozen_target_sha256=existing.digest(freeze), dataset_sha256=existing.digest(path),
        initial_state_sha256=state_hash, training_points_sha256=points_hash,
        representation_version=VERSION, planned_epochs=PLANNED_EPOCHS, noise=.01, n_observations=1200,
        loss_weights=dict(pde=1.,obs=1.,ic=1.,bc=1.), warmup_updates=0,
        target_regularization='none', alpha=0., basis_size=8, basis_family='rbf',
        rbf_width_scale=1.35, reaction_floor=.5, initial_coefficient_offset=.5,
        target_representation='0.5 + PoU_RBF_8x8 @ nonnegative_coefficients',
        state_learning_rate=.001, coefficient_learning_rate=.005 if args.method=='basis_pinn' else None,
        min_learning_rate=.00001, schedule='one 400000-update cosine schedule; no restart',
        coefficient_optimizer='projected Adam' if args.method=='basis_pinn' else 'NNLS every update',
        final_coefficients_convention=('Last conditional solve before final state update, matching original VP'
            if args.method=='vp' else 'Coefficients after the final Adam update and nonnegative projection'),
        scientific_config=scientific_config(cfg), source_sha256=hashes,
        smoke_steps=args.smoke_steps, runtime=dict(torch=torch.__version__, numpy=np.__version__,
            scipy=scipy.__version__, device_type=b.device.type, torch_num_threads=torch.get_num_threads(),
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)))
    return SimpleNamespace(benchmark=b, config=cfg, shared=shared,
        data_path=path, identity=identity)


class MatchedStepper:
    """One complete update; checkpointing is allowed only between updates."""
    def __init__(self, prepared):
        self.prepared = prepared
        self.benchmark = b = prepared.benchmark
        self.identity = prepared.identity
        self.method = self.identity['method']
        self.model = b._new_model(prepared.shared)
        initial = torch.full((b.q,1), prepared.shared['coefficient_offset'], device=b.device, dtype=b.dtype)
        if self.method == 'basis_pinn':
            self.coeff = torch.nn.Parameter(initial)
            self.optimizer = torch.optim.Adam([
                {'params':self.model.parameters(), 'lr':b.config.learning_rate_state},
                {'params':[self.coeff], 'lr':b.config.learning_rate_coeff}])
        else:
            self.coeff = initial
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=b.config.learning_rate_state)
        self.scheduler = ft.CosineFloorScheduler(self.optimizer, b.config.epochs, b.config.min_learning_rate)
        self.steps = 0
        self.kkt_max = 0.
        self.kkt_sum = 0.
        self.last_kkt = None
        self.last_loss = None
        self.rows = []
        self.wall_seconds_prior = 0.
        self.safe_boundary = True

    def step(self):
        self.safe_boundary = False
        self.optimizer.zero_grad(set_to_none=True)
        d, A, _, _ = self.benchmark.pde_terms(self.model)
        if self.method == 'vp':
            self.coeff, kkt = self.benchmark.solve_vp_coefficients(d, A)
            self.coeff = self.coeff.detach()
        else:
            kkt = None
        losses = self.benchmark.data_losses(self.model)
        losses['pde'] = (d-A@self.coeff).square().mean()
        # Preserve the original Vanilla+VP addition order exactly.
        total = losses['pde']+losses['obs']+losses['ic']+losses['bc']
        total.backward()
        self.optimizer.step()
        if self.method == 'basis_pinn':
            with torch.no_grad():
                self.coeff.clamp_(min=0)
        self.scheduler.step()
        self.steps += 1
        if kkt is not None:
            self.kkt_max = max(self.kkt_max, kkt)
            self.kkt_sum += kkt
        self.last_kkt = kkt
        self.last_loss = total.detach()
        self.safe_boundary = True

    def row(self, elapsed):
        metrics = self.benchmark.evaluate(self.model, self.coeff)
        row = dict(epoch=self.steps, own_loss=float(self.last_loss.cpu()),
            err_u=metrics['state_final_rel_l2'], err_target=metrics['reaction_rel_l2'],
            nnls_kkt=self.last_kkt, nnls_solve_count=self.steps if self.method=='vp' else 0,
            learning_rate=self.optimizer.param_groups[0]['lr'],
            coefficient_learning_rate=self.optimizer.param_groups[1]['lr'] if self.method=='basis_pinn' else None,
            coefficient_min=float(self.coeff.detach().min().cpu()), elapsed_seconds=elapsed)
        require(all(value is None or math.isfinite(value) for value in row.values()),
                'Nonfinite training diagnostic')
        return row

    def checkpoint(self, path, wall_seconds):
        require(self.safe_boundary, 'Cannot save a partially completed update')
        require(self.steps == self.scheduler.step_index, 'Scheduler step mismatch')
        payload = dict(version=VERSION, epoch=self.steps, identity=self.identity,
            model_state=self.model.state_dict(), coeff=self.coeff.detach().cpu(),
            optimizer=self.optimizer.state_dict(), scheduler=dict(step_index=self.scheduler.step_index,
                initial_lrs=self.scheduler.initial_lrs, total_steps=self.scheduler.total_steps,
                min_lr=self.scheduler.min_lr), rng=capture_rng(self.benchmark.device), history=self.rows,
            kkt_max=self.kkt_max, kkt_sum=self.kkt_sum, last_kkt=self.last_kkt,
            last_loss=None if self.last_loss is None else self.last_loss.cpu(),
            wall_seconds=wall_seconds, saved_at=stamp())
        temporary = path.with_name(path.name+'.tmp')
        torch.save(payload, temporary)
        temporary.replace(path)

    def restore(self, path):
        payload = torch.load(path, map_location='cpu', weights_only=False)
        require(payload['version'] == VERSION and payload['identity'] == self.identity,
                'Checkpoint scientific settings, sources or runtime changed')
        self.model.load_state_dict(payload['model_state'])
        if self.method == 'basis_pinn':
            with torch.no_grad():
                self.coeff.copy_(payload['coeff'].to(self.benchmark.device))
        else:
            self.coeff = payload['coeff'].to(device=self.benchmark.device, dtype=self.benchmark.dtype)
        self.optimizer.load_state_dict(payload['optimizer'])
        for key,value in payload['scheduler'].items():
            setattr(self.scheduler,key,value)
        self.steps = int(payload['epoch'])
        require(self.steps == self.scheduler.step_index, 'Checkpoint scheduler position mismatch')
        require(self.scheduler.total_steps == PLANNED_EPOCHS, 'Checkpoint schedule was restarted')
        self.rows = payload['history']
        require(not self.rows or max(r['epoch'] for r in self.rows) <= self.steps,
                'Checkpoint history extends beyond its committed step')
        self.kkt_max, self.kkt_sum = payload['kkt_max'], payload['kkt_sum']
        self.last_kkt = payload['last_kkt']
        self.last_loss = None if payload['last_loss'] is None else payload['last_loss'].to(self.benchmark.device)
        self.wall_seconds_prior = payload['wall_seconds']
        self.safe_boundary = True
        restore_rng(payload['rng'], self.benchmark.device)


def finalize(args, prepared, stepper, elapsed):
    require(source_hashes() == prepared.identity['source_sha256'],
            'Source files changed during execution; finalization is prohibited')
    b, path = prepared.benchmark, prepared.data_path
    coeff, model = stepper.coeff.detach(), stepper.model
    metrics = b.evaluate(model, coeff)
    reaction = lambda xy: b.reaction_from_coeff(xy, coeff)
    training = common_objective(model, reaction, b)
    clean_args = SimpleNamespace(seed=args.seed, noise=.01, target='analytic_shifted', method='vp',
        device=args.device, epochs=PLANNED_EPOCHS, basis_size=8, basis_family='rbf',
        n_observations=1200, alpha=0., output=args.output, data_root=path.parents[2])
    clean_b = existing.clean_validation_benchmark(clean_args, path)
    clean = common_objective(model, reaction, clean_b)
    clean_metadata = existing.validation_fields(clean, clean_b)
    with torch.no_grad():
        xy = b.eval_xy.cpu().double().numpy()
        pred_r = reaction(b.eval_xy).cpu().numpy()
        pred_u = model(b.state_eval_txy).cpu().numpy()
    truth = target_reaction(xy, 'analytic_shifted')
    temporary = args.output/'predictions.tmp.npz'
    np.savez_compressed(temporary, reaction_xy=xy, reaction_pred=pred_r,
        reaction_truth=b.r_true_eval.cpu().numpy(), reaction_analytic_truth=truth,
        state_txy=b.state_eval_txy.cpu().numpy(), state_pred=pred_u,
        state_truth=b.state_true_eval.cpu().numpy(), coefficients=coeff.cpu().numpy())
    temporary.replace(args.output/'predictions.npz')
    complete = stepper.steps == PLANNED_EPOCHS and not args.smoke_steps
    summary = {**prepared.identity, 'epochs':stepper.steps, 'completed_epochs':stepper.steps,
        'is_complete_original_budget':complete, 'run_kind':'cpu_smoke' if args.smoke_steps else 'full',
        'err_u':metrics['state_final_rel_l2'], 'err_target':metrics['reaction_rel_l2'],
        'err_target_analytic':float(np.linalg.norm(pred_r.ravel()-truth)/np.linalg.norm(truth)),
        'own_loss':sum(training['common_loss_components'].values()),
        'own_loss_components':training['common_loss_components'],
        'common_validation_loss_unweighted':sum(clean['common_loss_components'].values()),
        'common_validation_components':clean['common_loss_components'],
        'common_validation_weights':dict(pde=1.,obs=1.,ic=1.,bc=1.),
        'common_validation_points_sha256':clean_metadata['common_validation_points_sha256'],
        'common_validation_protocol':clean_metadata['common_validation_protocol'],
        'common_loss_definition':'Unweighted sum of PDE/observation/IC/BC MSE; no regularization',
        'nnls_solve_count':stepper.steps if args.method=='vp' else 0,
        'nnls_kkt_max':stepper.kkt_max if args.method=='vp' else None,
        'nnls_kkt_mean':stepper.kkt_sum/stepper.steps if args.method=='vp' else None,
        'phase_steps':{'profile' if args.method=='vp' else 'joint':stepper.steps},
        'coefficient_min':float(coeff.min().cpu()), 'wall_seconds':elapsed,
        'wall_seconds_note':'Accumulated training-loop process intervals including checkpoint IO; setup/final evaluation excluded; not computational cost',
        'adapter_sha256':existing.digest(__file__), 'manifest_sha256':existing.digest(args.output/'manifest.json'),
        'final_checkpoint_sha256':existing.digest(args.output/'checkpoint_final.pt'), 'finished_at':stamp()}
    write_json(args.output/'summary.json', summary)
    write_json(args.output/'progress.json', {'status':'completed' if complete else 'smoke_completed', **summary})
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def run(args):
    args._run_started = False
    out = args.output
    require(not (out/'manifest.json').exists() or args.resume,
            'Existing outputs are protected; --resume is required')
    require(not args.resume or (out/'manifest.json').exists(), 'Resume manifest is missing')
    prepared = prepare(args)
    stepper = MatchedStepper(prepared)
    identity = prepared.identity
    if args.resume:
        manifest = json.loads((out/'manifest.json').read_text())
        require(manifest['identity'] == identity, 'Resume manifest differs from current scientific settings or source hashes')
        if (out/'summary.json').exists():
            summary = json.loads((out/'summary.json').read_text())
            require(all(summary.get(k) == v for k,v in identity.items()), 'Completed summary identity differs')
            if summary['is_complete_original_budget'] or summary['run_kind']=='cpu_smoke':
                print(json.dumps({'event':'already_completed','summary':str(out/'summary.json')}),flush=True)
                return summary
        saved = out/'checkpoint_latest.pt'
        if not saved.exists():
            saved = out/'checkpoint_initial.pt'
        stepper.restore(saved)
        args._run_started = True
        if (out/'history.csv').exists():
            backup = out/f'history_before_resume_{time.time_ns()}.csv'
            backup.write_bytes((out/'history.csv').read_bytes())
        write_history(out/'history.csv', stepper.rows)
        with (out/'resume_events.jsonl').open('a') as stream:
            stream.write(json.dumps({'time':stamp(),'restored_epoch':stepper.steps,
                'checkpoint':str(saved),'checkpoint_sha256':existing.digest(saved)})+'\n')
    else:
        out.mkdir(parents=True, exist_ok=True)
        args._run_started = True
        write_json(out/'manifest.json', {**identity, 'identity':identity,
            'protocol_sha256':fingerprint(identity), 'training_config':asdict(prepared.config),
            'dataset_path':str(prepared.data_path), 'adapter_sha256':existing.digest(__file__),
            'initialization_protocol':'Supplied make_shared_initialization; same seed and fixed training points as corrected Vanilla',
            'device':str(prepared.benchmark.device),
            'physical_gpu':os.environ.get('CUDA_VISIBLE_DEVICES'), 'started_at':stamp()})
        stepper.checkpoint(out/'checkpoint_initial.pt', 0.)
    limit = args.smoke_steps or PLANNED_EPOCHS
    require(stepper.steps <= limit, 'Checkpoint extends beyond requested run')
    stop = {'signal':None}
    def request_stop(signum, frame):
        stop['signal'] = signum
    previous = {s:signal.signal(s,request_stop) for s in (signal.SIGTERM,signal.SIGINT)}
    start = time.perf_counter()
    elapsed = lambda: stepper.wall_seconds_prior + time.perf_counter()-start
    print(json.dumps({'event':'started','method':args.method,'seed':args.seed,
        'start_epoch':stepper.steps,'limit':limit,'identity_sha256':fingerprint(identity)}),flush=True)
    try:
        for epoch in range(stepper.steps+1,limit+1):
            stepper.step()
            if epoch == 1 or epoch % LOG_EVERY == 0 or epoch == limit or stop['signal']:
                row = stepper.row(elapsed())
                stepper.rows.append(row)
                write_history(out/'history.csv',stepper.rows)
                write_json(out/'progress.json',{**row,'status':'running','planned_epochs':PLANNED_EPOCHS,
                    'method':args.method,'seed':args.seed,'smoke_test':bool(args.smoke_steps),'updated_at':stamp()})
                print(json.dumps(row),flush=True)
            if epoch % CHECKPOINT_EVERY == 0 or epoch == limit or stop['signal']:
                stepper.checkpoint(out/'checkpoint_latest.pt',elapsed())
            if stop['signal']:
                write_json(out/'progress.json',{'status':'interrupted','signal':stop['signal'],
                    'completed_epochs':stepper.steps,'planned_epochs':PLANNED_EPOCHS,'updated_at':stamp()})
                return None
        stepper.checkpoint(out/'checkpoint_final.pt',elapsed())
        result = finalize(args,prepared,stepper,elapsed())
        if (out/'failure.json').exists():
            (out/'failure.json').rename(out/f'failure_resolved_{time.time_ns()}.json')
        return result
    finally:
        for sig,handler in previous.items():
            signal.signal(sig,handler)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=['vp','basis_pinn'],required=True)
    p.add_argument('--seed',type=int,default=100)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--data-root',type=Path,default=ROOT/'datasets/fisher')
    p.add_argument('--frozen-target',type=Path,default=FREEZE)
    p.add_argument('--smoke-steps',type=int,default=0)
    p.add_argument('--resume',action='store_true')
    args = p.parse_args()
    if args.smoke_steps and (args.device != 'cpu' or not 1 <= args.smoke_steps <= 10):
        p.error('Smoke checks use CPU and 1..10 full-grid updates; full runs retain all 400000 updates')
    torch.set_num_threads(1)
    try:
        run(args)
    except Exception as error:
        # Invalid fresh/restart requests must not alter existing experiment files.
        if getattr(args,'_run_started',False) or not (args.output/'manifest.json').exists():
            args.output.mkdir(parents=True,exist_ok=True)
            write_json(args.output/'failure.json',{'status':'failed','error':repr(error),'time':stamp(),
                'resume_policy':'Resume the latest committed checkpoint; discard and archive any later uncommitted history'})
        raise


if __name__ == '__main__':
    main()

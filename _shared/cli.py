#!/usr/bin/env python3
"""Shared command-line entry point for the Table 1 experiments."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROBLEMS = ('parabolic', 'elliptic', 'darcy', 'fisher')
METHODS = ('vp', 'basis_pinn', 'vanilla', 'vanilla_weighted', 'hpinn', 'multiadam', 'bpn', 'varprof1')
TARGETS = dict(parabolic='original', elliptic='original', darcy='analytic', fisher='analytic_shifted')
SEEDS = dict(parabolic=(42, 43, 44), elliptic=(42, 43, 44),
             darcy=(100, 101, 102), fisher=tuple(range(100, 110)))
ELLIPTIC_COSINE_METHODS = ('vp', 'basis_pinn', 'bpn', 'varprof1')


def build_command(problem, method, seed, device, output, data_root, smoke=False):
    """Translate public method names to the verified experiment adapters."""
    freeze = ROOT / '_shared/targets.json'
    if method == 'varprof1':
        script = 'varpro.py'
        args = ['--problem', problem, '--method', 'varprof1', '--target', TARGETS[problem],
                '--seed', str(seed), '--device', 'cpu', '--output', str(output),
                '--frozen-target', str(freeze), '--data-root', str(data_root),
                '--noise', '0.01' if problem == 'fisher' else '0', '--max-nfev', '400000']
        if problem == 'fisher':
            args += ['--n-observations', '1200']
        if problem == 'elliptic':
            args += ['--basis-family', 'cosine']
        if smoke:
            args[args.index('--max-nfev') + 1] = '2'
            args += ['--smoke-test']
    elif problem in ('parabolic', 'elliptic'):
        script = 'source_runner.py'
        args = ['--problem', problem, '--method', method, '--seed', str(seed),
                '--device', device, '--output', str(output), '--target', 'original',
                '--basis-size', '5' if problem == 'parabolic' else '48',
                '--basis-family', 'cosine' if problem == 'elliptic' and method in ELLIPTIC_COSINE_METHODS else 'sine',
                '--alpha', '1e-6', '--noise', '0',
                '--frozen-target', str(freeze)]
        if method == 'bpn':
            args += ['--bpn-basis-size', '5']
        if smoke:
            args += ['--smoke-steps', '2']
    elif problem == 'darcy':
        script = 'darcy.py'
        native = 'vanilla100' if method == 'vanilla_weighted' else method
        args = ['--method', native, '--seed', str(seed), '--device', device,
                '--output', str(output), '--target', 'analytic', '--frozen-target', str(freeze),
                '--basis-family', 'rbf', '--basis-size', '8', '--ridge', '0',
                '--n-obs', '256', '--noise', '0', '--epochs', '400000',
                '--profile-every', '0', '--profile-after', '0', '--profile-steps', '0',
                '--checkpoint-every', '0']
        if method == 'vanilla_weighted':
            args += ['--source-protocol']
        if smoke:
            args += ['--smoke-test']
    elif problem == 'fisher' and method in ('vp', 'basis_pinn'):
        script = 'fisher_basis.py'
        args = ['--method', method, '--seed', str(seed), '--device', device,
                '--output', str(output), '--frozen-target', str(freeze),
                '--data-root', str(data_root)]
        if smoke:
            args += ['--smoke-steps', '3']
    else:
        script = ('fisher_mlp.py' if method in ('vanilla', 'vanilla_weighted')
                  else 'fisher_methods.py' if method in ('hpinn', 'multiadam', 'bpn')
                  else 'fisher_shared.py')
        native = 'vanilla100' if method == 'vanilla_weighted' else method
        args = ['--method', native, '--seed', str(seed), '--device', device,
                '--output', str(output), '--target', 'analytic_shifted', '--frozen-target', str(freeze),
                '--data-root', str(data_root), '--noise', '0.01', '--n-observations', '1200',
                '--basis-family', 'rbf', '--basis-size', '8', '--alpha', '1e-5', '--epochs', '400000']
        if smoke:
            args += ['--smoke-test']
    return [sys.executable, str(ROOT / '_shared' / script), *args]


def run(problem, method, argv=None):
    parser = argparse.ArgumentParser(description=f"{problem}: {method} (Table 1 settings)")
    parser.set_defaults(problem=problem, method=method)
    parser.add_argument('--seed', type=int,
                        help='Default: 42 for Parabolic/Elliptic, 100 for Darcy/Fisher')
    parser.add_argument('--device', default='cuda:0', help='PyTorch device; VarPro-F1 always uses CPU')
    parser.add_argument('--output', type=Path, help='New output directory; existing results are never overwritten')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'datasets/fisher', help='Generated Fisher reference-data cache')
    parser.add_argument('--dry-run', action='store_true', help='Print the exact command without creating data or training')
    parser.add_argument('--smoke', action='store_true', help='Short CPU execution check; not a paper result')
    args = parser.parse_args(argv)
    if args.seed is None:
        args.seed = SEEDS[args.problem][0]
    if args.seed < 0:
        parser.error('--seed must be nonnegative')
    device = 'cpu' if args.smoke else args.device
    suffix = f'seed{args.seed}' + ('_smoke' if args.smoke else '')
    output = (args.output or ROOT / 'outputs' / args.problem / args.method / suffix).resolve()
    data_root = args.data_root.resolve()
    if output == ROOT or ROOT in output.parents and output.parts[len(ROOT.parts)] not in ('outputs', 'datasets'):
        parser.error('Choose an output under outputs/, datasets/, or outside this source repository')
    command = build_command(args.problem, args.method, args.seed, device, output, data_root, args.smoke)
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    if output.exists() and any(output.iterdir()):
        parser.error(f'Output is not empty: {output}. Choose a new directory.')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'launch.json').write_text(json.dumps(dict(problem=args.problem, method=args.method,
        seed=args.seed, target=TARGETS[args.problem], smoke=args.smoke, argv=command,
        intended_updates=None if args.method == 'varprof1' else 400000,
        max_function_evaluations=400000 if args.method == 'varprof1' else None), indent=2) + '\n')
    env = os.environ.copy()
    env.setdefault('MPLBACKEND', 'Agg')
    result = subprocess.run(command, cwd=ROOT, env=env)
    raise SystemExit(result.returncode)

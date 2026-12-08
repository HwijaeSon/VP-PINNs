#!/usr/bin/env python3
"""Run one camera-ready benchmark with explicit, frozen scientific defaults.

This entry point has no scheduler, target search, timing experiment, or network
operation. Each invocation runs one method and seed in a new output directory.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROBLEMS = ('parabolic', 'elliptic', 'darcy', 'fisher')
METHODS = ('vp', 'basis_pinn', 'vanilla', 'vanilla_weighted', 'hpinn', 'multiadam', 'bpn', 'varprof1')
TARGETS = dict(parabolic='original', elliptic='original', darcy='analytic', fisher='analytic_shifted')
SEEDS = dict(parabolic=(42, 43, 44), elliptic=(42, 43, 44),
             darcy=(100, 101, 102), fisher=tuple(range(100, 110)))


def result_provenance(problem, method):
    if (problem in ('darcy', 'fisher') or method == 'basis_pinn'
            or problem == 'elliptic' and method in ('multiadam', 'varprof1')):
        return 'verified final per-seed summaries'
    return ('retained original three-run aggregate; seeds confirmed by the original '
            'experiment authors; individual records and original SD convention unavailable')


def build_command(problem, method, seed, device, output, data_root, smoke=False):
    """Translate public method names to the verified experiment adapters."""
    freeze = ROOT / 'configs/frozen_targets.json'
    if method == 'varprof1':
        script = 'rebuttal_varpro.py'
        args = ['--problem', problem, '--method', 'varprof1', '--target', TARGETS[problem],
                '--seed', str(seed), '--device', 'cpu', '--output', str(output),
                '--frozen-target', str(freeze), '--data-root', str(data_root),
                '--noise', '0.01' if problem == 'fisher' else '0', '--max-nfev', '400000']
        if problem == 'fisher':
            args += ['--n-observations', '1200']
        if smoke:
            args[args.index('--max-nfev') + 1] = '2'
            args += ['--smoke-test']
    elif problem in ('parabolic', 'elliptic'):
        script = 'rebuttal_sources.py'
        args = ['--problem', problem, '--method', method, '--seed', str(seed),
                '--device', device, '--output', str(output), '--target', 'original',
                '--basis-size', '5' if problem == 'parabolic' else '48',
                '--basis-family', 'sine', '--alpha', '1e-6', '--noise', '0',
                '--frozen-target', str(freeze)]
        if method == 'bpn':
            args += ['--bpn-basis-size', '5']
        if smoke:
            args += ['--smoke-steps', '2']
    elif problem == 'darcy':
        script = 'rebuttal_darcy.py'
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
        script = 'fisher_matched_vanilla.py'
        args = ['--method', method, '--seed', str(seed), '--device', device,
                '--output', str(output), '--frozen-target', str(freeze),
                '--data-root', str(data_root)]
        if smoke:
            args += ['--smoke-steps', '3']
    else:
        script = ('fisher_mlp_baseline.py' if method in ('vanilla', 'vanilla_weighted')
                  else 'fisher_extra_baselines.py' if method in ('hpinn', 'multiadam', 'bpn')
                  else 'rebuttal_fisher.py')
        native = 'vanilla100' if method == 'vanilla_weighted' else method
        args = ['--method', native, '--seed', str(seed), '--device', device,
                '--output', str(output), '--target', 'analytic_shifted', '--frozen-target', str(freeze),
                '--data-root', str(data_root), '--noise', '0.01', '--n-observations', '1200',
                '--basis-family', 'rbf', '--basis-size', '8', '--alpha', '1e-5', '--epochs', '400000']
        if smoke:
            args += ['--smoke-test']
    return [sys.executable, str(ROOT / 'experiments' / script), *args]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--problem', choices=PROBLEMS)
    parser.add_argument('--method', choices=METHODS)
    parser.add_argument('--seed', type=int,
                        help='Default: 42 for Parabolic/Elliptic, 100 for Darcy/Fisher')
    parser.add_argument('--device', default='cuda:0', help='PyTorch device; VarPro-F1 always uses CPU')
    parser.add_argument('--output', type=Path, help='New output directory; existing results are never overwritten')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'datasets/fisher', help='Generated Fisher reference-data cache')
    parser.add_argument('--dry-run', action='store_true', help='Print the exact command without creating data or training')
    parser.add_argument('--smoke', action='store_true', help='Short CPU execution check; not a paper result')
    parser.add_argument('--list', action='store_true', help='List supported combinations and reported-result provenance')
    args = parser.parse_args()
    if args.list:
        print(json.dumps([dict(problem=p, method=m, target=TARGETS[p],
            reported_seeds=list(SEEDS[p]), provenance=result_provenance(p, m))
            for p in PROBLEMS for m in METHODS], indent=2))
        return
    if args.problem is None or args.method is None:
        parser.error('--problem and --method are required unless --list is used')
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


if __name__ == '__main__':
    main()

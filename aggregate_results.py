#!/usr/bin/env python3
"""Aggregate complete Table 1 runs; incomplete runs never count as results."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from run_experiment import METHODS, PROBLEMS, SEEDS, ELLIPTIC_COSINE_METHODS

ROOT = Path(__file__).resolve().parent
CORRECTED_VERSIONS = {
    ('elliptic', 'multiadam'): 'elliptic_multiadam_full_divergence_v2',
    ('elliptic', 'varprof1'): 'elliptic_varpro_noise0_v2',
    ('fisher', 'bpn'): 'fisher_bpn_basis8_v2',
}


def collect(output_root):
    rows = []
    for problem in PROBLEMS:
        seeds = SEEDS[problem]
        for method in METHODS:
            values, completed_seeds = [], []
            for seed in seeds:
                directory = output_root / problem / method / f'seed{seed}'
                summary_path = directory / 'summary.json'
                if not summary_path.exists():
                    continue
                summary = json.loads(summary_path.read_text())
                launch = json.loads((directory / 'launch.json').read_text())
                if any(launch[key] != value for key, value in
                       [('problem', problem), ('method', method), ('seed', seed)]):
                    raise ValueError(f'Run identity mismatch: {directory}')
                if launch.get('smoke') or summary.get('seed') != seed:
                    raise ValueError(f'Not a full run of the requested seed: {directory}')
                if method == 'varprof1':
                    complete = (summary.get('is_complete_original_budget') is True
                                and summary.get('max_nfev') == 400000)
                else:
                    complete = (summary.get('epochs') == 400000 and
                        (summary.get('is_complete_original_budget') is True or
                         (problem == 'darcy' and summary.get('completed') is True
                          and summary.get('run_kind') == 'full_original_budget')))
                if not complete:
                    raise ValueError(f'Partial/smoke summary cannot be aggregated: {directory}')
                expected_version = CORRECTED_VERSIONS.get((problem, method))
                if expected_version and summary.get('algorithm_version') != expected_version:
                    raise ValueError(f'Outdated experiment protocol: {directory}; expected {expected_version}')
                if problem == 'elliptic' and method in ELLIPTIC_COSINE_METHODS:
                    expected_size = 5 if method == 'bpn' else 48
                    if (summary.get('basis_family') != 'cosine'
                            or summary.get('native_basis_family') != 'cosine'
                            or summary.get('native_basis_size') != expected_size):
                        raise ValueError(f'Outdated Elliptic dictionary: {directory}; '
                                         f'expected {expected_size}x{expected_size} cosine modes')
                pair = [float(summary[k]) for k in ('err_u', 'err_target')]
                if not all(math.isfinite(value) and value >= 0 for value in pair):
                    raise ValueError(f'Nonfinite or invalid final error: {directory}')
                values.append(pair)
                completed_seeds.append(seed)
            row = dict(problem=problem, method=method, n=len(values), planned_n=len(seeds),
                       seeds=';'.join(map(str, completed_seeds)))
            for index, metric in enumerate(('state', 'target')):
                column = [pair[index] for pair in values]
                row[metric + '_mean'] = statistics.mean(column) if column else ''
                row[metric + '_sample_sd'] = statistics.stdev(column) if len(column) >= 2 else ''
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / 'outputs')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/table1.csv')
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    rows = collect(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    complete = sum(row['n'] == row['planned_n'] for row in rows)
    print(f'{complete}/32 groups complete. Results: {args.output}')
    print('SD is sample SD (ddof=1); blank when fewer than two runs exist.')
    print('Final Table 1 uses verified individual runs for all 32 groups; Elliptic basis methods use cosine dictionaries.')
    if args.require_complete and complete != 32:
        raise SystemExit(2)


if __name__ == '__main__':
    main()

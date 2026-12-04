#!/usr/bin/env python3
"""Render the published Table 1 records; no experiment execution or re-selection."""
from pathlib import Path
import argparse
import csv

ROOT = Path(__file__).resolve().parents[1]
METHODS = [('vanilla', 'Vanilla'), ('hpinn', 'h-PINN'), ('vanilla_weighted', r'Vanilla ($\lambda$)'),
           ('multiadam', 'MultiAdam'), ('bpn', 'BPN'), ('varpro', 'VarPro-F1'),
           ('basis_pinn', 'Basis-PINN'), ('vp', 'VP-PINN (Ours)')]
PROBLEMS = [('parabolic', 'Parabolic'), ('elliptic', 'Elliptic'), ('darcy', 'Darcy'), ('fisher', 'Fisher--KPP')]


def number(value, digits):
    mantissa, exponent = f'{float(value):.{digits}e}'.split('e')
    return rf'{mantissa}\mathrm{{e}}{{{int(exponent):+d}}}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/table1.tex')
    args = parser.parse_args()
    rows = list(csv.DictReader((ROOT / 'paper_results/table1.csv').open()))
    assert len(rows) == 64
    index = {(r['problem'], r['method'], r['metric']): r for r in rows}
    output = [r'% Requires \usepackage{booktabs}. Values are published rounded aggregates.',
              r'\begin{table*}[t]', r'\centering', r'\small']
    for metric, title in [('err_u', 'State error'), ('err_target', 'Unknown target function error')]:
        output += [r'\textbf{' + title + r'}\par', r'\begin{tabular}{@{}lcccc@{}}', r'\toprule',
                   'Method & ' + ' & '.join(label for _, label in PROBLEMS) + r' \\', r'\midrule']
        ranks = {}
        for problem, _ in PROBLEMS:
            ranks[problem] = sorted(set(float(index[problem, m, metric]['mean_as_printed']) for m, _ in METHODS))[:2]
        for method, label in METHODS:
            if method == 'vp':
                output.append(r'\midrule')
            cells = []
            for problem, _ in PROBLEMS:
                r = index[problem, method, metric]
                digits = 2 if problem in ('parabolic', 'elliptic') and method != 'basis_pinn' else 3
                expression = number(r['mean_as_printed'], digits) + r'\pm' + number(r['sd_as_printed'], digits)
                value = float(r['mean_as_printed'])
                if value == ranks[problem][0]:
                    expression = r'\mathbf{' + expression + '}'
                elif value == ranks[problem][1]:
                    expression = r'\underline{' + expression + '}'
                if value >= .5:
                    expression += r'\,{}^\dagger'
                cells.append('$' + expression + '$')
            output.append(label + ' & ' + ' & '.join(cells) + r' \\')
        output += [r'\bottomrule', r'\end{tabular}\par']
    output += [r'\caption{Relative $L^2$ errors (mean $\pm$ SD). Darcy and Fisher--KPP use fixed out-of-span targets and sample SD over 3 and 10 seeds, respectively. The parabolic/elliptic Basis-PINN entries use 3 seeds and sample SD; other inverse-source entries retain the original three-run summaries. Fisher state error is evaluated at $T=1$. Boldface/underlining mark lowest/second-lowest means without implying significance. $\dagger$ marks mean error $\geq0.5$.}',
               r'\label{tab:main}', r'\end{table*}']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('\n'.join(output) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()

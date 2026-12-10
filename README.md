# VP-PINNs

Code for the four benchmarks and eight methods in Table 1.

## Structure

```text
parabolic/          Parabolic inverse source
elliptic/           Elliptic inverse source
darcy/              Darcy permeability identification
fisher/             Fisher–KPP reaction identification
_shared/            Shared implementations and fixed settings
reference/          Table 1 and individual-run reference errors
```

Each problem folder contains:

```text
vp_pinn.py          basis_pinn.py       vanilla_pinn.py     weighted_pinn.py
hpinn.py            multiadam.py        bpn.py              varpro_f1.py
```

## Install

Python 3.12. Install the dependencies in a virtual environment. For GPU runs, use a compatible PyTorch/CUDA installation.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

Run from the repository root. Each command trains one method with one seed.

```bash
python elliptic/vp_pinn.py --seed 42 --device cuda:0
python fisher/basis_pinn.py --seed 100 --device cuda:0
python darcy/varpro_f1.py --seed 100
```

To select a physical GPU, prefix the command with `CUDA_VISIBLE_DEVICES=0`. VarPro-F1 runs on CPU. Use `--help` for options, `--dry-run` to inspect a command, or `--smoke` for a short CPU execution check.

The Table 1 seed sets are:

| Problem | Seeds |
| --- | --- |
| Parabolic | 42, 43, 44 |
| Elliptic | 42, 43, 44 |
| Darcy | 100, 101, 102 |
| Fisher | 100–109 |

Omitting `--seed` uses the first seed. All methods within a problem use the same set. For example:

```bash
for seed in 42 43 44; do
    python elliptic/vp_pinn.py --seed "$seed" --device cuda:0
done
```

Settings are fixed to Table 1. Neural methods use 400,000 updates; VarPro-F1 uses its native stopping criteria with at most 400,000 function evaluations. Elliptic uses cosine dictionaries for VP/Basis/VarPro-F1 (48×48) and BPN (5×5). Darcy and Fisher use the analytic targets in `_shared/targets.json`. Fisher reference data are generated and cached locally; no dataset download is required.

## Results

Outputs are written to `outputs/<problem>/<method>/seed<seed>/`. Existing nonempty directories are protected; `--output` selects another directory. Generated data and model files are ignored by Git.

```bash
python aggregate_results.py
python aggregate_results.py --require-complete
```

Aggregation reports state and target relative L2 error, mean and sample SD. The second command requires all 152 runs. Smoke runs are excluded. `reference/table1.csv` and `reference/runs.csv` contain the paper's aggregate and individual-run errors. Results can vary with device and library versions.

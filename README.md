# VP-PINNs

Code and verified result records for **VP-PINNs: Variable-Projection Physics-Informed Neural Networks for Inverse Problems**, aligned with the camera-ready manuscript dated 2026-12-04.

The release covers four PDE benchmarks and eight methods: VP-PINN, Basis-PINN, Vanilla PINN, weighted Vanilla, h-PINN, MultiAdam, BPN, and VarPro-F1. Darcy uses the frozen `analytic` permeability and Fisher uses the frozen `analytic_shifted` reaction rate. Both targets lie outside the reconstruction dictionary span. Parabolic and elliptic retain their original targets.

The published Table 1 includes the completed parabolic/elliptic Basis-PINN runs. Basis-PINN is described as a main baseline. The manuscript contains no correlation experiment. Target searches, experiment schedulers, computational-cost experiments, confidential reviews, and the separate experimental “Vanilla + VP only” Fisher run are not release entry points or published results here.

## Installation

The checked environment is Linux with Python 3.12. Exact installed package versions are recorded in `environment.json` and `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use a PyTorch installation compatible with your CUDA environment for GPU training. VarPro-F1 uses the CPU. Short CPU execution checks are available for every method; they are not accuracy results.

## Run one experiment

```bash
# Inspect the complete method/benchmark matrix without training.
python run_experiment.py --list

# Print the exact command and frozen settings without executing it.
python run_experiment.py --problem fisher --method vanilla --seed 100 --dry-run

# Check the corrected independent-target-MLP Fisher path on CPU.
python run_experiment.py --problem fisher --method vanilla --seed 100 --smoke

# Full runs use the paper's 400,000-update budget.
python run_experiment.py --problem darcy --method vp --seed 100 --device cuda:0
python run_experiment.py --problem fisher --method basis_pinn --seed 100 --device cuda:0
python run_experiment.py --problem parabolic --method basis_pinn --seed 100 --device cuda:0
python run_experiment.py --problem elliptic --method basis_pinn --seed 100 --device cuda:0

# VarPro-F1 has native stopping criteria and a 400,000-function-evaluation cap.
# Function evaluations are not Adam updates.
python run_experiment.py --problem darcy --method varprof1 --seed 100
```

Public method names are `vp`, `basis_pinn`, `vanilla`, `vanilla_weighted`, `hpinn`, `multiadam`, `bpn`, and `varprof1`. Results go to `outputs/<problem>/<method>/seed<seed>/`; smoke runs have a separate suffix. Existing nonempty output directories are rejected. `--output` can select a new directory. Generated Fisher finite-difference reference data are cached under `datasets/fisher/`, with a file lock for concurrent preparation.

Each command runs exactly one method and seed. There is no background scheduler or automatic GPU allocation. To select a physical GPU, set `CUDA_VISIBLE_DEVICES` and use the corresponding logical PyTorch device. Simultaneous runs must use distinct output directories.

## Scientific protocol and result provenance

| Published result group | Seeds | Provenance |
| --- | --- | --- |
| Darcy, all eight methods | 100–102 | Final summaries; mean and sample SD |
| Fisher, all eight methods | 100–109 | Final summaries; mean and sample SD |
| Parabolic/Elliptic, Basis-PINN | 100–102 | Final summaries; mean and sample SD |
| Parabolic/Elliptic, other seven methods | Original seed IDs unavailable | Original reported three-run aggregates retained in the paper |

The unified adapters provide runnable new P/E comparisons, but **do not establish exact reproduction of the retained legacy P/E aggregates**. They must not be described as paired seedwise comparisons with those aggregates. Original notebook definitions are retained under `source/` so implementation history remains inspectable. See [experiment protocols](docs/experiment_protocols.md) for adapter differences, including elliptic MultiAdam and VarPro-F1, and [result provenance](docs/results_provenance.md) for the evidence behind each published entry.

Vanilla and weighted Vanilla use independent target MLPs in the corrected Fisher implementation. Basis-PINN uses the VP target dictionary and coefficient objective but learns coefficients with Adam (projected Adam for nonnegative Darcy/Fisher coefficients). VP eliminates that block with a least-squares or NNLS solve. Other baselines preserve their method-specific representations; they are not all basis-matched controls.

The launcher fixes the current Table 1 conditions. It does not expose target selection, reduced observation counts, modified regularization, or timing budgets. Low-level adapters retain some historical options to avoid rewriting tested scientific code; commands for the current paper should go through `run_experiment.py`.

## Published tables and figures

```bash
# Verify packaged final summaries, sample SDs, rounded Table 1 values, and Figure 1 points.
python paper_results/verify_results.py

# Rebuild Table 1 LaTeX from the published numerical records.
python tools/build_table1.py --output outputs/table1.tex

# Rebuild Figure 1 from the retained original P/E vector panels and D/F seed-100 points.
python -m pip install -r requirements-figures.txt
python tools/build_figure1.py --output-dir outputs/figure1
```

Figure 1 retains the original P/E reported-loss panels because their underlying point coordinates, seed IDs, and loss normalization were not supplied. Its updated D/F panels contain final seed-100 results for all eight methods, using unweighted common validation MSEs; they are not the Table 1 seed means. The Darcy VarPro-F1 point was obtained by a rerun that reproduced the original final coefficients and errors. See the bundled figure provenance before interpreting cross-panel comparisons.

The manuscript's original parabolic robustness table is included as a retained legacy table with its original source; no missing seed-level robustness evidence is invented, and no cancelled additional experiments are presented as completed.

## Validation

All 32 benchmark/method combinations passed short CPU execution checks from a relocated copy. Packaged summaries and Table 1 values were verified, the rebuilt table compiled, and the rebuilt Figure 1 matched the published raster exactly. These checks do not replace full-budget or GPU reproduction. See [validation records](docs/release_validation.json).

## Layout

```text
run_experiment.py        One-run entry point with frozen Table 1 defaults
configs/                Frozen targets and audited protocol inventory
experiments/            Scientific adapters and their required helpers
source/                 Supplied scientific cores and notebook definitions
paper_results/          Published values, sanitized final summaries, figure assets
tools/                  Table and figure rebuilding tools
docs/                   Protocol, provenance, and release notes
outputs/                Generated runs (ignored by Git)
datasets/               Generated reference data (ignored by Git)
```

This directory can be copied into the intended Git repository. It contains no checkpoints, generated training datasets, historical search queues, or local account configuration. The original scientific source files and attribution comments are preserved. This export does not assign a new license or invent author/citation metadata.

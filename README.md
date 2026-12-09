# VP-PINNs — Table 1 experiments

Minimal runnable code for the final Table 1 of **VP-PINNs: Variable-Projection Physics-Informed Neural Networks for Inverse Problems**. It includes the seed-aligned results, Elliptic cosine dictionaries, and corrected Elliptic VarPro-F1, Elliptic MultiAdam and Fisher BPN implementations.

Four problems (`parabolic`, `elliptic`, `darcy`, `fisher`) and eight methods are available: `vp`, `basis_pinn`, `vanilla`, `vanilla_weighted`, `hpinn`, `multiadam`, `bpn`, and `varprof1`.

## Install

Python 3.12 was used for validation. Use a PyTorch build compatible with your GPU when needed.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

Each command runs one method and seed. Neural runs use 400,000 state updates. VarPro-F1 uses native stopping criteria and a maximum of 400,000 nonlinear least-squares function evaluations, which are not Adam updates.

```bash
# List all 32 combinations, or inspect a command without running it.
python run_experiment.py --list
python run_experiment.py --problem fisher --method vp --seed 100 --dry-run

# Short CPU execution check, not an accuracy result.
python run_experiment.py --problem fisher --method vp --seed 100 --smoke

# Full runs. CUDA_VISIBLE_DEVICES selects the physical GPU.
CUDA_VISIBLE_DEVICES=0 python run_experiment.py --problem fisher --method vp --seed 100 --device cuda:0
CUDA_VISIBLE_DEVICES=0 python run_experiment.py --problem fisher --method basis_pinn --seed 100 --device cuda:0
CUDA_VISIBLE_DEVICES=0 python run_experiment.py --problem elliptic --method vp --seed 42 --device cuda:0
python run_experiment.py --problem elliptic --method varprof1 --seed 42
```

Use another problem/method with the same entry point. Results go to `outputs/<problem>/<method>/seed<seed>/`; smoke outputs have a separate suffix. Existing nonempty directories are protected. `--output` selects another directory. Fisher reference data are generated locally and cached in `datasets/fisher/` with a file lock. No private experiment directory or external dataset is needed.

All eight methods use the same seed set within each problem: **42–44 for Parabolic and Elliptic**, **100–102 for Darcy**, and **100–109 for Fisher**. Omitting `--seed` selects the first seed for that problem. `--list` includes the seed sets and provenance for all 32 combinations.

```bash
# Aggregate your complete runs: state/target mean and sample SD.
python aggregate_results.py

# Require all planned seeds in all 32 groups.
python aggregate_results.py --require-complete
```

Aggregation uses these problem-specific seed sets, reports `n/planned_n`, excludes no completed seed based on accuracy, and rejects partial/smoke summaries and obsolete Elliptic sine runs. `table1_reference.csv` contains all 64 final state/target table cells; `table1_runs_reference.csv` contains the corresponding 152 individual results. These are reference values, not generated training output. Method names match the launcher.

## Fixed Table 1 settings

- **Targets:** Parabolic/Elliptic retain their original targets. Darcy `analytic` and Fisher `analytic_shifted` are frozen analytic targets outside the reconstruction span; see `configs/frozen_targets.json`.
- **Fisher VP/Basis:** fixed 8×8 positive partition-of-unity RBFs with floor 0.5; unit PDE/observation/IC/BC MSE weights; no warmup or coefficient regularization; 400k updates. State Adam starts at `1e-3` with one cosine decay to `1e-5`. VP solves NNLS each update. Basis coefficients use Adam (`5e-3` to `1e-5`) and nonnegative projection. Data, state initialization and training points match corrected unweighted Vanilla seed by seed.
- **Vanilla/weighted Vanilla:** independent state and target MLPs. Fisher's target is `0.5 + softplus(MLP(x,y))`, with no basis-coefficient penalty. Weighted Fisher uses PDE weight 1 and observation/IC/BC weights 100.
- **Darcy VP/Basis:** 8×8 RBFs, no coefficient penalty, PDE/observation weights 1/100, constant state/coefficient rate `1e-3`.
- **Parabolic VP/Basis:** 5×5 sine dictionary, `sin(m*pi*x)*sin(n*pi*y)` with modes 1–5.
- **Elliptic VP/Basis/VarPro-F1:** 48×48 cosine dictionary, `cos(m*pi*x)*cos(n*pi*y)` with modes 0–47, including the constant mode. The cosine dictionary permits nonzero source values on the boundary. It is not an exact representation of the analytic reference source.
- **Inverse-source optimization:** VP/Basis use ridge `1e-6` and constant state/coefficient Adam rate `1e-4`. Native half-MSE conventions are preserved. BPN retains 5×5 modes: sine for Parabolic and cosine for Elliptic. Its native bilevel optimizer, coefficient initialization and update schedule are unchanged. The cosine constant coefficient is regularized like every other coefficient.
- **Other methods:** method-specific representations and optimizers are retained. Fisher BPN now uses the same 8×8 positive partition-of-unity RBF dictionary (width scale 1.35, floor 0.5) as VP/Basis, while retaining its native observation sampler, optimizer, regularization and 400k update schedule. BPN and VarPro-F1 are not optimization-only controls. Fisher h-PINN uses the documented Parabolic augmented-Lagrangian adaptation.

Point sets remain fixed within each run and are used in full. The canonical Fisher dataset uses 1,200 observations with 1% Gaussian noise, fixed across training seeds; for methods using this shared dataset, SD describes training variation rather than independent noise realizations. BPN retains its seed-dependent native observation and noise sampler. Fisher state error is evaluated at `T=1`; target error uses bilinear interpolation of the reference target. `err_target_analytic`, when logged, is a different metric from Table 1.

## Provenance and reproduction limits

All 32 problem/method groups are now based on verified final individual runs: three per method for Parabolic, Elliptic and Darcy, and ten for Fisher (152 runs total). Every reported SD is the sample SD (`ddof=1`). The reference CSVs include all completed runs, including poor outcomes; no earlier aggregate with an unknown SD convention is retained.

Elliptic MultiAdam differentiates the full variable-coefficient flux, including `grad(sigma)·grad(u)`. Elliptic VarPro-F1 uses clean observations (`noise=0`), matching the other Elliptic methods. Fisher BPN uses an 8×8 RBF dictionary. For Elliptic VP/Basis/BPN/VarPro-F1, only the target dictionary family changes from the earlier sine experiments: targets, data, initial state, loss weights, regularization, optimizers and budgets are unchanged. The public launcher selects cosine automatically; old sine results must not be mixed into the final table.

The Fisher protocol was selected after the seed-100 diagnostic. Seed 100 remains in the ten-seed reported aggregate; it is not an independent holdout. Device/library differences can change numerical trajectories.

The previous release passed short CPU execution checks for all 32 problem/method combinations from a relocated copy. The final release changes only the four Elliptic cosine launch commands; all other 28 are unchanged. Six additional relocated CPU smoke checks cover the four cosine methods and two Parabolic methods. Against the completed cosine experiment implementation, VP/Basis match bitwise over three updates; BPN matches through an inner and outer update; VarPro-F1 matches a reduced native solver run. All 64 reference means and sample SDs were independently recomputed from the 152 individual records. These are short execution/equivalence checks and aggregation checks, not new full-budget accuracy runs.

## Files

`run_experiment.py` is the supported entry point; `aggregate_results.py` summarizes outputs. `experiments/` holds adapters and `source/` holds original scientific definitions. Twelve notebooks are runtime dependencies: loaders extract definitions without executing their training cells. Keep the nested VarPro `vendor` and Fisher `fisher_core` packages.

Paper sources/PDFs, Figure 1 generation, appendix experiments, searches, schedulers, checkpoints and generated datasets are excluded. The cost profiler in `rebuttal_timing.py` is replaced by inert compatibility contexts. Low-level historical modules remain implementation dependencies; the fixed public launcher exposes only Table 1 runs.

Native or weighted loss diagnostics in the adapters, including historical fields named `common_loss`, are not the shared unweighted validation loss used for Figure 1. Table 1 aggregation uses only the final state and target relative L2 errors.

Source attribution and the supplied VarPro citation are preserved. This release does not assign a new license or author metadata.

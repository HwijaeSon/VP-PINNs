# VP-PINNs — Table 1 experiments

Minimal runnable code for Table 1 of **VP-PINNs: Variable-Projection Physics-Informed Neural Networks for Inverse Problems**, including the final Fisher VP-PINN/Basis-PINN protocol completed on 2026-12-04.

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
python run_experiment.py --problem elliptic --method varprof1 --seed 100
```

Use another problem/method with the same entry point. Results go to `outputs/<problem>/<method>/seed<seed>/`; smoke outputs have a separate suffix. Existing nonempty directories are protected. `--output` selects another directory. Fisher reference data are generated locally and cached in `datasets/fisher/` with a file lock. No private experiment directory or external dataset is needed.

Use seeds 100–102 for Darcy and Parabolic/Elliptic Basis-PINN, and 100–109 for Fisher. Seeds 100–102 also support new comparisons for the other Parabolic/Elliptic methods, subject to the provenance limits below.

```bash
# Aggregate your complete runs: state/target mean and sample SD.
python aggregate_results.py

# Require all planned seeds in all 32 groups.
python aggregate_results.py --require-complete
```

Aggregation reports `n/planned_n`, excludes no completed seed based on accuracy, and rejects partial/smoke summaries. `table1_reference.csv` contains the manuscript's reported values for comparison; it is not generated training output. Its `varpro` rows correspond to the launcher method `varprof1`.

## Fixed Table 1 settings

- **Targets:** Parabolic/Elliptic retain their original targets. Darcy `analytic` and Fisher `analytic_shifted` are frozen analytic targets outside the reconstruction span; see `configs/frozen_targets.json`.
- **Fisher VP/Basis:** fixed 8×8 positive partition-of-unity RBFs with floor 0.5; unit PDE/observation/IC/BC MSE weights; no warmup or coefficient regularization; 400k updates. State Adam starts at `1e-3` with one cosine decay to `1e-5`. VP solves NNLS each update. Basis coefficients use Adam (`5e-3` to `1e-5`) and nonnegative projection. Data, state initialization and training points match corrected unweighted Vanilla seed by seed.
- **Vanilla/weighted Vanilla:** independent state and target MLPs. Fisher's target is `0.5 + softplus(MLP(x,y))`, with no basis-coefficient penalty. Weighted Fisher uses PDE weight 1 and observation/IC/BC weights 100.
- **Darcy VP/Basis:** 8×8 RBFs, no coefficient penalty, PDE/observation weights 1/100, constant state/coefficient rate `1e-3`.
- **Parabolic/Elliptic VP/Basis:** 5×5/48×48 sine dictionaries, ridge `1e-6`, constant state/coefficient Adam rate `1e-4`. Native half-MSE conventions are preserved.
- **Other methods:** method-specific representations and optimizers are retained. BPN and VarPro-F1 are not same-basis optimization-only controls. Fisher BPN retains its native observation sampler; Fisher h-PINN uses the documented Parabolic augmented-Lagrangian adaptation.

Point sets remain fixed within each run and are used in full. The canonical Fisher dataset uses 1,200 observations with 1% Gaussian noise, fixed across training seeds; for methods using this shared dataset, SD describes training variation rather than independent noise realizations. BPN retains its seed-dependent native observation and noise sampler. Fisher state error is evaluated at `T=1`; target error uses bilinear interpolation of the reference target. `err_target_analytic`, when logged, is a different metric from Table 1.

## Provenance and reproduction limits

Darcy/Fisher and Parabolic/Elliptic Basis-PINN have verified final per-seed records. Other Parabolic/Elliptic entries retain the original three-run aggregates; original seed IDs and the original SD convention are unavailable. New runs do **not** establish exact reproduction of those legacy aggregates.

Legacy Elliptic MultiAdam detaches the known coefficient when assembling its divergence term; this original behavior is retained for code reproduction. It differs from differentiating the full continuous variable-coefficient operator. Native Elliptic VarPro-F1 uses 1% observation noise with its original sampler. These legacy settings are not a newly verified common-protocol rerun.

The Fisher protocol was selected after the seed-100 diagnostic. Seed 100 remains in the ten-seed reported aggregate; it is not an independent holdout. Device/library differences can change numerical trajectories.

All 32 problem/method combinations passed short CPU execution checks from a relocated copy. Fisher VP/Basis also matched the frozen experiment implementation exactly over three CPU updates. These are execution and equivalence checks, not new full-budget accuracy runs.

## Files

`run_experiment.py` is the supported entry point; `aggregate_results.py` summarizes outputs. `experiments/` holds adapters and `source/` holds original scientific definitions. Twelve notebooks are runtime dependencies: loaders extract definitions without executing their training cells. Keep the nested VarPro `vendor` and Fisher `fisher_core` packages.

Paper sources/PDFs, Figure 1 generation, appendix experiments, searches, schedulers, checkpoints and generated datasets are excluded. The cost profiler in `rebuttal_timing.py` is replaced by inert compatibility contexts. Low-level historical modules remain implementation dependencies; the fixed public launcher exposes only Table 1 runs.

Source attribution and the supplied VarPro citation are preserved. This release does not assign a new license or author metadata.

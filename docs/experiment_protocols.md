# Experiment protocols for the current manuscript

This inventory corresponds to `deliverables/camera_ready_no_correlation_20261204/project/main.tex` in the preparation workspace. The machine-readable companion is [`../configs/protocol_inventory.json`](../configs/protocol_inventory.json). It records 32 benchmark/method combinations, example command arguments, verified provenance, and exceptions to shared settings.

## What the paper's numbers represent

| Table 1 entries | Runs in the current paper | Provenance |
|---|---|---|
| Darcy, all eight methods | Seeds 100, 101, 102 | Verified final runs on frozen `analytic` target; mean and sample SD |
| Fisher, all eight methods | Seeds 100–109 | Verified final runs on frozen `analytic_shifted` target; mean and sample SD |
| Parabolic/Elliptic Basis-PINN | Seeds 100, 101, 102 | Verified final 400,000-update runs; mean and sample SD |
| Other Parabolic/Elliptic entries | Original three-run aggregate reports | Original seed identities and SD convention have not been established from the supplied aggregate reports |

The inverse-source example commands below create new runs with an explicit seed. They do **not** establish that the retained original Table 1 aggregates have been reproduced. In particular, the new inverse-source Basis runs are not paired seedwise with those original aggregate reports. Some controlled inverse-source runs exist separately, but they do not replace the paper's original non-Basis cells.

All new statistics retain every planned completed seed, including poor results. The named Darcy/Fisher targets were frozen after exploratory seeds 42–44 and before validation seeds 100–109. Their exact definitions are in [`../configs/frozen_targets.json`](../configs/frozen_targets.json); do not select a new target using validation performance.

## Entry points and commands

The public `run_experiment.py` launcher provides the same configurations and supports `--dry-run` without training. The commands below expose the underlying adapters. Run commands from the repository root. `cuda:0` means the first visible GPU; select the actual GPU using the environment if needed. Use a new output directory for every run. The examples below run one seed and do not launch a queue. No timing, fixed-budget, target-search, or robustness job is included.

For Parabolic/Elliptic, the neural-method names are `vp`, `basis_pinn`, `vanilla`, `vanilla_weighted`, `hpinn`, `multiadam`, and `bpn`:

```bash
python experiments/rebuttal_sources.py \
  --problem parabolic --method basis_pinn --seed 100 --device cuda:0 \
  --target original --basis-size 5 --basis-family sine --alpha 1e-6 --noise 0 \
  --frozen-target configs/frozen_targets.json \
  --output outputs/parabolic/basis_pinn/seed100

python experiments/rebuttal_sources.py \
  --problem elliptic --method basis_pinn --seed 100 --device cuda:0 \
  --target original --basis-size 48 --basis-family sine --alpha 1e-6 --noise 0 \
  --frozen-target configs/frozen_targets.json \
  --output outputs/elliptic/basis_pinn/seed100
```

These entry points set the full budget to 400,000 state updates. Change `--method` and the output path for another method. Both inverse-source BPN implementations use **five modes per axis**, including Elliptic; add `--bpn-basis-size 5`. The generic `--basis-size 48` for Elliptic does not override BPN's native dictionary. Neural-target methods do not use the fixed-basis coefficient penalty.

For Darcy, the neural-method names are `vp`, `basis_pinn`, `vanilla`, `vanilla100`, `hpinn`, `multiadam`, and `bpn`:

```bash
python experiments/rebuttal_darcy.py \
  --method vp --target analytic --frozen-target configs/frozen_targets.json \
  --seed 100 --device cuda:0 --epochs 400000 \
  --basis-size 8 --basis-family rbf --ridge 0 --n-obs 256 --noise 0 \
  --profile-every 0 --profile-after 0 --profile-steps 0 \
  --log-every 5000 --output-dir outputs/darcy/vp/seed100

python experiments/rebuttal_darcy.py \
  --method vanilla100 --source-protocol \
  --target analytic --frozen-target configs/frozen_targets.json \
  --seed 100 --device cuda:0 --epochs 400000 \
  --basis-size 8 --basis-family rbf --ridge 0 --n-obs 256 --noise 0 \
  --profile-every 0 --profile-after 0 --profile-steps 0 \
  --log-every 5000 --output-dir outputs/darcy/vanilla_weighted/seed100
```

**The Darcy weighted Vanilla command needs `--source-protocol`.** It selects the native MLP baseline used in Table 1, including its initialization. Omitting this flag selects a different historical adapter path. Darcy BPN retains its native 12×12 basis despite the comparison-reference `--basis-size 8` argument.

For Fisher, the neural-method names are `vp`, `basis_pinn`, `vanilla`, `vanilla100`, `hpinn`, `multiadam`, and `bpn`:

```bash
python experiments/rebuttal_fisher.py \
  --method vp --target analytic_shifted \
  --frozen-target configs/frozen_targets.json --seed 100 --device cuda:0 \
  --epochs 400000 --noise 0.01 --n-observations 1200 \
  --basis-size 8 --basis-family rbf --alpha 1e-5 \
  --data-root datasets/fisher --output outputs/fisher/vp/seed100
```

Change `--method` and output path for another method. This entry point routes Vanilla/weighted Vanilla to the corrected **independent target MLP**, and hPINN to the documented augmented-Lagrangian adaptation. The common `--alpha` argument is a coefficient-objective setting; the MLP adapters explicitly apply **no coefficient penalty**. Fisher BPN retains its native 12×12 representation, coefficient ridge, and sampler.

VarPro-F1 is a CPU nonlinear least-squares baseline for every problem:

```bash
python experiments/rebuttal_varpro.py \
  --problem darcy --method varprof1 --target analytic \
  --frozen-target configs/frozen_targets.json --seed 100 --device cpu \
  --noise 0 --max-nfev 400000 --output outputs/darcy/varprof1/seed100

python experiments/rebuttal_varpro.py \
  --problem fisher --method varprof1 --target analytic_shifted \
  --frozen-target configs/frozen_targets.json --seed 100 --device cpu \
  --noise 0.01 --n-observations 1200 --data-root datasets/fisher \
  --max-nfev 400000 --output outputs/fisher/varprof1/seed100

python experiments/rebuttal_varpro.py \
  --problem parabolic --method varprof1 --target original \
  --seed 100 --device cpu --noise 0 --max-nfev 400000 \
  --output outputs/parabolic/varprof1/seed100
```

For a new controlled Elliptic VarPro run, change `parabolic` to `elliptic`. **This wrapper's noise-zero run differs from the original native Elliptic VarPro script, which adds 1% observation noise.** The original script remains in `source/aaai/varpro/.../elliptic_varpro_f1.py`; its direct CLI accepts `--output-dir`, `--seed`, `--max-nfev`, and `--quiet`. Neither an example seed nor a new wrapper result identifies the seeds underlying the original Table 1 aggregate.

For documented new results, repeat the selected command with seeds 100–102, or 100–109 for Fisher. The inventory supplies a concrete `command_argv` for each of the 32 combinations. Its legacy inverse-source commands are explicit new-run configurations rather than claims of exact aggregate reproduction.

## Shared data, targets, and evaluation

| Setting | Parabolic | Elliptic | Darcy | Fisher |
|---|---|---|---|---|
| State network | 3–20–20–20–20–1 | 2–20–20–20–20–1 | 2–64–64–64–64–1 | 3–64–64–64–64–1 |
| State output | Identity | Identity | Hard zero-Dirichlet envelope | Sigmoid; native BPN/VarPro differ |
| PDE points | 2,048 | 4,096 | 4,096 | 4,096 |
| IC points | 512 | — | — | 1,024 |
| BC points actually used | 1,024 | **396** | Hard condition | 1,024 |
| Observations | 2,500 final-time | **1,250 interior** | 256 interior | 1,200 space–time |
| VP/Basis dictionary | 5×5 sine | 48×48 sine | 8×8 normalized Gaussian RBF | 8×8 normalized Gaussian RBF |
| RBF width scale / floor | — | — | 1.5 / 0.5 | 1.35 / 0.5 |

The architecture row describes VP/Basis and the canonical state architecture. VarPro freezes hidden features; native BPN and neural-target methods retain the representation distinctions below. Full point sets are used at each full-objective update, without minibatch resampling.

Parabolic retains $u^\star=\sin(\pi t)\sin(\pi x)\sin(\pi y)$, $f^\star=\sin(\pi x)\sin(\pi y)$, and $g(t)=\pi\cos(\pi t)+2\pi^2\sin(\pi t)$, with $T=4/3$. State error is evaluated on the full 50×50×50 space–time grid; target error uses the 50×50 spatial grid. Its target is in the selected sine span.

Elliptic retains $u^\star=\sin(\pi x)+y^3$, $\sigma=c=\exp[-30((x-.5)^2+(y-.5)^2)]$, and the analytic source obtained from $-\nabla\cdot(\sigma\nabla u)+cu$. The actual observation rectangle is **[1/4,3/4]×[1/2,3/4]**, not a square. The 100×100 grid supplies 396 boundary points, so `n_bc=1024` is an upper bound. State and source errors use the 100×100 grid. The native boundary loss compares normal derivatives; the prescribed physical flux data are equivalent because the known coefficient is positive.

Darcy's frozen target is

$$
\kappa^\star=1.1+0.75e^{-(x-.32)^2/.10-(y-.35)^2/.13}
+0.55e^{-(x-.73)^2/.12-(y-.68)^2/.10}.
$$

The state is $\sin(\pi x)\sin(\pi y)$, and the forcing is evaluated analytically from the target and state. All reported state/target relative L2 errors use a 101×101 grid.

Fisher's frozen target is

$$
r^\star=1.1+0.75e^{-(x-.38)^2/.10-(y-.29)^2/.13}
+0.55e^{-(x-.67)^2/.12-(y-.74)^2/.10}.
$$

It uses diffusion 0.01, zero Neumann boundary conditions, and initial state

$$
u_0=.035+.26e^{-((x-.24)^2+(y-.30)^2)/.018}
+.10e^{-((x-.72)^2+(y-.75)^2)/.028}.
$$

The canonical Fisher data are regenerated on a 65×65 finite-difference grid with time step 0.002, semi-implicit diffusion, explicit reaction, and 101 saved times. Data seed 1234 selects 1,200 observations and Gaussian noise with standard deviation 1% of the clean observation standard deviation. This dataset is fixed across model seeds; the reported SD is not across independent noise datasets. Native BPN retains its own sampler and noise generator.

Fisher state error is measured only at $T=1$ on the 65×65 reference grid. The reported target error uses an 81×81 grid against **bilinear interpolation of the sampled 65×65 target**. The separately logged direct-analytic target error is not Table 1's metric. Original core fields called `err_u` or `err_f` can mean MSE in the inverse-source notebooks; use the adapters' explicitly computed relative L2 summaries when aggregating new results.

## Method-specific optimization

Let $L_j$ denote component MSE. The inverse-source VP/Basis implementations use **half-MSE** components; Darcy/Fisher use MSE unless noted.

| Method | Parabolic/Elliptic | Darcy | Fisher |
|---|---|---|---|
| VP-PINN | Exact unconstrained ridge LS; state Adam $10^{-4}$, 400k updates | NNLS every update; state Adam $10^{-3}$, 400k | 100k data-only state warmup + 300k NNLS/state updates |
| Basis-PINN | Same basis/objective; coefficient Adam $10^{-4}$ | Coefficient Adam $10^{-3}$, clamp nonnegative | Same warmup/objective as VP; coefficient Adam $5\times10^{-3}$, clamp nonnegative |
| Vanilla / weighted | Independent target MLP; state/target Adam $10^{-4}$ | Independent exponential target MLP; both Adam $10^{-3}$ | Independent $0.5+\mathrm{softplus}(g_\eta)$ target MLP; state $10^{-3}$, target $5\times10^{-3}$; no warmup |
| hPINN | Independent MLPs and native observation AL schedule | Independent exponential MLP and 20 AL rounds | Independent target MLP and documented 40-round AL adaptation |
| MultiAdam | Three state-loss groups; separate target Adam; $10^{-4}$ | Two groups; 8×8 projected coefficients; both rates $10^{-3}$ | State MultiAdam $3\times10^{-4}$; target MLP Adam $10^{-3}$ |
| BPN | 5×5 sine; coefficient Adam .01 (Parabolic) / .05 (Elliptic) | 12×12 RBF; coefficient Adam .01, nonnegative projection | 12×12 RBF; coefficient Adam .05, unconstrained; plain state output |
| VarPro-F1 | Fixed tanh hidden state features; optimized linear readout and LS target coefficients | Same with hard Dirichlet state envelope; unconstrained target LS | Linear state readout; unconstrained target LS |

All neural methods use 400k state updates. Each BPN run comprises 5,000 inner warmup updates and 7,900 outer coefficient updates with 50 inner state updates each. BPN uses the supplied Broyden hypergradient solve, rank/iteration limits 16, damping .01, and no inner Tikhonov penalty. Its target ridge is $10^{-6}$ for inverse-source problems, zero for Darcy, and $10^{-5}$ for Fisher. It is not a representation-matched control.

Parabolic VP/Basis use $\tfrac12 L_{\rm PDE}+25(L_{\rm IC}+L_{\rm BC}+L_{\rm obs})+\tfrac12 10^{-6}\|c\|^2$. Elliptic VP/Basis use $\tfrac12 L_{\rm PDE}+\tfrac12 L_{\rm BC}+50L_{\rm obs}+\tfrac12 10^{-6}\|c\|^2$. Inverse-source learning rates are constant. Vanilla uses unit component weights, while weighted Vanilla uses the corresponding 1/50/50/50 (Parabolic) or 1/1/100 (Elliptic) weights. Original Elliptic neural Vanilla/hPINN code uses MSE; VP/Basis/MultiAdam use half-MSE. Target MLPs have no coefficient ridge.

Parabolic Vanilla/weighted/hPINN target architecture is 2–20–20–1; Elliptic uses fourteen hidden layers of width 20. Both inverse-source MultiAdam target networks are 2–20–20–20–20–1. Darcy/Fisher target MLPs have four hidden layers of width 64.

Darcy VP/Basis and weighted Vanilla use $L_{\rm PDE}+100L_{\rm obs}$; Vanilla uses unit weights. There is no coefficient regularizer in the main Darcy runs. Fisher VP/Basis use

$$
L_{\rm PDE}+100(L_{\rm obs}+L_{\rm IC}+L_{\rm BC})
+\frac{10^{-5}}{112}\|Lc\|^2,
$$

where $L$ contains the 112 unscaled horizontal/vertical first differences on the 8×8 coefficient grid. This is smoothing, **not identity ridge**. Adam and cosine schedules restart after the 100k warmup; initial state LR is $10^{-3}$, Basis coefficient LR is $5\times10^{-3}$, and both cosine floors are $10^{-5}$. Fisher Vanilla/weighted/hPINN instead train both MLPs from update 1 with a single 400k cosine schedule and no coefficient penalty. Historical config objects may still contain `staged_warmup_fraction=.25`; the corrected MLP adapter does not use that field to introduce a warmup.

Fisher Vanilla uses all unit weights; weighted Vanilla uses PDE weight 1 and observation/IC/BC weights 100. Native Fisher MultiAdam uses PDE/obs/IC/BC weights 1/20/10/1. Native Fisher BPN uses unit half-MSE components and separates the observation objective from the inner PDE/IC/BC objective.

hPINN uses observation multipliers. Parabolic and the Fisher adaptation use 40 rounds × 10k updates, initial penalty .1, multiplier 1.2; Darcy uses 20 × 20k with .1/1.2; Elliptic uses 20 × 20k with 1/2. At a new round, `lambda += 2*mu_previous*observation_residual`, then the penalty increases. The Fisher AL objective is $\mu(L_{\rm PDE}+L_{\rm obs})+L_{\rm IC}+L_{\rm BC}+\operatorname{mean}(\lambda e_{\rm obs})$. An original historical Fisher AL implementation was not supplied; this is an explicit adaptation from the Parabolic protocol, not a claim to reproduce an unavailable historical AL run.

VarPro-F1's 400k cap counts nonlinear least-squares function evaluations, not Adam updates. It uses native solver tolerances and unconstrained target LS; it may terminate much earlier. Stored Adam learning rates and warmup fractions in native audit configs are reference settings and do not define its optimizer. Fisher VarPro initializes its linear state readout by the weighted data/IC/BC least-squares endpoint rather than 100k Adam steps.

## Limits of legacy reproduction and interpretation

- The current Elliptic MultiAdam adapter includes the coefficient-gradient contribution in the divergence operator. The original notebook differentiated a detached coefficient and omitted that contribution. The current paper retains the original aggregate number; a new corrected-adapter run must not silently replace its provenance.
- The original native Elliptic VarPro script adds 1% observation noise; the controlled wrapper's default is zero. Its original aggregate is not labeled a verified noise-zero rerun.
- The Fisher BPN native tensor-grid indexing, observation sampler, and noise generation are preserved. Its training observations differ from the canonical pool. Final reported errors use the wrapper's common evaluation grid, rather than the native BPN full-space-time error or its 65×65 target error.
- Figure 1's Darcy/Fisher points are seed-100 final-run comparisons, not Table 1 means. Darcy VarPro's missing final loss was supplied by one rerun that reproduced the original weights and errors. Parabolic/Elliptic panels retain original reported-loss points.
- The current manuscript contains no within-run correlation experiment. Timing and fixed-budget work, target searches, and the separate Fisher Vanilla-plus-VP diagnostic are outside this release's Table 1 protocol.

## Runtime dependencies and preservation

The canonical entry points dynamically load original definitions from `source/aaai/parabolic`, `elliptic`, `darcy`, `fisher`, and `varpro`. Keep the notebooks as source dependencies even when training through the Python wrappers. In particular, keep the nested VarPro `vendor` package and the Fisher `fisher_core` package. `rebuttal_timing.py` remains an import dependency of some accuracy wrappers even when timing modes are unused.

The package requires the numerical stack used by these sources: Python, PyTorch, NumPy, SciPy, Matplotlib, tqdm, and threadpoolctl; notebook helpers also import IPython. This document does not assert bitwise reproducibility across different library versions or CPU/GPU sampling backends. Record each generated manifest, raw final summary, and checkpoint. Never infer completion from a progress log alone or average partial checkpoints as final runs.

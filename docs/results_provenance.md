# Provenance of the published Table 1 and Figure 1

## Table 1

[`paper_results/table1.csv`](../paper_results/table1.csv) preserves all 64 printed cells: four benchmarks, eight methods, and two error metrics. Every planned method and completed seed is retained, including large errors. Entries are final-run results rather than minimum-error checkpoints.

| Entries | Runs per method | Target | Dispersion |
|---|---:|---|---|
| Parabolic and Elliptic, methods other than Basis-PINN | 3 originally reported runs | Original inverse-source targets | Original reported SD; its denominator convention is unknown |
| Parabolic and Elliptic, Basis-PINN | Seeds 100–102 | Original inverse-source targets | Sample SD, denominator n−1 |
| Darcy, all eight methods | Seeds 100–102 | Frozen `analytic` target outside the dictionary span | Sample SD, denominator n−1 |
| Fisher–KPP, all eight methods | Seeds 100–109 | Frozen `analytic_shifted` target outside the dictionary span | Sample SD, denominator n−1 |

The original inverse-source aggregates have no recovered seed identifiers or bundled per-run summaries. They are preserved as reported; no paired, same-seed comparison with the new Basis-PINN runs is implied. The six new Basis-PINN summaries and 104 Darcy/Fisher summaries are bundled and recomputable. Means and SDs in `table1_groups.json` retain full precision; the corresponding new cells in `table1.csv` use four significant digits.

The inverse-source Basis-PINN runs use 400,000 updates, the original targets, sine dictionaries of order 5/48, ridge coefficient 10⁻⁶, no observation noise, and all 2,500/1,250 observations for Parabolic/Elliptic. Before packaging, final checkpoints were checked for both state and coefficient Adam step counts of 400,000, architecture, learning rates, float32 precision, and effective sample counts. Checkpoint hashes and the validation outcome are recorded, but checkpoint tensors are not included in this compact results bundle. VarPro-F1 uses its native nonlinear least-squares stopping rule; its solver function-evaluation count is not an Adam epoch count.

Both state and target entries are relative L2 errors. Fisher state errors are evaluated at final time T=1. The reported Fisher target error is `err_target` against the shared interpolated reference, not the separately stored `err_target_analytic`. The revised Fisher Vanilla and weighted Vanilla runs use independent target MLPs. Displayed rank differences alone do not establish statistical significance; Fisher VP-PINN and Basis-PINN have nearly identical mean target errors.

## Figure 1

[`paper_results/figure1.pdf`](../paper_results/figure1.pdf) preserves the original Parabolic and Elliptic vector panels. Their raw numerical coordinates, aggregation seed counts, seed IDs, and exact reported-loss formula were not recovered. Corresponding CSV fields are empty and provenance fields are null. The panels are labeled “Reported final loss”; they are not asserted to use the common validation loss of the updated panels. Basis-PINN was added only to the updated Darcy and Fisher panels.

The updated panels contain all eight methods, using the final seed-100 checkpoint and its own target error for each point. These 16 points are single-run results, not Table 1 means. The x-coordinate is the unweighted sum of validation MSE components: PDE and observation for Darcy; PDE, observation, initial condition, and boundary for Fisher. Regularization and augmented-Lagrangian penalties are excluded. The verifier reconstructs this sum from the stored components. Native scalar objective fields are not used as interchangeable validation losses.

Darcy uses a fixed 41×41 midpoint PDE grid and a 101×101 noiseless state grid. Fisher uses shared fixed validation points and 1,200 noiseless observations. Those observations exclude the canonical training pool, although BPN's native sampling can overlap by chance. The Figure 1 Darcy VarPro-F1 point uses a separate final validation rerun whose state coefficients, inverse coefficients, and state/target errors reproduced the historical seed-100 result exactly. Its summary is kept separately and never enters Table 1 aggregation.

## File integrity and portability

The separately bundled `legacy_parabolic_robustness.tex` is copied unchanged from the current manuscript's retained original robustness table. It contains the original reported values; seed IDs, per-seed source records, aggregation details, and uncertainty metadata were not recovered. Its values are not replaced by the new Table 1 runs, and no new robustness runs are represented. The verifier checks its file integrity only, not statistical recomputation. `table1_published.tex` preserves the current Table 1 source, and `table1_macros.tex` supplies its formatting macros.

[`paper_results/provenance.json`](../paper_results/provenance.json) maps every included final summary to its relative bundled path and two hashes: the SHA256 of the original source file and the SHA256 of the sanitized copy. Copies preserve the retained original JSON values. Local paths, device metadata, timing instrumentation, and diagnostics unrelated to these artifacts were removed; a frozen-target provenance object retains only its original content hash. Thus source and copy hashes intentionally differ. The recorded source hashes identify prepackaging inputs; the local verifier verifies the bundled-copy hashes.

Run `python paper_results/verify_results.py` from the repository root. It checks all bundled checksums, 110 final-run records, all 18 recomputable mean/sample-SD groups, printed rounding, complete seed sets, and all 16 updated Figure 1 coordinates. It also checks that the 28 legacy table cells and 14 legacy vector-point records preserve their documented provenance. It does not claim to reconstruct unavailable legacy runs or to revalidate checkpoint tensors that are not bundled. No machine-specific directory, network access, model evaluation, or GPU is needed.

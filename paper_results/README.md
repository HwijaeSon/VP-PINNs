# Published results

This directory contains the published Table 1 and Figure 1 artifacts. All paths in the data files are relative to this directory.

From the repository root, run:

```sh
python paper_results/verify_results.py
```

The verifier uses Python 3.9 or newer and the standard library only. It reads the bundled files without training, loading models, or using a GPU.

- `table1.csv`: all 64 printed cells, with separate state and target errors, run counts, and dispersion provenance.
- `table1_published.tex` and `table1_macros.tex`: the published table source and its formatting macros; compiling requires `amsmath` and `booktabs`.
- `table1_per_seed.csv`: the 110 final runs available for recomputation: 104 Darcy/Fisher runs and six Parabolic/Elliptic Basis-PINN runs.
- `table1_groups.json`: the 18 corresponding groups with full-precision means and sample standard deviations.
- `raw_summaries/`: sanitized copies of final-summary fields, preserving their original numerical values. One additional Darcy VarPro-F1 summary supports Figure 1 only.
- `figure1_points.csv`: 16 updated single-seed coordinates and 14 legacy point records with unknown coordinates left empty.
- `figure1.pdf` and `figure1.png`: the published figure. `figure1_original_legacy_source.pdf` preserves its original inverse-source panel source.
- `provenance.json` and `figure1_provenance.json`: source identities, relative file references, and interpretation limits.
- `manifest.json`: SHA256 hashes of the bundled results and verifier.
- `legacy_parabolic_robustness.tex`: the retained original robustness table, with its provenance in `legacy_parabolic_robustness_provenance.json`; no new robustness runs are represented.

The retained non-Basis Parabolic/Elliptic Table 1 values are original three-run aggregates. Their underlying seed IDs and sample-versus-population SD convention were not recovered, so they are not claimed to be paired with the new Basis-PINN seeds 100–102. The verifier preserves those 28 printed cells but cannot recompute them from raw runs.

See [the provenance notes](../docs/results_provenance.md) for error definitions, Figure 1 qualifications, and the distinction between source and sanitized-copy hashes.

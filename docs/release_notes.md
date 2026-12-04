# Camera-ready code release, 2026-12-04

This package follows the manuscript version with correlation analysis removed, main-text Basis-PINN, completed Table 1, and the four-panel Figure 1.

The scientific settings and supplied implementation definitions are retained. A new launcher selects the corrected current adapters, fixes the targets and base conditions, rejects existing outputs, and disables profiling/queue behavior. Paths resolve relative to the repository, rather than the original experiment machine. Portability-only code changes are documented in `experiments/PORTABILITY_NOTES.txt`.

Raw experiment folders on the original workstation are not reorganized or deleted. The separate Fisher Vanilla+VP-only experiment remains independent and is excluded from this package's reported results.

The published P/E non-Basis aggregates have limited provenance. New runs from an adapter are new observations, not a reconstruction of unavailable historical seeds. Retained original P/E figures and the original parabolic robustness table are labelled accordingly. All poor final outcomes remain in the published records.

No push, commit, remote change, or publication is performed by the release scripts. Generated data, model weights, and execution logs are excluded by `.gitignore`; the compact published-result records are intentionally included.

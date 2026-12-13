# Changelog

## 0.2.0 (2026-12-12)

Added
- `power`: sample size, power, and minimum detectable effect for paired comparisons (Connor 1987), checked against simulation; `--pilot` estimates discordance; `--design-effect` for clustered data.
- Cluster-aware inference: cluster bootstrap CI, cluster sign-flip permutation test, design effect and effective sample size (`--cluster-field`).
- `--segment-field`: per-segment deltas, CIs, and p-values with Holm correction; `--fail-on-segment-regression`.
- McNemar's exact test in every comparison report.
- `--gate ci`: pass only if the lower 95% bound clears the tolerance.
- `judge`: Cohen's kappa with bootstrap CI, judge leniency bias, precision and recall against human labels.
- Synthetic session and judge datasets (`scripts/make_synthetic.py`), a false-alarm simulation experiment, and its figure.
- ruff linting and formatting in CI; Python 3.10-3.13; `CITATION.cff`.

Unchanged
- `reliable-evals DATA.jsonl` and the v0.1 report fields and default gate behave as before.

## 0.1.0 (2026-11-23)

- Paired exact-match comparison, paired bootstrap CI, regression gate, CLI.

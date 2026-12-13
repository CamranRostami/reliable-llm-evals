# Reliable LLM Evals

[![Tests](https://github.com/CamranRostami/reliable-llm-evals/actions/workflows/tests.yml/badge.svg)](https://github.com/CamranRostami/reliable-llm-evals/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![Dependencies](https://img.shields.io/badge/runtime%20dependencies-none-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

**Decide whether an LLM or agent change is safe to ship, with honest uncertainty.**

A single accuracy number can't tell you whether a new model, prompt, or agent version is actually better. This toolkit answers the questions a careful reviewer would ask before signing off:

| Question | Command / function |
|---|---|
| Is the candidate better, or is the difference noise? | `compare`: paired bootstrap CI, McNemar's exact test |
| My eval cases come in sessions. Am I overconfident? | `compare --cluster-field`: cluster bootstrap, cluster sign-flip test, design effect |
| Did the change hurt any segment? | `compare --segment-field`: per-segment tests, Holm-corrected |
| How many eval cases do I need? | `power`: sample size and minimum detectable effect |
| Can I trust my LLM judge? | `judge`: Cohen's kappa with CI, leniency bias |

Pure Python standard library: no NumPy, no SciPy, no API keys. Every method is tested against a hand-computed value or a simulation.

Maintained by **Kamran Rostami**. Independent portfolio project, not affiliated with any employer. All example data is synthetic.

## Quickstart

```bash
python -m pip install -e ".[dev]"
pytest -q
reliable-evals examples/synthetic_sessions.jsonl --segment-field segment --cluster-field session_id
```

## The finding: clustered evals inflate false alarms

Most LLM eval sets aren't independent cases. Several turns come from one conversation, several questions from one document, several runs from one user. If one system suits some sessions better than the other, its wins and losses cluster, and tests that treat every turn as independent become **overconfident**.

![False alarm rates of McNemar's test and the cluster sign-flip test](docs/false_alarms.png)

In 1,000 simulated evaluations per point where **both systems are equally good**, McNemar's test flags a "significant" difference in **17.9%** of runs at moderate clustering and **24.0%** at high clustering, against a nominal 5%. The cluster sign-flip test stays at the nominal rate. Reproduce with `python scripts/false_alarm_experiment.py` (results: [`docs/false_alarm_experiment.md`](docs/false_alarm_experiment.md)).

## Worked example: a release that looks safe

`examples/synthetic_sessions.jsonl`: 720 support-assistant turns from 60 sessions in 4 segments, built by `scripts/make_synthetic.py`. The simulated candidate is truly better in three segments and **10 points worse on disputes**.

**Overall:** baseline 77.1%, candidate 78.1%, delta **+1.0 point**.

| Check | Result | What it means |
|---|---|---|
| Point gate (`delta >= 0`) | **pass** | Looks at the point estimate only |
| CI gate, 2-point tolerance, turns treated as independent | **pass** | 95% CI −1.7 to +3.6 points: looks like a regression above 2 points is ruled out |
| CI gate, 2-point tolerance, **cluster-aware** | **fail** | 95% CI −3.2 to +5.1 points: a regression above 2 points is *not* ruled out |
| Design effect | **2.49** | 720 clustered turns carry the information of about **289** independent cases |
| Disputes segment (cluster-aware) | −6.7 points, CI **−17.2 to +2.2** | Too few sessions (15) to rule out a large regression |

The candidate shouldn't ship on this evidence. How much evidence would it need?

```bash
reliable-evals power --pilot examples/synthetic_sessions.jsonl --effect -0.02 --design-effect 2.5
```

To detect a 2-point regression with 80% power: **2,587** independent cases, or **6,468** turns at this level of clustering. With the current 720 turns, the smallest regression you can reliably detect is about **6 points**.

## Commands

### `compare` (default)

```bash
reliable-evals compare DATA.jsonl [--tolerance 0.02] [--gate point|ci] \
    [--segment-field segment] [--cluster-field session_id] [--fail-on-segment-regression]
```

Input: one JSON object per line with string fields `id`, `reference`, `baseline_response`, `candidate_response`, plus any segment or cluster fields you name. Scoring is whitespace-normalized, case-insensitive exact match: right for tasks with a canonical answer, not a semantic or safety evaluator.

- `--gate point` (default, v0.1 behavior) passes if `delta >= -tolerance`.
- `--gate ci` passes only if the lower 95% bound is `>= -tolerance`, using the cluster interval when `--cluster-field` is given. **Recommended for release decisions.**
- `--fail-on-segment-regression` also fails the gate if any segment shows a significant regression after Holm correction.

Exits 1 when the gate fails, so it can block a CI pipeline. `reliable-evals DATA.jsonl` without a subcommand still works.

### `power`

```bash
reliable-evals power --discordance 0.10 --effect -0.02     # cases needed
reliable-evals power --pilot pilot.jsonl --n 1000          # smallest detectable effect
```

**Discordance** (the share of cases where the two systems disagree) drives the sample size far more than accuracy does: doubling it roughly doubles the cases needed. Estimate it from a small pilot comparison. Uses the McNemar sample-size formula of Connor (1987), checked against simulation in the tests. `--design-effect` inflates the sample size for clustered data.

### `judge`

```bash
reliable-evals judge examples/synthetic_judge.jsonl --human-field human_label --judge-field judge_label
```

On the synthetic example (400 items): agreement 88.8%, **Cohen's kappa 0.75** (95% CI 0.68 to 0.81), but the judge passes **6.2 points more** items than humans do (precision 0.87, recall 0.96). A lenient judge inflates every score it grades, so measure it before you trust it.

## Python API

```python
from reliable_evals import cluster_sign_flip_test, sample_size

sample_size(effect=-0.02, discordance=0.10)  # cases needed for 80% power
cluster_sign_flip_test(baseline, candidate, clusters)["p_value"]
```

Also exported: `paired_bootstrap_delta`, `cluster_bootstrap_delta`, `mcnemar_exact`, `holm_adjust`, `segment_report`, `power_at`, `minimum_detectable_effect`, `discordance_rate`, `cohen_kappa`, `judge_agreement`.

## Methods

| Method | Use | Assumption |
|---|---|---|
| Paired percentile bootstrap | CI for the accuracy delta | Cases independent |
| Cluster bootstrap | CI when cases share sessions or users | Clusters independent; enough clusters (≥ 20 or so) |
| McNemar exact test | p-value from discordant pairs | Cases independent |
| Cluster sign-flip permutation test | p-value for clustered data | Systems exchangeable within a cluster under the null |
| Holm step-down | Multiple segments | Controls family-wise error; no independence needed |
| Connor (1987) | Sample size and power | Normal approximation to McNemar's test |
| Cohen's kappa + bootstrap | Judge vs human agreement | Items independent |
| Design effect | Effective sample size | Estimated as the squared ratio of cluster to case CI widths |

## Limitations

- Exact-match scoring only. Bring your own scores for open-ended tasks; the statistics work on any binary outcome.
- The cluster methods need a reasonable number of clusters. With fewer than about 20, intervals are unreliable.
- The design effect is estimated from bootstrap interval widths, so it is itself noisy on small datasets.
- The power formula assumes independent cases; use `--design-effect` for clustered data.
- Bootstrap intervals are percentile intervals (no bias correction).
- Example data is synthetic; its parameters were chosen to illustrate the effects above.

## Roadmap

Graded (non-binary) metrics and paired t-intervals; agent task suites with pass^k (success on every one of k runs); latency and cost reporting; model-provider adapters.

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT.

# Benchmark results — baseline run 1

## Reproduction details

- Benchmark commit: `21739aa7344fd347fb26d85362e4fedde77d6b78`
- Runtime: GitHub Actions, Ubuntu, Python 3.13
- Command: `python -m benchmarks.runner --seeds 100 --horizon 2000 --output-dir benchmark-results`
- Trials: 100 seeds per policy in each of 2 scenarios
- Decisions: 2,000,000 total (2 scenarios × 100 seeds × 5 policies × 2,000 rounds)
- Artifact: [raw CSV outputs and summaries](https://github.com/M8usman100/novara-causal-search/actions/runs/49383066281)

## Mean cumulative pseudo-regret

Lower is better. Values are averages across 100 seeds; each policy is evaluated for 2,000 rounds.

| Scenario | NOVARA | Epsilon-Greedy | Greedy | UCB1 | Random |
|---|---:|---:|---:|---:|---:|
| Stationary | **31.05** | 76.53 | 131.59 | 110.05 | 598.93 |
| Drifting | **73.12** | 123.94 | 113.48 | 116.35 | 648.52 |

## Paired-seed comparison

The table reports NOVARA regret minus baseline regret. Negative values favor NOVARA. Intervals are normal-approximation 95% confidence intervals over 100 matched seed-level differences.

| Scenario | Baseline | Mean difference | 95% CI |
|---|---|---:|---:|
| Stationary | Epsilon-Greedy | -45.48 | [-52.13, -38.84] |
| Stationary | Greedy | -100.55 | [-142.59, -58.50] |
| Stationary | UCB1 | -79.00 | [-82.38, -75.63] |
| Stationary | Random | -567.88 | [-570.21, -565.55] |
| Drifting | Epsilon-Greedy | -50.83 | [-54.91, -46.75] |
| Drifting | Greedy | -40.37 | [-74.78, -5.95] |
| Drifting | UCB1 | -43.23 | [-45.54, -40.92] |
| Drifting | Random | -575.41 | [-578.05, -572.77] |

## Interpretation

On these two synthetic scenarios and this fixed configuration, NOVARA recorded lower mean cumulative pseudo-regret than all four baselines. All eight paired normal-approximation intervals are below zero.

This is encouraging experimental evidence, not proof of general superiority. The benchmark covers only two synthetic environments, one epsilon value, standard UCB1, and fixed NOVARA weights. It does not include hyperparameter tuning on held-out environments, formal non-stationary benchmark suites, real-world data, cost-sensitive decisions, or corrections for multiple comparisons. The confidence intervals quantify seed-to-seed variation under this simulator; they do not address those design limitations.

Do not generalize these results to arbitrary tasks or describe peer-relative lift as causal. The benchmark uses a simulator-known oracle only to calculate pseudo-regret; policies do not receive hidden reward probabilities.

> **Historical results notice:** Runs 1 and 2 below were produced before the leave-one-out peer-lift correction in NOVARA. They are retained for auditability and must not be treated as performance measurements for the current implementation. The corrected implementation is being evaluated in the expanded six-scenario suite; its results will be added separately after the workflow and artifact are verified.

# Benchmark results

## Run 1 — baseline policies

- Benchmark commit: `21739aa7344fd347fb26d85362e4fedde77d6b78`
- Runtime: GitHub Actions, Ubuntu, Python 3.13
- Command: `python -m benchmarks.runner --seeds 100 --horizon 2000 --output-dir benchmark-results`
- Trials: 100 seeds per policy in each of 2 scenarios
- Decisions: 2,000,000 total (2 scenarios × 100 seeds × 5 policies × 2,000 rounds)
- [Run and CSV artifact](https://github.com/M8usman100/novara-causal-search/actions/runs/49383066281)

Mean cumulative pseudo-regret (lower is better):

| Scenario | NOVARA | Epsilon-Greedy | Greedy | UCB1 | Random |
|---|---:|---:|---:|---:|---:|
| Stationary | **31.05** | 76.53 | 131.59 | 110.05 | 598.93 |
| Drifting | **73.12** | 123.94 | 113.48 | 116.35 | 648.52 |

On these two synthetic scenarios and this fixed configuration, NOVARA recorded lower mean cumulative pseudo-regret than the four baseline policies. This is experimental evidence for these configurations, not proof of general superiority.

## Run 2 — one-at-a-time ablation

- Benchmark commit: `8475901f8203ab60e161a4f3f45a81a6c39eb76a`
- Runtime: GitHub Actions, Ubuntu, Python 3.13
- Command: `python -m benchmarks.runner --seeds 100 --horizon 2000 --output-dir benchmark-results`
- Trials: 100 matched seeds per policy in each of 2 scenarios
- Decisions: 3,200,000 total (2 scenarios × 100 seeds × 8 policies × 2,000 rounds)
- [Successful workflow and CSV artifact](https://github.com/M8usman100/novara-causal-search/actions/runs/49383813546)

Mean cumulative pseudo-regret (lower is better):

| Scenario | Full NOVARA | No exploration | No peer lift | No novelty |
|---|---:|---:|---:|---:|
| Stationary | **31.05** | 223.95 | 47.01 | 29.99 |
| Drifting | **73.12** | 157.21 | 82.45 | 73.24 |

Paired-seed difference is full NOVARA regret minus ablated-policy regret. Negative values favor full NOVARA. Intervals are normal-approximation 95% confidence intervals over 100 matched seed-level differences.

| Scenario | Ablation | Mean difference | 95% CI |
|---|---|---:|---:|
| Stationary | No exploration | -192.90 | [-237.35, -148.45] |
| Stationary | No peer lift | -15.96 | [-18.68, -13.25] |
| Stationary | No novelty | +1.06 | [-1.42, +3.55] |
| Drifting | No exploration | -84.09 | [-117.47, -50.71] |
| Drifting | No peer lift | -9.34 | [-11.18, -7.50] |
| Drifting | No novelty | -0.12 | [-1.55, +1.31] |

### Interpretation

- **Exploration:** Removing exploration substantially increased regret in both tested environments. The paired intervals are below zero, supporting a benefit from this component under these settings.
- **Peer lift:** Removing peer lift also increased regret in both environments. The paired intervals are below zero, supporting a benefit under these settings. The signal remains observational and is not a causal-effect estimator.
- **Novelty:** Removing novelty did not produce a measurable regret penalty. Both paired intervals include zero. The current experiment therefore does not demonstrate that the novelty term improves performance; consider removing it or redesigning it only after validation on broader held-out environments.

These are controlled component-removal comparisons in one simulator, not general causal estimates. Results depend on the selected environments, weights, prior, horizon, and seed distribution. There is no held-out hyperparameter tuning, formal non-stationary benchmark suite, real-world dataset, cost-sensitive experiment, or multiple-comparison correction. Confidence intervals quantify seed-to-seed variability in this simulator and do not address those limitations.

The simulator uses hidden expected rewards only to generate Bernoulli outcomes and calculate per-round pseudo-regret. Policies receive only their selected action's observed reward. Pseudo-regret is the best arm's expected reward minus the selected arm's expected reward; it is not the realized reward difference.

Do not generalize these results to arbitrary tasks or describe peer-relative lift as causal.

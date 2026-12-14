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

## Run 3 — corrected peer-lift, expanded held-out evaluation

- **Status:** Successful GitHub Actions run; artifact inspected.
- **Benchmark commit:** `93e826823322d4916c098fc9341f7d134f1bef9d`
- **Workflow run:** [49385332293](https://github.com/M8usman100/novara-causal-search/actions/runs/49385332293)
- **Artifact:** `novara-benchmark-results` (raw results, summary, paired comparisons)
- **Runtime:** GitHub Actions, Ubuntu, Python 3.13
- **Command:** `python -m benchmarks.runner --seeds 100 --horizon 2000`
- **Trials:** 100 matched seeds per policy in each of 6 scenarios
- **Policies:** 8 (four baselines, full NOVARA, and three ablations)
- **Decisions:** 9,600,000 total (6 × 100 × 8 × 2,000)

This run uses the corrected leave-one-out peer-lift calculation and the O(n) aggregation implementation. It supersedes the previous benchmark runs for evaluating the current scoring implementation.

### Mean cumulative pseudo-regret

Lower is better. Bold marks the lowest regret within each scenario.

| Scenario | NOVARA | No exploration | No peer lift | No novelty | Greedy | Epsilon-Greedy | UCB1 | Random |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stationary | 29.70 | 235.47 | 47.01 | **28.32** | 131.59 | 76.53 | 110.05 | 598.93 |
| Drifting | **71.74** | 158.41 | 82.45 | 72.11 | 113.48 | 123.94 | 116.35 | 648.52 |
| Held-out close gap | 50.15 | 66.36 | 54.06 | 47.02 | 49.17 | **42.64** | 63.95 | 79.86 |
| Held-out abrupt shift | **79.35** | 695.65 | 80.30 | 95.32 | 666.01 | 619.92 | 118.32 | 719.43 |
| Held-out rotating best | 165.67 | 597.49 | **137.45** | 181.25 | 506.92 | 466.70 | 140.87 | 599.71 |
| Held-out 20 arms | 142.23 | 402.19 | 194.62 | 134.57 | **98.19** | 125.72 | 320.89 | 649.35 |

### Full NOVARA uncertainty intervals

Normal-approximation 95% confidence intervals across 100 seeds:

| Scenario | Mean cumulative regret | 95% CI |
|---|---:|---:|
| Stationary | 29.70 | [27.74, 31.65] |
| Drifting | 71.74 | [70.28, 73.20] |
| Held-out close gap | 50.15 | [47.79, 52.50] |
| Held-out abrupt shift | 79.35 | [69.62, 89.08] |
| Held-out rotating best | 165.67 | [153.60, 177.74] |
| Held-out 20 arms | 142.23 | [137.96, 146.51] |

### Paired ablation findings

Paired difference is full NOVARA regret minus ablation regret; negative values favor full NOVARA. Intervals are normal-approximation 95% confidence intervals over matched seeds.

| Scenario | Ablation | Mean difference | 95% CI |
|---|---|---:|---:|
| Stationary | No exploration | -205.77 | [-247.55, -164.00] |
| Stationary | No peer lift | -17.32 | [-20.13, -14.50] |
| Stationary | No novelty | +1.37 | [-1.97, +4.71] |
| Drifting | No exploration | -86.67 | [-116.50, -56.84] |
| Drifting | No peer lift | -10.71 | [-12.55, -8.88] |
| Drifting | No novelty | -0.36 | [-1.61, +0.89] |
| Close gap | No exploration | -16.21 | [-26.79, -5.63] |
| Close gap | No peer lift | -3.92 | [-6.64, -1.19] |
| Close gap | No novelty | +3.13 | [+0.39, +5.87] |
| Abrupt shift | No exploration | -616.30 | [-630.60, -601.99] |
| Abrupt shift | No peer lift | -0.95 | [-12.36, +10.46] |
| Abrupt shift | No novelty | -15.97 | [-32.73, +0.79] |
| Rotating best | No exploration | -431.82 | [-459.79, -403.85] |
| Rotating best | No peer lift | +28.22 | [+15.26, +41.18] |
| Rotating best | No novelty | -15.57 | [-32.33, +1.18] |
| 20 arms | No exploration | -259.95 | [-280.92, -238.99] |
| 20 arms | No peer lift | -52.38 | [-57.54, -47.22] |
| 20 arms | No novelty | +7.66 | [+3.27, +12.06] |

### Interpretation

- **Exploration:** Removing exploration substantially increased regret in all six scenarios. Every paired interval is below zero. This is the most consistent component-level result in this suite.
- **Peer lift:** It helped in stationary, drifting, close-gap, and 20-arm settings; the paired intervals are below zero there. It had no measurable effect in abrupt shift, while removing it improved results in rotating-best. Peer lift is therefore environment-dependent, not a universally beneficial term.
- **Novelty:** The effect is inconsistent and usually small. Removing it improved the close-gap and 20-arm results; other intervals include zero. Its default contribution needs further study.
- **Held-out generalization:** Full NOVARA did not win every held-out scenario. Epsilon-Greedy led close-gap, Greedy led 20-arm, and the no-peer-lift ablation led rotating-best. NOVARA led abrupt-shift.
- **Scaling:** The 20-arm result exposes a weakness: full NOVARA is behind Greedy and Epsilon-Greedy. Candidate-count scaling and exploration calibration deserve targeted work.

### Limitations

These are synthetic Bernoulli bandit experiments, not real-world application tests. The six scenarios are still a narrow benchmark suite. Confidence intervals quantify seed-to-seed variability and do not correct for multiple comparisons. Ablations are controlled component-removal comparisons, not causal estimates. No policy receives hidden arm probabilities; the simulator uses them only to generate rewards and calculate pseudo-regret. Do not claim universal superiority, causal validity, or real-world generalization from these results.


## Run 4 — eight-scenario reward-distribution benchmark

- **Status:** Successful; uploaded CSV artifact inspected.
- **Commit:** `0255c02532d32cd3b1c011269a9df146450481fb`
- **Workflow:** [49386654840](https://github.com/M8usman100/novara-causal-search/actions/runs/49386654840)
- **Artifact:** `novara-benchmark-results`, SHA-256 `839e0316b292091e5e39348c43ba14ed3232edbdeb98e9a49985b809228baeae`
- **Runtime:** GitHub Actions, Python 3.13
- **Configuration:** 100 seeds × 2,000 rounds × 8 policies × 8 scenarios = **12,800,000 decisions**.
- **Tests:** separate CI run passed on Python 3.10, 3.11, 3.12, and 3.13.

### Mean cumulative pseudo-regret

Lower is better. NOVARA is compared with the strongest baseline in each scenario; the best policy across all eight is shown in the last column.

| Scenario | NOVARA | Strongest baseline | Best policy |
|---|---:|---:|---|
| Stationary | 29.70 | Epsilon-Greedy 76.53 | NOVARA |
| Drifting | 71.74 | Greedy 113.48 | NOVARA |
| Close gap | 50.15 | Epsilon-Greedy 42.64 | Epsilon-Greedy |
| Abrupt shift | 79.35 | UCB1 118.32 | NOVARA |
| Rotating best | 165.67 | UCB1 140.87 | No-peer-lift NOVARA 137.45 |
| 20 arms | 142.23 | Greedy 98.19 | Greedy |
| Continuous Beta | 30.14 | Greedy 22.73 | Greedy |
| Beta mixture | 30.36 | Greedy 16.51 | Greedy |

### NOVARA mean regret and 95% confidence intervals

| Scenario | Mean | 95% CI |
|---|---:|---:|
| Stationary | 29.70 | [27.74, 31.65] |
| Drifting | 71.74 | [70.28, 73.20] |
| Close gap | 50.15 | [47.79, 52.50] |
| Abrupt shift | 79.35 | [69.62, 89.08] |
| Rotating best | 165.67 | [153.60, 177.74] |
| 20 arms | 142.23 | [137.96, 146.51] |
| Continuous Beta | 30.14 | [29.62, 30.66] |
| Beta mixture | 30.36 | [29.91, 30.81] |

### Component observations

- Removing exploration increased regret in every scenario; the paired 95% intervals were below zero throughout.
- Peer lift improved results in six scenarios, had no measurable effect in abrupt shift, and harmed performance in rotating-best.
- Removing novelty improved the close-gap, continuous Beta, and Beta-mixture scenarios; the effect was mixed elsewhere.
- Greedy outperformed full NOVARA in the 20-arm and both continuous-reward scenarios. Epsilon-Greedy led the close-gap case.
- These results argue against treating the current NOVARA weights as universally optimal.

### Limitations and interpretation

The first six environments and two Beta-family environments are still synthetic. Continuous bounded rewards are not equivalent to logged production data. Intervals are normal approximations across seeds and do not correct for multiple comparisons. This benchmark is a reproducible simulator result, not real-world validation and not evidence of causal validity.

The prior Run 3 section remains a valid historical record for its earlier eight-scenario code state; Run 4 supersedes it for the current expanded reward-distribution benchmark.

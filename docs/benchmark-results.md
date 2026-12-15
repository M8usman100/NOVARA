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

The prior Run 3 section remains a valid historical record for its earlier six-scenario code state; Run 4 supersedes it for the current expanded reward-distribution benchmark.



# Current benchmark results

## Run 5 — current legacy and stochastic policy comparison

- **Status:** Successful; benchmark artifact downloaded and inspected.
- **Commit:** `abc3d78028a4a08c4572ebea1732ac2293c8134c`
- **Workflow:** [GitHub Actions run 49487034193](https://github.com/M8usman100/novara-causal-search/actions/runs/49487034193)
- **Configuration:** 100 seeds × 2,000 decisions per policy × eight scenarios.
- **Unit tests:** Python 3.10, 3.11, 3.12, and 3.13 passed.

Mean cumulative pseudo-regret (lower is better):

| Scenario | Legacy NOVARA | Strongest standard baseline | Baseline regret |
|---|---:|---|---:|
| Stationary | 29.70 | Epsilon-Greedy | 76.53 |
| Drifting | 71.74 | Greedy | 113.48 |
| Close gap | 50.15 | Epsilon-Greedy | 42.64 |
| Abrupt shift | 79.35 | UCB1 | 118.32 |
| Rotating best | 165.67 | UCB1 | 140.87 |
| 20 arms | 142.23 | Greedy | 98.19 |
| Continuous Beta | 30.14 | Greedy | 22.73 |
| Beta mixture | 30.36 | Greedy | 16.51 |

Legacy NOVARA's mean regret and normal-approximation 95% confidence intervals across 100 seeds:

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

Legacy NOVARA does not win all scenarios. Standard baselines outperform it in close-gap, rotating-best, 20-arm, and both Beta-reward environments. This is evidence about these fixed simulator configurations only.

## Run 6 — experimental greedy-mixture comparison

- **Status:** Successful; artifact inspected. The experiment was not merged.
- **Commit:** `b99214d516fd5e88d5877e0af5d0aeab2f6285bd`
- **Workflow:** [GitHub Actions run 49487291439](https://github.com/M8usman100/novara-causal-search/actions/runs/49487291439)
- **Configuration:** 100 matched seeds × 2,000 decisions × eight scenarios.
- **Unit tests:** Python 3.10–3.13 passed.
- **Policy definitions:** v2 softmax uses the legacy engine score and a 10% uniform floor. Greedy mixture assigns 10% uniformly and the remaining 90% to the highest-scoring action(s), splitting exploitation mass across exact ties.

Mean cumulative pseudo-regret:

| Scenario | Legacy NOVARA | v2 softmax | v2 greedy mixture |
|---|---:|---:|---:|
| Stationary | 29.70 | 177.82 | 77.92 |
| Drifting | 71.74 | 226.85 | 124.66 |
| Close gap | 50.15 | 68.51 | 48.99 |
| Abrupt shift | 79.35 | 399.20 | 364.88 |
| Rotating best | 165.67 | 410.24 | 316.41 |
| 20 arms | 142.23 | 328.00 | 179.96 |
| Continuous Beta | 30.14 | 175.93 | 73.15 |
| Beta mixture | 30.36 | 177.22 | 72.95 |

Greedy mixture improved on v2 softmax in all eight scenarios. However, it did not beat legacy NOVARA in seven of eight scenarios. In the close-gap scenario, the paired difference was not distinguishable from zero (greedy-mixture minus legacy: -1.16 regret, 95% CI [-4.39, 2.08]). In the other seven scenarios, greedy-mixture regret was higher than legacy, with paired intervals excluding zero.

**Decision:** PR #2 was not merged and neither stochastic strategy is recommended as the default. The legacy deterministic engine remains the recommended implementation. The stochastic API remains available where explicit action probabilities are required, but its current ranking policy is not competitive on this synthetic suite.

## Run 7 — contextual Open Bandit replay

- **Status:** Successful; CSV/JSON artifacts inspected.
- **Main workflow:** [GitHub Actions run 49487001365](https://github.com/M8usman100/novara-causal-search/actions/runs/49487001365)
- **Rows:** 500,000 training, 500,000 chronological random holdout, and 500,000 BTS evaluation rows.
- **Bootstrap:** 2,000 temporal block replicates, block size 1,000, 500 blocks per evaluation split.
- **Limit:** no repeated-user cluster adjustment; the event fields used here do not provide a stable user identifier.

DR estimates (click reward per impression):

| Split | Policy | DR | Temporal block 95% CI | ESS | Max weight |
|---|---|---:|---:|---:|---:|
| Random holdout | Random | 0.003423 | [0.003188, 0.003659] | 500,000 | 1.00 |
| Random holdout | Contextual NOVARA | 0.003438 | [0.003210, 0.003682] | 499,576 | 1.15 |
| BTS | Random | 0.003249 | [0.002585, 0.004165] | 35,734 | 277.78 |
| BTS | Contextual Greedy | 0.006981 | [0.005587, 0.008462] | 12,363 | 836.82 |
| BTS | Contextual NOVARA | 0.003308 | [0.002581, 0.004305] | 36,427 | 276.43 |

On random holdout, the paired NOVARA-minus-Random DR difference was +0.000015 (temporal block 95% CI [+0.000007, +0.000023]). The estimated uplift is positive but small in absolute terms; marginal policy intervals overlap.

On BTS, the paired NOVARA-minus-Random difference was +0.000059 (95% CI [+0.000010, +0.000126]), while NOVARA was below contextual Greedy by -0.003673 (95% CI [-0.005358, -0.001978]). NOVARA had better overlap diagnostics than deterministic Greedy on this split, but did not match Greedy's DR point estimate.

These are off-policy estimates from a fitted reward model and historical logged data, not randomized online results. DR depends on model specification; temporal blocks do not account for repeated-user clustering, unmeasured confounding, or all forms of distribution shift. Do not interpret these estimates as causal proof or production performance.

## Overall conclusion

The repository contains a tested, reproducible research implementation with deterministic scoring, feedback updates, optional stochastic action probabilities, synthetic benchmark tooling, and contextual offline evaluation. The evidence does not support claiming universal superiority. Legacy NOVARA is strongest in some synthetic settings, standard baselines win others, and the current stochastic variants underperform legacy NOVARA in most tested scenarios. Contextual replay shows only a very small estimated uplift on the random holdout and no advantage over contextual Greedy on BTS.

All reported numbers are specific to the commits, datasets, split definitions, fixed parameters, and evaluation methods above.

# Open Bandit Dataset replay evaluation

## Purpose

This is the first real logged-data evaluation of NOVARA. It uses the public Open Bandit Dataset (OBD), collected from the ZOZOTOWN fashion e-commerce recommendation system. Each logged event includes an item action, display position, click outcome, and action propensity. The upstream repository includes a 10,000-row sample for each campaign/behavior-policy pair; this experiment uses the `random/all/all.csv` sample.

- Dataset: https://github.com/st-tech/zr-obp/tree/master/obd/random/all
- Dataset description: https://research.zozo.com/data.html
- Paper: Yuta Saito et al., *Open Bandit Dataset and Pipeline: Towards Realistic and Reproducible Off-Policy Evaluation*, https://arxiv.org/abs/2008.07146

## Evaluation method

The evaluator uses rejection-sampling replay on the uniformly-random logging split:

1. Read events in timestamp order.
2. Treat each item ID as an arm; the `all` campaign has 80 item arms.
3. Maintain separate policy state for each display position (1, 2, or 3).
4. At each event, ask the target policy to choose an item.
5. Update the target policy only if its chosen item equals the logged item. Otherwise the event is skipped for that policy.
6. Estimate click rate from accepted matches only.

The evaluator validates that every logged propensity equals `1 / n_actions`. It rejects non-uniform data. This is deliberate: rejection replay is appropriate for a uniformly randomized logger, not a general replacement for inverse-propensity or doubly robust off-policy estimators.

The current pilot is position-stratified but context-free: user features and item features are not yet passed to NOVARA. It tests whether the existing action-ranking engine can learn from actual item-click feedback, not whether it has learned personalized recommendations.

## Reproduction

Download the upstream sample and run:

```bash
curl -L https://raw.githubusercontent.com/st-tech/zr-obp/master/obd/random/all/all.csv -o /tmp/open-bandit-random-all.csv
python -m benchmarks.open_bandit --csv /tmp/open-bandit-random-all.csv --n-actions 80
```

The script uses only the Python standard library and writes `open-bandit-replay.csv`. A GitHub Actions workflow runs this process and uploads the result as an artifact.

## Pilot result

- Workflow: https://github.com/M8usman100/novara-causal-search/actions/runs/49388402627
- Commit: `3629d25718a2dcfe6d4af4925437ae4720ecfa4f`
- Logged events: 10,000
- Arms: 80
- Logging propensity: 0.0125 per action
- Overall logged click rate: 0.38%

| Policy | Accepted matches | Acceptance rate | Clicks in accepted sample | Estimated click rate |
|---|---:|---:|---:|---:|
| Random | 136 | 1.36% | 0 | 0.00% |
| Greedy | 135 | 1.35% | 0 | 0.00% |
| Epsilon-Greedy | 97 | 0.97% | 0 | 0.00% |
| UCB1 | 135 | 1.35% | 0 | 0.00% |
| NOVARA | 135 | 1.35% | 0 | 0.00% |

## Interpretation

This run verifies the data download, schema checks, uniform-propensity validation, chronological replay, policy updates, and artifact pipeline. It does **not** establish that the policies have equal or zero click performance. With only about 100 accepted events per policy and a 0.38% overall click rate, observing zero clicks in an accepted sample is not surprising. The estimates are too noisy for ranking or tuning.

The next valid step is a larger random-logging sample with enough accepted clicks, followed by a separate contextual evaluation using user and item features and an off-policy estimator designed for non-uniform propensities. Do not tune NOVARA weights on this 10,000-row pilot.

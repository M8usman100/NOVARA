# NOVARA — Adaptive Outcome-Guided Decision Engine

NOVARA is a dependency-free Python research implementation of an adaptive action-ranking policy. The legacy deterministic engine combines a supplied reward estimate, historical prediction-error calibration, an uncertainty bonus, peer-relative observed performance, a diminishing novelty term, and an optional resource-cost penalty. The newer `AdaptivePolicy` API converts the legacy engine's full score—including observational peer lift—into an explicit stochastic action distribution, applies a positive uniform support floor, and returns the exact selection probability when sampling.

Peer-relative lift is descriptive, not causal. Because the policy influences which actions are observed, this signal can suffer from selection bias and confounding. NOVARA is an experimental baseline, not a proven optimal policy or a claim of unprecedented invention.

## Requirements and tests

- Python 3.10+
- No third-party runtime dependencies

```bash
git clone https://github.com/M8usman100/novara-causal-search.git
cd novara-causal-search
python -m unittest discover -s tests -v
python examples/basic.py
```

## Quick start

```python
from novara import Candidate, AdaptiveDecisionEngine

engine = AdaptiveDecisionEngine()
options = [
    Candidate("red", predicted_reward=0.60, cost=1.0),
    Candidate("blue", predicted_reward=0.55, cost=0.5),
]

decision = engine.choose("level-1", options, budget=1.0)
print(decision.action, decision.score)

# Record the actual measured reward after executing the chosen action.
# Pass the ORIGINAL prediction, not decision.predicted_reward.
original_prediction = next(
    candidate.predicted_reward
    for candidate in options
    if candidate.action == decision.action
)
engine.observe(
    context="level-1",
    action=decision.action,
    reward=0.9,
    predicted_reward=original_prediction,
)
```

## Scoring model

`score = calibrated_prediction + exploration + peer_weight * peer_lift + novelty_weight * novelty - cost_weight * cost`

- `calibrated_prediction`: supplied prediction plus the action's historical mean prediction error.
- `exploration`: `exploration_weight * sqrt(log(1 + context_trials) / (1 + action_trials))`.
- `peer_lift`: action mean reward minus the mean of other observed feasible actions in the same context.
- `novelty`: `1 / sqrt(1 + action_trials)`.
- `cost_penalty`: `cost_weight * candidate.cost`.

All weights default to fixed heuristic values. Tune only on development data, then freeze the configuration before evaluating held-out scenarios. Reward predictions, observed rewards, and costs must use consistent scales.

## API

- `Candidate(action, predicted_reward, cost=0.0)` defines an option.
- `AdaptiveDecisionEngine(...).choose(context, candidates, budget=None)` returns a `Decision`.
- `observe(context, action, reward, predicted_reward=None)` records measured feedback.
- `report(context, action)` returns count, mean reward, sample variance, and mean prediction bias.
- `AdaptivePolicy(engine, exploration_floor=0.1, temperature=0.1, strategy="softmax").distribution(context, candidates)` returns normalized action probabilities with a guaranteed minimum probability for every feasible action. The experimental `strategy="greedy_mixture"` assigns the remaining probability mass to the highest-scoring action(s), splitting it across exact ties.
- `AdaptivePolicy.sample(context, candidates)` samples an action and returns its selection probability. Pass a seeded `random.Random` instance for reproducible sampling.

Contexts and actions must be hashable. Numeric inputs must be finite real numbers; booleans and complex values are rejected. Weights, costs, and budgets must be non-negative. A candidate list must contain unique actions. Invalid input raises `TypeError` or `ValueError`.

The engine stores state in memory only. It is not thread-safe and does not persist observations. `report` is read-only; considering a candidate does not create history for it.

## Benchmarks

Run tests and the reproducible stationary/drifting bandit benchmarks:

```bash
python -m unittest discover -s tests -v
python -m benchmarks.runner --seeds 100 --horizon 2000
```

The runner writes raw per-seed results, aggregate summaries, and paired-seed comparisons with 95% confidence intervals to `benchmark-results/`. Policies receive observed rewards only; hidden reward probabilities are reserved for simulation and pseudo-regret calculation. The suite includes two development scenarios and six held-out configurations: close reward gaps, an abrupt ranking reversal, a rotating best arm, a 20-arm action set, continuous Beta rewards, and a Beta-mixture reward distribution. It compares legacy NOVARA, stochastic NOVARA v2 softmax, and the experimental greedy-mixture strategy on every scenario, with paired seed comparisons. Policy weights remain fixed across all scenarios; held-out results are not used for tuning.

Earlier baseline and ablation tables are retained as historical records. They predate the corrected leave-one-out peer-lift calculation and must not be treated as measurements of the current implementation. The earlier eight-scenario benchmark predates NOVARA v2; the updated v2 comparison is pending its CI and fresh benchmark run.

See [benchmark methodology](docs/benchmark-methodology.md) for assumptions and limitations, and [measured results and ablations](docs/benchmark-results.md) for tables and reproduction details.

## Real-world replay pilot

A first 10,000-row offline replay pilot validated the logged-data pipeline but was too small to rank policies. A second phase adds a contextual reward model and IPS/SNIPS/DR evaluation on 1.5 million selected rows from the Open Bandit Dataset (not the full 26-million-row archive). The evaluator now includes temporal block-bootstrap intervals and paired NOVARA-versus-baseline comparisons; the updated estimates require a fresh full-data run. See [initial replay pilot](docs/open-bandit.md) and [contextual OPE methodology](docs/contextual-open-bandit.md). The full-data workflow processes 500,000 training rows and 500,000 rows from each of two evaluation splits by default.

## Research roadmap

The initial deterministic contextual OPE run did not show a NOVARA win on the chronological random holdout; its BTS point estimate was higher but had weak overlap and high variance. NOVARA v2 adds a stochastic policy with a positive uniform support floor while retaining the legacy score components. Peer lift remains observational and potentially selection-biased. A full benchmark after this ranking correction is running; no performance gain is claimed until its artifact is inspected. Next priorities: test block-length sensitivity, improve policy support, test delayed feedback and temporal drift, and measure latency and memory growth. The held-out synthetic suite is a broader stress test, not evidence of real-world generalization or causal validity.

## License

MIT. See [LICENSE](LICENSE).

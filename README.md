# NOVARA — Adaptive Outcome-Guided Decision Engine

NOVARA is a dependency-free Python research implementation of an adaptive action-ranking policy. It combines a supplied reward estimate, historical prediction-error calibration, an uncertainty bonus, peer-relative observed performance, a diminishing novelty term, and an optional resource-cost penalty.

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

All weights default to fixed heuristic values and should be tuned using held-out experiments. Reward predictions, observed rewards, and costs must use consistent scales.

## API

- `Candidate(action, predicted_reward, cost=0.0)` defines an option.
- `AdaptiveDecisionEngine(...).choose(context, candidates, budget=None)` returns a `Decision`.
- `observe(context, action, reward, predicted_reward=None)` records measured feedback.
- `report(context, action)` returns count, mean reward, sample variance, and mean prediction bias.

Contexts and actions must be hashable. Numeric inputs must be finite real numbers; booleans and complex values are rejected. Weights, costs, and budgets must be non-negative. A candidate list must contain unique actions. Invalid input raises `TypeError` or `ValueError`.

The engine stores state in memory only. It is not thread-safe and does not persist observations. `report` is read-only; considering a candidate does not create history for it.

## Research roadmap

Next: add ablation studies, broader non-stationary environments, and external reproducibility checks. The current synthetic benchmark is not sufficient to claim general performance or causal validity.

## License

MIT. See [LICENSE](LICENSE).
## Benchmarks

Compare NOVARA with Random, Greedy, Epsilon-Greedy, and UCB1 on stationary and drifting Bernoulli bandits:

```bash
python -m unittest discover -s tests -v
python -m benchmarks.runner --seeds 100 --horizon 2000
```

The benchmark writes raw per-seed results, aggregate summaries, and paired-seed regret comparisons with 95% confidence intervals to `benchmark-results/`. Policies receive observed rewards only; hidden reward probabilities are reserved for simulation and pseudo-regret calculation. See [benchmark methodology](docs/benchmark-methodology.md) for assumptions and limitations, and [the first 100-seed results](docs/benchmark-results.md) for measured outcomes.

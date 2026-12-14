# NOVARA — Adaptive Outcome-Guided Decision Engine

NOVARA is a small, dependency-free Python research implementation of an adaptive decision policy. It ranks candidate actions using four signals:

1. **Outcome estimate** — the candidate's supplied estimate, calibrated by historical prediction error.
2. **Uncertainty bonus** — an upper-confidence term that gives under-tested actions a controlled opportunity.
3. **Peer-relative lift** — the action's observed mean reward compared with other actions observed in the same context. This is an association signal, not proof of causality.
4. **Novelty and resource cost** — a diminishing exploration bonus and an explicit cost penalty.

The engine records predictions and outcomes, then updates its statistics online. It is intended as a transparent baseline for experiments, not a claim of human-level intelligence or proven causal inference.

## Install

Python 3.10+; no third-party dependencies.

```bash
git clone https://github.com/M8usman100/novara-causal-search.git
cd novara-causal-search
python -m unittest discover -s tests -v
```

## Quick start

```python
from novara import Candidate, AdaptiveDecisionEngine

engine = AdaptiveDecisionEngine(exploration=0.8, peer_weight=0.25)

options = [
    Candidate("red", predicted_reward=0.60, cost=1.0),
    Candidate("blue", predicted_reward=0.55, cost=0.5),
    Candidate("green", predicted_reward=0.45, cost=0.2),
]

decision = engine.choose("level-1", options, budget=1.0)
print(decision.action, decision.score)

# Feed back the measured reward after the action is actually performed.
engine.observe(
    context="level-1",
    action=decision.action,
    reward=0.9,
    predicted_reward=decision.predicted_reward,
)
```

## Scoring model

For candidate action a in context c:

`score(a,c) = calibrated_prediction + exploration + peer_weight × peer_lift + novelty_weight × novelty − cost_weight × cost`

- `calibrated_prediction` = supplied prediction plus the action's historical mean prediction error.
- `exploration` = `exploration × sqrt(log(1 + context_trials) / (1 + action_trials))`.
- `peer_lift` = action mean reward minus the mean reward of other observed actions in the same context.
- `novelty` = `1 / sqrt(1 + action_trials)`.

This is a heuristic ranking policy. Peer-relative lift can be confounded by action selection and context drift; it must not be described as a causal effect without a valid experimental design.

## Design goals

- Online updates; no model retraining or external API.
- Explainable score components.
- Context-aware action history.
- Optional hard cost budget.
- Standard-library-only implementation.
- Reproducible tests.

## Limitations and research plan

NOVARA does not discover causal structure, guarantee optimal decisions, or prove that its architecture has never appeared elsewhere. The next research steps are controlled comparisons against epsilon-greedy and UCB baselines, regret measurement on synthetic environments, ablation tests, and tests under non-stationary rewards.

## License

MIT. See [LICENSE](LICENSE).

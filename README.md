# NOVARA — Adaptive Outcome-Guided Decision Engine

NOVARA is an adaptive decision-ranking engine, not a causal-search or causal-inference system. Peer-relative lift is observational and does not estimate causal effects.

NOVARA is a dependency-free Python research implementation of an adaptive action-ranking policy. The legacy deterministic engine combines a supplied reward estimate, historical prediction-error calibration, an uncertainty bonus, peer-relative observed performance, a diminishing novelty term, and an optional resource-cost penalty. The newer `AdaptivePolicy` API converts the legacy engine's full score—including observational peer lift—into an explicit stochastic action distribution, applies a positive uniform support floor, and returns the exact selection probability when sampling.

Peer-relative lift is descriptive, not causal. Because the policy influences which actions are observed, this signal can suffer from selection bias and confounding. NOVARA is an experimental baseline, not a proven optimal policy or a claim of unprecedented invention.

## Requirements and tests

- Python 3.10+
- No third-party runtime dependencies

```bash
git clone https://github.com/M8usman100/NOVARA.git
cd NOVARA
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
- `AdaptivePolicy(engine, exploration_floor=0.1, temperature=0.1).distribution(context, candidates)` returns normalized action probabilities with a guaranteed minimum probability for every feasible action.
- `AdaptivePolicy.sample(context, candidates)` samples an action and returns its selection probability. Pass a seeded `random.Random` instance for reproducible sampling.

Contexts and actions must be hashable. Numeric inputs must be finite real numbers; booleans and complex values are rejected. Weights, costs, and budgets must be non-negative. A candidate list must contain unique actions. Invalid input raises `TypeError` or `ValueError`.

The engine stores state in memory only. It is not thread-safe and does not persist observations. `report` is read-only; considering a candidate does not create history for it.

## Optional monitoring

`NOVARAMonitor` wraps the engine and records bounded decision/reward history, cumulative reward and prediction-error means, actual `choose`/`observe` call latency, and failed-operation counts. It does not change scoring or learning behavior.

```python
from novara import AdaptiveDecisionEngine, Candidate
from novara_monitor import NOVARAMonitor

monitor = NOVARAMonitor(AdaptiveDecisionEngine(), history_limit=500)
decision = monitor.choose("level-1", [Candidate("red", 0.6)])
monitor.observe("level-1", decision.action, reward=0.8, predicted_reward=0.6)
print(monitor.report())
```

See [monitoring documentation](docs/monitoring.md) for metric definitions and limitations.

## Benchmarks

Run tests and the reproducible stationary/drifting bandit benchmarks:

```bash
python -m unittest discover -s tests -v
python -m benchmarks.runner --seeds 100 --horizon 2000
```

The runner writes raw per-seed results, aggregate summaries, and paired-seed comparisons with 95% confidence intervals to `benchmark-results/`. Policies receive observed rewards only; hidden reward probabilities are reserved for simulation and pseudo-regret calculation. The suite includes two development scenarios and six held-out configurations: close reward gaps, an abrupt ranking reversal, a rotating best arm, a 20-arm action set, continuous Beta rewards, and a Beta-mixture reward distribution. The latest inspected run compares legacy NOVARA and stochastic NOVARA v2 across all eight scenarios; a separate experimental run also evaluates greedy mixture. Policy weights remain fixed across scenarios; held-out results are not used for tuning. The results show that legacy NOVARA does not win every scenario and that both stochastic variants underperform it in most tested settings.

Earlier baseline and ablation tables are retained as historical records. They predate the corrected leave-one-out peer-lift calculation and must not be treated as measurements of the current implementation. The earlier eight-scenario benchmark predates NOVARA v2; the updated v2 comparison is pending its CI and fresh benchmark run.

See [benchmark methodology](docs/benchmark-methodology.md) for assumptions and limitations, and [measured results and ablations](docs/benchmark-results.md) for tables and reproduction details.

## Real-world replay pilot

The contextual Open Bandit evaluation processes 1.5 million selected rows (500,000 training, 500,000 chronological random holdout, and 500,000 BTS evaluation rows), with temporal block-bootstrap intervals and paired policy comparisons. The latest completed run shows only a small estimated NOVARA uplift over Random on the random holdout and lower DR than contextual Greedy on BTS. See [initial replay pilot](docs/open-bandit.md), [contextual OPE methodology](docs/contextual-open-bandit.md), and [inspected benchmark results](docs/benchmark-results.md).

## Research roadmap

The completed eight-scenario synthetic benchmark shows that legacy NOVARA beats standard baselines in some settings but loses in close-gap, rotating-best, 20-arm, and both Beta-reward scenarios. Stochastic softmax v2 underperforms legacy NOVARA in all eight scenarios; greedy mixture improves on softmax but still loses to legacy in seven, with no significant difference in close-gap. The contextual replay estimates a small positive NOVARA-minus-Random DR difference on the random holdout, but NOVARA trails contextual Greedy on BTS. Next work should focus on redesigning and independently validating stochastic ranking, testing block-length sensitivity and repeated-user effects where identifiers permit, and measuring runtime/memory. These evaluations do not establish causal validity or real-world generalization.

## License

MIT. See [LICENSE](LICENSE).

## Optional SQLite persistence

The core engine remains in-memory. Installations can opt into the standard-library
`SQLiteExperienceStore` adapter to persist measured observations and rebuild an
engine after restart. It uses an append-only event log, schema versioning, WAL,
and per-operation connections. For safety, stored context/action keys are limited
to `None`, booleans, integers, finite floats, and strings; arbitrary objects are
never pickled. Engine hyperparameters must be supplied again during recovery.

Selected decisions can also be assigned unique IDs and receive delayed rewards
exactly once, even when feedback arrives out of order. Schema v1 and v2 databases are
migrated transactionally to v3 without losing observations or their learning statistics. See [SQLite persistence documentation](docs/persistence.md)
for the API and storage limitations. This adapter does not make the core engine thread-safe.

## End-to-end application integration

See [integration example](examples/integration.py) and [integration lifecycle and failure boundaries](docs/integration.md) for a runnable flow connecting selection, SQLite decision IDs, external execution, delayed feedback, monitoring, and restart recovery. The example uses a deterministic stand-in executor; replace it with real application execution and measured outcomes before a pilot.


## Search, evidence and feedback learning

NOVARA also includes a provider-backed search and evidence workflow. It stores provenance-aware results, retrieves them with BM25, lets an adaptive policy select one source, and learns only from explicit relevance feedback.

```bash
python -m pip install .
export BRAVE_SEARCH_API_KEY="your-key"

novara search "causal discovery" --db data/evidence.sqlite3 --country PK --limit 10
novara retrieve "causal discovery" --db data/evidence.sqlite3 --limit 10
novara select "causal discovery" --db data/evidence.sqlite3 --learning-db data/learning.sqlite3
novara feedback DECISION_ID 1.0 --learning-db data/learning.sqlite3
novara learning-report "causal discovery" "https://source.example/paper" --learning-db data/learning.sqlite3
```

SQLite database parent directories are created automatically. The Brave key is read from the environment and must never be committed or passed as a command-line argument. Search snippets remain untrusted evidence; NOVARA does not crawl result pages, automatically verify claims, or self-modify its source code. See [search and research CLI documentation](docs/search-research-cli.md).

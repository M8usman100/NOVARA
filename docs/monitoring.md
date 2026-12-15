# Monitoring and audit metrics

`NOVARAMonitor` wraps an existing `AdaptiveDecisionEngine` without changing
its scoring or learning rules.

## Usage

```python
from novara import AdaptiveDecisionEngine, Candidate
from novara_monitor import NOVARAMonitor

monitor = NOVARAMonitor(AdaptiveDecisionEngine(), history_limit=500)
decision = monitor.choose("level-1", [
    Candidate("red", predicted_reward=0.6),
    Candidate("blue", predicted_reward=0.5),
])
# Execute the selected action and measure its actual outcome.
monitor.observe("level-1", decision.action, reward=0.8,
                predicted_reward=0.6)

metrics = monitor.report()
print(metrics["health"])
print(metrics["operations"]["choose"])
print(metrics["learning"])
```

## Metrics contract

- Decision history records successful selections, timestamp, context, action,
  score, and calibrated predicted reward.
- Reward history records successful observations and optional prediction error.
- Observation count, cumulative mean reward, and cumulative mean prediction
  error are retained even when old history entries roll out of the bounded deque.
- `choose` and `observe` latency is measured around the actual wrapped method
  call using a monotonic high-resolution clock. Mean and maximum cover all calls;
  p95 uses the retained latency window.
- Failed engine calls are re-raised unchanged and counted. Health is
  `degraded` after any failed operation; it is a cumulative indicator, not an
  uptime/SLA claim.
- `report()` returns a snapshot and does not change the engine or metrics.

History is bounded by `history_limit` (default 1,000). Aggregate counters are
cumulative for the lifetime of the monitor. All monitoring history, latency
samples, and aggregates are in memory only and are lost when the process exits.
The separate SQLite experience store persists decisions and observed rewards;
it does not persist these monitoring aggregates or latency samples. The monitor
is not thread-safe and does not measure application/network/action-execution
latency.

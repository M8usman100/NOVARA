# SQLite persistence

NOVARA's core engine remains in-memory and has no mandatory runtime dependencies.
`SQLiteExperienceStore` is an optional standard-library adapter that appends
observations to a SQLite event log and reconstructs engine statistics by replay.

## Usage

```python
from novara import AdaptiveDecisionEngine
from novara_storage import SQLiteExperienceStore

store = SQLiteExperienceStore("novara.sqlite3")

# Persist feedback after the action has actually been executed and measured.
store.append(
    context="level-1",
    action="red",
    reward=0.82,
    predicted_reward=0.65,
)

# On a later process start, replay the log into a new engine.
engine = store.load_engine(
    engine=AdaptiveDecisionEngine(exploration=0.8, peer_weight=0.25)
)
print(engine.report("level-1", "red"))
```

## Storage contract

- Contexts and actions must be scalar `None`, `bool`, `int`, finite `float`, or
  `str` values. This is intentionally narrower than the core engine's general
  hashable-key API.
- Arbitrary objects are not pickled. This avoids executing attacker-controlled
  serialized Python objects during recovery.
- Reward and optional prediction values must be finite real numbers.
- Every append is one SQLite transaction. Each operation owns its connection;
  WAL mode, foreign-key enforcement, and a configurable busy timeout support
  local concurrent writers and referential integrity.
- The append-only event log is replayed in ID order. `load_engine` requires an
  empty engine and returns the supplied engine or a new default engine.
- Engine hyperparameters are not stored. Recreate the engine with the same
  configuration used by the application before replaying.
- Schema version is tracked with SQLite `user_version`; databases from a newer
  unsupported version are rejected rather than silently modified.

The store persists observed feedback and pending decision records. The optional
`policy_state` snapshot on `record_decision()` stores versioned, caller-supplied
state needed to replay a logged policy; it does not persist random-generator
state or the calling application's timeout, cancellation, and retry policy.
The in-memory engine itself is not made thread-safe.

## Delayed feedback

A decision can be persisted before its reward is known. Pass the selected
`Decision` returned by `AdaptiveDecisionEngine.choose()` to
`record_decision()`; the returned UUID is the correlation ID to retain with the
application's request, game round, job, or transaction. The optional
`candidate_set` stores the full candidate snapshot, while `policy_state` stores
versioned sufficient state for later policy replay. Both are JSON-encoded and
never use Python object serialization.

**Prediction calibration:** `Decision.predicted_reward` is the engine's
calibrated prediction, while `Candidate.predicted_reward` is the original
caller-supplied estimate. To preserve prediction-bias learning after feedback
replay, pass the original estimate explicitly to `record_decision()`:

```python
candidates = list(candidates)  # Preserve the selected candidate for correlation.
decision = engine.choose("level-1", candidates)
original_prediction = next(
    item.predicted_reward for item in candidates
    if item.action == decision.action
)
decision_id = store.record_decision(
    "level-1", decision, predicted_reward=original_prediction
)

# Later, including after process restart:
store.record_feedback(decision_id, reward=0.82)
```

The optional `predicted_reward` argument defaults to the calibrated decision
value for backward compatibility. New integrations should pass the original
candidate prediction.

`record_feedback` atomically inserts the observation and marks the decision as
observed. Unknown IDs are rejected, and duplicate feedback is rejected rather
than counted twice. Pending decisions can be inspected with
`pending_decisions()`. Feedback may arrive in any order; each reward is joined
to its original context, action, and prediction by the decision ID.

The store does not expire pending decisions automatically. The calling
application owns timeout, cancellation, and retry policy. The decision ID must
be persisted alongside the external operation so it can be supplied when the
reward arrives. Manual `append()` remains available for observations that are
not associated with a recorded decision.

Schema versions 1–5 migrate transactionally to version 6 without discarding
existing observations or decisions. The migrations preserve existing propensity
and candidate snapshots; the v6 migration adds a nullable `policy_state_json`
column, so legacy decisions are not assigned fabricated policy state. Versions
1 and 2 also build per-pair running aggregates in one ordered pass over the event
log. These aggregates store `count`, `mean`, `m2`, prediction-error sum and
prediction count for each context/action pair. Each new observation validates
and updates them in the same transaction as its event-log insert, avoiding a
replay of the pair's full history on every write. The event log remains canonical;
`load_engine()` still replays it in ID order. If a legacy event cannot be
represented without numeric overflow, migration fails and rolls back.

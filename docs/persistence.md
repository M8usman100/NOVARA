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
  WAL mode and a configurable busy timeout support concurrent local writers.
- The append-only event log is replayed in ID order. `load_engine` requires an
  empty engine and returns the supplied engine or a new default engine.
- Engine hyperparameters are not stored. Recreate the engine with the same
  configuration used by the application before replaying.
- Schema version is tracked with SQLite `user_version`; databases from a newer
  unsupported version are rejected rather than silently modified.

This first persistence layer stores observed feedback, not pending decisions,
random-generator state, policy configuration, or application-specific delayed
feedback identifiers. It does not make the in-memory engine itself thread-safe.
Applications should persist an observation only after its reward is known.

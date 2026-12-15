# Provider adapter contract

NOVARA does not call external services directly. The application supplies two
callables to the integration layer:

- `execute(action, decision_id) -> reward`: submit or execute the selected
  action using the durable decision ID as the provider idempotency key.
- `lookup_reward(decision_id) -> reward | None`: query authoritative provider
  state. Return a measured reward only after completion is confirmed. Return
  `None` for unknown, queued, running, or otherwise unconfirmed work.

## Executor requirements

1. Treat `decision_id` as the stable idempotency/correlation key for one
   logical operation.
2. Persist the key-to-operation association before or atomically with the
   external side effect, according to the provider's guarantees.
3. Repeating the same key and same action must return the original operation
   result without repeating the side effect.
4. Reject reuse of one key for a different action.
5. Return a finite numeric reward on the same scale used by candidate
   predictions. Do not convert an unknown outcome or transport failure into
   a guessed reward.

A provider that cannot guarantee idempotency must expose a reliable status
lookup before the application retries an uncertain operation. Passing an ID
alone does not create exactly-once execution.

## Recovery sequence

1. Persist the NOVARA decision before executing the external action.
2. On startup, load a fresh engine from the SQLite event log and create its
   monitor.
3. Call `reconcile_pending(store, monitor, lookup_reward)` serially.
4. The lookup callback returns a reward only for confirmed completed work.
   Unknown or in-progress operations remain pending.
5. If feedback was committed before a process interruption, rebuilding the
   engine from the event log restores it; do not observe that feedback again.

The store and monitor are single-writer components. The example reconciliation
helper does not provide cross-process locking, automatic retries, provider
transactions, or distributed exactly-once guarantees.

## Reward measurement

Define the reward before connecting a real application. It must measure the
outcome the application actually values, be finite, and use a consistent scale
for predictions and observations. A boolean success flag is valid only if the
application intentionally defines reward as 0/1. Record enough application
telemetry to audit how each reward was calculated.

The deterministic provider in `tests/test_provider_recovery.py` exercises the
crash-after-provider-success boundary and idempotent replay. It is a test
double, not a production provider implementation.

# End-to-end integration

The integration example connects the decision engine, SQLite event store, and
monitor without adding runtime dependencies.

Run it from the repository root:

    python examples/integration.py
    python examples/integration.py --db ./application-state/novara.sqlite3

## Application lifecycle

1. Open SQLiteExperienceStore and rebuild a fresh engine with load_engine().
2. Wrap that engine with NOVARAMonitor.
3. Materialize candidates and call monitor.choose().
4. Persist the selected decision and original candidate prediction. Keep the
   returned decision ID with the application's job, game round, or request.
5. Execute the external action with the selected action and decision ID. Use
   the ID as the provider's idempotency key when supported.
6. Persist measured feedback with record_feedback(decision_id, reward).
7. Update the in-memory engine with monitor.observe().

The decision ID is durable before external side effects begin. If execution
fails or the process stops before feedback arrives, the ID remains visible in
pending_decisions(). NOVARA does not automatically retry or expire external
work.

## Reconcile pending operations

Use reconcile_pending(store, monitor, lookup_reward) during startup or a
controlled recovery pass. The callback receives each pending decision ID and
must query the external provider's authoritative status using that ID. Return
a measured numeric reward only when completion is confirmed; return None for
unknown, running, or unconfirmed operations. The helper persists feedback
before updating the in-memory monitor and leaves unconfirmed decisions pending.

If the provider supports idempotency keys, pass decision_id unchanged when
submitting or retrying the action. If it does not support idempotency or status
lookup, reconcile manually before retrying; blindly retrying may duplicate a
side effect. Run reconciliation serially for a given store and monitor. The
helper does not provide cross-process locking or exactly-once external action
execution.

If a process stops after feedback is persisted but before monitor.observe(),
restart by rebuilding a fresh engine from the SQLite event log. Do not call
observe() twice for the same feedback.

## Integration boundary

Replace the example executor and lookup callback with the application's real
action execution, provider-status lookup, and reward measurement. Use a
consistent numeric scale for candidate predictions and measured rewards. A
reward is the observed outcome, not a success flag unless the application
intentionally defines it that way.

The store and monitor do not make the decision engine thread-safe. Serialize
updates to a shared engine. This local integration example is not evidence of
production readiness, causal validity, or improved real-world outcomes.

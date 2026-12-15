# End-to-end integration

The integration example connects the decision engine, SQLite event store, and
monitor without adding runtime dependencies.

Run it from the repository root:

    python examples/integration.py
    python examples/integration.py --db ./application-state/novara.sqlite3

## Application lifecycle

1. Open SQLiteExperienceStore and rebuild a fresh engine with load_engine().
2. Wrap that engine with NOVARAMonitor.
3. Materialize the candidate iterable and call monitor.choose().
4. Persist the selected decision and its original candidate prediction. Save
   the returned decision ID with the application's job, game round, or request.
5. Execute the external action with both the selected action and decision ID.
   Use that durable ID as the provider's idempotency key when supported.
6. Call record_feedback(decision_id, reward) to durably attach feedback.
7. Update the in-memory engine with monitor.observe().

The order is intentional. A pending decision is durable before external side
effects begin. If execution fails or the process stops before feedback arrives,
the ID remains visible in pending_decisions() for application-level
reconciliation. NOVARA does not automatically retry or expire external work.

The integration executor receives `(action, decision_id)`. If the external
provider supports idempotency keys, pass `decision_id` unchanged so retrying a
pending operation does not repeat the side effect. If the provider does not
support idempotency or status lookup, the application must reconcile the
operation before retrying; blindly retrying may execute it twice.

Feedback is persisted before the in-memory engine is updated. If the process
stops between those operations, restart by rebuilding a fresh engine from the
SQLite event log. Do not call observe() twice for the same feedback.

## Integration boundary

Replace the example executor with the application's real action execution and
reward measurement. Use a consistent numeric scale for candidate predictions
and measured rewards. A reward is the observed outcome, not a success flag
unless the application intentionally defines it that way.

The store and monitor do not make the decision engine thread-safe. Serialize
updates to a shared engine in the application. SQLite's exactly-once feedback
association prevents duplicate observations for a decision ID; it cannot
guarantee that an external action itself executes once.

This example is a local integration smoke test, not evidence of production
readiness, causal validity, or improved real-world outcomes.

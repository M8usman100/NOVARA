# Controlled pilot readiness

This runbook defines the evidence and operational controls required before
connecting NOVARA to a real application. It is application-neutral: the
application owner must fill in the domain-specific values before any live use.

NOVARA is an adaptive action-ranking component, not a causal inference system.
Offline benchmark results do not establish that it will improve an external
application.

## Phase 0 — Define the decision contract

Do not proceed until all of these are written down:

- **Decision unit:** what one context and one decision represent.
- **Candidate set:** how candidates are generated, validated, deduplicated,
  and constrained. NOVARA cannot make an unsafe candidate safe.
- **Hard constraints:** eligibility, budget, rate limits, authorization, and
  actions that must never be selected. Enforce these outside the policy too.
- **Reward:** a finite numeric outcome, its exact formula, direction
  (higher/lower is better), units, bounds, observation window, and treatment
  of missing, delayed, cancelled, or partial outcomes.
- **Attribution:** how a reward is tied to the exact persisted decision ID.
- **Baseline:** the current production policy and the metrics used to compare
  it with NOVARA.
- **Risk owner:** who can stop the pilot and who approves resumption.

Do not normalize or clip rewards merely to make them fit a convenient range.
If a transform is necessary, document it, apply it consistently to predictions
and observations, and test boundary cases.

## Phase 1 — Offline replay

- Replay representative historical or synthetic data without external side
  effects.
- Compare NOVARA with the current baseline using matched contexts, identical
  candidate sets, and fixed random seeds where applicable.
- Report mean and distribution of reward, regret where the ground truth is
  known, decision latency, constraint violations, and failure counts.
- Include stationary, abrupt-change, delayed-feedback, missing-feedback,
  and adversarial/misleading-context scenarios where relevant.
- Report uncertainty intervals and per-scenario results; do not rely only on
  aggregate averages.
- Verify that any proposed research policy is evaluated separately from the
  stable default engine.

Offline replay is a screening gate, not proof of causal lift or production
benefit.

## Phase 2 — Shadow mode

- Run NOVARA alongside the existing production policy.
- Log NOVARA's proposed action and probability, but do not execute its action.
- Keep the existing production policy fully in control.
- Record the actual production action and outcome separately.
- Do not feed the production outcome to NOVARA as if it were the reward for a
  different, unexecuted NOVARA action. Only use valid action-specific feedback
  or a defensible off-policy estimator with its assumptions documented.
- Compare proposed actions, constraint eligibility, latency, and operational
  errors over a predeclared observation window.

Shadow agreement is not evidence that the unexecuted action would have produced
the same reward.

## Phase 3 — Supervised, bounded canary

Proceed only after Phases 0–2 are signed off.

- Use a low-risk, reversible action class and a small, explicitly capped cohort.
- Keep hard business and safety constraints outside NOVARA.
- Require human approval for irreversible, financial, safety-critical, or
  otherwise high-impact actions.
- Keep a kill switch that immediately routes decisions back to the baseline.
- Use provider-supported idempotency keys and authoritative status lookup.
- Persist the NOVARA decision before the external side effect.
- Reconcile pending operations after restart before accepting new work.
- Define maximum exposure, rate, duration, and stop thresholds before launch.
- Expand only after the canary meets its predeclared criteria.

Never start with unrestricted traffic or an action that cannot be rolled back.

## Reward and evaluation record

For each decision, retain enough information to audit the measurement:

- decision ID, timestamp, context version, candidate set, selected action;
- predicted reward and policy configuration/version;
- provider operation ID and idempotency key;
- outcome status, reward value, reward formula/version, and measurement window;
- whether the result was direct, delayed, estimated, missing, or corrected.

Do not silently turn provider errors, timeouts, unknown states, or missing
outcomes into zero reward. Leave uncertain operations pending until their
status is authoritative. Keep raw application outcomes separately from any
derived reward.

Before launch, define:
- primary outcome and minimum practically important improvement;
- guardrail metrics and absolute stop thresholds;
- maximum tolerated constraint violation rate (normally zero for hard rules);
- minimum sample size or observation window;
- treatment of repeated users, correlated observations, and delayed outcomes;
- the statistical comparison and confidence interval to be reported.

Avoid repeated unplanned peeking and changing success criteria after results
are visible.

## Operations and rollback

- Run one writer per SQLite store/monitor instance; the current components do
  not provide cross-process coordination.
- Use a durable local volume with adequate free space and restricted access.
- Back up SQLite using its backup API or a controlled quiesced/checkpointed
  procedure; do not copy only the main database file while WAL writes are
  active.
- Regularly run SQLite integrity checks and rehearse restoring a backup.
- Monitor decision/observation counts, pending age and count, reward/error
  distributions, choose/observe latency, exceptions, and provider failures.
- Alert on growing pending queues, stale feedback, non-finite or out-of-range
  rewards, abnormal latency, and unexpected action distributions.
- Keep application secrets outside the repository and logs.
- On a stop condition: disable NOVARA routing, return to the baseline, stop
  creating new NOVARA decisions, reconcile already-submitted operations, and
  preserve logs and database snapshots for investigation.
- Resume only after the cause is understood, corrected, and retested.

The monitor's current metrics are process-local; they are not a replacement
for durable application telemetry or an external alerting system.

## Go / no-go sign-off

A pilot is **NO-GO** if any item is missing:

- [ ] Application and decision unit identified.
- [ ] Candidate generation and hard constraints reviewed.
- [ ] Reward formula, units, direction, bounds, and attribution tested.
- [ ] Baseline and success/stop criteria fixed before evaluation.
- [ ] Offline replay and shadow evaluation reviewed.
- [ ] Provider idempotency and authoritative lookup verified against the real
      provider, not only a test double.
- [ ] Restart, pending reconciliation, duplicate retry, and backup restore
      rehearsed.
- [ ] Single-writer deployment and kill switch verified.
- [ ] Owner, monitoring, incident response, and rollback responsibilities
      assigned.
- [ ] Low-risk canary scope and maximum exposure approved.

Passing this checklist authorizes only the specifically scoped pilot. It does
not establish general production readiness.

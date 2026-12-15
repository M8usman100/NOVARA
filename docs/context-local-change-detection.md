# Context-local change-detection experiment

## Purpose

This research-only experiment tests whether change detection should be scoped
to a specific (context, action) pair rather than an action globally. A reward
shift in the `new` context must not erase learned statistics for the same
action in the `returning` context.

## Design

- One existing `AdaptiveDecisionEngine` stores context/action observations.
- A two-sided, fixed-threshold CUSUM detector is maintained independently for
  each observed (context, action) pair.
- Parameters are fixed before evaluation: delta=0.05, threshold=22,
  minimum observations=30.
- On alarm, only that context/action's learned statistics and detector state
  are reset. The triggering reward is retained as the first new observation.
- Rewards are bounded to [0, 1]. The experiment does not modify production
  NOVARA code, public APIs, defaults, or persistence.

This is a fixed-threshold heuristic, not a variance estimator and not a formal
false-alarm guarantee. Sparse feedback can delay detection because only the
selected action receives an observation.

## Evaluation

The workflow compares context-local reset against legacy NOVARA using the same
seeded reward stream, alternating two contexts, and three predefined cases:
stationary contextual rewards, a shift isolated to one context, and shifts in
both contexts. It runs 100 seeds and 4,000 decisions per seed. Paired regret
differences and 95% normal-approximation intervals are emitted as CSV.

The benchmark is synthetic. It does not establish causal validity, real-world
generalization, or universal superiority. Do not integrate the detector into
the default policy unless independent evaluation supports that change.

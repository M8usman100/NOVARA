# NOVARA Technical Notes

## State model

For each observed context-action pair, NOVARA stores an observation count, online mean reward, Welford M2 accumulator, and mean prediction error when predictions are supplied. Each context also has a total observation count. Merely considering a candidate does not create a history record.

## Decision cycle

1. Validate input types, finite numeric values, hashability, and uniqueness.
2. Filter candidates exceeding the optional hard cost budget.
3. Calibrate supplied estimates using the action's historical mean prediction error.
4. Add the exploration term: `exploration_weight * sqrt(log(1 + context_trials) / (1 + action_trials))`.
5. Add peer-relative lift when at least two feasible actions have observations in the same context.
6. Add diminishing novelty and subtract weighted resource cost.
7. Return the highest-scoring candidate; exact ties preserve input order.
8. After executing the action, call `observe` with the measured reward and the original, uncalibrated prediction.

## Statistical interpretation

Peer-relative lift is a descriptive comparison between observed action means. Since the policy chooses which actions receive observations, this signal can be affected by selection bias, confounding, and changing environments. It is not a causal treatment-effect estimate. A causal claim requires a suitable randomized or otherwise identified experimental design.

The exploration and novelty terms are heuristic bonuses, not confidence intervals. NOVARA does not currently implement a formal regret guarantee, propensity correction, randomized assignment, or non-stationary forgetting.

## Complexity and operational limits

For `k` candidates, selection is O(k) time and O(k) temporary space. Each observation update is O(1) expected time. Historical storage grows with the number of distinct context-action pairs actually observed.

State is process-local and in-memory. The engine is not thread-safe; callers must serialize access or add synchronization when sharing one instance across threads. Persistence, distributed coordination, and concurrent mutation are outside the current implementation.

## Input guarantees

- Contexts and actions must be hashable.
- Numeric values must be finite real numbers; booleans and complex values are rejected.
- Weights, costs, and budgets must be non-negative.
- Failed observation updates do not partially change accumulated statistics.
- `report` does not mutate state or create unseen records.

## Validation roadmap

- Compare cumulative regret against epsilon-greedy and UCB baselines.
- Test stationary and drifting reward distributions across many random seeds.
- Ablate calibration, peer lift, novelty, and cost terms independently.
- Measure decision latency and memory growth.
- Evaluate on held-out seeds and publish raw benchmark data.

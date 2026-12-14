# NOVARA Technical Notes

## State model

For every context-action pair, NOVARA stores:
- observation count,
- online mean reward and Welford's M2 accumulator,
- mean prediction error when a prediction was supplied.

For each context it also stores the total number of observed decisions.

## Decision cycle

1. Filter candidates that exceed the optional cost budget.
2. Calibrate each supplied reward estimate using that action's mean historical prediction error.
3. Add an upper-confidence exploration term. Its magnitude decreases as the action receives more observations.
4. Add peer-relative lift when at least two feasible actions have observations in the same context.
5. Add a diminishing novelty bonus and subtract the weighted resource cost.
6. Select the highest score; exact ties preserve candidate input order.
7. After execution, call `observe` with the measured reward and the original, uncalibrated prediction.

## Important interpretation

Peer-relative lift is a descriptive comparison between observed action means. Since the policy chooses which actions receive observations, this signal can be affected by selection bias, confounding, and changing environments. It is not a causal treatment-effect estimate. A causal claim requires a suitable randomized or otherwise identified experimental design.

## Complexity

For k candidate actions, selection is O(k) time and O(k) temporary space. Each observation update is O(1) expected time. Historical storage grows with the number of distinct context-action pairs.

## Validation roadmap

- Compare cumulative regret against epsilon-greedy and UCB baselines.
- Test stationary and drifting reward distributions.
- Ablate calibration, peer lift, novelty, and cost terms independently.
- Measure decision latency and memory growth.
- Evaluate on held-out seeds and publish raw benchmark data.

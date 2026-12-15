# Variance-aware arm-local reset experiment

## Status

Research-only. This experiment does not change NOVARA's production engine,
default policy, persistence schema, or public API.

## Method

The policy wraps the legacy NOVARA benchmark policy with a per-arm,
two-sided Page-Hinkley-style cumulative detector. Rewards must be bounded
to [0, 1]. The detector uses a conservative fixed threshold (delta=0.05,
threshold=18, minimum 30 observations) to reduce alarms caused by ordinary
Bernoulli reward variance. These parameters are fixed before the benchmark
and are not tuned against its results.

When an alarm occurs, only the selected arm's NOVARA statistics and detector
state are reset. Statistics and detector state for every other arm are
preserved. The triggering reward is retained as the first observation of
the selected arm's new regime. The engine's context-wide trial count remains
cumulative.

## Evaluation

Run:

~~~bash
python -m unittest discover -s tests -v
python -m benchmarks.local_reset --seeds 100 --horizon 2000
~~~

The benchmark compares the experimental policy with legacy NOVARA using
matched reward seeds over all eight existing synthetic scenarios. It writes
per-seed raw results, policy summaries, and paired regret differences with
95% normal-approximation confidence intervals. Positive paired differences
mean the experimental policy is worse.

## Limitations

The threshold is a heuristic false-alarm control, not a formal guarantee.
The detector is evaluated only on bounded synthetic rewards and can miss
small or gradual changes. Per-arm feedback is sparse when an arm is rarely
selected. Pseudo-regret results are simulator-specific and do not establish
causal validity or real-world superiority.

Do not merge unless stationary false alarms are acceptably low and matched
non-stationary regret improves without unacceptable regressions. Report the
exact commit, seed count, and horizon.

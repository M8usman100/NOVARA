# Conservative arm-local CUSUM experiment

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

The threshold is a conservative heuristic, not a variance estimator or a formal false-alarm guarantee.
The detector is evaluated only on bounded synthetic rewards and can miss
small or gradual changes. Per-arm feedback is sparse when an arm is rarely
selected. Pseudo-regret results are simulator-specific and do not establish
causal validity or real-world superiority.

## Initial benchmark result\n\nOn commit `73b56d872c777b0fce24aa4eaec868ae093669f9`, 100 matched seeds and horizon 2,000:\n\n| Scenario | Legacy regret | Local-reset regret | Paired difference (95% CI) |\n|---|---:|---:|---:|\n| Stationary | 29.70 | 29.70 | 0.00 |\n| Drifting | 71.74 | 72.27 | +0.53 (-0.28, +1.34) |\n| Abrupt shift | 79.35 | 47.30 | -32.05 (-40.25, -23.84) |\n| Rotating best | 165.67 | 147.29 | -18.38 (-28.30, -8.46) |\n| Close gap | 50.15 | 50.15 | 0.00 |\n| 20 arms | 142.23 | 142.23 | 0.00 |\n| Continuous Beta | 30.14 | 30.14 | 0.00 |\n| Beta mixture | 30.36 | 30.36 | 0.00 |\n\nThe detector fired in 0/100 stationary seeds, 0/100 close-gap seeds, 0/100\n20-arm seeds, and 0/100 Beta/Beta-mixture seeds. It improved abrupt-shift and\nrotating-best regret with paired intervals below zero. Drifting regret was\nslightly higher, but its paired interval includes zero. This is synthetic\nbenchmark evidence only, not proof of general or causal performance.\n\nDo not make this the default policy without further evaluation. Report the\nexact commit, seed count, and horizon.

# Adaptive change-detection experiment

## Status

Research-only benchmark. This module does not alter the production engine,
its defaults, persistence format, or public API.

## Mechanism

The experiment wraps legacy NOVARA with a two-sided, per-arm Page-Hinkley-style
detector. It observes only rewards returned for the selected arm. Once an
arm has at least 20 observations, upward and downward cumulative deviations
are updated against that arm's prior running mean. An alarm resets the
experimental NOVARA engine and all detector state; the triggering observation
is retained as the first observation in the new model.

Initial fixed settings are delta=0.02, threshold=5.0, and minimum observations=20.
They are deliberately fixed for the first comparison rather than tuned against
the held-out benchmark results.

## Evaluation

Run:

~~~bash
python -m unittest discover -s tests -v
python -m benchmarks.change_detection --seeds 100 --horizon 2000
~~~

The runner compares legacy NOVARA with the change-detection wrapper using
matched seeds across the existing eight synthetic scenarios. It writes:
- Per-seed raw results, including cumulative pseudo-regret, alarm count, and
  first alarm step.
- Per-policy summaries with mean regret, normal-approximation 95% confidence
  intervals, and alarm frequency.
- Matched-seed regret differences (change detection minus legacy) with
  95% confidence intervals. Positive values mean change detection is worse.

The simulator's true reward means are not passed to either policy. The full
GitHub Actions benchmark workflow runs 100 seeds at horizon 2,000 and uploads
all three CSV outputs.

## Interpretation limits

This is a preliminary detector, not a production feature. Per-arm alarms can
be delayed when an arm is selected infrequently. A local arm shift triggers a
global model reset, which may discard useful observations from unaffected
arms. Page-Hinkley-style thresholds are sensitive to reward variance and
observation frequency. Alarm counts on stationary scenarios are therefore
required to assess false-positive behavior.

The initial benchmark is not proof of real-world or causal performance.
Do not merge this experiment unless matched-seed regret improves on relevant
non-stationary scenarios without unacceptable stationary regret or false
alarms, and CI passes on every supported Python version. Results must be
reported with the exact commit, seed count, and horizon.

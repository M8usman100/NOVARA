# Benchmark methodology

## Purpose

This benchmark compares NOVARA with Random, Greedy, Epsilon-Greedy, and UCB1 on a small, reproducible multi-armed bandit task. It is an engineering baseline, not evidence that one policy is universally superior.

## Experimental design

- **Stationary:** five Bernoulli arms with fixed reward probabilities 0.20, 0.35, 0.50, 0.65, and 0.80.
- **Drifting:** the same five base probabilities move over time using bounded sinusoidal shifts. The best arm can change during a run.
- **Feedback:** every policy sees only the reward from the arm it selected. True reward probabilities are held by the simulator and are not passed to policy objects.
- **Prior:** NOVARA receives the same constant prediction (0.5) for every arm. It does not receive the hidden arm means.
- **Seeds:** each policy is evaluated with matching integer seeds. Separate deterministic random streams are used for policy choices and reward draws.
- **Oracle:** per-round regret is the best arm's current expected reward minus the selected arm's current expected reward. This is pseudo-regret, not realized reward difference.
- **Uncertainty:** the summary reports mean cumulative reward and pseudo-regret with normal-approximation 95% confidence intervals across independent seeds.

## Run

~~~bash
python -m unittest discover -s tests -v
python -m benchmarks.runner --seeds 100 --horizon 2000
~~~

The runner writes raw_results.csv, summary.csv, and paired_comparisons.csv under benchmark-results/. The paired file compares NOVARA's cumulative pseudo-regret with each baseline on matching seeds; negative differences favor NOVARA. Its 95% intervals are normal-approximation intervals over per-seed paired differences.

For a quick smoke test:

~~~bash
python -m benchmarks.runner --seeds 3 --horizon 100 --output-dir /tmp/novara-benchmark
~~~

## Interpretation and limitations

Lower cumulative pseudo-regret is better; higher cumulative reward is better. Confidence intervals describe variability across the tested seeds and scenarios only. They do not establish universal superiority or account for every source of model uncertainty.

This first benchmark uses only two synthetic environments, one fixed epsilon value, standard UCB1, and fixed NOVARA defaults. It does not tune hyperparameters, test statistical significance between all pairs, model costs, or evaluate real-world data. The drifting environment is not a formal non-stationary benchmark suite. Results must be reported with the exact command, commit, Python version, seed count, and horizon.

The benchmark's oracle knows the time-varying means only to calculate regret; no policy receives this information. Reward observations are Bernoulli samples, while the oracle metric uses expected rewards. This distinction is intentional.

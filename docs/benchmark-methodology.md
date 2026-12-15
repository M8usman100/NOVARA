# Benchmark methodology

## Purpose

This benchmark compares legacy deterministic NOVARA, stochastic NOVARA v2, three legacy NOVARA ablations, and Random, Greedy, Epsilon-Greedy, and UCB1. It separates two development environments from six held-out configurations. Held-out scenarios are evaluated without changing policy weights or hyperparameters.

## Previously reported development scenarios

- **Stationary:** five Bernoulli arms with fixed reward probabilities 0.20, 0.35, 0.50, 0.65, and 0.80.
- **Smooth drift:** the same five base probabilities move over time using bounded sinusoidal shifts.

## Held-out evaluation scenarios

- **Close-gap stationary:** five arms with probabilities 0.46, 0.48, 0.50, 0.52, and 0.54. This reduces the gap between the best and neighboring arms.
- **Abrupt shift:** five arms begin at 0.15, 0.25, 0.40, 0.60, and 0.80, then reverse their ranking halfway through the horizon.
- **Rotating best arm:** five arms rotate through the same reward levels every quarter of the horizon, requiring adaptation to repeated changes.
- **Twenty-arm stationary:** twenty arms span probabilities from 0.15 to 0.80, testing a larger action set.
- **Continuous Beta rewards:** five arms have means 0.20, 0.35, 0.50, 0.65, and 0.80. Rewards are sampled from bounded Beta distributions rather than Bernoulli distributions.
- **Beta-mixture rewards:** the same five arm means use a mixture of concentrated and broad Beta distributions. Both mixture components preserve each arm's mean while changing reward variance.

## Controls and metrics

- **Feedback:** each policy sees only the reward from the arm it selected. True expected rewards are held by the simulator and are not passed to policy objects.
- **Prior:** both NOVARA versions and legacy ablations receive the same constant prediction (0.5) for every arm. They do not receive hidden arm means.
- **NOVARA v2:** the softmax strategy uses a 10% uniform probability floor across all feasible arms and converts the full legacy engine scores—including observational peer lift—into a stable softmax distribution. The experimental greedy-mixture strategy assigns the same uniform floor and allocates the remaining probability mass to the highest-scoring action(s), splitting it across exact ties. Both strategies receive only selected-arm rewards. Peer lift is observational and may be selection-biased.
- **Paired comparisons:** the runner reports matched-seed regret differences against both legacy NOVARA and NOVARA v2.
- **Peer lift:** each observed feasible action is compared against the mean reward of the other observed feasible actions; the action itself is excluded from its peer baseline.
- **Ablations:** `novara_no_exploration` sets exploration to zero; `novara_no_peer_lift` sets peer weight to zero; `novara_no_novelty` sets novelty weight to zero. All remaining defaults are unchanged.
- **Hyperparameters:** all policy settings remain fixed across development and held-out scenarios. No tuning is performed on held-out results.
- **Seeds:** each policy is evaluated with matching integer seeds. Separate deterministic random streams are used for policy choices and reward draws.
- **Oracle:** per-round pseudo-regret is the best arm's current expected reward minus the selected arm's current expected reward. It is not realized reward difference.
- **Uncertainty:** summaries report mean cumulative reward and pseudo-regret with normal-approximation 95% confidence intervals across independent seeds. Paired comparisons use matched seed-level differences.

## Run

~~~bash
python -m unittest discover -s tests -v
python -m benchmarks.runner --seeds 100 --horizon 2000
~~~

The runner writes `raw_results.csv`, `summary.csv`, and `paired_comparisons.csv` under `benchmark-results/`.

## Interpretation and limitations

Lower cumulative pseudo-regret is better; higher cumulative reward is better. The six held-out scenarios test a broader but still synthetic set of conditions, including continuous and variance-mixture reward distributions. They do not establish generalization to real-world tasks. The 20-arm case is stationary; the rotating-best case is non-stationary.

This remains a small simulator suite with Bernoulli and bounded Beta-family rewards, one epsilon value, standard UCB1, fixed NOVARA defaults, and normal-approximation intervals. NOVARA v2's support floor is a fixed heuristic and does not imply optimality or a formal regret guarantee. It does not test correlated arms, delayed or missing feedback, adversarial rewards, cost-sensitive decisions, or formal regret guarantees. A separate initial replay pilot on real logged fashion clicks is documented in [open-bandit.md](open-bandit.md); that pilot is position-stratified and context-free, and is too small to rank policies. Multiple pairwise comparisons are exploratory and are not corrected for multiplicity. Ablations do not prove causal component effects.

The oracle knows expected rewards only to calculate regret. No policy receives this information. Reward observations are Bernoulli or Beta-distributed samples, while pseudo-regret uses expected rewards. Results must be reported with the exact commit, Python version, seed count, and horizon.

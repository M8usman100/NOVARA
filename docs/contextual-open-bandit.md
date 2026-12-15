# Contextual NOVARA evaluation on Open Bandit Dataset slices

## Objective

This phase adds shared contextual reward learning and off-policy evaluation (OPE) on selected slices of the Open Bandit Dataset. The official archive contains approximately 26 million logged impressions; each run below processes a configured subset, not the entire archive.

The dataset includes user features, item features, user-item affinity signals, click outcomes, and logging propensities. The complete archive is linked from the [ZOZO Research data release page](https://research.zozo.com/data.html). The dataset is released under CC BY 4.0; cite the dataset paper when using it.

## Method

The workflow streams the official ZIP without extracting the full archive.

1. Train a lightweight online logistic reward model on the first 500,000 rows of the uniformly-random `random/all` campaign.
2. Use the following 500,000 rows from `random/all` as a chronological holdout.
3. Evaluate separately on the first 500,000 rows of `bts/all`, whose logging propensities are non-uniform.
4. Use the 80-item catalogue and per-event user features, item context, position, and logged user-item affinity for each candidate item.
5. Compare Random, contextual Greedy, contextual Epsilon-Greedy, and contextual NOVARA.
6. Calculate IPS, SNIPS, doubly robust (DR), direct-method, clipped IPS/SNIPS, effective sample size, support rate, and maximum importance weight.

The contextual reward model shares weights across users and items. It uses categorical user features, item ID and item attributes, position, user-item affinity, and two user/item categorical interactions. It is a compact, dependency-free research baseline, not a claim of state-of-the-art recommendation quality.

The NOVARA v2 evaluation uses a probability-producing policy over the learned per-position action statistics. It combines the engine's calibrated prediction, uncertainty bonus, peer-relative lift, novelty, and cost penalty through a numerically stable softmax, then mixes in a uniform exploration floor (10% by default). Peer lift is observational and can be selection-biased; retaining it matches the legacy score but does not make it causal. The constructor requires a floor in `[1e-12, 1]` to preserve non-zero support within floating-point precision. The probability floor is important for off-policy support; it does not by itself guarantee low-variance estimates when the logging policy assigns tiny propensities.

The stochastic policy uses the same score components as the legacy engine, including peer-relative lift, before converting scores into probabilities. Peer lift is observational and can amplify exposure and selection bias; it is not a causal-effect estimate, so results must be evaluated for sensitivity to this component. The legacy deterministic `choose()` API remains available for compatibility. Use `AdaptivePolicy.distribution()` when exact action probabilities are required, and `AdaptivePolicy.sample()` when selecting an action online; the returned result includes the selected action's probability.

## OPE definitions

For a logged event with context (x), logged action (a), reward (r), and logging propensity (p(a|x)), let target policy probability be (pi(a|x)), and let (hat q(x,a)) be the reward-model prediction.

- IPS: average of (pi(a|x)r/p(a|x)).
- SNIPS: sum of IPS reward contributions divided by the sum of importance weights.
- DR: average of (sum_{a'}pi(a'|x)hat q(x,a') + pi(a|x)(r-hat q(x,a))/p(a|x)).
- Clipped IPS/SNIPS: same estimators after capping each importance weight at 20.

The evaluator validates every propensity as finite and in (0, 1]. It does not assume uniform logging and does not use rejection sampling for the BTS split.

## Temporal uncertainty estimation

The evaluator now calculates 95% percentile intervals with a deterministic temporal block bootstrap:

- Consecutive impressions are grouped into non-overlapping blocks of 1,000 rows by default.
- Each bootstrap replicate resamples whole blocks, preserving within-block temporal dependence.
- DR, IPS, and SNIPS receive block-bootstrap intervals when at least two blocks are available. With fewer than two blocks, interval fields are undefined (`null` in JSON and blank in CSV), rather than reporting a misleading zero-width interval.
- NOVARA-minus-Random and NOVARA-minus-Greedy DR differences receive paired block-bootstrap intervals using the same resampled time blocks for both policies.
- The NOVARA v2 policy requires an exploration floor of at least `1e-12` and assigns at least `exploration_floor / number_of_feasible_actions` probability to each feasible action.
- Defaults are 2,000 replicates. If a dataset split yields fewer than two blocks, block-bootstrap intervals are reported as undefined. Metadata records both requested and actually processed row counts. The block size and replicate count can be changed with `--block-size` and `--bootstrap-replicates`.

This addresses local serial dependence at the selected block length. It does not account for repeated-user clustering because the released event fields used by this evaluator do not provide a stable user identifier. Results should also be checked for sensitivity to block length; a single block-size choice is not definitive.

## Reproduction

Run the GitHub Actions workflow **Full Open Bandit contextual evaluation**. Defaults are 500,000 training rows and 500,000 evaluation rows per split. The workflow downloads the official archive, streams the required CSV members, and uploads only compact CSV/JSON result files; raw data is not committed to this repository.

To run locally:

```bash
python -m benchmarks.contextual_open_bandit \
  --zip /path/to/open_bandit_dataset.zip \
  --train-rows 500000 \
  --eval-rows 500000 \
  --block-size 1000 \
  --bootstrap-replicates 2000 \
  --output open-bandit-contextual.csv
```

## Previously measured run

The first full-data workflow completed successfully in [GitHub Actions run 49390266081](https://github.com/M8usman100/novara-causal-search/actions/runs/49390266081). It processed 1.5 million rows: 500,000 training rows, the next 500,000 random holdout rows, and 500,000 BTS evaluation rows.

The estimates below are click reward per impression. These are the original row-level DR normal intervals, before temporal block-bootstrap intervals were added.

| Split | Policy | DR | Row-level 95% CI | SNIPS | ESS | Max weight | Support |
|---|---|---:|---:|---:|---:|---:|---:|
| Random holdout | Random | 0.003423 | 0.003261–0.003585 | 0.003418 | 500,000 | 1.0 | 100% |
| Random holdout | Contextual Greedy | 0.003990 | 0.002454–0.005526 | 0.003924 | 6,116 | 80.0 | 1.223% |
| Random holdout | Contextual Epsilon-Greedy | 0.003933 | 0.002549–0.005318 | 0.003873 | 7,562 | 72.1 | 100% |
| Random holdout | Contextual NOVARA | 0.002470 | 0.001255–0.003685 | 0.002450 | 6,123 | 80.0 | 1.225% |
| BTS | Random | 0.003249 | 0.002676–0.003822 | 0.003255 | 35,734 | 277.8 | 100% |
| BTS | Contextual Greedy | 0.006981 | 0.005836–0.008126 | 0.006342 | 12,363 | 836.8 | 10.519% |
| BTS | Contextual Epsilon-Greedy | 0.006608 | 0.005574–0.007642 | 0.006031 | 15,173 | 754.2 | 100% |
| BTS | Contextual NOVARA | 0.008252 | 0.003833–0.012671 | 0.007815 | 333 | 7,692.3 | 6.868% |

### Interpretation of the first run

- On the chronological random holdout, NOVARA's DR estimate (0.00247) is below the random policy estimate (0.00342). This run does not support a claim that NOVARA improves click reward in this split.
- On BTS, NOVARA has the highest point estimate, but its ESS is only 333, its maximum importance weight is 7,692, and its row-level DR interval is wide and overlaps the Greedy interval. This is weak-overlap, high-variance evidence, not a reliable win.
- Deterministic Greedy and NOVARA policies have low support because only a small fraction of logged actions match their selected action. Their IPS/SNIPS estimates are consequently sensitive to a few large weights.
- The original CSV field named `matched_clicks` counted positive-reward rows where the policy assigned non-zero probability to the logged action. That is a supported-click count, not necessarily an exact action match. The evaluator now labels this field `supported_clicks`.
- The first run's row-level intervals do not account for temporal or repeated-user dependence. The new bootstrap implementation must be rerun on the dataset before its intervals can be reported.

The first report is retained as the workflow artifact `novara-contextual-open-bandit-results` for run 49390266081.

## Interpretation limits

- The target policy is fixed after training; evaluation rows are not used for model updates or parameter tuning. NOVARA v2 uses a stochastic distribution with a 10% uniform floor by default (minimum allowed floor: `1e-12`); this is a policy design choice, not a guarantee of unbiased estimates or a demonstrated reward improvement.
- IPS and SNIPS can have high variance when logging propensities are small. Always inspect ESS, maximum importance weight, and support.
- DR depends on the reward model. A low-variance estimate is not proof that the model is correctly specified.
- Temporal block bootstrap does not eliminate unmeasured confounding, model misspecification, or lack of policy overlap.
- The data is historical, anonymized fashion-e-commerce traffic. Results do not establish performance on ZEVRON, Pakistani users, or a live production system.
- The current contextual model is a research baseline. It does not establish causal validity or general superiority.

## Citation

Yuta Saito, Shunsuke Aihara, Megumi Matsutani, and Yusuke Narita. *Large-scale Open Dataset, Pipeline, and Benchmark for Bandit Algorithms*. arXiv:2008.07146 (2020). Dataset information and access: [ZOZO Research](https://research.zozo.com/data.html).


## Latest completed contextual evaluation

The current completed workflow is [run 49487001365](https://github.com/M8usman100/novara-causal-search/actions/runs/49487001365), with the matching experiment-branch run [49487291403](https://github.com/M8usman100/novara-causal-search/actions/runs/49487291403). Both processed 500,000 training rows, 500,000 chronological random-holdout rows, and 500,000 BTS rows. The artifact contains 500 temporal blocks per evaluation split and uses 2,000 bootstrap replicates.

| Split | Policy | DR | Temporal block 95% CI | ESS | Max weight |
|---|---|---:|---:|---:|---:|
| Random holdout | Random | 0.003423 | [0.003188, 0.003659] | 500,000 | 1.00 |
| Random holdout | Contextual NOVARA | 0.003438 | [0.003210, 0.003682] | 499,576 | 1.15 |
| BTS | Random | 0.003249 | [0.002585, 0.004165] | 35,734 | 277.78 |
| BTS | Contextual Greedy | 0.006981 | [0.005587, 0.008462] | 12,363 | 836.82 |
| BTS | Contextual NOVARA | 0.003308 | [0.002581, 0.004305] | 36,427 | 276.43 |

The paired temporal-block-bootstrap DR difference (NOVARA minus Random) was +0.000015 on random holdout (95% CI [+0.000007, +0.000023]) and +0.000059 on BTS (95% CI [+0.000010, +0.000126]). On BTS, NOVARA was below contextual Greedy by -0.003673 (95% CI [-0.005358, -0.001978]). The random-holdout uplift is small in absolute terms, and the marginal DR intervals overlap.

These estimates are model-dependent off-policy evaluations, not randomized online measurements. Temporal block bootstrap does not account for repeated-user clustering because a stable user identifier is unavailable in the event fields used here. Do not claim causal validity, production performance, or generalization from these results.

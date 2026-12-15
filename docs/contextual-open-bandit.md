# Contextual NOVARA evaluation on Open Bandit Dataset slices

## Objective

The initial 10,000-row replay established that the data pipeline worked, but its acceptance counts were too small for meaningful policy comparison. This phase adds shared contextual reward learning and off-policy evaluation (OPE) on a larger slice of the full Open Bandit Dataset.

The official dataset contains approximately 26 million logged impressions from ZOZOTOWN. It includes user features, item features, user-item affinity signals, click outcomes, and logging propensities. The complete archive is linked from the [ZOZO Research data release page](https://research.zozo.com/data.html). The dataset is released under CC BY 4.0; cite the dataset paper when using it.

## Method

The workflow streams the official ZIP without extracting the full archive.

1. Train a lightweight online logistic reward model on the first 500,000 rows of the uniformly-random `random/all` campaign.
2. Use the following 500,000 rows from `random/all` as a chronological holdout.
3. Evaluate separately on the first 500,000 rows of `bts/all`, whose logging propensities are non-uniform.
4. Use the 80-item catalogue and per-event user features, item context, position, and the logged user-item affinity for each candidate item.
5. Compare Random, contextual Greedy, contextual Epsilon-Greedy, and contextual NOVARA.
6. Calculate IPS, SNIPS, doubly robust (DR), direct-method, clipped IPS/SNIPS, effective sample size, support rate, and maximum importance weight.

The contextual reward model shares weights across users and items. It uses categorical user features, item ID and item attributes, position, user-item affinity, and two user/item categorical interactions. The model is intentionally a compact, dependency-free baseline, not a claim of state-of-the-art recommendation quality.

NOVARA receives the contextual reward predictions as candidate priors and adds its learned per-position action statistics, calibration, exploration, peer lift, and novelty terms. It is therefore an experimental contextual wrapper around the existing NOVARA engine; it does not change the core engine API.

## OPE definitions

For a logged event with context (x), logged action (a), reward (r), and logging propensity (p(a|x)), let the target policy probability be (pi(a|x)), and let (hat q(x,a)) be the reward-model prediction.

- IPS: average of (pi(a|x)r/p(a|x)).
- SNIPS: sum of the IPS reward contributions divided by the sum of importance weights.
- DR: average of (sum_{a'}pi(a'|x)hat q(x,a') + pi(a|x)(r-hat q(x,a))/p(a|x)).
- Clipped IPS/SNIPS: same estimators after capping each importance weight at 20.

The evaluator validates every propensity as finite and in (0, 1]. It does not assume uniform logging and does not use rejection sampling for the BTS split.

## Reproduction

Run the GitHub Actions workflow **Full Open Bandit contextual evaluation**. Defaults are 500,000 training rows and 500,000 evaluation rows per split. The workflow downloads the official archive, streams the required CSV members, and uploads only the compact CSV/JSON result files; raw data is not committed to this repository.

To run locally:

```bash
python -m benchmarks.contextual_open_bandit \
  --zip /path/to/open_bandit_dataset.zip \
  --train-rows 500000 \
  --eval-rows 500000 \
  --output open-bandit-contextual.csv
```

## Interpretation limits

- The evaluation uses a fixed target policy learned from the random-logging training slice; evaluation rows are not used for model updates or parameter tuning.
- IPS and SNIPS can have high variance when logging propensities are small. Always inspect effective sample size and maximum importance weight.
- DR depends on the reward model. A low-variance estimate is not proof that the model is correctly specified.
- The reported normal confidence intervals are row-level approximations. They do not account for repeated-user, temporal, or other cluster dependence.
- The data is historical, anonymized fashion-e-commerce traffic. Results do not establish performance on ZEVRON, Pakistani users, or a live production system.
- The current contextual model is a research baseline. It does not establish causal validity or general superiority.

## Measured run (2026-12-14)

The full archive download and evaluation workflow completed successfully in [GitHub Actions run 49390266081](https://github.com/M8usman100/novara-causal-search/actions/runs/49390266081). The archive contains approximately 26 million impressions, but this run processed a 1.5-million-row slice: 500,000 random-logging training rows, the next 500,000 random holdout rows, and 500,000 BTS evaluation rows. It is not an evaluation over all 26 million rows.

The following estimates are click reward per impression. ESS is effective sample size; support is the fraction of logged rows on which the target policy assigns positive probability to the logged action.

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

### Interpretation

- On the chronological random holdout, NOVARA's DR estimate (0.00247) is below the random policy estimate (0.00342). This run does not support a claim that NOVARA improves click reward in this split.
- On BTS, NOVARA has the highest point estimate, but its ESS is only 333, its maximum importance weight is 7,692, and its row-level DR interval is wide and overlaps the Greedy interval. This is weak-overlap, high-variance evidence, not a reliable win.
- Deterministic Greedy and NOVARA policies have low support because only a small fraction of logged actions match their selected action. IPS/SNIPS estimates on these rows are consequently sensitive to a few large weights.
- The reported intervals are row-level normal approximations and do not account for repeated-user or temporal clustering. They should not be interpreted as definitive inferential intervals.
- The evaluation is a fixed-policy offline estimate on selected slices of historical fashion e-commerce traffic. It does not demonstrate causal validity, live performance, or generalization to other markets.

The compact CSV/JSON report is retained as the workflow artifact `novara-contextual-open-bandit-results` for run 49390266081.


## Citation

Yuta Saito, Shunsuke Aihara, Megumi Matsutani, and Yusuke Narita. *Large-scale Open Dataset, Pipeline, and Benchmark for Bandit Algorithms*. arXiv:2008.07146 (2020). Dataset information and access: [ZOZO Research](https://research.zozo.com/data.html).

## Measured run (2026-12-14)

The full archive download and evaluation workflow completed successfully in [GitHub Actions run 49390266081](https://github.com/M8usman100/novara-causal-search/actions/runs/49390266081). The archive contains approximately 26 million impressions, but this run processed a 1.5-million-row slice: 500,000 random-logging training rows, the next 500,000 random holdout rows, and 500,000 BTS evaluation rows. It is not an evaluation over all 26 million rows.

The following estimates are click reward per impression. ESS is effective sample size; support is the fraction of logged rows on which the target policy assigns positive probability to the logged action.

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

### Interpretation

- On the chronological random holdout, NOVARA's DR estimate (0.00247) is below the random policy estimate (0.00342). This run does not support a claim that NOVARA improves click reward in this split.
- On BTS, NOVARA has the highest point estimate, but its ESS is only 333, its maximum importance weight is 7,692, and its row-level DR interval is wide and overlaps the Greedy interval. This is weak-overlap, high-variance evidence, not a reliable win.
- Deterministic Greedy and NOVARA policies have low support because only a small fraction of logged actions match their selected action. IPS/SNIPS estimates on these rows are consequently sensitive to a few large weights.
- The reported intervals are row-level normal approximations and do not account for repeated-user or temporal clustering. They should not be interpreted as definitive inferential intervals.
- The evaluation is a fixed-policy offline estimate on selected slices of historical fashion e-commerce traffic. It does not demonstrate causal validity, live performance, or generalization to other markets.

The compact CSV/JSON report is retained as the workflow artifact `novara-contextual-open-bandit-results` for run 49390266081.

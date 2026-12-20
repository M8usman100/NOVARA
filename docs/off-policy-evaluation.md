# Logged off-policy evaluation

NOVARA records the selected action's exact behavior propensity and the complete candidate snapshot for each new search decision. This module uses those logs to estimate two static baselines:

- `bm25_top`: select the candidate with the highest initial BM25-derived predicted relevance (ties are split uniformly).
- `uniform`: select uniformly from the logged candidate set.

The evaluator reports inverse-propensity scoring (IPS), self-normalized IPS (SNIPS), effective sample size (ESS), target-policy support rate, importance-weight clipping, valid bootstrap replicate fraction, and query-context-clustered confidence intervals. Pending decisions and legacy decisions without candidate snapshots or propensities are counted and skipped.

## Run

```bash
python -m novara_research off-policy --learning-db data/learning.sqlite3
```

A comparison passes only when there are at least 10 unique query contexts, ESS is at least 20, at least 90% of cluster-bootstrap replicates have target-policy support, and the lower clustered 95% confidence bound for NOVARA's observed reward minus the target baseline's SNIPS estimate is positive. These thresholds can be changed explicitly on the command line. Passing is evidence for the logged task and context distribution, not permission for automatic adoption.

## Assumptions and limits

- Logged propensities are exact and refer to the candidate set stored with that decision.
- Reward is an immediate, consistently defined 0–1 relevance label.
- The target policy is evaluated on the logged context distribution; actions do not change future contexts.
- IPS/SNIPS can have high variance. Inspect ESS and maximum importance weight; clipping reduces variance but introduces bias; any clipped estimate is therefore blocked from passing the comparison gate.
- Bootstrap resampling is clustered by pseudonymous query context. Few distinct queries cannot support a reliable confidence interval.
- The evaluator compares static BM25-top and uniform baselines. It does not estimate long-term causal effects, source truth, or a new NOVARA parameter configuration.
- No parameter or code change is adopted automatically.

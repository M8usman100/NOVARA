# Feedback-driven search learning benchmark

The synthetic benchmark measures whether NOVARA can learn source relevance from explicit feedback when the initial BM25 ranking is deliberately misleading.

## Environment

- Source A: BM25 score 0.90, reward probability 0.20.
- Source B: BM25 score 0.60, reward probability 0.85.
- Source C: BM25 score 0.30, reward probability 0.60.

NOVARA sees the BM25 scores and receives only the sampled 0/1 reward for the source it selected. The reward probabilities are benchmark ground truth and are not provided to the learner. Results are compared against always choosing the top BM25 source and uniform random selection. Paired seeds use common reward uniforms to reduce comparison noise.

## Run

```bash
python -m benchmarks.search_learning --seeds 20 --horizon 200 --output search-learning-results.json
```

The report includes per-seed average reward, 95% confidence intervals, paired differences, first/last-quarter learning curves, and a promotion eligibility flag. A positive result demonstrates adaptation on this synthetic task only; it does not establish relevance quality on live web search. The benchmark never changes production parameters automatically.

## Interpretation

- `selection_probability` is the probability of selecting the chosen action under the policy, not a relevance confidence.
- BM25 score is only the initial prior.
- Rewards are explicit observations; the learner does not infer source truth.
- Promotion eligibility requires the lower paired 95% confidence bounds to be above zero against both baselines. Human review is still required.

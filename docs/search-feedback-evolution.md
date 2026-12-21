# Search-feedback policy evolution

`novara evolve-search` proposes bounded changes to the search-feedback policy using only decisions with explicit observed rewards, candidate snapshots, propensities and versioned policy-state snapshots.

## Protocol

1. Read completed decisions from the SQLite learning database. Pending decisions and legacy rows without policy-state snapshots are excluded.
2. Split by decision time. A query context is assigned wholly to development or holdout; contexts spanning the cutoff are excluded to prevent query leakage.
3. Generate a deterministic one-parameter-at-a-time candidate set around the baseline engine weights and softmax temperature. The positive exploration floor remains fixed.
4. Rank configurations on development contexts using SNIPS, subject to target-support and effective-sample-size requirements.
5. Freeze the top development configuration. Compare it once with the baseline on the untouched chronological holdout using paired query-context bootstrap intervals.
6. Mark a proposal eligible only when the candidate-minus-baseline SNIPS 95% interval is strictly positive, both policies meet the ESS and support requirements, and the minimum holdout-context count is met.

The holdout is never used to tune candidate parameters. Cross-cutoff query contexts are discarded rather than split across development and holdout. No importance-weight clipping is used for promotion because clipping introduces bias.

## Run

```bash
python -m novara_research.cli evolve-search \
  --learning-db novara-learning.sqlite3 \
  --development-fraction 0.7 \
  --min-contexts 10 \
  --min-ess 20 \
  --bootstrap-samples 1000 \
  --seed 0
```

The command selects the most recent bounded decision window (up to `--limit`) before splitting it chronologically. The report includes the development ranking, selected configuration, paired holdout estimate, confidence interval, support/ESS diagnostics, and an eligibility decision. It is always a proposal. It does not alter the active policy, write engine defaults, or merge code.

## Limitations

- This is one-step contextual-bandit evaluation. It does not estimate long-term effects of changing a learning policy whose future state would evolve differently.
- It requires enough real, independently labelled search-feedback contexts. Synthetic fixtures test the implementation but are not evidence of real-world performance.
- IPS/SNIPS estimates rely on accurate logged propensities, candidate snapshots and policy-state snapshots. Bad logging invalidates the result.
- Query contexts are pseudonymized identifiers. Do not store sensitive search queries.
- A statistically eligible proposal still requires a new independent evaluation and human review before adoption.

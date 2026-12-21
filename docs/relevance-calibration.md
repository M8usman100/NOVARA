# Relevance calibration audit

NOVARA stores the pre-selection relevance prediction and the later explicit 0–1 feedback for each completed decision. The calibration audit compares those values without treating feedback as verified truth.

Run:

```bash
python -m novara_research.cli calibration-report \
  --learning-db novara-learning.sqlite3 \
  --limit 100000 \
  --bins 10 \
  --bootstrap-samples 1000 \
  --seed 0
```

The command selects the newest bounded decision window, then reports:

- Brier score and mean absolute error between predicted relevance and explicit feedback.
- Mean prediction versus observed feedback rate.
- Fixed-width reliability bins, expected calibration error (ECE), and maximum calibration error.
- A 95% percentile interval for the Brier score using query-context-clustered bootstrap resampling.

Predictions and rewards must both be finite values in [0, 1]. Pending and incomplete records are excluded. The bootstrap interval is omitted when fewer than two independent query contexts are present.

Interpretation limits:

- This is a descriptive audit of feedback labels, not a causal policy evaluation.
- Explicit relevance feedback may be noisy, inconsistent, or biased by who supplied it.
- A low Brier score does not establish factual accuracy, source independence, or downstream task success.
- ECE depends on the selected bin count and sample size; always inspect per-bin counts and gaps.
- Do not compare reports with different feedback rubrics or label populations as if they were the same benchmark.

Use this report as a diagnostic baseline before proposing policy changes. It does not alter the active policy or promote any configuration.

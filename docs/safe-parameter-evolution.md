# Safe parameter evolution

NOVARA's first evolution layer searches declarative engine parameters, not source code. It generates a bounded one-parameter-at-a-time candidate set around the current engine configuration. Candidate selection uses the two development scenarios only. The selected candidate and baseline are then compared on six held-out synthetic scenarios using identical pre-generated per-arm reward outcomes for paired seeds.

A proposal is promotion-eligible only when the aggregate paired 95% confidence interval for regret improvement is strictly positive and every held-out scenario stays within a predeclared non-inferiority margin. This is a conservative research gate, not a guarantee of generalization. The report is always a proposal: it requires human approval and never changes production defaults or executes generated code.

Run a small deterministic experiment with `python -m benchmarks.evolution --seeds 20 --horizon 500 --output evolution-results.json`. Increase seeds and horizon for serious evaluation. Do not use held-out results to tune candidate parameters; any changed candidate-generation or scoring procedure requires a new frozen evaluation protocol and fresh holdout data.

The evaluator reuses the repository's synthetic bandit scenarios. It does not learn from external search evidence yet, does not evaluate BM25 retrieval, and does not establish causal effects or real-world readiness.


## Measured proposal (2026-12-20)

The full CI experiment used 20 seeds per split and a 500-step horizon. Development selection chose peer_weight=0.5 (baseline 0.25); the other three weights remained at baseline. Aggregate mean regret improvement across six held-out scenarios was 0.443, but the seed-clustered Student-t 95% CI was [-2.545, 3.432]. The aggregate lower bound was not positive.

The candidate also failed per-scenario non-inferiority. Abrupt-shift mean improvement was -9.793 (95% CI [-26.677, 7.092]) and rotating-best mean improvement was -18.900 (95% CI [-29.677, -8.123]); both breached the allowed degradation bound on the lower confidence limit. Gains on the 20-arm and both Beta-reward scenarios did not compensate for these regressions.

**Result: not promotion-eligible.** The baseline remains unchanged. The experiment's safety gate correctly blocks a candidate that looks slightly better on average but has substantial scenario-specific regressions and no statistically supported aggregate improvement.

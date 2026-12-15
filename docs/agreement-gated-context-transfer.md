# Agreement-gated context transfer experiment

## Motivation

The hierarchical transfer experiment in PR #9 demonstrated that explicit
context grouping can help when contexts are similar, but can cause severe
negative transfer when grouped contexts have opposing action rankings.

## Gate

This research-only policy requires callers to explicitly declare recipient
contexts. Other contexts in the same caller-declared group act only as donors
and never receive transferred estimates. Each recipient needs at least two
donor contexts in its group. Each donor must have at least the configured minimum number of observations
for every candidate action (not merely in total) and independently rank the
same action first by at least the configured empirical reward margin. Only agreeing donors contribute to the pooled ranking, which must also agree
and clear that margin. Otherwise, the wrapper delegates unchanged
to the legacy NOVARA engine.

When the gate opens, the pooled empirical means adjust supplied candidate
predictions with a capped weight. The weight decreases as local evidence
accumulates. Rewards must be in [0, 1].

## Limitations

Agreement among donors is evidence of consistency, not proof that an unseen
target context is similar. Two or more donors can share the same bias, and
distribution shift can still cause negative transfer. The gate is not a
statistical confidence bound, causal estimator, or formal safety guarantee.
The implementation is isolated from production defaults and persistence.

## Validation

Run:

```bash
python -m unittest discover -s tests -v
python -m benchmarks.agreement_gated_transfer --seeds 100 --horizon 3000
```

The matched-seed benchmark covers agreeing donors, opposing donors, unrelated
groups, and a deliberately misleading-consensus case where two donors agree
but the target has the opposite optimal action. This last case is expected to
expose residual negative transfer: donor agreement cannot establish target
similarity. Review paired regret differences and confidence intervals.
Do not merge based only on a passing workflow; require independent review and
evidence that the gate blocks adversarial negative transfer.

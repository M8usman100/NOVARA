# Context-transfer research: evaluation and decision

Status: **not approved for the default engine or production use**.

This document records the current evidence from research pull requests #9,
#10, #11 and adversarial benchmark PR #18. None of these changes is part of
the stable `main` engine. Context transfer remains an optional research
direction, not a validated NOVARA capability.

## Summary decision

Do not merge or enable context transfer in the default policy. The experiments
show that donor agreement can improve performance when contexts genuinely
share a reward structure, but it cannot establish that similarity. When donors
share a systematic bias or the target changes independently, transfer can
materially increase regret.

The stable engine remains the fallback. No context-transfer state, API, or
persistence schema is added to `main`.

## Evidence

### PR #9: hierarchical context transfer

- Similar-context scenario: regret difference -26.299 versus legacy.
- Unrelated-context scenario: no meaningful change.
- Incorrectly grouped contexts: regret difference +651.707.
- Decision: reject. The negative-transfer failure is too large to accept.

### PR #10: agreement-gated transfer

- Similar donor contexts: mean regret difference -2.191; 79/100 seeds improved
  and 21/100 tied.
- Opposing or unrelated donors: observed fallback to legacy behavior.
- This gate does not establish that agreeing donors are relevant to the target.
- Decision: do not merge; require adversarial evaluation.

### PR #11: target-evidence-first transfer veto

- Matching donors: regret difference -0.077; 95% CI [-0.166, +0.012].
- Misleading or opposing donors: no observed change.
- Target-only shift: regret difference +3.563; 95% CI [-3.189, +10.315].
- Decision: inconclusive. The available evidence does not establish a reliable
  improvement.

### PR #18: adversarial stress test of PR #10

Configuration: 300 paired seeds, 4,000 decisions per seed, five synthetic
scenarios, Bernoulli rewards. The benchmark reports paired mean regret
difference (gated minus legacy) and descriptive 95% normal-approximation
intervals. Positive values indicate worse regret under transfer.

| Scenario | Mean difference | 95% interval | Interpretation |
|---|---:|---:|---|
| Aligned stationary | -3.577 | [-3.856, -3.298] | Transfer helps when donor and target rankings match |
| Correlated systematic bias | +33.938 | [+32.578, +35.299] | Donor consensus can be confidently wrong for target |
| Abrupt target reversal | +183.542 | [+177.183, +189.902] | Stale donor prior causes severe target regret |
| Donor disagreement | 0.000 | [0.000, 0.000] | Gate falls back to legacy |
| Weak donor margin | -0.523 | [-1.016, -0.030] | Small improvement in this synthetic case |

The PR #18 workflow completed successfully:
- 98 automated tests passed.
- 300 matched seeds per scenario completed.
- Raw per-trial and paired-summary CSV artifacts were uploaded.

The confidence intervals are descriptive, use a normal approximation, and are
not adjusted for multiple scenario/metric comparisons. These are synthetic
benchmarks, not evidence of real-world application performance.

## Engineering conclusion

The central limitation is not merely a threshold choice. Donor agreement is
not proof of target-context exchangeability. Multiple donors may share the
same hidden bias, and a target may change independently of its donors. A
fixed transfer weight or agreement count cannot guarantee safety against
these cases.

Accordingly:
1. Keep legacy NOVARA as the only supported decision policy.
2. Keep all transfer implementations research-only and unmerged.
3. Do not describe context transfer as completed, safe, or generally
   beneficial.
4. Revisit only with an application-specific definition of context similarity,
   target-local validation, explicit shift monitoring, and pre-registered
   non-inferiority/safety criteria.
5. Any future experiment must report target-only regret, post-shift regret,
   negative-transfer frequency and severity, plus matched-seed uncertainty.

## Reproduction

The PR #18 benchmark can be run from its experiment branch with:

```bash
python -m unittest discover -s tests -v
python -m benchmarks.agreement_gated_adversarial --seeds 300 --horizon 4000
```

Inspect both CSV outputs, not just the CI status:
- `agreement-gated-adversarial.csv`
- `agreement-gated-adversarial-paired.csv`

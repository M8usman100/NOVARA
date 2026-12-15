# Agreement-gated transfer: adversarial validation

This experiment stress-tests the research-only policy from PR #10. It does
not change NOVARA's production engine, default policy, public API, or storage.

## Cases

- **Aligned stationary:** donors and recipient share the same reward ranking.
- **Correlated systematic bias:** both donors agree, but the target's optimal
  action is the opposite. This demonstrates that donor agreement cannot prove
  target similarity.
- **Abrupt target reversal:** donors remain stationary while the recipient
  reverses its optimal action halfway through the run.
- **Weak donor margin:** donor ranking gap is below the configured transfer
  gate, so transfer should remain disabled.
- **Donor disagreement:** donors rank different actions first, so the gate
  should remain closed.

Each scenario compares the legacy engine and gated policy on matched seeds.
The benchmark reports total regret, target-only regret, and post-shift target
regret, with paired 95% normal-approximation intervals. A positive difference
means the gated policy is worse. These intervals are descriptive and are not
a multiple-comparison-adjusted confirmatory analysis.

## Run

```bash
python -m unittest discover -s tests -v
python -m benchmarks.agreement_gated_adversarial --seeds 300 --horizon 4000
```

The workflow uploads raw trial rows and paired summaries. Inspect the CSVs,
not only the workflow conclusion. A passing workflow means the code executed;
it does not mean transfer is safe or beneficial.

## Merge criteria

Do not merge the policy into production defaults. Any future merge of the
research module requires:
- no material, statistically supported regret regression in adversarial
  recipient-shift or systematic-bias cases;
- repeatable improvement in aligned cases across seeds and horizons;
- an explicit fallback when donor similarity is unknown;
- independent review of the implementation and benchmark methodology.

Agreement among donors is not evidence of statistical independence, and
repeatedly agreeing donors may share a common systematic error.

# Target-evidence-first transfer experiment

## Safety rule

This research-only wrapper never transfers into a target context until the
target has at least 20 observations for every candidate action, independently
ranks a winner by the configured margin, and that winner agrees with at least
two independently eligible donor contexts. Donors also need balanced evidence
for every candidate. Conflicting or insufficient evidence closes the gate and
delegates to unchanged NOVARA behavior.

The target's own empirical means are the prediction baseline. Donor means can
only make a small adjustment (maximum weight 0.10), and that weight decays as
target-local evidence accumulates. Recipient contexts are excluded as donors.
Rewards must be in [0, 1].

## Limitations

This is a conservative heuristic, not a statistical confidence guarantee.
A target can change after accumulating evidence; the local learner must detect
that change through subsequent observations. Donor agreement cannot establish
target similarity. The experiment does not modify the production engine,
default policy, persistence, or public API.

## Reproduction

```bash
python -m unittest discover -s tests -v
python -m benchmarks.target_evidence_transfer --seeds 100 --horizon 3000
```

The matched-seed benchmark covers matching contexts, deliberately misleading
donor consensus, opposing donors, and a target-only shift. Review paired
regret differences and confidence intervals; a passing workflow alone is not
evidence of generalization.

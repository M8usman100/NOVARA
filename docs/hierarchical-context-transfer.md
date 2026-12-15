# Hierarchical context-transfer experiment

## Hypothesis

A new context may benefit from observations in another context when both belong
to a genuinely similar group. Unrelated contexts must remain isolated. Sharing
can also cause negative transfer when contexts are grouped incorrectly or
their reward relationships diverge.

## Design

The research-only `HierarchicalContextPolicy` wraps the existing NOVARA engine.
The caller explicitly assigns each context to a group; this experiment does
not infer similarity. For each candidate action, the policy computes a pooled
mean from *other contexts in the same group*, excluding the current context.
That leave-one-context-out mean is blended into the supplied prediction. The
sharing weight decreases as the current context accumulates local observations.

The baseline and experimental policy use identical NOVARA scoring and seeded
reward streams. The experiment evaluates three synthetic cases:

- Similar contexts share a group and have matching action rewards.
- Unrelated contexts have separate groups and must not transfer evidence.
- Negative transfer deliberately groups contexts with opposing reward rankings.

This is a heuristic empirical prior, not a causal estimator, automatic context
similarity model, or production feature. Incorrect group assignments can hurt
performance. The policy is isolated from the default engine and persistence.

## Reproduction

```bash
python -m unittest discover -s tests -v
python -m benchmarks.hierarchical_transfer --seeds 100 --horizon 3000
```

The benchmark writes per-seed regret and paired differences with 95%
normal-approximation intervals. Synthetic results do not establish real-world
generalization or universal superiority. Do not merge into the default policy
unless independent evaluations show reliable benefit without unacceptable
negative transfer.

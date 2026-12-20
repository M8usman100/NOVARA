# Target-first evidence consensus audit

NOVARA can audit an explicit EvidenceAssessment without treating source count as truth. The audit separates records captured for the target query from records captured under other query IDs.

Run:

```bash
python -m novara_research consensus ASSESSMENT_ID --target-query-id TARGET_QUERY_ID --db data/evidence.sqlite3 --min-target-sources 2
```

The report includes raw record counts, distinct host counts, exact-content cluster counts, and conservative effective source units. Effective units are the maximum number of one-to-one host/content pairs: each hostname and each normalized-content fingerprint can contribute to at most one unit. This is stricter than taking the minimum of the two distinct counts because the observed host/content pairings may not support that many non-reused pairs. Donor content already present in target-local evidence is excluded from donor corroboration. This reduces inflation from one host publishing many records, multiple hosts repeating identical content, or donors merely copying target evidence. It is a heuristic, not proof that publishers are independent; it does not detect paraphrased syndication or shared ownership.

## Transfer guard

- Target-local evidence determines target_status; donor records never change that status.
- Donor-only agreement cannot replace missing target evidence.
- Any target-local contradiction or mixed target evidence vetoes donor transfer.
- Donor support is eligible only as secondary corroboration when target-local evidence independently meets the support threshold and donor evidence also meets it.
- Concentrated donor support is flagged when raw donor record count exceeds effective source units.

This is an audit gate, not an automatic truth detector or a live context-transfer policy. Assessments must be explicit and evidence-linked. A reviewer still decides whether each item genuinely supports or contradicts the claim. The report does not prove causality, source independence, factual accuracy, or general safety of transfer.

The stable NOVARA decision policy does not consume donor evidence. Context transfer remains disabled by default and requires separate adversarial benchmarks before any policy integration.

# Evidence research workspace

EvidenceResearchWorkspace composes search acquisition, atomic evidence ingestion, BM25 retrieval and explicit claim review. acquire() validates a provider response, persists all results in one SQLite transaction and refreshes the retrieval snapshot. search() returns ranked evidence with provenance and per-term score explanations. review_claim() records a caller-authored assessment with explicit supporting and contradicting evidence IDs.

No claim is automatically verified. Assessment method, status, evidence roles and optional confidence must be supplied by the caller. Confidence is not inferred from BM25 scores. Conflicting records are preserved independently. The workspace never fetches result URLs or executes retrieved content.

Batch persistence ensures a malformed late result or duplicate ID cannot leave a partially ingested search response. The store remains append-only; evidence and assessments are immutable. Run python -m examples.search_research for a deterministic offline walkthrough.

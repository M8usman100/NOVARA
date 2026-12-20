# Evidence retrieval

`EvidenceRetriever` builds a refreshable in-memory BM25 index over immutable evidence records. Results include the original provenance record, total BM25 score and per-term contributions. Optional query/provider filters restrict retrieval to a query lineage or source. Call `refresh()` after appending new records; the index is a snapshot.

BM25 scores measure lexical matching only. They are not truth scores, confidence estimates, source-quality ratings or proof of corroboration. Conflicting records remain separate. No automatic claim assessment is performed; `EvidenceAssessment` remains an explicit, traceable review with supporting and contradicting evidence IDs.

`SQLiteEvidenceStore.list_records()` provides stable pagination. The retriever currently loads the complete store into memory, so larger collections require a persistent index and measured memory/latency budgets.

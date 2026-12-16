# Evidence store v1

`novara_evidence.SQLiteEvidenceStore` is a separate, append-only SQLite store for
search evidence. It does not alter the decision engine's schema or reward history.

## Example

```python
from novara_evidence import EvidenceRecord, SQLiteEvidenceStore

store = SQLiteEvidenceStore("evidence.sqlite3")
evidence_id = store.add_record(EvidenceRecord(
    query_id="query-001",
    source_id="approved-provider",
    source_type="search-api",
    source_uri="https://example.org/report",
    retrieved_at="2026-12-17T10:00:00Z",
    title="Report title",
    text="Captured source text",
    license="provider terms reference",
))
```

## Guarantees and boundaries

- Source URI, provider ID, query lineage, retrieval/publication timestamps, content,
  parser/normalizer versions, and usage-policy metadata are retained.
- Content hashes identify exact normalized title/text duplicates. Duplicate records
  from different sources are retained; they are never collapsed into one source.
- Assessments separately link supporting and contradicting evidence. No consensus
  or confidence is inferred from the number of sources.
- Evidence, assessment, and link tables reject SQL UPDATE/DELETE through database triggers; writes are append-only.
- Only HTTP(S) source URIs without embedded credentials are accepted. This is URI
  validation, not an SSRF-safe fetcher; network access is deliberately out of scope.
- Retrieved content is untrusted data. This package never executes it.
- Full-text retention must still comply with provider terms and applicable privacy
  requirements. The caller is responsible for deciding whether to store text or
  only an allowed reference/hash.

Schema version: 1. The store requires a file-backed SQLite database; `:memory:` is rejected because each operation uses a separate connection. Future schema changes require explicit migrations and tests.

# Search ingestion foundation

This phase adds a provider-independent search contract and an offline fixture provider. A provider returns typed results; the ingestor validates query lineage, provider identity, result count, HTTP(S) source URIs, timezone-aware timestamps and content size before appending each hit to the provenance-aware evidence store.

## Safety and scope

- No live network client, crawler, URL fetcher or credentials are included.
- Search content is untrusted data and is never executed or treated as instructions.
- HTTP(S) URI validation is not SSRF protection. A future network adapter needs destination/IP checks, redirect controls, timeouts, response-size limits and rate limits.
- Duplicate content from different sources is retained independently.
- Query ID, provider ID, retrieval/publication timestamps, license and usage-policy metadata are preserved.
- This layer does not infer truth, consensus, confidence or relevance.

## Provider contract

Implement SearchProvider.search(SearchRequest) -> SearchResponse. The response query ID and provider ID must match the request and configured provider. Use FixtureSearchProvider for deterministic offline replay before adding a live provider adapter.

## Limits

Requests allow 1–100 results. Default per-result limits are 100,000 text characters and 2,000 title characters. Licensing metadata is recorded but not interpreted as legal permission; callers must apply provider terms before collection and retention.

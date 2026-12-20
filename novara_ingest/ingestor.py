"""Deterministic provider contracts; external content remains untrusted data."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, Sequence
from novara_evidence import EvidenceRecord, SQLiteEvidenceStore, canonicalize_uri

@dataclass(frozen=True)
class SearchRequest:
    query_id: str
    query: str
    limit: int = 10
    def __post_init__(self):
        if not isinstance(self.query_id, str) or not self.query_id.strip(): raise ValueError("query_id must be non-empty.")
        if not isinstance(self.query, str) or not self.query.strip(): raise ValueError("query must be non-empty.")
        if isinstance(self.limit, bool) or not isinstance(self.limit, int): raise TypeError("limit must be an integer.")
        if not 1 <= self.limit <= 100: raise ValueError("limit must be between 1 and 100.")

@dataclass(frozen=True)
class SearchHit:
    uri: str
    title: str
    text: str
    published_at: str | None = None
    language: str | None = None
    license: str | None = None
    usage_policy: str | None = None
    raw_reference: str | None = None

@dataclass(frozen=True)
class SearchResponse:
    query_id: str
    provider_id: str
    retrieved_at: str
    hits: tuple[SearchHit, ...]

class SearchProvider(Protocol):
    provider_id: str
    def search(self, request: SearchRequest) -> SearchResponse: ...

class FixtureSearchProvider:
    """Offline deterministic replay provider."""
    def __init__(self, provider_id: str, responses: Sequence[SearchResponse]):
        if not isinstance(provider_id, str) or not provider_id.strip(): raise ValueError("provider_id must be non-empty.")
        self.provider_id = provider_id.strip()
        self._responses = {r.query_id: r for r in responses}
        if len(self._responses) != len(responses): raise ValueError("Fixture query IDs must be unique.")
    def search(self, request: SearchRequest) -> SearchResponse:
        try: return self._responses[request.query_id]
        except KeyError as exc: raise KeyError(f"No fixture for query_id: {request.query_id}") from exc

class EvidenceIngestor:
    """Validate provider output and append hits with query/source provenance."""
    def __init__(self, provider: SearchProvider, store: SQLiteEvidenceStore, *, max_text_chars: int = 100_000, max_title_chars: int = 2_000):
        for name, value in (("max_text_chars", max_text_chars), ("max_title_chars", max_title_chars)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1: raise ValueError(f"{name} must be a positive integer.")
        self.provider, self.store = provider, store
        self.max_text_chars, self.max_title_chars = max_text_chars, max_title_chars

    def ingest(self, request: SearchRequest) -> list[str]:
        response = self.provider.search(request)
        if not isinstance(response, SearchResponse): raise TypeError("provider must return SearchResponse.")
        if response.query_id != request.query_id: raise ValueError("response query_id does not match request.")
        provider_id = getattr(self.provider, "provider_id", None)
        if not isinstance(provider_id, str) or not provider_id.strip() or response.provider_id != provider_id: raise ValueError("response provider identity mismatch.")
        if not isinstance(response.hits, tuple): raise TypeError("response hits must be a tuple.")
        if len(response.hits) > request.limit: raise ValueError("provider returned more hits than requested.")
        self._timestamp(response.retrieved_at, "retrieved_at")
        records = []
        for hit in response.hits:
            if not isinstance(hit, SearchHit): raise TypeError("each result must be SearchHit.")
            uri = canonicalize_uri(hit.uri)
            if not isinstance(hit.title, str) or len(hit.title) > self.max_title_chars: raise ValueError("invalid or oversized title.")
            if not isinstance(hit.text, str) or len(hit.text) > self.max_text_chars: raise ValueError("invalid or oversized text.")
            if not hit.title.strip() and not hit.text.strip(): raise ValueError("hit must contain title or text.")
            if hit.published_at is not None: self._timestamp(hit.published_at, "published_at")
            records.append(EvidenceRecord(query_id=request.query_id, source_id=provider_id, source_type="search-provider", source_uri=uri, retrieved_at=response.retrieved_at, published_at=hit.published_at, title=hit.title, text=hit.text, language=hit.language, raw_reference=hit.raw_reference, license=hit.license, usage_policy=hit.usage_policy))
        return self.store.add_records(records)

    @staticmethod
    def _timestamp(value: str, name: str):
        if not isinstance(value, str): raise TypeError(f"{name} must be an ISO-8601 string.")
        try: parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc: raise ValueError(f"{name} must be valid ISO-8601.") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None: raise ValueError(f"{name} must include a timezone.")

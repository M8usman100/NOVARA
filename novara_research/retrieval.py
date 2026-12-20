"""Explainable BM25 retrieval over append-only evidence."""
from __future__ import annotations
from dataclasses import dataclass
from novara_evidence import EvidenceRecord, SQLiteEvidenceStore
from novara_search import Document, SearchIndex

@dataclass(frozen=True)
class EvidenceSearchResult:
    record: EvidenceRecord
    score: float
    term_scores: tuple[tuple[str, float], ...]

class EvidenceRetriever:
    """Refreshable lexical index; ranking is not a truth or confidence score."""
    def __init__(self, store: SQLiteEvidenceStore, *, k1: float = 1.2, b: float = 0.75):
        self.store, self.k1, self.b = store, k1, b
        self._records: tuple[EvidenceRecord, ...] = ()
        self._index = SearchIndex(k1=k1, b=b)
        self.refresh()

    @property
    def evidence_count(self) -> int:
        return len(self._records)

    def refresh(self) -> int:
        records, offset, size = [], 0, 10000
        while True:
            page = self.store.list_records(limit=size, offset=offset)
            records.extend(page)
            if len(page) < size: break
            offset += len(page)
        index = SearchIndex(k1=self.k1, b=self.b)
        for r in records:
            index.add_document(Document(r.evidence_id, r.title, r.text, {
                "query_id": r.query_id, "source_id": r.source_id,
                "source_type": r.source_type, "source_uri": r.source_uri,
                "retrieved_at": r.retrieved_at,
            }))
        self._records, self._index = tuple(records), index
        return len(records)

    def search(self, query: str, *, limit: int = 10, query_id: str | None = None,
               source_id: str | None = None) -> list[EvidenceSearchResult]:
        if not isinstance(query, str): raise TypeError("query must be a string.")
        if isinstance(limit, bool) or not isinstance(limit, int): raise TypeError("limit must be an integer.")
        if limit < 1: raise ValueError("limit must be at least 1.")
        for name, value in (("query_id", query_id), ("source_id", source_id)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string or None.")
        records = [r for r in self._records if
                   (query_id is None or r.query_id == query_id) and
                   (source_id is None or r.source_id == source_id)]
        if not records: return []
        index = self._index
        if query_id is not None or source_id is not None:
            index = SearchIndex(k1=self.k1, b=self.b)
            for r in records: index.add_document(Document(r.evidence_id, r.title, r.text))
        ranked = index.search(query, limit=limit)
        by_id = {r.evidence_id: r for r in records}
        return [EvidenceSearchResult(by_id[x.document.id], x.score, x.term_scores) for x in ranked]

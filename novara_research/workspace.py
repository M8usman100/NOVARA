"""End-to-end evidence acquisition, retrieval and explicit claim review."""
from __future__ import annotations

from typing import Iterable

from novara_evidence import EvidenceAssessment, SQLiteEvidenceStore
from novara_ingest import EvidenceIngestor, SearchProvider, SearchRequest

from .retrieval import EvidenceRetriever, EvidenceSearchResult


class EvidenceResearchWorkspace:
    """Compose ingestion, BM25 retrieval and human-authored evidence assessments."""

    def __init__(
        self,
        provider: SearchProvider,
        store: SQLiteEvidenceStore,
        *,
        max_text_chars: int = 100_000,
        max_title_chars: int = 2_000,
    ) -> None:
        self.store = store
        self._ingestor = EvidenceIngestor(
            provider,
            store,
            max_text_chars=max_text_chars,
            max_title_chars=max_title_chars,
        )
        self._retriever = EvidenceRetriever(store)

    def acquire(self, request: SearchRequest) -> tuple[str, ...]:
        """Search and atomically persist all valid results for one query."""
        evidence_ids = self._ingestor.ingest(request)
        self._retriever.refresh()
        return tuple(evidence_ids)

    def refresh(self) -> int:
        """Rebuild the retrieval snapshot after external store writes."""
        return self._retriever.refresh()

    def search(
        self,
        query: str,
        *,
        limit: int = 10,
        query_id: str | None = None,
        source_id: str | None = None,
    ) -> list[EvidenceSearchResult]:
        return self._retriever.search(
            query,
            limit=limit,
            query_id=query_id,
            source_id=source_id,
        )

    def review_claim(
        self,
        claim: str,
        *,
        assessment_method: str,
        status: str,
        supporting_evidence_ids: Iterable[str] = (),
        contradicting_evidence_ids: Iterable[str] = (),
        confidence: float | None = None,
        claim_type: str = "unspecified",
        model_or_rule_version: str = "1",
    ) -> str:
        if isinstance(supporting_evidence_ids, (str, bytes)) or isinstance(
            contradicting_evidence_ids, (str, bytes)
        ):
            raise TypeError("Evidence ID collections must be iterables of IDs, not strings.")
        assessment = EvidenceAssessment(
            claim=claim,
            assessment_method=assessment_method,
            status=status,
            supporting_evidence_ids=tuple(supporting_evidence_ids),
            contradicting_evidence_ids=tuple(contradicting_evidence_ids),
            confidence=confidence,
            claim_type=claim_type,
            model_or_rule_version=model_or_rule_version,
        )
        return self.store.add_assessment(assessment)

    def get_review(self, assessment_id: str) -> EvidenceAssessment | None:
        return self.store.get_assessment(assessment_id)

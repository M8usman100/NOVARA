"""Dependency-free in-memory BM25 index for deterministic lexical retrieval."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import isfinite, log
from types import MappingProxyType
import unicodedata
from typing import Mapping


_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> tuple[str, ...]:
    """Case-fold text and return Unicode alphanumeric tokens.

    This intentionally does not stem or remove stop words. Those transformations
    are language-dependent and will be introduced only with explicit evaluators.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    normalized = unicodedata.normalize("NFC", text).casefold()
    normalized = unicodedata.normalize("NFC", normalized)
    tokens: list[str] = []
    current: list[str] = []
    for character in normalized:
        category = unicodedata.category(character)[0]
        if category in {"L", "N"} or (category == "M" and current):
            current.append(character)
        else:
            if current:
                tokens.append("".join(current))
                current.clear()
    if current:
        tokens.append("".join(current))
    return tuple(tokens)


@dataclass(frozen=True)
class Document:
    """A document stored in the lexical index."""

    id: str
    title: str
    text: str
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchResult:
    """A ranked document and its additive BM25 term contributions."""

    document: Document
    score: float
    term_scores: tuple[tuple[str, float], ...]


class SearchIndex:
    """Mutable in-memory BM25 index with deterministic result ordering.

    The index is intentionally lexical-only. Query intent, entities, semantic
    retrieval, fusion, and adaptive reranking are separate future layers.
    """

    def __init__(self, *, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = self._finite_number(k1, "k1")
        self.b = self._finite_number(b, "b")
        if self.k1 <= 0:
            raise ValueError("k1 must be positive.")
        if not 0.0 <= self.b <= 1.0:
            raise ValueError("b must be between 0 and 1.")

        self._documents: dict[str, Document] = {}
        self._terms: dict[str, Counter[str]] = {}
        self._postings: dict[str, dict[str, int]] = defaultdict(dict)
        self._document_lengths: dict[str, int] = {}
        self._total_length = 0
        self._insertion_order: dict[str, int] = {}
        self._next_insertion_order = 0

    @staticmethod
    def _finite_number(value: float, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a finite real number.")
        result = float(value)
        if not isfinite(result):
            raise ValueError(f"{name} must be finite.")
        return result

    @staticmethod
    def _validate_document(document: Document) -> None:
        if not isinstance(document, Document):
            raise TypeError("document must be a Document instance.")
        if not isinstance(document.id, str) or not document.id.strip():
            raise ValueError("document id must be a non-empty string.")
        if not isinstance(document.title, str) or not isinstance(document.text, str):
            raise TypeError("document title and text must be strings.")
        if not isinstance(document.metadata, Mapping):
            raise TypeError("document metadata must be a mapping.")
        if any(not isinstance(k, str) or not isinstance(v, str)
               for k, v in document.metadata.items()):
            raise TypeError("document metadata keys and values must be strings.")

    @property
    def document_count(self) -> int:
        return len(self._documents)

    @property
    def average_document_length(self) -> float:
        if not self._documents:
            return 0.0
        return self._total_length / len(self._documents)

    def add_document(self, document: Document) -> None:
        """Add a document; duplicate IDs are rejected rather than overwritten."""
        self._validate_document(document)
        if document.id in self._documents:
            raise ValueError(f"document id already exists: {document.id}")

        stored_document = Document(
            id=document.id,
            title=document.title,
            text=document.text,
            metadata=MappingProxyType(dict(document.metadata)),
        )
        terms = Counter(tokenize(stored_document.title + " " + stored_document.text))
        length = sum(terms.values())
        self._documents[stored_document.id] = stored_document
        self._terms[document.id] = terms
        self._document_lengths[document.id] = length
        self._total_length += length
        self._insertion_order[document.id] = self._next_insertion_order
        self._next_insertion_order += 1
        for term, frequency in terms.items():
            self._postings[term][document.id] = frequency

    def remove_document(self, document_id: str) -> bool:
        """Remove a document and its postings; return False when it is absent."""
        if not isinstance(document_id, str):
            raise TypeError("document_id must be a string.")
        document = self._documents.pop(document_id, None)
        if document is None:
            return False

        terms = self._terms.pop(document_id)
        self._total_length -= self._document_lengths.pop(document_id)
        del self._insertion_order[document_id]
        for term in terms:
            postings = self._postings[term]
            del postings[document_id]
            if not postings:
                del self._postings[term]
        return True

    def search(self, query: str, *, limit: int = 10) -> list[SearchResult]:
        """Return positive-scoring matches ordered by score then insertion order."""
        if not isinstance(query, str):
            raise TypeError("query must be a string.")
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit must be an integer.")
        if limit < 1:
            raise ValueError("limit must be at least 1.")

        query_terms = tuple(dict.fromkeys(tokenize(query)))
        if not query_terms or not self._documents:
            return []

        average_length = self.average_document_length
        scores: dict[str, list[tuple[str, float]]] = defaultdict(list)
        document_count = len(self._documents)

        for term in query_terms:
            postings = self._postings.get(term)
            if not postings:
                continue
            document_frequency = len(postings)
            inverse_document_frequency = log(
                1.0 + (document_count - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )
            for document_id, frequency in postings.items():
                length = self._document_lengths[document_id]
                length_norm = (
                    1.0 - self.b + self.b * length / average_length
                    if average_length > 0 else 1.0
                )
                denominator = frequency + self.k1 * length_norm
                contribution = (
                    inverse_document_frequency
                    * frequency * (self.k1 + 1.0) / denominator
                )
                if not isfinite(contribution):
                    raise ArithmeticError("BM25 produced a non-finite score.")
                scores[document_id].append((term, contribution))

        ranked = [
            SearchResult(
                document=self._documents[document_id],
                score=sum(contribution for _, contribution in contributions),
                term_scores=tuple(contributions),
            )
            for document_id, contributions in scores.items()
        ]
        if any(not isfinite(result.score) for result in ranked):
            raise ArithmeticError("BM25 produced a non-finite aggregate score.")
        ranked.sort(key=lambda result: (
            -result.score, self._insertion_order[result.document.id]
        ))
        return ranked[:limit]

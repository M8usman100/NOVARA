"""Provider-independent search ingestion for NOVARA."""
from .brave import BraveSearchProvider
from .brave_context import BraveLLMContextError, BraveLLMContextProvider
from .ingestor import EvidenceIngestor, FixtureSearchProvider, SearchHit, SearchProvider, SearchRequest, SearchResponse
__all__ = ["BraveLLMContextError", "BraveLLMContextProvider", "BraveSearchProvider", "EvidenceIngestor", "FixtureSearchProvider", "SearchHit", "SearchProvider", "SearchRequest", "SearchResponse"]

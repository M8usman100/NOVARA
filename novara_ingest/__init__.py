"""Provider-independent search ingestion for NOVARA."""
from .brave import BraveSearchProvider
from .brave import BraveLLMContextError, BraveLLMContextProvider
from .ingestor import EvidenceIngestor, FixtureSearchProvider, SearchHit, SearchProvider, SearchRequest, SearchResponse
__all__ = ["BraveSearchProvider", "EvidenceIngestor", "FixtureSearchProvider", "SearchHit", "SearchProvider", "SearchRequest", "SearchResponse"]

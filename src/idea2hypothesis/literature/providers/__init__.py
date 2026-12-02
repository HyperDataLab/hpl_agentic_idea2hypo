"""Literature providers: OpenAlex, Semantic Scholar, arXiv and Crossref."""

from idea2hypothesis.literature.providers.arxiv import ArxivProvider
from idea2hypothesis.literature.providers.crossref import CrossrefProvider
from idea2hypothesis.literature.providers.http import CircuitBreaker, ProviderError, QuotaExhausted
from idea2hypothesis.literature.providers.openalex import OpenAlexProvider
from idea2hypothesis.literature.providers.semantic_scholar import SemanticScholarProvider

__all__ = [
    "ArxivProvider",
    "CircuitBreaker",
    "CrossrefProvider",
    "OpenAlexProvider",
    "ProviderError",
    "QuotaExhausted",
    "SemanticScholarProvider",
]

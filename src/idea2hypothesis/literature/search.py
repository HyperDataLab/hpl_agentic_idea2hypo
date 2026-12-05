"""Multi-query, multi-provider search with per-source error recording and optional cache."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

import httpx

from idea2hypothesis.config import LiteratureConfig
from idea2hypothesis.literature.dedup import deduplicate
from idea2hypothesis.literature.lab import LabGateway
from idea2hypothesis.literature.models import Paper, SearchReport, SourceStats
from idea2hypothesis.literature.providers.arxiv import BASE_URL as ARXIV_URL
from idea2hypothesis.literature.providers.arxiv import ArxivProvider
from idea2hypothesis.literature.providers.crossref import BASE_URL as CROSSREF_URL
from idea2hypothesis.literature.providers.crossref import CrossrefProvider
from idea2hypothesis.literature.providers.http import ProviderError, QuotaExhausted, RateLimited
from idea2hypothesis.literature.providers.lab_sources import LabKgProvider, SciAtlasProvider
from idea2hypothesis.literature.providers.openalex import BASE_URL as OPENALEX_URL
from idea2hypothesis.literature.providers.openalex import OpenAlexProvider
from idea2hypothesis.literature.providers.semantic_scholar import BASE_URL as S2_URL
from idea2hypothesis.literature.providers.semantic_scholar import SemanticScholarProvider

logger = logging.getLogger(__name__)

SOURCE_INFO: dict[str, tuple[str, str]] = {
    "openalex": ("OpenAlex", OPENALEX_URL),
    "semantic_scholar": ("Semantic Scholar", S2_URL),
    "arxiv": ("arXiv", ARXIV_URL),
    "crossref": ("Crossref", CROSSREF_URL),
    "lab_kg": (
        "Lab KG (HyperDataLab)",
        "https://paperlab-pdf-worker.hyperdatalab.workers.dev/v1/kg",
    ),
    "sciatlas": ("SciAtlas (ids, via OpenAlex)", "http://sciatlas.openkg.cn"),
}
#: Sources that need the run's lab gateway (the Cloudflare Worker); skipped without one.
LAB_SOURCES = ("lab_kg", "sciatlas")
_MAX_STALE_SEC = 30 * 86400.0  # cached results are only a fallback when a provider fails


class Provider(Protocol):
    name: str

    async def search(self, query: str, *, limit: int, year_min: int = 0) -> list[Paper]: ...


class FileCache:
    """Small JSON cache keyed by (provider, query, limit, year_min); used on provider failure."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    def _path(self, provider: str, query: str, limit: int, year_min: int) -> Path:
        raw = f"{provider}|{query.strip().lower()}|{limit}|{year_min}"
        return self._root / f"{hashlib.sha256(raw.encode()).hexdigest()[:20]}.json"

    def get(self, provider: str, query: str, limit: int, year_min: int) -> list[Paper] | None:
        path = self._path(provider, query, limit, year_min)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if time.time() - float(data.get("timestamp", 0)) > _MAX_STALE_SEC:
            return None
        return [Paper.from_dict(p) for p in data.get("papers", []) if isinstance(p, dict)]

    def put(
        self, provider: str, query: str, limit: int, year_min: int, papers: list[Paper]
    ) -> None:
        path = self._path(provider, query, limit, year_min)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"timestamp": time.time(), "papers": [p.to_dict() for p in papers]}
            path.write_text(json.dumps(payload), encoding="utf-8")
        except OSError:
            logger.debug("literature cache write failed", exc_info=True)


class MultiSourceSearch:
    """Implements :class:`LiteraturePort` over a list of providers."""

    def __init__(
        self,
        providers: Sequence[Provider],
        *,
        inter_query_delay: float = 1.0,
        cache: FileCache | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        fallbacks: Sequence[Provider] = (),
    ) -> None:
        if not providers:
            raise ValueError("at least one literature provider is required")
        self._providers = list(providers)
        #: Asked for a query only when every main provider found nothing for it.
        self._fallbacks = list(fallbacks)
        self._delay = inter_query_delay
        self._cache = cache
        self._sleep = sleep

    async def search(self, queries: list[str], *, limit: int, year_min: int = 0) -> SearchReport:
        report = SearchReport(per_source={p.name: SourceStats() for p in self._providers})
        collected: list[Paper] = []
        for index, query in enumerate(queries):
            if index > 0 and self._delay > 0:
                await self._sleep(self._delay)
            counts = report.per_query.setdefault(query, {})
            found = 0
            for provider in self._providers:
                papers = await self._query_provider(provider, query, limit, year_min, report)
                counts[provider.name] = len(papers)
                collected.extend(papers)
                found += len(papers)
            for provider in self._fallbacks if not found else ():
                report.per_source.setdefault(provider.name, SourceStats())
                papers = await self._query_provider(provider, query, limit, year_min, report)
                counts[provider.name] = len(papers)
                collected.extend(papers)
                if papers:
                    break
        report.raw_count = len(collected)
        titled = [p for p in collected if p.title.strip()]
        report.dropped_without_title = len(collected) - len(titled)
        unique, removed = deduplicate(titled)
        unique.sort(key=lambda p: (p.citation_count, p.year), reverse=True)
        report.papers = unique
        report.duplicates_removed = removed
        return report

    async def _query_provider(
        self, provider: Provider, query: str, limit: int, year_min: int, report: SearchReport
    ) -> list[Paper]:
        stats = report.per_source[provider.name]
        stats.requests += 1
        try:
            papers = await provider.search(query, limit=limit, year_min=year_min)
        except ProviderError as exc:
            stats.errors.append(f"{query!r}: {exc}")
            if isinstance(exc, RateLimited):
                stats.rate_limited += 1
            if isinstance(exc, QuotaExhausted):
                stats.retry_at = min(stats.retry_at or exc.until, exc.until)
            failure = failure_of(exc)
            report.query_errors.setdefault(query, {})[provider.name] = failure
            cached = self._cache.get(provider.name, query, limit, year_min) if self._cache else None
            if cached:
                failure["cached"] = len(cached)
                stats.served_from_cache += len(cached)
                stats.papers += len(cached)
                return cached
            return []
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            stats.errors.append(f"{query!r}: unexpected {type(exc).__name__}")
            report.query_errors.setdefault(query, {})[provider.name] = {"reason": "error"}
            return []
        stats.papers += len(papers)
        if self._cache:
            self._cache.put(provider.name, query, limit, year_min, papers)
        return papers


def failure_of(exc: ProviderError) -> dict[str, Any]:
    """Why a provider gave nothing for a query, for the run's progress and ``search_meta.json``.

    ``reason`` is ``quota_exhausted`` (with ``until``, a UNIX time), ``rate_limited`` or
    ``error``; ``keyless`` is set when no account with an API key was configured. Never a key.
    """
    out: dict[str, Any]
    if isinstance(exc, QuotaExhausted):
        out = {"reason": "quota_exhausted", "until": exc.until}
    elif isinstance(exc, RateLimited):
        out = {"reason": "rate_limited"}
    else:
        out = {"reason": "error"}
    text = str(exc)
    if ":public" in text or "[public]" in text or "no API key" in text:
        out["keyless"] = True
    return out


def _common(cfg: LiteratureConfig, sleep: Callable[[float], Awaitable[None]]) -> dict[str, Any]:
    return {"timeout": cfg.timeout_sec, "max_retries": cfg.max_retries, "sleep": sleep}


def contact_email(cfg: LiteratureConfig) -> str:
    """The configured contact email, else ``OPENALEX_MAILTO`` (OpenAlex, Crossref polite pools)."""
    return cfg.openalex_email or os.environ.get("OPENALEX_MAILTO", "")


def build_openalex(
    cfg: LiteratureConfig,
    *,
    client: httpx.AsyncClient | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> OpenAlexProvider:
    """The OpenAlex client (also used to resolve PaperLab corpus members)."""
    return OpenAlexProvider(
        client or httpx.AsyncClient(timeout=cfg.timeout_sec, follow_redirects=True),
        email=contact_email(cfg),
        api_key=os.environ.get(cfg.openalex_api_key_env, "") if cfg.openalex_api_key_env else "",
        **_common(cfg, sleep),
    )


def build_literature(
    cfg: LiteratureConfig,
    *,
    cache_root: Path | None = None,
    client: httpx.AsyncClient | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    gateway: LabGateway | None = None,
) -> MultiSourceSearch:
    """Create the configured providers; secrets are read from the named environment variables.

    The lab sources need ``gateway``; without it they are left out with a log line rather than
    failing the run. PaperLab corpora are not a search source (see ``literature/corpus.py``).
    """
    http = client or httpx.AsyncClient(timeout=cfg.timeout_sec, follow_redirects=True)
    common = _common(cfg, sleep)

    def openalex() -> OpenAlexProvider:
        return build_openalex(cfg, client=http, sleep=sleep)

    def build(name: str) -> Provider | None:
        if name in LAB_SOURCES and gateway is None:
            logger.warning("literature source %s needs the Worker gateway; skipped", name)
            return None
        if name == "openalex":
            return openalex()
        if name == "lab_kg" and gateway is not None:
            return LabKgProvider(gateway)
        if name == "sciatlas" and gateway is not None:
            return SciAtlasProvider(gateway, openalex())
        if name == "semantic_scholar":
            return SemanticScholarProvider(
                http,
                api_key=os.environ.get(cfg.s2_api_key_env, "") if cfg.s2_api_key_env else "",
                **common,
            )
        if name == "arxiv":
            return ArxivProvider(http, **common)
        if name == "crossref":
            return CrossrefProvider(http, email=contact_email(cfg), **common)
        return None

    providers = [p for p in (build(n) for n in cfg.sources) if p is not None]
    fallbacks = [
        p for p in (build(n) for n in cfg.fallback_sources if n not in cfg.sources) if p is not None
    ]
    cache = FileCache(cache_root / "literature") if cfg.cache and cache_root else None
    return MultiSourceSearch(
        providers,
        inter_query_delay=cfg.inter_query_delay_sec,
        cache=cache,
        sleep=sleep,
        fallbacks=fallbacks,
    )

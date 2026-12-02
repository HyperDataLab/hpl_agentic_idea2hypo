"""Semantic Scholar paper search with a circuit breaker for the free tier."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

from idea2hypothesis.literature.credentials import EnvAccounts, SourceAccount, accounts_for
from idea2hypothesis.literature.models import Author, Paper, SourceRecord, normalise_doi
from idea2hypothesis.literature.providers.http import (
    CircuitBreaker,
    ProviderError,
    RateSpacer,
    Sleep,
    request_rotating,
)

logger = logging.getLogger(__name__)

BASE_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
FIELDS = "paperId,title,abstract,year,venue,citationCount,authors,externalIds,url"
MAX_PER_REQUEST = 100


class SemanticScholarProvider:
    name = "semantic_scholar"

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        api_key: str = "",
        timeout: float = 30.0,
        max_retries: int = 3,
        min_interval: float | None = None,
        sleep: Sleep = asyncio.sleep,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._env = EnvAccounts(s2_api_key=api_key)
        self._keyed_retries = max_retries
        self._account_breakers: dict[str, CircuitBreaker] = {}
        self._timeout = timeout
        self._sleep = sleep
        # With a key S2 allows 1 request/s. Without one the run shares S2's public pool, which
        # throttles cloud addresses almost always: one try per query, and the first 429 stops S2
        # for the rest of the run (30 min) instead of three retries on every query.
        self._max_retries = max_retries if api_key else 1
        interval = min_interval if min_interval is not None else (1.1 if api_key else 1.5)
        self._spacer = RateSpacer(interval, sleep)
        self.breaker = breaker or (
            CircuitBreaker("semantic_scholar")
            if api_key
            else CircuitBreaker("semantic_scholar", threshold=1, cooldown_sec=1800.0)
        )

    async def search(self, query: str, *, limit: int, year_min: int = 0) -> list[Paper]:
        params: dict[str, Any] = {
            "query": query,
            "limit": str(min(limit, MAX_PER_REQUEST)),
            "fields": FIELDS,
        }
        if year_min > 0:
            params["year"] = f"{year_min}-"
        accounts = await accounts_for(self.name, self._env)
        keyed = any(a.api_key for a in accounts)

        def prepare(account: SourceAccount) -> dict[str, Any]:
            if not account.api_key:
                # The public pool: the breaker stops S2 for the run after its first 429.
                return {
                    "params": params,
                    "headers": {"Accept": "application/json"},
                    "max_retries": self._max_retries,
                    "breaker": self.breaker,
                }
            if account.id == "env" and self._api_key:
                breaker = self.breaker  # the key this provider was built with
            else:
                breaker = self._account_breakers.setdefault(
                    account.id, CircuitBreaker(f"semantic_scholar [{account.id}]")
                )
            return {
                "params": params,
                "headers": {"Accept": "application/json", "x-api-key": account.api_key},
                "max_retries": self._keyed_retries,
                "breaker": breaker,
            }

        try:
            response = await request_rotating(
                self._client,
                "GET",
                BASE_URL,
                provider=self.name,
                accounts=accounts,
                prepare=prepare,
                timeout=self._timeout,
                spacer=self._spacer,
                sleep=self._sleep,
            )
        except ProviderError as exc:
            if keyed:
                raise
            raise ProviderError(
                f"{exc} (no API key: set S2_API_KEY for a quota of its own)"
            ) from exc
        try:
            data = response.json().get("data", [])
        except ValueError as exc:
            raise ProviderError("semantic_scholar: invalid JSON response") from exc
        papers: list[Paper] = []
        for item in data if isinstance(data, list) else []:
            try:
                papers.append(parse_paper(item))
            except (KeyError, TypeError, ValueError):
                logger.debug("skipping unparsable Semantic Scholar entry")
        return papers


def parse_paper(item: dict[str, Any]) -> Paper:
    external = item.get("externalIds") or {}
    authors = tuple(
        Author(name=str(a.get("name") or "Unknown"))
        for a in item.get("authors") or []
        if isinstance(a, dict)
    )
    source_id = str(item.get("paperId") or "")
    url = str(item.get("url") or "").strip()
    record = SourceRecord(provider="semantic_scholar", source_id=source_id, url=url)
    return Paper(
        paper_id="",
        title=str(item.get("title") or "").strip(),
        authors=authors,
        year=int(item.get("year") or 0),
        abstract=str(item.get("abstract") or "").strip(),
        venue=str(item.get("venue") or "").strip(),
        citation_count=int(item.get("citationCount") or 0),
        doi=normalise_doi(str(external.get("DOI") or "")),
        arxiv_id=str(external.get("ArXiv") or "").strip(),
        url=url,
        source_records=(record,),
    )

"""Crossref works search: a keyless fallback when the main scholarly sources are rate limited.

Crossref has no ranking by topic as good as OpenAlex and few abstracts, but it is free, needs no
key and rarely throttles cloud addresses. With a contact email the requests go to its "polite"
pool (``mailto``), which Crossref serves first.
"""

from __future__ import annotations

import asyncio
import html
import logging
import re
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

BASE_URL = "https://api.crossref.org/works"
MAX_PER_REQUEST = 50
_SELECT = "DOI,title,author,issued,container-title,is-referenced-by-count,abstract,URL,type"
#: Crossref types that are papers; components, datasets, peer reviews and the like are left out.
_PAPER_TYPES = frozenset(
    {
        "journal-article", "proceedings-article", "posted-content", "book-chapter", "report",
        "monograph", "book", "dissertation",
    }
)  # fmt: skip
_TAG_RE = re.compile(r"<[^>]+>")


class CrossrefProvider:
    name = "crossref"

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        email: str = "",
        timeout: float = 30.0,
        max_retries: int = 3,
        min_interval: float = 0.5,
        sleep: Sleep = asyncio.sleep,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self._client = client
        self._env = EnvAccounts(openalex_email=email)
        self._timeout = timeout
        self._max_retries = max_retries
        self._sleep = sleep
        self._spacer = RateSpacer(min_interval, sleep)
        self.breaker = breaker or CircuitBreaker("crossref")

    async def search(self, query: str, *, limit: int, year_min: int = 0) -> list[Paper]:
        params: dict[str, Any] = {
            "query.bibliographic": query,
            "rows": str(min(limit, MAX_PER_REQUEST)),
            "select": _SELECT,
        }
        if year_min > 0:
            params["filter"] = f"from-pub-date:{year_min}-01-01"

        def prepare(account: SourceAccount) -> dict[str, Any]:
            sent = dict(params)
            headers = {"Accept": "application/json"}
            if account.email:
                sent["mailto"] = account.email  # Crossref's polite pool
                headers["User-Agent"] = f"idea2hypothesis/0.1 (mailto:{account.email})"
            else:
                headers["User-Agent"] = "idea2hypothesis/0.1"
            if account.api_key:  # a Metadata Plus token
                headers["Crossref-Plus-API-Token"] = f"Bearer {account.api_key}"
            return {"params": sent, "headers": headers}

        response = await request_rotating(
            self._client,
            "GET",
            BASE_URL,
            provider=self.name,
            accounts=await accounts_for(self.name, self._env),
            prepare=prepare,
            max_retries=self._max_retries,
            timeout=self._timeout,
            breaker=self.breaker,
            spacer=self._spacer,
            sleep=self._sleep,
        )
        try:
            items = (response.json().get("message") or {}).get("items", [])
        except (ValueError, AttributeError) as exc:
            raise ProviderError("crossref: invalid JSON response") from exc
        papers: list[Paper] = []
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict) or item.get("type") not in _PAPER_TYPES:
                continue
            try:
                paper = parse_work(item)
            except (KeyError, TypeError, ValueError):
                logger.debug("skipping unparsable Crossref work %s", item.get("DOI", "?"))
                continue
            if paper.title:
                papers.append(paper)
        return papers


def _first(value: Any) -> str:
    if isinstance(value, list):
        value = value[0] if value else ""
    return re.sub(r"\s+", " ", html.unescape(_TAG_RE.sub("", str(value or "")))).strip()


def _year(item: dict[str, Any]) -> int:
    for key in ("issued", "published", "published-print", "published-online"):
        parts = (item.get(key) or {}).get("date-parts") or []
        if parts and parts[0] and parts[0][0]:
            return int(parts[0][0])
    return 0


def parse_work(item: dict[str, Any]) -> Paper:
    doi = normalise_doi(str(item.get("DOI") or ""))
    authors = tuple(
        Author(
            name=" ".join(p for p in (str(a.get("given") or ""), str(a.get("family") or "")) if p)
            or str(a.get("name") or "Unknown"),
            affiliation=str(((a.get("affiliation") or [{}])[0] or {}).get("name") or ""),
        )
        for a in item.get("author") or []
        if isinstance(a, dict)
    )
    url = f"https://doi.org/{doi}" if doi else str(item.get("URL") or "")
    return Paper(
        paper_id="",
        title=_first(item.get("title")),
        authors=authors,
        year=_year(item),
        abstract=_first(item.get("abstract")),
        venue=_first(item.get("container-title")),
        citation_count=int(item.get("is-referenced-by-count") or 0),
        doi=doi,
        url=url,
        source_records=(SourceRecord(provider="crossref", source_id=doi, url=url),),
    )

"""OpenAlex duplication and gap-saturation checks for advisory leads."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any, Literal

from idea2hypothesis.literature.models import normalise_doi
from idea2hypothesis.literature.providers.http import ProviderError
from idea2hypothesis.literature.providers.openalex import OpenAlexProvider
from idea2hypothesis.literature.search import FileCache

DISCLAIMER = "leads, not proof"
MAX_GAPS = 5
_CACHE_NAMESPACE = "openalex-landscape"
_SELECT = (
    "id,doi,title,publication_year,publication_date,cited_by_count,relevance_score,is_retracted"
)
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "should", "would",
        "may", "might", "will", "does", "do", "did", "whether", "there", "any", "more", "less",
        "than", "better", "worse", "best", "new", "novel", "replace", "replacing", "improve",
        "improving", "improves", "effect", "effects", "impact", "impacts", "role", "use", "uses",
        "used", "using", "based", "approach", "approaches", "method", "methods", "study", "studies",
        "analysis", "evaluate", "evaluating", "evaluation", "assess", "assessing", "investigate",
        "investigating", "examine", "explore", "among", "across", "between", "versus", "vs",
        "compared", "comparison", "human", "humans", "people", "toward", "towards", "within",
        "without", "via", "for", "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
        "their", "this", "to", "was", "were", "what", "when", "where", "which", "who", "why",
        "with",
    }
)  # fmt: skip


def _terms(question: str) -> list[str]:
    tokens = re.sub(r"[^\w\s-]|_", " ", question).split()
    keywords = [word for word in tokens if word.lower() not in _STOPWORDS]
    return (keywords or tokens)[:12]


def _paper_views(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    views = []
    for row in rows[:limit]:
        doi = normalise_doi(str(row.get("doi") or ""))
        wid = str(row["id"]).rstrip("/").rsplit("/", 1)[-1]
        views.append(
            {
                "title": row.get("title"),
                "year": row.get("publication_year"),
                "doi": doi or None,
                "openalex_id": wid,
                "url": f"https://doi.org/{doi}" if doi else f"https://openalex.org/{wid}",
                "cited_by_count": row.get("cited_by_count"),
                "relevance": row.get("relevance_score"),
                "retracted": row.get("is_retracted") is True,
            }
        )
    return views


def _rows(body: dict[str, Any]) -> list[dict[str, Any]]:
    return [row for row in body["results"] if isinstance(row, dict) and row.get("id")]


def _publication_date(work: dict[str, Any]) -> str:
    return str(work.get("publication_date") or f"{work.get('publication_year') or 0:0>4}-01-01")


class LandscapeChecks:
    """One OpenAlex client and its cache for both advisory checks."""

    def __init__(self, openalex: OpenAlexProvider, cache: FileCache | None = None) -> None:
        self._openalex = openalex
        self._cache = cache

    async def _query(
        self,
        query: str,
        filters: tuple[str, ...],
        warnings: list[str],
        label: str,
        **params: str,
    ) -> dict[str, Any] | None:
        key = json.dumps([query, filters, params], sort_keys=True)
        try:
            body = await self._openalex.filtered(query, filters, **params)
            if "group_by" in params:
                groups = body.get("group_by")
                if not isinstance(groups, list) or any(
                    not isinstance(g, dict)
                    or "key" not in g
                    or type(g.get("count")) is not int
                    or g["count"] < 0
                    for g in groups
                ):
                    raise ProviderError("openalex: invalid year groups")
            else:
                meta = body.get("meta")
                if (
                    not isinstance(body.get("results"), list)
                    or not isinstance(meta, dict)
                    or type(meta.get("count")) is not int
                    or meta["count"] < 0
                ):
                    raise ProviderError("openalex: invalid works response")
        except ProviderError as exc:
            cached = self._cache.get_data(_CACHE_NAMESPACE, key) if self._cache else None
            suffix = " (used cached results)" if cached is not None else ""
            warnings.append(f"{label}: {exc}{suffix}")
            return cached
        if self._cache is not None:
            self._cache.put_data(_CACHE_NAMESPACE, key, body)
        return body

    async def _broaden(
        self,
        question: str,
        filters: tuple[str, ...],
        warnings: list[str],
        **params: str,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        terms = _terms(question)
        original = best_query = " ".join(terms)
        if not original:
            warnings.append("no searchable terms")
            return {}, None
        best = await self._query(original, filters, warnings, "keyword search", **params)
        for removed in range(1, min(3, len(terms) - 3) + 1):
            if best is None or best["meta"]["count"] >= 25:
                break
            query = " ".join(terms[:-removed])
            candidate = await self._query(query, filters, warnings, "broadened search", **params)
            if candidate is None:
                break
            if candidate["meta"]["count"] > best["meta"]["count"]:
                best_query, best = query, candidate
        fields = {"query_used": best_query}
        if best_query != original:
            fields["broadened_from"] = original
        return fields, best

    async def duplication_test(
        self, question: str, mode: Literal["general", "sr"] = "general"
    ) -> tuple[dict[str, Any], list[str]]:
        """Return topic neighbours and, for SR mode, published reviews and protocols."""
        warnings: list[str] = []
        fields, found = await self._broaden(
            question, (), warnings, per_page="10", sort="relevance_score:desc", select=_SELECT
        )
        result = {
            "mode": mode,
            **fields,
            "neighbours": _paper_views(_rows(found), 10) if found is not None else None,
            "existing_reviews": None,
            "existing_protocols": None,
        }
        if mode != "sr" or found is None:
            return result, warnings

        async def recent(filter_: str, label: str, limit: int) -> dict[str, Any] | None:
            return await self._query(
                fields["query_used"],
                (filter_,),
                warnings,
                label,
                per_page=str(limit),
                sort="publication_date:desc",
                select=_SELECT,
            )

        # Independently query type:review so it still supplies leads if the design is rejected.
        designs = await recent(
            "study_designs.id:systematic-review|meta-analysis", "review design", 10
        )
        reviews = await recent("type:review", "review type", 10)
        protocols = await recent("study_designs.id:study-protocol", "protocol design", 5)
        if designs is not None or reviews is not None:
            unique = {row["id"]: row for body in (designs, reviews) if body for row in _rows(body)}
            result["existing_reviews"] = _paper_views(
                sorted(unique.values(), key=_publication_date, reverse=True), 10
            )
        if protocols is not None:
            result["existing_protocols"] = _paper_views(_rows(protocols), 5)
        result["prospero_caveat"] = "OpenAlex omits PROSPERO registrations without a publication."
        return result, warnings

    async def gap_saturation(
        self, gap_statement: str, window_years: int = 10
    ) -> tuple[dict[str, Any], list[str]]:
        """Estimate annual counts and retrieve recent, relevant non-review works."""
        if not 1 <= window_years <= 30:
            raise ValueError("window_years must be in [1, 30]")
        warnings: list[str] = []
        end = datetime.now(UTC).year
        start = end - window_years + 1
        years = f"{start}-{end}"
        filters = (f"publication_year:{years}", "type:!review")
        fields, found = await self._broaden(
            gap_statement, filters, warnings, per_page="1", select="id"
        )
        result = {
            **fields,
            "window": years,
            "counts_by_year": None,
            "total_estimate": None,
            "closest_recent": None,
        }
        if found is None:
            return result, warnings

        query = fields["query_used"]
        grouped = await self._query(
            query, filters, warnings, "annual counts", group_by="publication_year"
        )
        if grouped is not None:
            counts = dict.fromkeys((str(year) for year in range(start, end + 1)), 0)
            for group in grouped["group_by"]:
                year = str(group["key"])
                if year in counts:
                    counts[year] = group["count"]
            result.update(counts_by_year=counts, total_estimate=sum(counts.values()))
        recent = await self._query(
            query,
            (f"publication_year:{max(start, end - 1)}-{end}", "type:!review"),
            warnings,
            "recent works",
            per_page="5",
            sort="relevance_score:desc",
            select=_SELECT,
        )
        if recent is not None:
            result["closest_recent"] = _paper_views(_rows(recent), 5)
        return result, warnings

"""Stage 4 - LITERATURE_COLLECT: real retrieval, deduplication, provenance and BibTeX.

The PaperLab corpora of a run are read here as anchor papers: they join the search results before
deduplication, are listed in ``anchors.jsonl`` (with the files' SHA-256 for stage 6), and are
reported under ``anchors`` in ``search_meta.json``, apart from the per-search-source stats.

After the keyword search, a one-hop citation snowball (``literature/snowball.py``) scores every
candidate by its links to a seed set and adds central works the queries missed. Each candidate
row then carries a ``graph`` entry, and ``search_meta.json`` a ``snowball`` entry.
"""

from __future__ import annotations

import dataclasses
import re
import time
from typing import Any

import httpx

from idea2hypothesis.literature.citations import papers_to_bibtex
from idea2hypothesis.literature.corpus import CORPUS_PROVIDER, CorpusSeed
from idea2hypothesis.literature.dedup import deduplicate
from idea2hypothesis.literature.models import (
    Paper,
    SearchReport,
    SourceStats,
    normalise_doi,
    normalise_title,
)
from idea2hypothesis.literature.novelty import extract_keywords
from idea2hypothesis.literature.providers.http import ProviderError
from idea2hypothesis.literature.providers.openalex import MAX_PER_REQUEST
from idea2hypothesis.literature.snowball import SnowballResult, pick_seeds, snowball
from idea2hypothesis.pipeline.control import PAUSE, RunInterrupted
from idea2hypothesis.pipeline.models import StageContext
from idea2hypothesis.stages.base import StageFailure
from idea2hypothesis.storage.artifacts import ArtifactStore
from idea2hypothesis.storage.runs import utc_now

STAGE = 4
ANCHORS_FILE = "anchors.jsonl"
#: Pause reason (prefix) of a run whose sources were all rate limited; resume searches again.
RATE_LIMIT_PAUSE = "LITERATURE_RATE_LIMITED"


def read_anchors(artifacts: ArtifactStore) -> dict[str, dict[str, Any]]:
    """Anchor rows of stage 4 by paper id; empty for runs without corpora (or from before)."""
    if not artifacts.exists(STAGE, ANCHORS_FILE):
        return {}
    return {str(r["paper_id"]): r for r in artifacts.read_jsonl(STAGE, ANCHORS_FILE)}


def expand_queries(queries: list[str], topic: str) -> list[str]:
    """Broader variants of the planned queries (shorter topic windows, survey/benchmark forms)."""
    expanded: list[str] = []
    seen = {q.lower().strip() for q in queries}
    # Keep words only: punctuation such as "?" makes some sources reject the query.
    words = [w for w in (re.sub(r"[^\w-]", "", word) for word in topic.split()) if w]

    def add(candidate: str) -> None:
        key = candidate.lower().strip()
        if key and key not in seen:
            seen.add(key)
            expanded.append(candidate.strip())

    if len(words) > 5:
        add(" ".join(words[:5]))
        add(" ".join(words[-5:]))
    for suffix in ("survey", "benchmark", "comparison"):
        add(f"{' '.join(words[:4])} {suffix}")
    return expanded


def _merge_stats(total: dict[str, SourceStats], report: SearchReport) -> None:
    for name, stats in report.per_source.items():
        current = total.setdefault(name, SourceStats())
        current.requests += stats.requests
        current.papers += stats.papers
        current.errors.extend(stats.errors)
        current.served_from_cache += stats.served_from_cache
        current.rate_limited += stats.rate_limited
        if stats.retry_at:
            current.retry_at = min(current.retry_at or stats.retry_at, stats.retry_at)


async def run(ctx: StageContext) -> list[str]:
    queries_doc = ctx.artifacts.read_json(3, "queries.json")
    year_min = int(queries_doc.get("year_min") or 0)
    planned = [q["text"] for q in queries_doc["queries"]]
    extra = expand_queries(planned, ctx.topic)
    all_queries = [*planned, *extra]
    limit = ctx.config.literature.max_results_per_query

    raw = 0
    dropped = 0
    papers: list[Paper] = []
    per_source: dict[str, SourceStats] = {}
    per_query: dict[str, dict[str, int]] = {}
    query_hits: dict[str, int] = {}  # planned queries per normalised title (snowball seeds)
    await ctx.progress("queries", planned=len(planned), expanded=len(extra))
    for index, query in enumerate(all_queries):
        await ctx.safe_point()
        if index > 0:
            await ctx.sleep(ctx.config.literature.inter_query_delay_sec)
        report = await ctx.literature.search([query], limit=limit, year_min=year_min)
        raw += report.raw_count
        dropped += report.dropped_without_title
        papers.extend(report.papers)
        if index < len(planned):
            for title in {normalise_title(p.title) for p in report.papers}:
                query_hits[title] = query_hits.get(title, 0) + 1
        _merge_stats(per_source, report)
        per_query.update(report.per_query)
        await ctx.progress(
            "query",
            text=query,
            index=index + 1,
            total=len(all_queries),
            hits=dict(report.per_query.get(query, {})),
            raw=raw,
        )

    seed: CorpusSeed | None = None
    if ctx.corpus is not None:
        await ctx.safe_point()
        seed = await ctx.corpus.read()
        await ctx.progress(
            "anchors", requested=len(seed.requested), resolved=len(seed.anchors),
            unresolved=len(seed.unresolved), errors=len(seed.errors),
        )  # fmt: skip
    anchors = list(seed.anchors) if seed else []

    unique, _ = deduplicate([*papers, *anchors])
    graph: SnowballResult | None = None
    added: list[Paper] = []
    snowball_failure = ""
    if ctx.config.literature.snowball and ctx.citations is not None:
        await ctx.safe_point()
        anchor_ids = {
            p.paper_id for p in unique
            if any(r.provider == CORPUS_PROVIDER for r in p.source_records)
        }  # fmt: skip
        seeds = pick_seeds(unique, query_hits, anchor_ids, extract_keywords(ctx.topic))
        try:
            graph = await snowball(
                unique, seeds, ctx.citations, max_added=ctx.config.literature.snowball_max_added
            )
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            snowball_failure = f"unexpected {type(exc).__name__}; keyword results only"
        else:
            added = graph.added
            await ctx.progress("snowball", **graph.stats)
            if added:
                unique, _ = deduplicate([*unique, *added])
    unique, retraction_warnings = await _check_retractions(ctx, unique)
    unique.sort(key=lambda p: (p.citation_count, p.year), reverse=True)
    duplicates = raw - dropped + len(anchors) + len(added) - len(unique)
    errors = [f"{n}: {e}" for n, s in per_source.items() for e in s.errors]
    anchor_rows = seed.anchor_rows(unique) if seed else []

    meta: dict[str, Any] = {
        "schema_version": 1,
        "queries_used": [
            *({"text": q, "origin": "plan"} for q in planned),
            *({"text": q, "origin": "expansion"} for q in extra),
        ],
        "year_min": year_min,
        "raw": raw,
        "unique": len(unique),
        "duplicates": duplicates,
        "dropped_without_title": dropped,
        "per_source": {name: stats.to_dict() for name, stats in per_source.items()},
        "per_query": per_query,
        "errors": errors,
        "ts": utc_now(),
    }
    if seed is not None:
        meta["anchors"] = seed.summary(resolved=len(anchor_rows))
    if graph is not None:
        meta["snowball"] = {**graph.stats, "errors": list(graph.errors)}
    elif snowball_failure:
        meta["snowball"] = {"errors": [snowball_failure]}

    if seed is not None:
        ctx.artifacts.write_jsonl(STAGE, ANCHORS_FILE, anchor_rows)
    if not unique:
        ctx.artifacts.write_json(STAGE, "search_meta.json", meta)
        limited = rate_limit_reason(per_source)
        if limited:
            # Not the topic's fault: pause so the person can add an account or wait, then resume.
            await ctx.progress("rate_limited", message=limited)
            raise RunInterrupted(PAUSE, limited)
        raise StageFailure(
            "NO_LITERATURE",
            "no papers were retrieved from any configured source"
            + (f" (errors: {'; '.join(errors[:5])})" if errors else ""),
        )

    ctx.artifacts.write_jsonl(STAGE, "candidates.jsonl", [_row(p, graph) for p in unique])
    ctx.artifacts.write_text(STAGE, "references.bib", papers_to_bibtex(unique))
    ctx.artifacts.write_json(STAGE, "search_meta.json", meta)

    warnings = [*retraction_warnings, *(f"source error: {e}" for e in errors[:10])]
    if graph is not None:
        warnings += [f"citation snowball: {e}" for e in graph.errors[:5]]
    if snowball_failure:
        warnings.append(f"citation snowball failed: {snowball_failure}")
    if seed is not None:
        warnings += _anchor_warnings(seed, len(anchor_rows))
    failed_sources = [n for n, s in per_source.items() if s.requests and s.papers == 0 and s.errors]
    if failed_sources:
        warnings.append(f"no results from: {', '.join(sorted(failed_sources))}")
    return warnings


async def _check_retractions(
    ctx: StageContext, papers: list[Paper]
) -> tuple[list[Paper], list[str]]:
    if ctx.citations is None:
        return papers, []
    dois = list(
        dict.fromkeys(
            normalise_doi(p.doi)
            for p in papers
            if p.doi
            and not p.retracted
            and not any(
                r.provider == "openalex"
                and r.source_id
                and r.retracted is not None
                and r.has_doi is not False
                for r in p.source_records
            )
        )
    )
    dois = [doi for doi in dois if doi.startswith("10.") and "," not in doi and "|" not in doi]
    warnings: list[str] = []
    retracted: set[str] = set()
    for start in range(0, len(dois), MAX_PER_REQUEST):
        await ctx.safe_point()
        batch = dois[start : start + MAX_PER_REQUEST]
        try:
            found = await ctx.citations.lookup(dois=batch)
        except ProviderError as exc:
            warnings.append(f"OpenAlex retraction check: {exc}")
        else:
            retracted.update(
                normalise_doi(p.doi) for p in found if p.retracted and normalise_doi(p.doi) in batch
            )
    return [
        dataclasses.replace(p, retracted=True) if normalise_doi(p.doi) in retracted else p
        for p in papers
    ], warnings


def rate_limit_reason(per_source: dict[str, SourceStats]) -> str:
    """The pause message when the search found nothing because sources were rate limited.

    Empty when no source was rate limited (then the topic really has no literature).
    """
    limited = {name: s for name, s in per_source.items() if s.rate_limited}
    if not limited:
        return ""
    names = ", ".join(sorted(limited))
    waits = [s.retry_at for s in limited.values() if s.retry_at]
    when = ""
    if waits:
        clock = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(min(waits)))
        when = f" The first account frees up at {clock}."
    return (
        f"{RATE_LIMIT_PAUSE}: no papers were retrieved because the sources hit their rate limits "
        f"({names}).{when} Add another account in Settings > Literature sources, or wait, then "
        "resume the run: the search starts again from the saved queries."
    )


def _row(paper: Paper, graph: SnowballResult | None) -> dict[str, Any]:
    row = paper.to_dict()
    info = graph.info(paper) if graph is not None else None
    if info is not None and graph is not None:
        row["graph"] = info.to_dict(graph.min_links)
    return row


def _anchor_warnings(seed: CorpusSeed, resolved: int) -> list[str]:
    out = [f"PaperLab corpus: {e}" for e in seed.errors[:10]]
    if seed.requested and not resolved:
        out.append(
            f"PaperLab corpora were requested ({len(seed.requested)}) but no member was resolved "
            f"to a paper; the run uses search results only ({len(seed.unresolved)} unresolved)"
        )
    elif seed.unresolved:
        out.append(f"{len(seed.unresolved)} PaperLab corpus members could not be resolved")
    return out

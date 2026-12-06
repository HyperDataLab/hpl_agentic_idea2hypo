"""Stage 5 - LITERATURE_SCREEN: keyword pre-filter, batched LLM screening, per-paper decisions.

Anchor papers (the run's PaperLab corpora, see stage 4) skip the keyword pre-filter and the
``max_shortlist`` cut, but are scored by the reviewer model against the same bars as every other
paper; a rejected anchor is recorded with its reason and flagged ``anchor: true``.

Papers the citation snowball of stage 4 added skip the keyword pre-filter (their evidence is the
citation graph, and older work uses other words). Every paper's seed links are shown to the
reviewer, and up to ``CENTRAL_QUOTA`` central papers that clear both bars but fall below the
shortlist cap are kept anyway, ranked by seed links.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from idea2hypothesis.literature.novelty import extract_keywords
from idea2hypothesis.pipeline.contracts import Findings
from idea2hypothesis.pipeline.models import StageContext
from idea2hypothesis.stages.base import StageFailure, compact_json, gather_limited, request_json
from idea2hypothesis.stages.literature_collect import read_anchors
from idea2hypothesis.storage.runs import utc_now

STAGE = 5
MAX_ABSTRACT_CHARS = 800
MAX_BATCH_CHARS = 30_000
MAX_BATCH_PAPERS = 40
MAX_MISSING_FRACTION = 0.2
#: Kept papers central in the citation graph that may pass the shortlist cap (``graph.central``).
CENTRAL_QUOTA = 5
SCREEN_RULES = [
    "Domain match",
    "Method relevance",
    "Cross-domain rejection",
    "Recency preference",
    "Quality floor",
]


def topic_keywords(topic: str, domains: tuple[str, ...]) -> list[str]:
    keywords = extract_keywords(topic)
    for domain in domains:
        for part in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]+", domain.lower()):
            if len(part) >= 2 and part not in keywords:
                keywords.append(part)
    return keywords


def prefilter(
    candidates: list[dict[str, Any]], keywords: list[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split into ``(to_screen, prefiltered)`` by keyword overlap with the topic and domains."""
    to_screen: list[tuple[int, dict[str, Any]]] = []
    dropped: list[dict[str, Any]] = []
    for row in candidates:
        blob = f"{row.get('title', '')} {row.get('abstract', '')}".lower()
        overlap = sum(1 for kw in keywords if kw in blob)
        if overlap >= 1:
            to_screen.append((overlap, row))
        else:
            dropped.append(row)
    to_screen.sort(key=lambda item: item[0], reverse=True)
    return [r for _, r in to_screen], dropped


def make_batches(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group papers into prompt-sized batches so that none is silently truncated."""
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    size = 0
    for row in rows:
        item = _prompt_view(row)
        length = len(compact_json(item))
        if current and (size + length > MAX_BATCH_CHARS or len(current) >= MAX_BATCH_PAPERS):
            batches.append(current)
            current, size = [], 0
        current.append(row)
        size += length
    if current:
        batches.append(current)
    return batches


def _prompt_view(row: dict[str, Any]) -> dict[str, Any]:
    abstract = str(row.get("abstract") or "")
    if len(abstract) > MAX_ABSTRACT_CHARS:
        abstract = abstract[:MAX_ABSTRACT_CHARS] + "..."
    return {
        "paper_id": row["paper_id"],
        "title": row.get("title", ""),
        "year": row.get("year") or None,
        "venue": row.get("venue") or None,
        "citation_count": row.get("citation_count", 0),
        "abstract": abstract or None,
        **_graph_view(row),
    }


def _graph(row: dict[str, Any]) -> dict[str, Any]:
    graph = row.get("graph")
    return graph if isinstance(graph, dict) else {}


def _graph_view(row: dict[str, Any]) -> dict[str, Any]:
    """Seed links for the reviewer: cited by / citing N of the search's core papers."""
    graph = _graph(row)
    out: dict[str, Any] = {}
    if graph.get("cited_by_seeds"):
        out["cited_by_core_papers"] = graph["cited_by_seeds"]
    if graph.get("cites_seeds"):
        out["cites_core_papers"] = graph["cites_seeds"]
    return out


def _snowballed(row: dict[str, Any]) -> bool:
    return _graph(row).get("origin") in ("backward", "forward")


def check_screen_batch(data: Any, expected: set[str]) -> Findings:
    f = Findings()
    entries = data.get("screened") if isinstance(data, dict) else None
    if not f.require(isinstance(entries, list), "the answer needs a 'screened' list"):
        return f
    seen: set[str] = set()
    for i, entry in enumerate(entries):
        if not f.require(isinstance(entry, dict), f"screened[{i}] must be an object"):
            continue
        pid = entry.get("paper_id")
        if pid not in expected:
            f.warn(f"screened[{i}] has unknown paper_id {pid!r}")
            continue
        seen.add(str(pid))
        f.require(
            entry.get("decision") in ("keep", "reject"), f"{pid}: decision must be keep or reject"
        )
        for key in ("relevance_score", "quality_score"):
            value = entry.get(key)
            f.require(
                isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1,
                f"{pid}: {key} must be a number in [0, 1]",
            )
        f.require(
            isinstance(entry.get("reason"), str) and entry["reason"].strip(),
            f"{pid}: reason is required",
        )
    missing = sorted(expected - seen)
    if len(missing) > MAX_MISSING_FRACTION * len(expected):
        f.error(f"{len(missing)} of {len(expected)} papers were not screened: {missing[:5]}...")
    elif missing:
        f.warn(f"{len(missing)} papers were not scored")
    return f


def _batch_name(batch: list[dict[str, Any]]) -> str:
    """Partial-result file of a batch, keyed by its papers (another batch never reuses it)."""
    ids = "\n".join(str(r["paper_id"]) for r in batch)
    return f"batch-{hashlib.sha256(ids.encode('utf-8')).hexdigest()[:16]}.json"


async def _screen_batch(
    ctx: StageContext, batch: list[dict[str, Any]], index: int
) -> dict[str, dict[str, Any]]:
    """Scores of one batch; a batch already scored in this attempt (before a pause) is reused."""
    name = _batch_name(batch)
    cached = ctx.artifacts.read_partial(STAGE, ctx.attempt, name)
    if isinstance(cached, dict):
        return cached
    scored = await _request_batch(ctx, batch, index)
    ctx.artifacts.write_partial(STAGE, ctx.attempt, name, scored)
    return scored


async def _request_batch(
    ctx: StageContext, batch: list[dict[str, Any]], index: int
) -> dict[str, dict[str, Any]]:
    research = ctx.config.research
    prompt = ctx.prompts.render(
        "literature_screen",
        topic=ctx.topic,
        domains=", ".join(ctx.domains) or "general",
        min_relevance=research.min_relevance,
        min_quality=research.min_quality,
        candidates_json=compact_json([_prompt_view(r) for r in batch]),
    )
    expected = {str(r["paper_id"]) for r in batch}
    data, _ = await request_json(
        ctx,
        prompt,
        label=f"literature_screen batch {index + 1}",
        validate=lambda d: check_screen_batch(d, expected),
    )
    return {str(e["paper_id"]): e for e in data["screened"] if str(e.get("paper_id")) in expected}


def _decision(
    row: dict[str, Any],
    screened: dict[str, Any] | None,
    min_rel: float,
    min_qual: float,
    anchor: bool = False,
) -> dict[str, Any]:
    base = {
        "paper_id": row["paper_id"],
        "title": row.get("title", ""),
        "year": row.get("year") or None,
        "venue": row.get("venue") or None,
        "relevance_score": None,
        "quality_score": None,
        "false_friend": None,
        "anchor": anchor,
    }
    if row.get("retracted") is True:
        return {**base, "decision": "rejected", "reason": "retracted"}
    if screened is None:
        return {
            **base,
            "decision": "unscored",
            "reason": "not scored by the reviewer model; excluded",
        }
    rel = round(float(screened["relevance_score"]), 3)
    qual = round(float(screened["quality_score"]), 3)
    reason = str(screened["reason"]).strip()
    kept = screened["decision"] == "keep" and rel >= min_rel and qual >= min_qual
    if screened["decision"] == "keep" and not kept:
        reason += f" (below thresholds: relevance {rel} / quality {qual})"
    return {
        **base,
        "decision": "kept" if kept else "rejected",
        "relevance_score": rel,
        "quality_score": qual,
        "reason": reason,
        "false_friend": screened.get("false_friend") or None,
    }


def _prefiltered(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "paper_id": str(row["paper_id"]), "title": row.get("title", ""),
        "year": row.get("year") or None, "venue": row.get("venue") or None,
        "relevance_score": None, "quality_score": None, "false_friend": None, "anchor": False,
        "decision": "prefiltered",
        "reason": "no keyword overlap with the topic or domains; not sent to the reviewer",
    }  # fmt: skip


def _cut_reason(reason: str, cap: int) -> str:
    return f"{reason} (cleared both bars but ranked below the {cap} best-scored papers kept)"


def _anchor_counts(decisions: list[dict[str, Any]]) -> dict[str, int]:
    """Decisions on anchor papers: ``screened`` and one count per decision."""
    rows = [d for d in decisions if d.get("anchor")]
    counts = {
        "screened": sum(d["reason"] != "retracted" for d in rows),
        "kept": 0,
        "rejected": 0,
        "unscored": 0,
    }
    for row in rows:
        counts[row["decision"]] = counts.get(row["decision"], 0) + 1
    return counts


async def run(ctx: StageContext) -> list[str]:
    candidates = ctx.artifacts.read_jsonl(4, "candidates.jsonl")
    research = ctx.config.research
    keywords = topic_keywords(ctx.topic, ctx.domains)
    anchor_ids = set(read_anchors(ctx.artifacts))
    eligible = [r for r in candidates if r.get("retracted") is not True]
    anchors = [r for r in eligible if str(r["paper_id"]) in anchor_ids]
    others = [r for r in eligible if str(r["paper_id"]) not in anchor_ids]
    graph_found = [r for r in others if _snowballed(r)]
    others = [r for r in others if not _snowballed(r)]
    to_screen, dropped = prefilter(others, keywords)
    bypassed = False
    if not to_screen:  # nothing overlaps: let the reviewer model judge everything instead
        to_screen, dropped, bypassed = list(others), [], True
    # Eligible anchors and snowballed papers bypass the keyword pre-filter.
    to_screen = [*anchors, *graph_found, *to_screen]

    batches = make_batches(to_screen)
    await ctx.progress(
        "screen_plan",
        candidates=len(candidates),
        to_screen=len(to_screen),
        batches=len(batches),
        prefiltered=[_prefiltered(r) for r in dropped],
        rules=SCREEN_RULES,
        min_relevance=research.min_relevance,
        min_quality=research.min_quality,
    )
    done = 0

    async def screen(index: int, batch: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        nonlocal done
        scored = await _screen_batch(ctx, batch, index)
        done += 1
        # Decisions against the bars; whether a paper makes the capped shortlist is only known
        # once every batch is in, so kept papers are announced with the shortlist.
        bars = (research.min_relevance, research.min_quality)
        rows = [
            _decision(r, scored.get(str(r["paper_id"])), *bars, str(r["paper_id"]) in anchor_ids)
            for r in batch
        ]
        await ctx.progress("screen_batch", index=done, total=len(batches), decisions=rows)
        return scored

    results = await gather_limited(
        [lambda i=i, b=b: screen(i, b) for i, b in enumerate(batches)],
        ctx.config.runtime.concurrency,
    )
    scored: dict[str, dict[str, Any]] = {}
    for result in results:
        scored.update(result)

    decisions: list[dict[str, Any]] = []
    shortlist: list[dict[str, Any]] = []
    by_id = {str(r["paper_id"]): r for r in candidates}
    dropped_ids = {str(r["paper_id"]) for r in dropped}
    for row in candidates:
        pid = str(row["paper_id"])
        if pid in dropped_ids:
            decisions.append(_prefiltered(row))
            continue
        decision = _decision(
            row, scored.get(pid), research.min_relevance, research.min_quality, pid in anchor_ids
        )
        decisions.append(decision)
        if decision["decision"] == "kept":
            shortlist.append(
                {
                    **by_id[pid],
                    "relevance_score": decision["relevance_score"],
                    "quality_score": decision["quality_score"],
                    "keep_reason": decision["reason"],
                    **({"anchor": True} if pid in anchor_ids else {}),
                }
            )
    shortlist.sort(key=lambda r: (r["relevance_score"], r["quality_score"]), reverse=True)
    # The cap ranks search results only: every kept anchor stays, on top of ``cap`` others.
    cap = research.max_shortlist
    ranked = [r for r in shortlist if not r.get("anchor")]
    central_ids: set[str] = set()
    if cap and len(ranked) > cap:
        # Rescue a few central papers: the reviewer's ranking ignores the citation graph.
        central = [r for r in ranked[cap:] if _graph(by_id[str(r["paper_id"])]).get("central")]
        central.sort(key=lambda r: _graph(by_id[str(r["paper_id"])])["seed_links"], reverse=True)
        central_ids = {str(r["paper_id"]) for r in central[:CENTRAL_QUOTA]}
        cut_ids = {str(r["paper_id"]) for r in ranked[cap:]} - central_ids
        shortlist = [r for r in shortlist if str(r["paper_id"]) not in cut_ids]
        for decision in decisions:
            if decision["paper_id"] in cut_ids:
                decision["decision"] = "below_cutoff"
                decision["reason"] = _cut_reason(decision["reason"], cap)
            elif decision["paper_id"] in central_ids:
                links = _graph(by_id[decision["paper_id"]])["seed_links"]
                decision["reason"] += (
                    f" (kept past the {cap}-paper cap as a central paper: {links} links to the "
                    "search's core papers)"
                )

    counts = {
        "candidates": len(candidates),
        "kept": len(shortlist),
        "rejected": sum(1 for d in decisions if d["decision"] == "rejected"),
        "below_cutoff": sum(1 for d in decisions if d["decision"] == "below_cutoff"),
        "unscored": sum(1 for d in decisions if d["decision"] == "unscored"),
        "prefiltered": len(dropped_ids),
        "central_kept_past_cap": len(central_ids),
        "snowballed_screened": len(graph_found),
    }
    if anchor_ids:
        counts["anchors"] = _anchor_counts(decisions)
    review = {
        "schema_version": 1,
        "rules": SCREEN_RULES,
        "thresholds": {
            "min_relevance": research.min_relevance,
            "min_quality": research.min_quality,
            "max_shortlist": cap,
        },
        "summary": counts,
        "decisions": decisions,
        "human_review": None,
    }
    ctx.artifacts.write_jsonl(STAGE, "shortlist.jsonl", shortlist)
    ctx.artifacts.write_json(STAGE, "review.json", review)
    ctx.artifacts.write_json(
        STAGE,
        "screen_meta.json",
        {
            "schema_version": 1,
            "outcome": "shortlist" if shortlist else "empty_shortlist",
            **counts,
            "batches": len(batches),
            "keywords": keywords,
            "prefilter_bypassed": bypassed,
            "generated_at": utc_now(),
        },
    )
    if not shortlist:
        raise StageFailure(
            "EMPTY_SHORTLIST",
            f"screening kept 0 of {len(candidates)} papers; refine the search strategy",
        )
    warnings = []
    if anchor_ids and counts["anchors"]["rejected"]:
        total_anchors = sum(d["anchor"] for d in decisions)
        warnings.append(
            f"{counts['anchors']['rejected']} of {total_anchors} PaperLab anchor "
            "papers were rejected by screening (reasons in review.json)"
        )
    if counts["unscored"]:
        warnings.append(
            f"{counts['unscored']} papers were not scored by the reviewer and were excluded"
        )
    return warnings

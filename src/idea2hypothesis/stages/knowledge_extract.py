"""Stage 6 - KNOWLEDGE_EXTRACT: one evidence card per shortlisted paper.

Each card states its evidence scope (``evidence_scope``: ``full_text`` or ``abstract``) and where
the text came from (``fulltext_source``). Reading order per shortlisted paper:

1. ``paperlab_model``: the paper model PaperLab published for the file of an anchor paper
   (the run's PaperLab corpora; SHA-256 from stage 4's ``anchors.jsonl``);
2. ``lab_pdf``: the PDF Paper Fetch Hub stored for its DOI, read by GROBID;
3. ``paperlab_queue``: a published model for a DOI requested through the PaperLab queue;
4. ``abstract``: the abstract.
"""

from __future__ import annotations

import asyncio
from typing import Any, TypedDict

from idea2hypothesis.literature.fulltext import FullText, FulltextPort
from idea2hypothesis.literature.fulltext_requests import (
    MAX_REQUEST_DOIS,
    FulltextRequestNotFound,
    ItemState,
    RequestItem,
    RequestState,
)
from idea2hypothesis.literature.models import normalise_doi
from idea2hypothesis.literature.providers.http import ProviderError
from idea2hypothesis.pipeline.contracts import CARD_FIELDS, Findings, card_id_for
from idea2hypothesis.pipeline.models import StageContext
from idea2hypothesis.stages.base import StageFailure, compact_json, gather_limited, request_json
from idea2hypothesis.stages.literature_collect import read_anchors
from idea2hypothesis.storage.runs import utc_now

STAGE = 6
EVIDENCE_SCOPE = "abstract"
FULLTEXT_SCOPE = "full_text"
MODEL_SOURCE = "paperlab_model"
PDF_SOURCE = "lab_pdf"
QUEUE_SOURCE = "paperlab_queue"
FULLTEXT_SOURCES = (MODEL_SOURCE, PDF_SOURCE, QUEUE_SOURCE, EVIDENCE_SCOPE)
POLL_SECONDS = 30
REQUEST_CHECKPOINT = "fulltext_requests.json"


def check_card_fields(data: Any) -> Findings:
    f = Findings()
    if not f.require(isinstance(data, dict), "the card must be a JSON object"):
        return f
    for key in CARD_FIELDS:
        value = data.get(key)
        f.require(
            key in data and (value is None or isinstance(value, str)),
            f"{key} must be a string or null",
        )
    return f


def render_card_markdown(card: dict[str, Any]) -> str:
    lines = [
        f"# {card['title']}",
        "",
        f"- Card: `{card['card_id']}`",
        f"- Paper: `{card['paper_id']}`",
    ]
    lines += [
        f"- Cite key: `{card['cite_key']}`",
        f"- Evidence scope: {card['evidence_scope']}"
        + (f" ({card['fulltext_source']})" if card.get("fulltext_source") else ""),
        "",
    ]
    for key in CARD_FIELDS:
        lines += [f"## {key.title()}", "", str(card[key]) if card[key] else "_unknown_", ""]
    return "\n".join(lines)


class _Fulltexts:
    """Full text per paper id with its source, and what could not be read (never fatal)."""

    def __init__(self) -> None:
        self.found: dict[str, tuple[FullText, str]] = {}
        self.missing_dois: set[str] = set()
        self.missing_models: list[str] = []
        self.errors: list[str] = []
        self.request_ids: list[str] = []
        self.pending: list[dict[str, str]] = []
        self.unavailable: list[dict[str, str | None]] = []

    def metadata(self) -> dict[str, Any]:
        return {
            "fulltext_request_id": next(iter(self.request_ids), None),
            "fulltext_request_ids": self.request_ids,
            "fulltext_missing_dois": sorted(self.missing_dois),
            "fulltext_missing_models": self.missing_models,
            "fulltext_pending_dois": self.pending,
            "fulltext_unavailable": self.unavailable,
            "fulltext_errors": list(dict.fromkeys(self.errors)),
        }


async def _fulltexts(ctx: StageContext, shortlist: list[dict[str, Any]]) -> _Fulltexts:
    out = _Fulltexts()
    port = ctx.fulltext
    if port is None:
        return out
    anchors = read_anchors(ctx.artifacts)

    async def one(paper: dict[str, Any]) -> None:
        pid = str(paper["paper_id"])
        await ctx.safe_point()
        hashes = (anchors.get(pid) or {}).get("sha256") or []
        for sha in hashes:
            try:
                text = await port.fetch_model(sha)
            except ProviderError as exc:
                out.errors.append(f"{pid} (PaperLab model): {exc}")
                continue
            if text is not None:
                out.found[pid] = (text, MODEL_SOURCE)
                return
        if hashes:
            out.missing_models.append(pid)
        doi = normalise_doi(str(paper.get("doi") or ""))
        if not doi:
            return
        try:
            text = await port.fetch(doi)
        except ProviderError as exc:
            out.errors.append(f"{doi}: {exc}")
            text = None
        if text is None:
            out.missing_dois.add(doi)
        else:
            out.found[pid] = (text, PDF_SOURCE)

    await gather_limited([lambda p=p: one(p) for p in shortlist], ctx.config.runtime.concurrency)
    out.missing_models.sort()
    return out


class _RequestRecord(TypedDict):
    dois: list[str]
    invalid: list[str]


def _recorded_requests(ctx: StageContext) -> dict[str, _RequestRecord]:
    for attempt in range(ctx.attempt, 0, -1):
        saved = ctx.artifacts.read_partial(STAGE, attempt, REQUEST_CHECKPOINT)
        if saved is not None:
            return saved
    return {}


async def _apply_queue_item(
    read: _Fulltexts, fulltext: FulltextPort, item: RequestItem, paper_ids: list[str]
) -> None:
    doi = item.doi
    if item.state == ItemState.READY and item.paper_id is not None:
        try:
            text = await fulltext.fetch_model(item.paper_id)
            if text is None:
                raise ProviderError(f"paper model {item.paper_id} has no body text")
        except ProviderError as exc:
            read.errors.append(f"{doi} (PaperLab queue): {exc}")
        else:
            for pid in paper_ids:
                read.found[pid] = (text, QUEUE_SOURCE)
            read.missing_dois.discard(doi)
    elif doi in read.missing_dois:
        if item.state.pending:
            read.pending.append({"doi": doi, "state": item.state})
        else:
            read.unavailable.append({"doi": doi, "state": item.state, "reason": item.reason})


async def _queue_fulltexts(
    ctx: StageContext, shortlist: list[dict[str, Any]], read: _Fulltexts
) -> None:
    port, fulltext = ctx.fulltext_requests, ctx.fulltext
    if port is None or fulltext is None:
        return
    papers_by_doi: dict[str, list[str]] = {}
    for paper in shortlist:
        doi = normalise_doi(str(paper.get("doi") or ""))
        if doi:
            papers_by_doi.setdefault(doi, []).append(str(paper["paper_id"]))

    records = _recorded_requests(ctx)
    states: dict[str, RequestState] = {}

    async def refresh(request_id: str) -> None:
        try:
            states[request_id] = await port.status(request_id)
        except FulltextRequestNotFound as exc:
            records.pop(request_id)
            states.pop(request_id, None)
            read.errors.append(str(exc))
        except ProviderError as exc:
            read.errors.append(f"PaperLab request {request_id}: {exc}")

    def relevant_ids() -> list[str]:
        return [rid for rid, batch in records.items() if papers_by_doi.keys() & batch["dois"]]

    def persist() -> None:
        read.request_ids = relevant_ids()
        ctx.artifacts.write_partial(STAGE, ctx.attempt, REQUEST_CHECKPOINT, records)
        ctx.artifacts.write_json(
            STAGE, "knowledge_meta.json", {"schema_version": 1, **read.metadata()}
        )

    for request_id in relevant_ids():
        await ctx.safe_point()
        await refresh(request_id)
    submitted = {doi for batch in records.values() for doi in batch["dois"]}
    missing = sorted(read.missing_dois - submitted)
    for start in range(0, len(missing), MAX_REQUEST_DOIS):
        await ctx.safe_point()
        batch = missing[start : start + MAX_REQUEST_DOIS]
        try:
            state = await port.request(
                ctx.run_id, batch, batch if ctx.config.research.fulltext_required else []
            )
        except ProviderError as exc:
            read.errors.append(f"PaperLab full-text request: {exc}")
            continue
        records[state.request_id] = {"dois": batch, "invalid": list(state.invalid)}
        states[state.request_id] = state
        persist()
        await ctx.progress("fulltext_requested", request_id=state.request_id)
    if records or read.errors:
        persist()

    wait = ctx.config.research.fulltext_wait_seconds if ctx.try_index == 0 else 0
    deadline = ctx.clock() + wait
    while pending := [
        rid for rid, state in states.items()
        if any(item.state.pending and item.doi in read.missing_dois for item in state.items)
    ]:  # fmt: skip
        remaining = deadline - ctx.clock()
        if remaining <= 0:
            break
        await ctx.safe_point()
        await ctx.sleep(min(POLL_SECONDS, remaining))
        await ctx.safe_point()
        remaining = deadline - ctx.clock()
        if remaining <= 0:
            break
        try:
            async with asyncio.timeout(remaining):
                await gather_limited(
                    [lambda rid=rid: refresh(rid) for rid in pending],
                    ctx.config.runtime.concurrency,
                )
        except TimeoutError:
            break

    for request_id in relevant_ids():
        batch_record = records[request_id]
        for doi in sorted(read.missing_dois.intersection(batch_record["invalid"])):
            read.unavailable.append({"doi": doi, "state": "invalid", "reason": "invalid DOI"})
        state = states.get(request_id)
        if state is None:
            continue
        for item in state.items:
            doi = item.doi
            if doi in papers_by_doi and doi in batch_record["dois"]:
                await ctx.safe_point()
                await _apply_queue_item(read, fulltext, item, papers_by_doi[doi])
    if read.request_ids:
        persist()


async def _extract(
    ctx: StageContext, paper: dict[str, Any], full: tuple[FullText, str] | None = None
) -> dict[str, Any]:
    authors = [a.get("name", "") for a in paper.get("authors", [])[:5] if isinstance(a, dict)]
    view: dict[str, Any] = {
        "paper_id": paper["paper_id"],
        "title": paper.get("title", ""),
        "authors": authors,
        "year": paper.get("year") or None,
        "venue": paper.get("venue") or None,
        "abstract": paper.get("abstract", "") or (full[0].abstract if full else ""),
    }
    template, scope, source = "knowledge_extract", EVIDENCE_SCOPE, EVIDENCE_SCOPE
    if full is not None:
        view["sections"] = full[0].excerpt()
        template, scope, source = "knowledge_extract_fulltext", FULLTEXT_SCOPE, full[1]
    prompt = ctx.prompts.render(template, topic=ctx.topic, paper_json=compact_json(view))
    data, _ = await request_json(
        ctx, prompt, label=f"knowledge_extract {paper['paper_id']}", validate=check_card_fields
    )
    return {
        "schema_version": 1,
        "card_id": card_id_for(str(paper["paper_id"])),
        "paper_id": paper["paper_id"],
        "title": paper.get("title", ""),
        "cite_key": paper.get("cite_key", ""),
        "year": paper.get("year") or None,
        "venue": paper.get("venue") or None,
        "doi": paper.get("doi") or None,
        "arxiv_id": paper.get("arxiv_id") or None,
        "url": paper.get("url") or None,
        "evidence_scope": scope,
        "fulltext_source": source,
        **{k: (data[k].strip() or None) if isinstance(data[k], str) else None for k in CARD_FIELDS},
        "generated_at": utc_now(),
    }


def _partial_name(paper: dict[str, Any]) -> str:
    return f"{card_id_for(str(paper['paper_id']))}.json"


async def run(ctx: StageContext) -> list[str]:
    shortlist = ctx.artifacts.read_jsonl(5, "shortlist.jsonl")
    if not shortlist:
        raise StageFailure("EMPTY_SHORTLIST", "stage 6 needs a non-empty shortlist")
    read = await _fulltexts(ctx, shortlist)
    await _queue_fulltexts(ctx, shortlist, read)
    fulltexts = read.found
    count, total = len(fulltexts), len(shortlist)
    if ctx.config.research.fulltext_required and (count < 5 or count * 10 < total * 7):
        ctx.artifacts.write_json(
            STAGE,
            "knowledge_meta.json",
            {"schema_version": 1, "shortlist_size": total, **read.metadata()},
        )
        request_ids = ", ".join(read.request_ids) or "none"
        raise StageFailure(
            "FULLTEXT_COVERAGE",
            f"Full text available for {count}/{total} shortlisted papers. "
            "Stage 6 requires at least 70% and at least 5 papers. "
            f"PaperLab request IDs: {request_ids}.",
        )
    skipped: list[dict[str, str]] = []
    papers: list[dict[str, Any]] = []
    for paper in shortlist:
        if str(paper.get("abstract") or "").strip() or str(paper["paper_id"]) in fulltexts:
            papers.append(paper)
        else:
            skipped.append({"paper_id": str(paper["paper_id"]), "reason": "no abstract available"})

    # Reuse partial cards when the same evidence source is still available.
    cached: dict[str, dict[str, Any]] = {}
    for paper in papers:
        card = ctx.artifacts.read_partial(STAGE, ctx.attempt, _partial_name(paper))
        pid = str(paper["paper_id"])
        full = fulltexts.get(pid)
        source = full[1] if full else EVIDENCE_SCOPE
        if isinstance(card, dict) and card.get("paper_id") == pid and _source(card) == source:
            cached[pid] = card
    await ctx.progress("cards_plan", total=len(papers), cached=len(cached), skipped=len(skipped))
    done = 0

    async def extract(paper: dict[str, Any]) -> dict[str, Any]:
        nonlocal done
        card = cached.get(str(paper["paper_id"]))
        if card is None:
            card = await _extract(ctx, paper, fulltexts.get(str(paper["paper_id"])))
            ctx.artifacts.write_partial(STAGE, ctx.attempt, _partial_name(paper), card)
        done += 1
        await ctx.progress(
            "card", partial=_partial_name(paper), card_id=card["card_id"], index=done,
            total=len(papers),
        )  # fmt: skip
        return card

    ordered = sorted(papers, key=lambda p: str(p["paper_id"]) not in cached)
    cards = await gather_limited(
        [lambda p=p: extract(p) for p in ordered], ctx.config.runtime.concurrency
    )
    if not cards:
        raise StageFailure("NO_CARDS", "no shortlisted paper has an abstract to extract from")
    for card in cards:
        ctx.artifacts.write_json(STAGE, f"cards/{card['card_id']}.json", card)
        ctx.artifacts.write_text(STAGE, f"cards/{card['card_id']}.md", render_card_markdown(card))
    ctx.artifacts.write_json(
        STAGE,
        "knowledge_meta.json",
        {
            "schema_version": 1,
            "shortlist_size": len(shortlist),
            "cards": len(cards),
            "evidence_scope": FULLTEXT_SCOPE if any(
                c["evidence_scope"] == FULLTEXT_SCOPE for c in cards
            ) else EVIDENCE_SCOPE,
            "full_text_cards": sum(1 for c in cards if c["evidence_scope"] == FULLTEXT_SCOPE),
            "fulltext_sources": {
                name: sum(1 for c in cards if _source(c) == name) for name in FULLTEXT_SOURCES
            },
            **read.metadata(),
            "skipped": skipped,
            "generated_at": utc_now(),
        },
    )  # fmt: skip
    warnings = [f"{s['paper_id']}: {s['reason']}" for s in skipped]
    if read.errors:
        warnings.append(f"{len(set(read.errors))} full-text lookup errors; see knowledge_meta.json")
    return warnings


def _source(card: dict[str, Any]) -> str:
    """Where a card's text came from (cards from before ``fulltext_source`` by their scope)."""
    if card.get("fulltext_source"):
        return str(card["fulltext_source"])
    return PDF_SOURCE if card.get("evidence_scope") == FULLTEXT_SCOPE else EVIDENCE_SCOPE

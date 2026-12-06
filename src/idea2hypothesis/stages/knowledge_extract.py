"""Stage 6 - KNOWLEDGE_EXTRACT: one evidence card per shortlisted paper.

Each card states its evidence scope (``evidence_scope``: ``full_text`` or ``abstract``) and where
the text came from (``fulltext_source``). Reading order per shortlisted paper:

1. ``paperlab_model``: the paper model PaperLab published for the file of an anchor paper
   (the run's PaperLab corpora; SHA-256 from stage 4's ``anchors.jsonl``);
2. ``lab_pdf``: the PDF Paper Fetch Hub stored for its DOI, read by GROBID;
3. ``abstract``: the abstract.
"""

from __future__ import annotations

from typing import Any

from idea2hypothesis.literature.fulltext import FullText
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
FULLTEXT_SOURCES = (MODEL_SOURCE, PDF_SOURCE, EVIDENCE_SCOPE)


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
    if card.get("retracted") is True:
        lines += ["**Retracted**", ""]
    for key in CARD_FIELDS:
        lines += [f"## {key.title()}", "", str(card[key]) if card[key] else "_unknown_", ""]
    return "\n".join(lines)


class _Fulltexts:
    """Full text per paper id with its source, and what could not be read (never fatal)."""

    def __init__(self) -> None:
        self.found: dict[str, tuple[FullText, str]] = {}
        self.missing_dois: list[str] = []
        self.missing_models: list[str] = []
        self.errors: list[str] = []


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
        doi = str(paper.get("doi") or "").strip()
        if not doi:
            return
        try:
            text = await port.fetch(doi)
        except ProviderError as exc:
            out.errors.append(f"{doi}: {exc}")
            return
        if text is None:
            out.missing_dois.append(doi)
        else:
            out.found[pid] = (text, PDF_SOURCE)

    await gather_limited([lambda p=p: one(p) for p in shortlist], ctx.config.runtime.concurrency)
    out.missing_dois.sort()
    out.missing_models.sort()
    return out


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
        "retracted": paper.get("retracted") is True,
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
    fulltexts = read.found
    skipped: list[dict[str, str]] = []
    papers: list[dict[str, Any]] = []
    for paper in shortlist:
        if str(paper.get("abstract") or "").strip() or str(paper["paper_id"]) in fulltexts:
            papers.append(paper)
        else:
            skipped.append({"paper_id": str(paper["paper_id"]), "reason": "no abstract available"})

    # Cards written before a pause or a retried try of this attempt are reused, not re-extracted.
    cached: dict[str, dict[str, Any]] = {}
    for paper in papers:
        card = ctx.artifacts.read_partial(STAGE, ctx.attempt, _partial_name(paper))
        if isinstance(card, dict) and card.get("paper_id") == paper["paper_id"]:
            cached[str(paper["paper_id"])] = card
    await ctx.progress("cards_plan", total=len(papers), cached=len(cached), skipped=len(skipped))
    done = 0

    async def extract(paper: dict[str, Any]) -> dict[str, Any]:
        nonlocal done
        card = cached.get(str(paper["paper_id"]))
        if card is None:
            card = await _extract(ctx, paper, fulltexts.get(str(paper["paper_id"])))
            ctx.artifacts.write_partial(STAGE, ctx.attempt, _partial_name(paper), card)
        else:
            card = {**card, "retracted": paper.get("retracted") is True}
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
            # DOIs the lab has no PDF for: queue them in Paper Fetch Hub, then redo stage 6.
            "fulltext_missing_dois": read.missing_dois,
            # Anchor papers with a file hash but no published PaperLab model: publish, then redo.
            "fulltext_missing_models": read.missing_models,
            "fulltext_errors": read.errors,
            "skipped": skipped,
            "generated_at": utc_now(),
        },
    )  # fmt: skip
    warnings = [f"{s['paper_id']}: {s['reason']}" for s in skipped]
    if read.errors:
        warnings.append(f"full text unavailable for {len(read.errors)} papers; abstracts used")
    return warnings


def _source(card: dict[str, Any]) -> str:
    """Where a card's text came from (cards from before ``fulltext_source`` by their scope)."""
    if card.get("fulltext_source"):
        return str(card["fulltext_source"])
    return PDF_SOURCE if card.get("evidence_scope") == FULLTEXT_SCOPE else EVIDENCE_SCOPE

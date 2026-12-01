"""One-hop citation snowball over OpenAlex: find central papers a flat keyword search misses.

Keyword queries rank by text match, so a paper that the field's work keeps citing can be absent
when its title uses other words. Following Wohlin's snowballing (backward: the seeds' reference
lists; forward: works citing the seeds) and the seed-link ranking of citation-mapping tools
(Connected Papers, Litmaps: co-citation plus bibliographic coupling), every work is scored by its
links to a seed set:

* ``cited_by_seeds``: how many seeds cite it (co-citation by the seed set, backward);
* ``cites_seeds``: how many seeds it cites (bibliographic coupling with the seed set, forward).

Seeds are the run's PaperLab anchors plus papers returned by two or more planned queries (not by
citation count, which pulls in the field's generic classics). Backward links come free with the
search results (``referenced_works``); seeds without them are looked up by OpenAlex id or DOI.
Forward citations cost one request per seed, for a few seeds. Works with at least ``min_links``
seed links that are not in the pool yet are added (at most ``max_added``, a third of them from
forward citations), with no year filter: references are older by nature. Relevance is still
judged by the stage 5 reviewer model.

Failures are recorded in ``errors`` and never raised: the keyword results stand on their own.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from idea2hypothesis.literature.models import Paper, normalise_doi, normalise_title
from idea2hypothesis.literature.providers.http import ProviderError

MAX_SEEDS = 30
MIN_SEEDS = 5
FORWARD_SEEDS = 8
FORWARD_PER_SEED = 25
LOOKUP_SLICE = 50


class CitationGraphPort(Protocol):
    """The OpenAlex calls the snowball needs (:class:`OpenAlexProvider` implements it)."""

    async def lookup(
        self, *, openalex_ids: Sequence[str] = (), dois: Sequence[str] = ()
    ) -> list[Paper]: ...

    async def citing(self, work_id: str, *, limit: int = 25) -> list[Paper]: ...


def openalex_id(paper: Paper) -> str:
    """The paper's OpenAlex work id (``W123``), or ``""``."""
    for record in paper.source_records:
        if record.provider == "openalex":
            short = record.source_id.rsplit("/", 1)[-1]
            if re.fullmatch(r"W\d+", short):
                return short
    return ""


@dataclass
class GraphInfo:
    cited_by_seeds: int = 0
    cites_seeds: int = 0
    seed: bool = False
    origin: str = "search"  # search | backward | forward

    @property
    def seed_links(self) -> int:
        return self.cited_by_seeds + self.cites_seeds

    def to_dict(self, min_links: int) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "origin": self.origin,
            "cited_by_seeds": self.cited_by_seeds,
            "cites_seeds": self.cites_seeds,
            "seed_links": self.seed_links,
            "central": self.seed_links >= min_links,
        }


@dataclass
class SnowballResult:
    added: list[Paper] = field(default_factory=list)
    #: By OpenAlex id, for every work with a seed link and every seed.
    graph: dict[str, GraphInfo] = field(default_factory=dict)
    min_links: int = 2
    stats: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def info(self, paper: Paper) -> GraphInfo | None:
        wid = openalex_id(paper)
        return self.graph.get(wid) if wid else None


def pick_seeds(
    papers: Sequence[Paper],
    query_hits: dict[str, int],
    anchor_ids: set[str],
    keywords: Sequence[str],
) -> list[Paper]:
    """Anchors, then papers hit by 2+ planned queries; topped up by title keyword overlap.

    ``query_hits`` counts planned queries per normalised title.
    """
    hits = {p.paper_id: query_hits.get(normalise_title(p.title), 0) for p in papers}
    anchors = [p for p in papers if p.paper_id in anchor_ids]
    ranked = sorted(
        (p for p in papers if p.paper_id not in anchor_ids),
        key=lambda p: (hits[p.paper_id], p.citation_count),
        reverse=True,
    )
    seeds = anchors + [p for p in ranked if hits[p.paper_id] >= 2]
    if len(seeds) < MIN_SEEDS:
        words = [k.lower() for k in keywords]
        chosen = {p.paper_id for p in seeds}
        for paper in ranked:
            if len(seeds) >= MIN_SEEDS:
                break
            title = paper.title.lower()
            if paper.paper_id not in chosen and sum(1 for w in words if w in title) >= 2:
                seeds.append(paper)
    return seeds[:MAX_SEEDS]


async def _references(
    seeds: Sequence[Paper], openalex: CitationGraphPort, result: SnowballResult
) -> dict[str, tuple[str, ...]]:
    """Reference lists by seed paper id; seeds without one are looked up (one request per 50)."""
    refs = {s.paper_id: s.references for s in seeds if s.references}
    missing = [s for s in seeds if not s.references]
    if not missing:
        return refs
    ids = [openalex_id(s) for s in missing if openalex_id(s)]
    dois = [s.doi for s in missing if not openalex_id(s) and s.doi]
    try:
        found = await openalex.lookup(openalex_ids=ids, dois=dois)
    except ProviderError as exc:
        result.errors.append(f"reference lookup: {exc}")
        return refs
    result.stats["requests"] += math.ceil(len(ids) / 50) + math.ceil(len(dois) / 50)
    by_id = {openalex_id(p): p for p in found}
    by_doi = {normalise_doi(p.doi): p for p in found if p.doi}
    for seed in missing:
        hit = by_id.get(openalex_id(seed)) or by_doi.get(normalise_doi(seed.doi))
        if hit is not None and hit.references:
            refs[seed.paper_id] = hit.references
            # A seed found only by S2/arXiv gets its OpenAlex id for the forward step.
            result.stats.setdefault("_resolved", {})[seed.paper_id] = openalex_id(hit)
    return refs


async def snowball(
    pool: Sequence[Paper],
    seeds: Sequence[Paper],
    openalex: CitationGraphPort,
    *,
    max_added: int = 25,
) -> SnowballResult:
    """Score ``pool`` by seed links and add up to ``max_added`` central works from outside it."""
    result = SnowballResult(stats={"seeds": len(seeds), "requests": 0})
    refs = await _references(seeds, openalex, result)
    resolved: dict[str, str] = result.stats.pop("_resolved", {})
    seed_wids = {resolved.get(s.paper_id) or openalex_id(s) for s in seeds} - {""}
    result.stats["seeds_with_refs"] = len(refs)
    result.min_links = max(2, math.ceil(0.1 * len(refs)))

    def node(wid: str) -> GraphInfo:
        return result.graph.setdefault(wid, GraphInfo())

    for wid in seed_wids:
        node(wid).seed = True
    backward = Counter(w for ids in refs.values() for w in set(ids))
    for wid, count in backward.items():
        node(wid).cited_by_seeds = count

    # Forward: the most-cited works citing each of a few seeds (anchors first, as given).
    citing: dict[str, Paper] = {}
    forward_seeds = [w for w in (resolved.get(s.paper_id) or openalex_id(s) for s in seeds) if w]
    for wid in forward_seeds[:FORWARD_SEEDS]:
        try:
            papers = await openalex.citing(wid, limit=FORWARD_PER_SEED)
        except ProviderError as exc:
            result.errors.append(f"forward citations of {wid}: {exc}")
            continue
        result.stats["requests"] += 1
        for paper in papers:
            citing.setdefault(openalex_id(paper), paper)
    citing.pop("", None)

    # Coupling for everything whose references are known: pool papers and citing works.
    in_pool = {openalex_id(p) for p in pool} - {""}
    for paper in [*pool, *citing.values()]:
        wid = openalex_id(paper)
        if wid and paper.references:
            linked = len(set(paper.references) & seed_wids)
            if linked:
                node(wid).cites_seeds = linked

    central = [
        wid
        for wid, info in result.graph.items()
        if wid not in in_pool and not info.seed and info.seed_links >= result.min_links
    ]
    known = {wid: p for wid, p in citing.items()}
    central.sort(key=lambda w: result.graph[w].seed_links, reverse=True)
    # Metadata (and so citation counts) for the best-linked slice first: one request of 50.
    to_fetch = [w for w in central if w not in known][:LOOKUP_SLICE]
    if to_fetch:
        try:
            for paper in await openalex.lookup(openalex_ids=to_fetch):
                known[openalex_id(paper)] = paper
            result.stats["requests"] += math.ceil(len(to_fetch) / 50)
        except ProviderError as exc:
            result.errors.append(f"metadata lookup: {exc}")
    ranked = sorted(
        (w for w in central if w in known and known[w].title.strip()),
        key=lambda w: (result.graph[w].seed_links, known[w].citation_count),
        reverse=True,
    )
    # Citing works are mostly recent and little cited; backward finds are the central classics.
    chosen: list[str] = []
    forward_room = max_added // 3
    for wid in ranked:
        if len(chosen) >= max_added:
            break
        info = result.graph[wid]
        if info.cites_seeds > info.cited_by_seeds:
            if forward_room <= 0:
                continue
            forward_room -= 1
        chosen.append(wid)
    for wid in chosen:
        info = result.graph[wid]
        info.origin = "backward" if info.cited_by_seeds >= info.cites_seeds else "forward"
        result.added.append(known[wid])
    result.stats.update(
        candidates_outside_pool=len(central),
        added=len(result.added),
        min_links=result.min_links,
        forward_seeds=min(len(forward_seeds), FORWARD_SEEDS),
    )
    return result

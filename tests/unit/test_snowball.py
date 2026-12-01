"""Citation snowball: seed choice, seed-link scoring, additions, failures (offline fake graph)."""

from __future__ import annotations

from collections.abc import Sequence

import httpx
import pytest

from idea2hypothesis.literature.dedup import deduplicate
from idea2hypothesis.literature.models import Paper, SourceRecord, normalise_title
from idea2hypothesis.literature.providers.http import ProviderError
from idea2hypothesis.literature.providers.openalex import parse_work
from idea2hypothesis.literature.snowball import openalex_id, pick_seeds, snowball


def _paper(wid: str, title: str, refs: Sequence[str] = (), cites: int = 0) -> Paper:
    return Paper(
        paper_id="",
        title=title,
        citation_count=cites,
        source_records=(SourceRecord("openalex", f"https://openalex.org/{wid}"),),
        references=tuple(refs),
    )


class FakeGraph:
    def __init__(self, works: dict[str, Paper], citing: dict[str, list[Paper]]) -> None:
        self.works = works
        self.citing_map = citing
        self.calls: list[str] = []
        self.fail_forward = False

    async def lookup(
        self, *, openalex_ids: Sequence[str] = (), dois: Sequence[str] = ()
    ) -> list[Paper]:
        self.calls.append("lookup")
        return [self.works[w] for w in openalex_ids if w in self.works]

    async def citing(self, work_id: str, *, limit: int = 25) -> list[Paper]:
        self.calls.append(f"citing:{work_id}")
        if self.fail_forward:
            raise ProviderError("openalex: HTTP 429 (rate limited)")
        return self.citing_map.get(work_id, [])[:limit]


def _pool() -> list[Paper]:
    # Five seeds that all cite W100 (the central classic) and three of them W101.
    seeds = [
        _paper(
            f"W{i}",
            f"staleness aware federated learning part {i}",
            ["W100", "W101"] if i < 3 else ["W100"],
        )
        for i in range(1, 6)
    ]
    other = _paper("W50", "unrelated keyword hit about federated pizza", ["W999"])
    unique, _ = deduplicate([*seeds, other])
    return unique


@pytest.mark.asyncio
async def test_backward_and_forward_links_add_central_papers() -> None:
    pool = _pool()
    hits = {normalise_title(p.title): 2 for p in pool if "staleness" in p.title}
    seeds = pick_seeds(pool, hits, set(), ["staleness", "federated"])
    assert {openalex_id(s) for s in seeds} == {f"W{i}" for i in range(1, 6)}

    classic = _paper("W100", "Communication-efficient learning of deep networks", cites=9000)
    rare = _paper("W101", "Asynchronous SGD with delays", cites=50)
    citer = _paper("W200", "A survey of asynchronous federated learning", ["W1", "W2", "W3"], 300)
    lone = _paper("W201", "Cites one seed only", ["W1"], 5000)
    graph = FakeGraph({"W100": classic, "W101": rare}, {"W1": [citer, lone]})

    result = await snowball(pool, seeds, graph, max_added=10)

    added = {openalex_id(p): p for p in result.added}
    assert set(added) == {"W100", "W101", "W200"}  # W201 links one seed only: not central
    assert result.graph["W100"].cited_by_seeds == 5
    assert result.graph["W100"].origin == "backward"
    assert result.graph["W200"].cites_seeds == 3
    assert result.graph["W200"].origin == "forward"
    assert result.graph["W1"].seed
    assert "W50" not in result.graph  # no seed link
    assert result.stats["added"] == 3 and result.stats["seeds_with_refs"] == 5


@pytest.mark.asyncio
async def test_forward_failure_is_recorded_not_raised() -> None:
    pool = _pool()
    graph = FakeGraph({"W100": _paper("W100", "Classic")}, {})
    graph.fail_forward = True
    result = await snowball(pool, pool[:5], graph, max_added=5)
    assert [openalex_id(p) for p in result.added] == ["W100"]
    assert result.errors and "429" in result.errors[0]


@pytest.mark.asyncio
async def test_max_added_caps_additions() -> None:
    pool = _pool()
    graph = FakeGraph({"W100": _paper("W100", "A"), "W101": _paper("W101", "B")}, {})
    result = await snowball(pool, pool[:5], graph, max_added=1)
    assert [openalex_id(p) for p in result.added] == ["W100"]


def test_parse_work_keeps_referenced_works_and_dedup_merges_them() -> None:
    work = parse_work(
        {
            "id": "https://openalex.org/W1",
            "ids": {"openalex": "https://openalex.org/W1"},
            "title": "A paper",
            "doi": "https://doi.org/10.1/x",
            "referenced_works": ["https://openalex.org/W7", "https://openalex.org/W8"],
        }
    )
    assert work.references == ("W7", "W8")
    s2 = Paper(paper_id="", title="A paper", doi="10.1/x", citation_count=99)
    merged, _ = deduplicate([s2, work])
    assert merged[0].references == ("W7", "W8")
    assert "references" not in merged[0].to_dict()


def test_s2_without_key_tries_once() -> None:
    from idea2hypothesis.literature.providers.semantic_scholar import SemanticScholarProvider

    provider = SemanticScholarProvider(httpx.AsyncClient())
    assert provider._max_retries == 1
    keyed = SemanticScholarProvider(httpx.AsyncClient(), api_key="k", max_retries=3)
    assert keyed._max_retries == 3


async def test_pipeline_snowball_reaches_screening(tmp_path) -> None:
    """Stage 4 adds a central paper with no keyword overlap; stage 5 screens it anyway."""
    import dataclasses

    from idea2hypothesis.pipeline.runner import run_pipeline
    from tests.conftest import make_services, request

    classic = _paper("W9001", "Zebra xylophone quandaries", cites=7000)
    seeds = {f"W{1000 + i}": _paper(f"W{1000 + i}", f"seed {i}", ["W9001"]) for i in range(1, 13)}
    graph = FakeGraph({**seeds, "W9001": classic}, {})
    services = dataclasses.replace(
        make_services(tmp_path, review={"mode": "auto"}), citations=graph
    )
    result = await run_pipeline(request(), services)
    art = services.store.artifacts(result.run_id)

    meta = art.read_json(4, "search_meta.json")
    assert meta["snowball"]["added"] == 1 and not meta["snowball"]["errors"]
    rows = {r["title"]: r for r in art.read_jsonl(4, "candidates.jsonl")}
    assert rows[classic.title]["graph"]["origin"] == "backward"
    assert rows[classic.title]["graph"]["central"] is True
    assert meta["unique"] == len(rows)
    review = art.read_json(5, "review.json")
    decision = next(d for d in review["decisions"] if d["title"] == classic.title)
    assert decision["decision"] != "prefiltered"
    assert review["summary"]["snowballed_screened"] == 1


def test_snowball_view_lists_added_then_central() -> None:
    from idea2hypothesis.api.platform_events import _snowball_view

    rows = [
        {"paper_id": "a", "title": "A", "citation_count": 9,
         "graph": {"origin": "backward", "seed_links": 3, "seed": False}},
        {"paper_id": "b", "title": "B", "citation_count": 5,
         "graph": {"origin": "search", "seed_links": 9, "central": True, "seed": False}},
        {"paper_id": "c", "title": "C", "graph": {"origin": "search", "seed_links": 1}},
        {"paper_id": "d", "title": "D", "graph": {"origin": "search", "seed": True}},
        {"paper_id": "e", "title": "E"},
    ]  # fmt: skip
    view = _snowball_view({"snowball": {"added": 1}}, rows)
    assert view is not None and view["added"] == 1
    assert [p["paper_id"] for p in view["papers"]] == ["a", "b"]
    assert _snowball_view({}, rows) is None

"""PaperLab corpora as anchor papers: reading, stage 4/5 handling and full text in stage 6.

All offline: the Worker and OpenAlex are an ``httpx.MockTransport``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from idea2hypothesis.config import config_from_dict
from idea2hypothesis.literature.corpus import CORPUS_PROVIDER, GatewayCorpora, read_corpora
from idea2hypothesis.literature.fulltext import (
    GatewayFulltext,
    parse_paper_model,
    published_model_id,
)
from idea2hypothesis.literature.lab import LabGateway
from idea2hypothesis.literature.providers.openalex import OpenAlexProvider
from idea2hypothesis.literature.search import SOURCE_INFO, build_literature
from idea2hypothesis.pipeline.runner import run_pipeline
from idea2hypothesis.stages.literature_collect import _anchor_warnings
from tests.conftest import make_services, request
from tests.fixtures.fixture_literature import OFFTOPIC_MARK

WORKER = "https://worker.test/internal"
C_NEW = "00000000-0000-4000-8000-000000000001"  # new store
C_LEGACY = "00000000-0000-4000-8000-000000000002"  # new store 204, legacy store has it
C_MISSING = "00000000-0000-4000-8000-000000000003"  # 204 then 404
C_CONFLICT = "00000000-0000-4000-8000-000000000004"  # new store 409, legacy 404
SHA_A = "a" * 64
SHA_B = "b" * 64
SEARCH_TITLE = "Sleep duration and academic performance in university students"


def _ids(**extra: Any) -> dict[str, Any]:
    return {"sha256": [], "paperIds": [], "libraryIds": [], **extra}


MEMBERS_NEW = [
    {"memberId": "m1", "title": "Seven", "identifiers": _ids(doi="10.1000/w7",
                                                             sha256=[f"sha256:{SHA_A}"])},
    {"memberId": "m2", "identifiers": _ids(openalexId="https://openalex.org/W8")},
    {"memberId": "m3", "title": "Only a title", "identifiers": _ids()},
    {"memberId": "m4", "identifiers": _ids(sha256=[SHA_B])},  # DOI only in its published model
    {"memberId": "m6", "identifiers": _ids(doi="https://doi.org/10.1000/fixture.1")},
]  # fmt: skip
MEMBERS_LEGACY = [{"memberId": "m5", "identifiers": _ids(doi="10.1000/w10")}]


def paper_model(doi: str | None, sections: list[tuple[str, str, str]]) -> dict[str, Any]:
    """A ``paper-model-v1`` document: sections are ``(id, role, title)``, one body block each."""
    return {
        "format": "paperlab-paper-model",
        "schemaVersion": 1,
        "document": {
            "source": {"kind": "pdf", "sha256": None, "pageCount": 3},
            "metadata": {"title": "M", "doi": doi, "abstract": None},
            "sections": [
                {"id": i, "parentId": None, "title": t, "level": 1, "role": r, "page": 1}
                for i, r, t in sections
            ],
            "blocks": [
                {
                    "id": f"b{i}",
                    "sectionId": i,
                    "kind": "body",
                    "page": 1,
                    "text": f"{t} text  of the paper.",
                    "textHash": "h",
                }
                for i, _, t in sections
            ]
            + [
                {
                    "id": "r1",
                    "sectionId": "s9",
                    "kind": "reference",
                    "page": 3,
                    "text": "A reference.",
                    "textHash": "h",
                }
            ],  # fmt: skip
            "references": [],
        },
    }


def work(value: str) -> dict[str, Any]:
    if value.startswith("10.1000/fixture."):
        title, doi, oid = SEARCH_TITLE, value, "W1001"
    else:
        n = int(value.rsplit("w", 1)[-1].lstrip("W"))
        title = f"OpenAlex work {n}" + (f" {OFFTOPIC_MARK}" if n == 10 else "")
        doi, oid = f"10.1000/w{n}", f"W{n}"
    return {
        "id": f"https://openalex.org/{oid}", "title": title, "publication_year": 2020,
        "cited_by_count": 1, "doi": f"https://doi.org/{doi}",
        "ids": {"openalex": f"https://openalex.org/{oid}"},
        "abstract_inverted_index": {"Real": [0], "abstract": [1]}, "authorships": [],
    }  # fmt: skip


class Lab:
    """Fake Worker routes (corpora, paper models, GROBID) plus OpenAlex."""

    def __init__(self) -> None:
        self.paths: list[str] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.openalex.org":
            flt = request.url.params.get("filter", "")
            values = flt.split(":", 1)[1].split("|") if ":" in flt else []
            return httpx.Response(200, json={"results": [work(v) for v in values]})
        route = request.url.path.removeprefix("/internal/runs/run-1/lab")
        self.paths.append(route)
        if route == f"/v1/data/corpora/{C_NEW}":
            return httpx.Response(200, json={"id": C_NEW, "members": MEMBERS_NEW})
        if route.startswith("/v1/data/corpora/"):
            if route.endswith(C_CONFLICT):
                return httpx.Response(409, json={"error": "version_conflict"})
            return httpx.Response(204)
        if route == f"/corpora/{C_LEGACY}":
            return httpx.Response(200, json={"corpus": {"members": MEMBERS_LEGACY}, "version": 1})
        if route.startswith("/corpora/"):
            return httpx.Response(404, json={"error": "not_found"})
        if route == f"/v1/papers/sha256-{SHA_A}/model":
            return httpx.Response(200, json=paper_model("10.1000/w7", [
                ("s0", "abstract", "Abstract"), ("s1", "methods", "Methods"),
                ("s2", "results", "Results"), ("s9", "references", "References"),
            ]))  # fmt: skip
        if route == f"/v1/papers/sha256-{SHA_B}/model":
            return httpx.Response(200, json=paper_model("10.1000/w9", [("s1", "other", "Body")]))
        if route.startswith("/v1/papers/"):
            return httpx.Response(404, json={"error": "not_found"})
        if route == "/fulltext":
            return httpx.Response(404, json={"error": "no_pdf"})
        return httpx.Response(503, json={"error": "unexpected"})


async def no_sleep(_: float) -> None:
    return None


def wiring(lab: Lab) -> tuple[LabGateway, OpenAlexProvider]:
    transport = httpx.MockTransport(lab.handle)
    gateway = LabGateway(WORKER, "engine-key", "run-1", transport=transport)
    openalex = OpenAlexProvider(httpx.AsyncClient(transport=transport), sleep=no_sleep)
    return gateway, openalex


async def test_get_json_treats_204_and_404_as_missing() -> None:
    gateway, _ = wiring(Lab())
    assert await gateway.get_json(f"/v1/data/corpora/{C_MISSING}") is None
    assert await gateway.get_json(f"/corpora/{C_MISSING}") is None


async def test_corpus_members_without_paper_ids_resolve() -> None:
    gateway, openalex = wiring(Lab())
    seed = await read_corpora(gateway, [C_NEW, C_LEGACY, C_MISSING, C_CONFLICT], openalex)
    titles = sorted(p.title for p in seed.anchors)
    assert titles == sorted([
        "OpenAlex work 7", "OpenAlex work 8", "OpenAlex work 9",
        f"OpenAlex work 10 {OFFTOPIC_MARK}", SEARCH_TITLE,
    ])  # fmt: skip
    assert all(p.source_records[-1].provider == CORPUS_PROVIDER for p in seed.anchors)
    assert {p.source_records[-1].source_id for p in seed.anchors} >= {f"{C_NEW}/m1"}
    assert seed.members[f"{C_NEW}/m1"].sha256 == (f"sha256:{SHA_A}",)
    assert [(u["member_id"], u["reason"]) for u in seed.unresolved] == [
        ("m3", "no DOI or OpenAlex id")
    ]
    assert seed.unresolved[0]["title"] == "Only a title"
    assert any(C_MISSING in e and "not found" in e for e in seed.errors)
    assert any(C_CONFLICT in e and "409" in e for e in seed.errors)


async def test_large_corpus_is_bounded_and_says_so() -> None:
    gateway, openalex = wiring(Lab())
    seed = await read_corpora(gateway, [C_NEW], openalex, max_members=2)
    assert len(seed.anchors) == 2
    assert any("only the first 2" in e for e in seed.errors)


def test_paper_model_parsing() -> None:
    text = parse_paper_model(
        paper_model(None, [
            ("s0", "abstract", "Abstract"),
            ("s1", "methods", "Procedure"),
            ("s2", "results", "Evaluation"),
            ("s3", "related-work", "Prior Studies"),
            ("s4", "unknown", "4.1 Limitations and Future Work"),
            ("s5", "unknown", "Acknowledgements"),
            ("s9", "references", "References"),
        ])
    )  # fmt: skip
    assert text.abstract == "Abstract text of the paper."
    assert [(s.heading, s.role) for s in text.sections] == [
        ("Procedure", "method"),
        ("Evaluation", "results"),
        ("Prior Studies", "background"),
        ("4.1 Limitations and Future Work", "limitations"),
        ("Acknowledgements", ""),
    ]
    with pytest.raises(ValueError):
        parse_paper_model({**paper_model(None, []), "schemaVersion": 2})
    assert published_model_id(f"sha256:{SHA_A.upper()}") == f"sha256-{SHA_A}"
    assert published_model_id("not-a-hash") == ""


def test_paperlab_corpus_is_no_longer_a_search_source() -> None:
    assert "paperlab_corpus" not in SOURCE_INFO
    cfg = config_from_dict({"literature": {"sources": ["openalex", "paperlab_corpus"]}})
    assert cfg.literature.sources == ("openalex",)
    only = config_from_dict({"literature": {"sources": ["paperlab_corpus"]}})
    assert "paperlab_corpus" not in only.literature.sources and only.literature.sources
    names = [p.name for p in build_literature(cfg.literature)._providers]
    assert names == ["openalex"]


def test_zero_resolved_anchors_warn() -> None:
    from idea2hypothesis.literature.corpus import CorpusSeed

    seed = CorpusSeed(requested=(C_MISSING,), errors=["corpus x: not found in PaperLab"])
    warnings = _anchor_warnings(seed, 0)
    assert any("no member was resolved" in w for w in warnings)


def cards_of(art: Any) -> list[dict[str, Any]]:
    names = [n for n in art.list_files(6) if n.startswith("cards/") and n.endswith(".json")]
    return [art.read_json(6, n) for n in names]


async def run_with_corpora(tmp_path: Path, corpora: list[str]) -> Any:
    lab = Lab()
    gateway, openalex = wiring(lab)
    services = make_services(tmp_path, review={"mode": "auto"}, research={"max_shortlist": 2})
    services.corpus = GatewayCorpora(gateway, corpora, openalex)
    services.fulltext = GatewayFulltext(gateway)
    result = await run_pipeline(request(), services)
    return result, services.store.artifacts(result.run_id), lab


async def test_anchors_survive_dedup_prefilter_and_cap(tmp_path: Path) -> None:
    result, art, _ = await run_with_corpora(tmp_path, [C_NEW, C_LEGACY, C_CONFLICT])
    assert result.status.value == "completed"

    meta = art.read_json(4, "search_meta.json")
    anchors = meta["anchors"]
    assert anchors["requested"] == [C_NEW, C_LEGACY, C_CONFLICT]
    assert anchors["resolved"] == 5
    assert [u["member_id"] for u in anchors["unresolved"]] == ["m3"]
    assert any("409" in e for e in anchors["errors"])
    assert CORPUS_PROVIDER not in meta["per_source"]

    rows = {r["title"]: r for r in art.read_jsonl(4, "anchors.jsonl")}
    assert rows["OpenAlex work 7"]["sha256"] == [f"sha256:{SHA_A}"]
    # The anchor that search also found is one candidate carrying both provenances.
    candidates = art.read_jsonl(4, "candidates.jsonl")
    merged = [c for c in candidates if c["title"] == SEARCH_TITLE]
    assert len(merged) == 1 and merged[0]["paper_id"] == rows[SEARCH_TITLE]["paper_id"]
    assert {r["provider"] for r in merged[0]["source_records"]} >= {"openalex", CORPUS_PROVIDER}

    review = art.read_json(5, "review.json")
    by_title = {d["title"]: d for d in review["decisions"]}
    # No keyword overlap with the topic, yet screened and kept; the cap of 2 does not cut them.
    for title in ("OpenAlex work 7", "OpenAlex work 8", "OpenAlex work 9"):
        assert by_title[title]["anchor"] is True and by_title[title]["decision"] == "kept"
        assert by_title[title]["relevance_score"] is not None
    rejected = by_title[f"OpenAlex work 10 {OFFTOPIC_MARK}"]
    assert rejected["anchor"] is True and rejected["decision"] == "rejected" and rejected["reason"]
    assert review["summary"]["anchors"] == {
        "screened": 5, "kept": 4, "rejected": 1, "unscored": 0,
    }  # fmt: skip
    shortlist = art.read_jsonl(5, "shortlist.jsonl")
    assert sum(1 for r in shortlist if not r.get("anchor")) == 2
    assert sum(1 for r in shortlist if r.get("anchor")) == 4

    by_doi = {c["doi"]: c for c in cards_of(art)}
    assert by_doi["10.1000/w7"]["evidence_scope"] == "full_text"
    assert by_doi["10.1000/w7"]["fulltext_source"] == "paperlab_model"
    assert by_doi["10.1000/w8"]["fulltext_source"] == "abstract"
    knowledge = art.read_json(6, "knowledge_meta.json")
    assert knowledge["fulltext_sources"]["paperlab_model"] == 2  # w7 and w9
    assert "10.1000/w8" in knowledge["fulltext_missing_dois"]
    assert "10.1000/w7" not in knowledge["fulltext_missing_dois"]


async def test_stage6_reads_the_published_model_by_sha256(tmp_path: Path) -> None:
    _, art, lab = await run_with_corpora(tmp_path, [C_NEW])
    assert f"/v1/papers/sha256-{SHA_A}/model" in lab.paths
    card = next(c for c in cards_of(art) if c["doi"] == "10.1000/w7")
    assert card["evidence_scope"] == "full_text" and card["fulltext_source"] == "paperlab_model"
    assert "paperlab_model" in art.read_text(6, f"cards/{card['card_id']}.md")


async def test_api_projects_an_anchor_run(tmp_path: Path) -> None:
    from tests.fixtures.api_helpers import harness

    gateway, openalex = wiring(Lab())
    async with harness(tmp_path, research={"max_shortlist": 2}) as h:
        services = h.service._injected  # injected services keep the corpus port as given
        services.corpus = GatewayCorpora(gateway, [C_NEW, C_LEGACY], openalex)
        services.fulltext = GatewayFulltext(gateway)
        run_id = (await h.start("p-1", review_mode="auto")).json()["popper_run_id"]
        await h.settle()
        assert (await h.state(run_id))["status"] == "completed"
        types = [e["type"] for e in await h.events(run_id)]
        assert types[-1] == "run.completed" and "card.extracted" in types

"""Full run 1 -> 9 with fixture LLM and literature."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from idea2hypothesis.literature.landscape import LandscapeChecks
from idea2hypothesis.literature.models import SourceRecord
from idea2hypothesis.literature.providers.openalex import OpenAlexProvider
from idea2hypothesis.pipeline.contracts import validate_stage
from idea2hypothesis.pipeline.models import RunStatus, Stage, StageStatus
from idea2hypothesis.pipeline.runner import build_context, execute_stage, run_pipeline
from tests.conftest import make_services, no_sleep, request
from tests.fixtures import FixtureLiterature, FixtureLLM, PromptInfo, make_fixture_papers

SPEC_ARTIFACTS = {
    1: ["goal.json", "goal.md", "hardware_profile.json"],
    2: ["problem_tree.json", "problem_tree.md", "topic_evaluation.json"],
    3: ["search_plan.yaml", "queries.json", "sources.json"],
    4: ["candidates.jsonl", "references.bib", "search_meta.json"],
    5: ["shortlist.jsonl", "screen_meta.json", "review.json"],
    6: ["knowledge_meta.json"],
    7: ["synthesis.json", "synthesis.md"],
    8: ["hypotheses.json", "hypotheses.md", "novelty_report.json", "novelty_lab.json"],
    9: ["argument_map.json", "semantic_graph.json", "research_canvas.json"],
}


@pytest.fixture
def auto_services(tmp_path: Path):
    return make_services(tmp_path, review={"mode": "auto"})


async def test_full_run_produces_all_spec_artifacts(auto_services) -> None:
    result = await run_pipeline(request(), auto_services)

    assert result.status is RunStatus.COMPLETED, result.error
    assert result.completed_stages == (1, 2, 3, 4, 5, 6, 7, 8, 9)

    run_dir = auto_services.store.run_dir(result.run_id)
    for name in (
        "run.json",
        "config.snapshot.json",
        "prompts.snapshot.json",
        "checkpoint.json",
        "events.jsonl",
    ):
        assert (run_dir / name).is_file(), name
    for stage, names in SPEC_ARTIFACTS.items():
        for name in names:
            assert (run_dir / f"stage-{stage:02d}" / name).is_file(), f"stage {stage}: {name}"
    assert list((run_dir / "stage-06" / "cards").glob("*.json"))
    assert list((run_dir / "stage-06" / "cards").glob("*.md"))
    assert list((run_dir / "stage-08" / "perspectives").glob("*.json"))
    assert (run_dir / "stage-08" / "manifest.json").is_file()


async def test_hypotheses_reference_real_gaps_and_cards(auto_services) -> None:
    result = await run_pipeline(request(), auto_services)
    art = auto_services.store.artifacts(result.run_id)
    hypotheses = art.read_json(8, "hypotheses.json")["hypotheses"]
    gaps = {g["id"] for g in art.read_json(7, "synthesis.json")["gaps"]}
    cards = {c.stem for c in (art.stage_dir(6) / "cards").glob("*.json")}
    assert len(hypotheses) >= 2
    for h in hypotheses:
        assert h["gap_id"] in gaps
        assert h["falsification_criteria"]
        assert set(h["evidence_refs"]) & cards


async def test_off_topic_papers_are_rejected_with_reasons(auto_services) -> None:
    result = await run_pipeline(request(), auto_services)
    art = auto_services.store.artifacts(result.run_id)
    review = art.read_json(5, "review.json")
    rejected = [d for d in review["decisions"] if d["decision"] == "rejected"]
    assert len(rejected) == 3
    assert all(d["reason"] and d["false_friend"] == "sleep" for d in rejected)
    shortlist_ids = {r["paper_id"] for r in art.read_jsonl(5, "shortlist.jsonl")}
    assert not shortlist_ids & {d["paper_id"] for d in rejected}


async def test_retraction_lookup_excludes_candidate_and_marks_legacy_card(tmp_path: Path) -> None:
    papers = make_fixture_papers()
    papers[0] = replace(
        papers[0],
        doi="https://doi.org/10.1000/FIXTURE.1",
        source_records=(SourceRecord("crossref", "10.1000/fixture.1"),),
    )
    papers[1] = replace(
        papers[1], source_records=(replace(papers[1].source_records[0], retracted=False),)
    )
    papers[2] = replace(papers[2], doi="10.1000/unsafe,doi|separator")
    batches = []

    def handler(req: httpx.Request) -> httpx.Response:
        filter_ = req.url.params["filter"]
        assert filter_.startswith("doi:") and req.url.params["per_page"] == "50"
        batches.append(filter_.removeprefix("doi:").split("|"))
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "https://openalex.org/W1001",
                        "doi": "https://doi.org/10.1000/fixture.1",
                        "is_retracted": True,
                    }
                ]
            },
        )

    llm = FixtureLLM()
    services = make_services(
        tmp_path,
        llm=llm,
        literature=FixtureLiterature(papers),
        review={"mode": "auto"},
    )
    services.config = replace(
        services.config, literature=replace(services.config.literature, snowball=False)
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        services.citations = OpenAlexProvider(client, min_interval=0, sleep=no_sleep)
        result = await run_pipeline(request(), services)
    assert result.status is RunStatus.COMPLETED, result.error
    assert len(batches) == 1 and "10.1000/fixture.1" in batches[0]
    assert "10.1000/fixture.2" not in batches[0] and not any("unsafe" in d for d in batches[0])

    art = services.store.artifacts(result.run_id)
    candidates = art.read_jsonl(4, "candidates.jsonl")
    candidate = next(r for r in candidates if r["title"] == papers[0].title)
    pid = candidate["paper_id"]
    assert candidate["retracted"] is True
    assert "note = {Retracted}" in art.read_text(4, "references.bib")
    decision = next(d for d in art.read_json(5, "review.json")["decisions"] if d["paper_id"] == pid)
    assert decision["decision"] == "rejected" and decision["reason"] == "retracted"
    assert decision["relevance_score"] is decision["quality_score"] is None
    assert all(pid not in call.user for call in llm.calls if call.key == "literature_screen")
    assert all(row["paper_id"] != pid for row in art.read_jsonl(5, "shortlist.jsonl"))

    # A separately supplied shortlist can contain a flagged paper. Extraction carries its flag.
    art.write_jsonl(5, "shortlist.jsonl", [candidate])
    stage = Stage.KNOWLEDGE_EXTRACT
    outcome = await execute_stage(stage, build_context(result.run_id, stage, services))
    assert outcome.status is StageStatus.COMPLETED, outcome.error
    assert art.read_json(6, f"cards/card-{pid}.json")["retracted"] is True


async def test_landscape_checks_first_five_gaps_and_keeps_leads_out(tmp_path: Path) -> None:
    filters = []
    year = datetime.now(UTC).year
    lead = "Landscape-only work"

    def handler(req: httpx.Request) -> httpx.Response:
        params = req.url.params
        filters.append(dict(params))
        if params.get("group_by"):
            return httpx.Response(
                200,
                json={
                    "group_by": [
                        {"key": str(year - 2), "count": 4},
                        {"key": year, "count": 6},
                        {"key": str(year - 10), "count": 500},
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "meta": {"count": 25},
                "results": [
                    {"id": "https://openalex.org/W999", "title": lead, "publication_year": year},
                ],
            },
        )

    def synthesis(info: PromptInfo) -> dict:
        data = FixtureLLM()._default_synthesis(info)
        first, second = data["gaps"]
        data["gaps"] = [
            first,
            second,
            *(
                {**first, "id": f"G{n}", "text": f"Sleep measurement condition {n}"}
                for n in (7, 4, 3, 5, 6)
            ),
        ]
        return data

    llm = FixtureLLM(overrides={"synthesis": [synthesis]})
    services = make_services(tmp_path, llm=llm, review={"mode": "auto"})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAlexProvider(client, min_interval=0, sleep=no_sleep)
        services.landscape = LandscapeChecks(provider)
        result = await run_pipeline(request(), services)
    assert result.status is RunStatus.COMPLETED, result.error

    art = services.store.artifacts(result.run_id)
    lab = art.read_json(8, "novelty_lab.json")
    assert lab["disclaimer"] == "leads, not proof" and not lab["warnings"] and lab["skipped"] == 2
    assert lab["duplication"]["neighbours"][0]["title"] == lead
    assert [g["gap_id"] for g in lab["gap_saturation"]] == ["G1", "G2", "G7", "G4", "G3"]
    assert all(g["total_estimate"] == 10 for g in lab["gap_saturation"])
    assert all(g["counts_by_year"][str(year - 1)] == 0 for g in lab["gap_saturation"])
    assert all(g["closest_recent"][0]["title"] == lead for g in lab["gap_saturation"])
    groups = [params for params in filters if params.get("group_by") == "publication_year"]
    assert len(groups) == 5
    assert all(f",publication_year:{year - 9}-{year},type:!review" in p["filter"] for p in groups)
    recent = [params for params in filters if params.get("per_page") == "5"]
    assert len(recent) == 5
    assert all(f",publication_year:{year - 1}-{year},type:!review" in p["filter"] for p in recent)
    assert sum(p.get("per_page") == "10" for p in filters) == 1
    report = art.read_json(8, "novelty_report.json")
    assert report["landscape"]["neighbours"] == 1 and report["landscape"]["skipped"] == 2
    assert lead not in art.read_text(8, "novelty_report.json")
    assert lead not in art.read_text(4, "candidates.jsonl")
    assert lead not in art.read_text(4, "references.bib")
    assert all(lead not in call.user for call in llm.calls)

    lab["gap_saturation"][0]["counts_by_year"][str(year)] = -1
    art.write_json(8, "novelty_lab.json", lab)
    assert any(
        "non-negative counts by year" in e for e in validate_stage(Stage.HYPOTHESIS_GEN, art).errors
    )


@pytest.mark.parametrize("status", [None, 429, 503])
async def test_landscape_failure_is_advisory(tmp_path: Path, status: int | None) -> None:
    calls = []
    waits = []

    async def record_wait(seconds: float) -> None:
        waits.append(seconds)

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.params["filter"])
        if status is None:
            raise httpx.ReadTimeout("no upstream response", request=req)
        return httpx.Response(status, headers={"Retry-After": "2"})

    services = make_services(tmp_path, review={"mode": "auto"})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAlexProvider(client, min_interval=0, max_retries=2, sleep=record_wait)
        services.landscape = LandscapeChecks(provider)
        result = await run_pipeline(request(), services)
    assert result.status is RunStatus.COMPLETED, result.error
    assert len(calls) == 6
    assert len(waits) == 3
    if status == 429:
        assert all(wait >= 2 for wait in waits)
    art = services.store.artifacts(result.run_id)
    lab = art.read_json(8, "novelty_lab.json")
    assert lab["duplication"]["neighbours"] is None
    assert len(lab["warnings"]) == 3
    assert all("timeout" in w if status is None else f"HTTP {status}" in w for w in lab["warnings"])
    assert all(g["total_estimate"] is None for g in lab["gap_saturation"])
    events = services.store.read_events(result.run_id)
    completed = next(e for e in events if e.type == "stage.completed" and e.stage == 8)
    assert all(w in completed.data["warnings"] for w in lab["warnings"])


async def test_events_are_sequenced_and_complete(auto_services) -> None:
    result = await run_pipeline(request(), auto_services)
    events = auto_services.store.read_events(result.run_id)
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    types = [e.type for e in events]
    assert types[0] == "run.started" and types[-1] == "run.completed"
    assert types.count("stage.started") == 9 and types.count("stage.completed") == 9
    raw = [
        json.loads(line)
        for line in (auto_services.store.run_dir(result.run_id) / "events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert {
        "schema_version",
        "run_id",
        "seq",
        "stage",
        "type",
        "timestamp",
        "attempt",
        "data",
    } <= set(raw[0])


async def test_usage_is_tracked_and_cost_absent_without_pricing(auto_services) -> None:
    result = await run_pipeline(request(), auto_services)
    assert result.usage["calls"] > 5
    assert result.usage["prompt_tokens"] > 0
    assert result.usage["cost_usd"] is None


async def test_cost_is_reported_when_responses_are_priced(tmp_path: Path) -> None:
    from tests.fixtures import FixtureLLM

    services = make_services(tmp_path, llm=FixtureLLM(cost_per_call=0.01), review={"mode": "auto"})
    result = await run_pipeline(request(), services)
    assert result.usage["cost_usd"] == pytest.approx(0.01 * result.usage["calls"])

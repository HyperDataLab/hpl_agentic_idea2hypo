"""PaperLab queue transport, bounded polling, stage retries and coverage."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from idea2hypothesis.literature.fulltext_requests import (
    FulltextRequestNotFound,
    GatewayFulltextRequests,
    ItemState,
)
from idea2hypothesis.literature.lab import LabGateway
from idea2hypothesis.literature.providers.http import ProviderError
from idea2hypothesis.pipeline.models import Stage, StageContext, StageStatus
from idea2hypothesis.pipeline.runner import build_context, create_run, execute_stage
from tests.conftest import make_services, request
from tests.fixtures.fixture_fulltext import (
    MODEL_ID,
    REQUEST_ID,
    FixtureClock,
    FixtureFulltext,
    FixtureFulltextTransport,
)

STAGE = Stage.KNOWLEDGE_EXTRACT


def doi(n: int) -> str:
    return f"10.1000/p{n:03d}"


async def stage_context(
    path: Path, port: FixtureFulltext, clock: FixtureClock, size: int,
    *, required: bool = False, wait: int = 0,
) -> StageContext:
    services = make_services(path)
    services.fulltext = port
    services.fulltext_requests = port
    services.clock, services.sleep = clock.now, clock.sleep
    run_id = await create_run(
        request(fulltext_required=required, fulltext_wait_seconds=wait), services
    )
    services.store.artifacts(run_id).write_jsonl(5, "shortlist.jsonl", [
        {"paper_id": f"p{n}", "doi": doi(n), "abstract": "An abstract", "title": f"Paper {n}"}
        for n in range(size)
    ])
    snapshot = services.store.read_snapshot(run_id, "config")
    assert snapshot["run"]["fulltext_required"] is required
    assert snapshot["research"]["fulltext_wait_seconds"] == wait
    return build_context(run_id, STAGE, services)


async def test_stage_requests_missing_dois_and_uses_ready_models(tmp_path: Path) -> None:
    port, clock = FixtureFulltext(), FixtureClock()
    port.pdf_dois.add(doi(0))
    port.items[doi(3)] = ItemState.FAILED, "Analysis failed"
    port.items[doi(4)] = ItemState.NOT_FOUND, "PDF unavailable"
    port.invalid.add(doi(5))
    port.status_items[doi(1)] = ItemState.READY, None
    port.status_items[doi(2)] = ItemState.DOWNLOADING, None
    ctx = await stage_context(tmp_path, port, clock, 6, wait=65)

    assert (await execute_stage(STAGE, ctx)).status == StageStatus.COMPLETED
    meta = ctx.artifacts.read_json(STAGE, "knowledge_meta.json")
    rid = meta["fulltext_request_id"]
    assert port.requests == [(ctx.run_id, [doi(n) for n in range(1, 6)], [])]
    assert port.status_calls == [rid, rid]
    assert clock.sleeps == [30, 30, 5]
    assert port.model_reads == [MODEL_ID]
    card = ctx.artifacts.read_json(STAGE, "cards/card-p1.json")
    assert (card["evidence_scope"], card["fulltext_source"]) == ("full_text", "paperlab_queue")
    assert ctx.artifacts.read_json(STAGE, "cards/card-p2.json")["evidence_scope"] == "abstract"
    assert meta["fulltext_request_ids"] == [rid]
    assert meta["full_text_cards"] == 2
    assert meta["fulltext_missing_dois"] == [doi(n) for n in range(2, 6)]
    assert meta["fulltext_pending_dois"] == [{"doi": doi(2), "state": "downloading"}]
    assert meta["fulltext_unavailable"] == [
        {"doi": doi(5), "state": "invalid", "reason": "invalid DOI"},
        {"doi": doi(3), "state": "failed", "reason": "Analysis failed"},
        {"doi": doi(4), "state": "not_found", "reason": "PDF unavailable"},
    ]


async def test_rerun_reuses_request_and_upgrades_cached_abstract_card(tmp_path: Path) -> None:
    port, clock = FixtureFulltext(), FixtureClock()
    ctx = await stage_context(tmp_path, port, clock, 2)
    assert (await execute_stage(STAGE, ctx)).status == StageStatus.COMPLETED
    meta = ctx.artifacts.read_json(STAGE, "knowledge_meta.json")
    rid = meta["fulltext_request_id"]
    assert meta["fulltext_pending_dois"] == [{"doi": doi(n), "state": "queued"} for n in range(2)]
    assert port.status_calls == []

    port.status_items[doi(0)] = ItemState.READY, None
    port.pdf_dois.add(doi(0))  # the queue's download has also reached the lab bucket
    assert (await execute_stage(STAGE, ctx)).status == StageStatus.COMPLETED
    assert len(port.requests) == 1
    assert port.status_calls == [rid]
    assert not clock.sleeps
    card = ctx.artifacts.read_json(STAGE, "cards/card-p0.json")
    assert card["fulltext_source"] == "paperlab_queue"

    del port.batches[rid]
    assert (await execute_stage(STAGE, ctx)).status == StageStatus.COMPLETED
    assert port.requests[-1] == (ctx.run_id, [doi(1)], [])
    meta = ctx.artifacts.read_json(STAGE, "knowledge_meta.json")
    assert meta["fulltext_request_id"] != rid


@pytest.mark.parametrize(("available", "size", "passes"), [
    (7, 10, True), (5, 7, True), (6, 10, False), (4, 5, False),
])
async def test_fulltext_coverage_gate(
    tmp_path: Path, available: int, size: int, passes: bool
) -> None:
    port, clock = FixtureFulltext(), FixtureClock()
    port.items = {doi(n): (ItemState.READY, None) for n in range(available)}
    ctx = await stage_context(tmp_path, port, clock, size, required=True)

    result = await execute_stage(STAGE, ctx)
    assert port.requests == [(ctx.run_id, [doi(n) for n in range(size)],
                              [doi(n) for n in range(size)])]  # fmt: skip
    if passes:
        assert result.status == StageStatus.COMPLETED
        return
    assert result.error and result.error.code == "FULLTEXT_COVERAGE"
    assert f"{available}/{size}" in result.error.message
    meta = ctx.artifacts.read_json(STAGE, "knowledge_meta.json")
    assert meta["fulltext_request_id"] in result.error.message

    port.status_items = {doi(n): (ItemState.READY, None) for n in range(size)}
    assert (await execute_stage(STAGE, ctx)).status == StageStatus.COMPLETED
    assert len(port.requests) == 1


async def test_stage_chunks_requests_at_200_dois(tmp_path: Path) -> None:
    port, clock = FixtureFulltext(), FixtureClock()
    ctx = await stage_context(tmp_path, port, clock, 201, required=True)
    result = await execute_stage(STAGE, ctx)
    meta = ctx.artifacts.read_json(STAGE, "knowledge_meta.json")
    assert [len(dois) for _, dois, _ in port.requests] == [200, 1]
    assert len({doi for _, dois, _ in port.requests for doi in dois}) == 201
    assert meta["fulltext_request_ids"] == list(port.batches)
    assert result.error and all(rid in result.error.message for rid in port.batches)


async def test_gateway_validates_request_and_status_responses() -> None:
    transport = FixtureFulltextTransport()
    gateway = LabGateway("https://worker.test/internal", "engine-key", "platform-run",
                         transport=transport)  # fmt: skip
    port = GatewayFulltextRequests(gateway)
    item = {"doi": doi(0), "doiKey": "key", "state": "queued"}
    transport.post = httpx.Response(201, json={
        "requestId": REQUEST_ID, "items": [item], "invalid": [],
    })
    try:
        submitted = await port.request("engine-run", [doi(0)], [doi(0)])
        assert submitted.items[0].state == ItemState.QUEUED
        assert json.loads(transport.calls[0].content) == {
            "runId": "engine-run", "dois": [doi(0)], "required": [doi(0)],
        }
        with pytest.raises(FulltextRequestNotFound, match=REQUEST_ID):
            await port.status(submitted.request_id)

        status = {
            "requestId": REQUEST_ID, "runId": "engine-run", "createdAt": "2026-12-06T00:00:00Z",
            "items": [{**item, "state": "ready", "paperId": MODEL_ID}],
            "counts": {"ready": 1}, "readyShare": 1,
        }
        transport.get = httpx.Response(200, json=status)
        assert (await port.status(submitted.request_id)).items[0].paper_id == MODEL_ID
        status["items"] = [{**item, "state": "unrecognised"}]
        transport.get = httpx.Response(200, json=status)
        with pytest.raises(ProviderError, match="unrecognised"):
            await port.status(submitted.request_id)
        status["items"] = [{**item, "state": "ready"}]
        transport.get = httpx.Response(200, json=status)
        with pytest.raises(ProviderError, match="paperId"):
            await port.status(submitted.request_id)
    finally:
        await gateway.aclose()

from __future__ import annotations

import asyncio
import base64
import hashlib
from pathlib import Path

import pytest

from idea2hypothesis.experiment.external import digest
from tests.contracts.test_api_mirror import MemoryMirror
from tests.fixtures.api_helpers import CALLBACK, SERVER_KEY, harness
from tests.fixtures.fixture_external import (
    FIXTURE_EXTERNAL_HYPOTHESIS,
    FIXTURE_SVG,
    external_example,
)


def _body(name: str = "paired-raw", platform_id: str = "p-ext") -> dict:
    upload = external_example(name)
    return {
        "platform_run_id": platform_id,
        "callback_url": CALLBACK,
        "parent_run_id": "p-parent",
        "parent_engine_run_id": "r-parent",
        "hypothesis": FIXTURE_EXTERNAL_HYPOTHESIS if "hypothesis_id" in upload else None,
        "upload": upload,
    }


async def test_external_route_validates_and_requires_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("I2H_SERVICE_KEY", SERVER_KEY)
    async with harness(tmp_path) as h:
        bad = _body()
        bad["upload"]["unit"] = ""
        bad["upload"]["values"]["treatment"][3] = "not a number"
        response = await h.client.post("/external-results", json=bad)
        assert response.status_code == 422
        assert response.json()["error"] == "invalid_upload"
        assert {x["field"] for x in response.json()["errors"]} == {"unit", "values.treatment[3]"}
        assert h.service.store.list_run_ids() == []
        unauthenticated = await h.client.post(
            "/external-results", json=_body(), headers={"X-Service-Key": "incorrect"}
        )
        assert unauthenticated.status_code == 401


async def test_external_route_writes_and_mirrors_artifacts_before_reply(tmp_path: Path) -> None:
    mirror = MemoryMirror()
    body = _body()
    body["files"] = {
        "figures": [
            {
                "name": "effect.svg",
                "content_type": "image/svg+xml",
                "base64": base64.b64encode(FIXTURE_SVG).decode(),
                "caption": "Measured effects",
            }
        ]
    }
    async with harness(tmp_path / "first", mirror=mirror) as h:
        store = h.service.store
        store.artifacts("r-parent").write_json(
            6,
            "cards/C1.json",
            {
                "card_id": "C1",
                "cite_key": "Anchor",
                "doi": "10.1/example",
                "evidence_scope": "full_text",
            },
        )
        response = await h.client.post("/external-results", json=body)
        assert response.status_code == 201, response.text
        run_id = response.json()["popper_run_id"]
        assert response.json() == {"popper_run_id": run_id, "status": "completed"}
        assert store.read_run(run_id)["kind"] == "external"
        assert store.read_run(run_id)["parent_run_id"] == "p-parent"
        art = store.artifacts(run_id)
        assert art.list_files(10) == ["hypothesis.json", "plan.json", "upload.json"]
        assert art.list_files(12) == [
            "evidence_pack.json",
            "figures/U1.svg",
            "result.json",
            "result.md",
        ]
        assert art.verify_manifest(12, run_id=run_id)
        upload = art.read_json(10, "upload.json")
        plan = art.read_json(10, "plan.json")
        assert plan["plan_hash"] == "sha256:" + digest(upload)
        assert plan["seeds"] == 10 and plan["simulable"] is None
        pack = art.read_json(12, "evidence_pack.json")
        assert pack["evidence_refs"] == [
            {
                "card_id": "C1",
                "cite_key": "Anchor",
                "doi": "10.1/example",
                "abstract_only": False,
            }
        ]
        assert pack["uploaded_figures"][0]["sha256"] == hashlib.sha256(FIXTURE_SVG).hexdigest()
        assert "uploaded" in art.read_text(12, "result.md")
        assert mirror.files[run_id]["stage-12/figures/U1.svg"] == FIXTURE_SVG
        assert "stage-10/upload.json" in mirror.files[run_id]
        assert "stage-12/manifest.json" in mirror.files[run_id]
        events = await h.events(run_id)
        assert [e["type"] for e in events] == [
            "run.started",
            "result.recorded",
            "verdict.written",
            "run.status",
            "run.completed",
        ]
        assert events[2]["payload"]["scope"] == "external_data"
        assert events[2]["payload"]["verdict"] == "supported"
        assert events[3]["payload"]["status"] == "completed"
        assert (await h.client.post("/external-results", json=body)).status_code == 200
        assert await h.events(run_id) == events

    async with harness(tmp_path / "second", mirror=mirror) as h:
        repeated = await h.client.post("/external-results", json=body)
        assert repeated.status_code == 200 and repeated.json()["popper_run_id"] == run_id
        assert await h.events(run_id) == events


async def test_new_hypothesis_numbers_with_concurrent_requests(tmp_path: Path) -> None:
    async with harness(tmp_path) as h:
        requests = [
            h.client.post(
                "/external-results",
                json=_body("independent-raw", f"p-ext-{i}"),
                headers={"X-External-Hypothesis-Offset": "3"},
            )
            for i in range(2)
        ]
        responses = await asyncio.gather(*requests)
        assert [r.status_code for r in responses] == [201, 201]
        identifiers = set()
        for response in responses:
            run_id = response.json()["popper_run_id"]
            art = h.service.store.artifacts(run_id)
            identifiers.add(art.read_json(10, "hypothesis.json")["id"])
            result = art.read_json(12, "result.json")
            assert (result["n_seeds"], result["n_paired"]) == (6, None)
            assert result["deterministic"] is None and result["attempts"] == 0
            assert result["code_sha256"] is None
            event = next(e for e in await h.events(run_id) if e["type"] == "verdict.written")
            assert event["payload"]["scope"] == "simulation"
            assert event["payload"]["label"] == "consistent_in_simulation"
        assert identifiers == {"E4", "E5"}

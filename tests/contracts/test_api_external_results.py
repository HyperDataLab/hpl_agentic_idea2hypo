from __future__ import annotations

import asyncio
import base64
import hashlib
import json
from pathlib import Path

import pytest

from idea2hypothesis.experiment.external import digest
from tests.contracts.test_api_mirror import MemoryMirror
from tests.fixtures.api_helpers import CALLBACK, SERVER_KEY, harness
from tests.fixtures.fixture_external import (
    EXAMPLES,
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
        batch = response.json()
        (row,) = batch["runs"]
        run_id = row["popper_run_id"]
        assert row["run_id"] == "p-ext" and row["analysis_id"] == "A1"
        assert row["verdict"] == "supported"
        assert store.read_run(run_id)["kind"] == "external"
        assert store.read_run(run_id)["parent_run_id"] == "p-parent"
        art = store.artifacts(run_id)
        assert art.list_files(10) == ["erp.json", "hypothesis.json", "plan.json", "upload.json"]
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
        assert (
            plan["erp_sha256"] == hashlib.sha256(art.path(10, "erp.json").read_bytes()).hexdigest()
        )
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
        assert repeated.status_code == 200 and repeated.json() == batch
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
            run_id = response.json()["runs"][0]["popper_run_id"]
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


def _erp_body(name: str = "erp-dropout", platform_id: str = "p-erp") -> dict:
    raw = (EXAMPLES / f"{name}.json").read_bytes().decode("utf-8")
    return {
        "platform_run_id": platform_id,
        "callback_url": CALLBACK,
        "parent_run_id": "p-parent",
        "parent_engine_run_id": "r-parent",
        "erp_json": raw,
        "inline_events": True,
    }


async def test_erp_upload_creates_one_run_per_confirmatory_analysis(tmp_path: Path) -> None:
    body = _erp_body()
    erp = json.loads(body["erp_json"])
    original = erp["protocol"]["specification"]["hypotheses"][0]["statement"]
    matching = {"id": "H1", "statement": f" {original.rstrip('.').upper()}!  "}
    conflicting = {"id": "H2", "statement": "A different hypothesis."}
    mirror = MemoryMirror()
    async with harness(tmp_path / "first", mirror=mirror) as h:
        store = h.service.store
        store.artifacts("r-parent").write_json(
            8,
            "hypotheses.json",
            {
                "hypotheses": [
                    matching,
                    conflicting,
                    {"id": "E1", "statement": "A reserved parent ID."},
                ],
            },
        )
        first, duplicate = await asyncio.gather(
            h.client.post("/external-results", json=body),
            h.client.post("/external-results", json={**body, "platform_run_id": "p-other"}),
        )
        assert sorted([first.status_code, duplicate.status_code]) == [200, 201]
        batch = first.json()
        assert duplicate.json() == batch
        assert batch["erp_id"] == erp["erp_id"]
        assert [(r["analysis_id"], r["hypothesis_id"], r["verdict"]) for r in batch["runs"]] == [
            ("A1", "H1", "supported"),
            ("A2", "E2", "inconclusive"),
            ("A3", "E3", "inconclusive"),
        ]
        assert len(store.list_run_ids()) == 3
        packs = []
        for row, hypothesis_id in zip(batch["runs"], ("H1", "H2", "H4"), strict=True):
            run_id = row["popper_run_id"]
            art = store.artifacts(run_id)
            assert art.path(10, "erp.json").read_bytes() == body["erp_json"].encode()
            assert (
                art.read_json(10, "plan.json")["erp_sha256"]
                == hashlib.sha256(body["erp_json"].encode()).hexdigest()
            )
            pack = art.read_json(12, "evidence_pack.json")
            packs.append(pack)
            assert pack["identity"]["erp_hypothesis_id"] == hypothesis_id
            assert pack["data_origin"] == "real"
            assert pack["claim_scope"] == "external_data"
            assert pack["erp"]["counts"]["byStatus"]["completed"] == 20
            assert [n["hypothesis_id"] for n in pack["not_tested"]] == ["H3", "H5", "H6"]
            assert pack["identity"]["deviations"][0]["id"] == "D1"
            assert [f["erp_figure_id"] for f in pack["figures"] if f["kind"] == "erp_chart"] == [
                "fig1",
                "fig2",
                "fig3",
            ]
            assert row["events"] == await h.events(run_id)
        assert packs[0]["recomputation"]["mismatch"] is True
        assert "L16.recomputation_mismatch" in {item["id"] for item in packs[0]["limitations_seed"]}
        assert packs[1]["source"] == "author_reported"
        assert packs[1]["results"]["estimate"] == -0.031105
        assert [
            r["comparison_id"] for r in packs[0]["secondary_results"] if r["comparison_id"]
        ] == [
            "A1-course",
            "SA",
        ]
        assert {r["analysis_id"] for r in packs[0]["secondary_results"]} == {"A1", "A4", "A5", "SA"}
        assert [r["comparison_id"] for r in packs[1]["secondary_results"]] == [
            "A2-below",
            "A2-above",
        ]
        assert [r["comparison_id"] for r in packs[2]["secondary_results"]] == ["A3-course"]
        assert "robustness check" in next(
            c["text"] for c in packs[0]["claims_allowed"] if c["id"] == "S1.estimate"
        )
        simple_body = _body("independent-raw", "p-simple")
        simple_body["upload"]["hypothesis"]["statement"] = original
        simple = await h.client.post(
            "/external-results",
            json=simple_body,
        )
        assert simple.json()["runs"][0]["hypothesis_id"] == "E4"

    async with harness(tmp_path / "second", mirror=mirror) as h:
        for req in (body, {**body, "platform_run_id": "p-new-request"}):
            repeated = await h.client.post("/external-results", json=req)
            assert repeated.status_code == 200
            assert repeated.json() == batch
        assert len(h.service.store.list_run_ids()) == 3
        new_version = {**erp, "version": 2, "supersedes_version": 1}
        changed_request = {**body, "erp_json": json.dumps(new_version)}
        assert (await h.client.post("/external-results", json=changed_request)).status_code == 200
        created = await h.client.post(
            "/external-results",
            json={**changed_request, "platform_run_id": "p-version2"},
            headers={"X-External-Hypothesis-Offset": "4"},
        )
        assert created.status_code == 201
        assert {r["run_id"] for r in created.json()["runs"]}.isdisjoint(
            r["run_id"] for r in batch["runs"]
        )
        other_parent = await h.client.post(
            "/external-results", json={**body, "parent_run_id": "p-different-parent"}
        )
        assert other_parent.status_code == 201


async def test_erp_upload_rejects_shape_status_and_reference_errors(tmp_path: Path) -> None:
    body = _erp_body()
    erp = json.loads(body.pop("erp_json"))
    async with harness(tmp_path) as h:
        erp["status"] = "blocked"
        erp["results"]["comparisons"][0]["estimate"] = "0.11"
        del erp["quality"]["assurance"]["conditions"]
        response = await h.client.post("/external-results", json={**body, "upload": erp})
        assert response.status_code == 422
        assert {e["field"] for e in response.json()["errors"]} == {
            "quality.assurance.conditions",
            "results.comparisons[0].estimate",
        }
        erp["quality"]["assurance"]["conditions"] = []
        erp["results"]["comparisons"][0].update(estimate=0.111268, analysis_id="missing")
        response = await h.client.post("/external-results", json={**body, "upload": erp})
        assert response.status_code == 422
        assert {e["field"] for e in response.json()["errors"]} == {"status", "erp"}
        assert {e["message"] for e in response.json()["errors"]} == {
            "blocked packages cannot be uploaded",
            "comparison A1 names unknown analysis: missing",
        }
        assert h.service.store.list_run_ids() == []

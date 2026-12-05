from __future__ import annotations

import asyncio
import base64
import hashlib
import json
from pathlib import Path
from time import perf_counter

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
        assert pack["design"]["seeds"] == body["upload"]["values"]["units"]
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


async def test_simple_two_sided_summary_records_decision_and_no_seeds(tmp_path: Path) -> None:
    body = _body("summary-only")
    body["hypothesis"] = {**body["hypothesis"], "prediction": "≠ 0"}
    body["upload"]["summary"].update(estimate=-2, ci_low=-3, ci_high=-1)
    async with harness(tmp_path) as h:
        response = await h.client.post("/external-results", json=body)
        assert response.status_code == 201, response.text
        (row,) = response.json()["runs"]
        pack = h.service.store.artifacts(row["popper_run_id"]).read_json(12, "evidence_pack.json")
        assert row["verdict"] == "supported"
        assert pack["decision"] == {"null_value": 0, "direction": "two_sided", "min_effect": None}
        assert pack["design"]["seeds"] is None


async def test_external_request_accepts_100000_pairs(tmp_path: Path) -> None:
    body = _body()
    base = list(range(100_000))
    body["upload"]["values"] = {
        "baseline": base,
        "treatment": [value + 1 + value % 2 for value in base],
    }
    async with harness(tmp_path) as h:
        body["inline_events"] = True
        start = perf_counter()
        response = await h.client.post("/external-results", json=body)
        elapsed = perf_counter() - start
        print(f"100,000-pair engine request completed in {elapsed:.2f} seconds")
        assert response.status_code == 201, response.text
        (row,) = response.json()["runs"]
        result = h.service.store.artifacts(row["popper_run_id"]).read_json(12, "result.json")
        assert result["n_paired"] == 100_000
        assert result["ci_method"] == "paired Student t interval"
        assert result["estimate"] == 1.5
        body["upload"]["values"]["treatment"].append(100_001)
        body["platform_run_id"] = "p-ext-over-limit"
        oversized = await h.client.post("/external-results", json=body)
        assert oversized.status_code == 422
        assert oversized.json()["errors"][0]["field"] == "values.treatment"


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
    matching_deferred = next(
        h for h in erp["protocol"]["specification"]["hypotheses"] if h["hypothesis_id"] == "H5"
    )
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
                    {"id": "H5", "statement": matching_deferred["statement"]},
                    {"id": "H6", "statement": "A different deferred hypothesis."},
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
            assert [(n["erp_hypothesis_id"], n["hypothesis_id"]) for n in pack["not_tested"]] == [
                ("H3", "E4"),
                ("H5", "H5"),
                ("H6", "E5"),
            ]
            assert pack["erp"]["hypothesis_ids"] == {
                "H1": "H1",
                "H2": "E2",
                "H4": "E3",
                "H3": "E4",
                "H5": "H5",
                "H6": "E5",
            }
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
        assert [p["erp"]["first_run"] for p in packs] == [True, False, False]
        shared = [r for r in packs[0]["secondary_results"] if r["analysis_class"] != "exploratory"]
        assert shared == packs[1]["secondary_results"] == packs[2]["secondary_results"]
        assert [r["comparison_id"] for r in shared] == [
            "A1-course",
            "A2-below",
            "A2-above",
            "A3-course",
        ]
        exploratory = [
            r for r in packs[0]["secondary_results"] if r["analysis_class"] == "exploratory"
        ]
        assert {r["analysis_id"] for r in exploratory} == {"A4", "A5", "SA"}
        assert all(p["identity"]["deviations"] == packs[0]["identity"]["deviations"] for p in packs)
        charts = [[f for f in p["figures"] if f["kind"] == "erp_chart"] for p in packs]
        assert charts[0] == charts[1] == charts[2]
        assert "robustness check" in next(
            c["text"] for c in packs[0]["claims_allowed"] if c["id"] == "S1.estimate"
        )
        simple_body = _body("independent-raw", "p-simple")
        simple_body["upload"]["hypothesis"]["statement"] = original
        simple = await h.client.post(
            "/external-results",
            json=simple_body,
        )
        assert simple.json()["runs"][0]["hypothesis_id"] == "E6"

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


async def test_erp_conflicts_after_receipt_is_restored(tmp_path: Path) -> None:
    body = _erp_body()
    erp = json.loads(body["erp_json"])
    mirror = MemoryMirror()
    async with harness(tmp_path / "first", mirror=mirror) as h:
        first = await h.client.post("/external-results", json=body)
        assert first.status_code == 201
        key = digest(["erp", body["parent_run_id"], erp["erp_id"], erp["version"]])
        receipt = await h.service.external_receipts.read(key)
        assert receipt["upload_digest"] == digest(erp)

    async with harness(tmp_path / "retry", mirror=mirror) as h:
        follow_up = await h.client.post(
            "/external-results",
            json=_body("independent-raw", "p-after-restart"),
            headers={"X-External-Hypothesis-Offset": "3"},
        )
        assert follow_up.status_code == 201
        assert follow_up.json()["runs"][0]["hypothesis_id"] == "E7"
        identical = await h.client.post(
            "/external-results", json={**body, "erp_json": json.dumps(erp, sort_keys=True)}
        )
        assert identical.status_code == 200 and identical.json() == first.json()
        erp["generated_by"] = "different author"
        for request_id in (body["platform_run_id"], "p-new-request"):
            conflict = await h.client.post(
                "/external-results",
                json={**body, "platform_run_id": request_id, "erp_json": json.dumps(erp)},
            )
            assert conflict.status_code == 409
            assert conflict.json() == {"error": "erp_version_conflict"}
        assert len(h.service.store.list_run_ids()) == 4


async def test_erp_runs_each_linked_hypothesis_and_lists_planned_ones_without_runs(
    tmp_path: Path,
) -> None:
    body = _erp_body()
    erp = json.loads(body["erp_json"])
    spec = erp["protocol"]["specification"]
    spec["analyses"][0]["hypothesis_ids"] += ["H2", "H2"]
    spec["hypotheses"].append(
        {**spec["hypotheses"][0], "hypothesis_id": "H7", "statement": "A planned test."}
    )
    spec["analyses"].append({**spec["analyses"][0], "analysis_id": "A7", "hypothesis_ids": ["H7"]})
    spec["hypotheses"].append(
        {**spec["hypotheses"][0], "hypothesis_id": "H8", "statement": "Another planned test."}
    )
    async with harness(tmp_path) as h:
        response = await h.client.post(
            "/external-results", json={**body, "erp_json": json.dumps(erp)}
        )
        assert response.status_code == 201, response.text
        rows = response.json()["runs"]
        assert [(r["analysis_id"], r["hypothesis_id"]) for r in rows] == [
            ("A1", "E1"),
            ("A1", "E2"),
            ("A2", "E2"),
            ("A3", "E3"),
        ]
        for i, row in enumerate(rows):
            art = h.service.store.artifacts(row["popper_run_id"])
            pack = art.read_json(12, "evidence_pack.json")
            assert pack["erp"]["first_run"] is (i == 0)
            assert pack["erp"]["hypothesis_ids"] == {
                "H1": "E1",
                "H2": "E2",
                "H4": "E3",
                "H3": "E4",
                "H5": "E5",
                "H6": "E6",
                "H7": "E7",
                "H8": "E8",
            }
            assert [n for n in pack["not_tested"] if n["erp_hypothesis_id"] in {"H7", "H8"}] == [
                {
                    "hypothesis_id": "E7",
                    "erp_hypothesis_id": "H7",
                    "statement": "A planned test.",
                    "reason": "no confirmatory analysis with a primary comparison",
                },
                {
                    "hypothesis_id": "E8",
                    "erp_hypothesis_id": "H8",
                    "statement": "Another planned test.",
                    "reason": "no confirmatory analysis with a primary comparison",
                },
            ]
            verdict = next(e["payload"] for e in row["events"] if e["type"] == "verdict.written")
            assert verdict["hypothesis_id"] == row["hypothesis_id"]
            assert f" {row['hypothesis_id']} " in verdict["reason"]
            if i < 2:
                assert pack["erp"]["comparison_id"] == "A1"
                assert pack["hypothesis"]["statement"] == spec["hypotheses"][i]["statement"]


async def test_limitations_suffix_repeated_source_ids(tmp_path: Path) -> None:
    body = _erp_body()
    erp = json.loads(body["erp_json"])
    for records, field, value in (
        (erp["results"]["flags"], "severity", "warning"),
        (erp["results"]["checks"], "status", "violated"),
        (erp["protocol"]["deviations"], "severity", "major"),
    ):
        records.extend({**records[0], field: value} for _ in range(3))
        records[0][field] = value
    async with harness(tmp_path) as h:
        response = await h.client.post(
            "/external-results", json={**body, "erp_json": json.dumps(erp)}
        )
        assert response.status_code == 201, response.text
        run_id = response.json()["runs"][0]["popper_run_id"]
        pack = h.service.store.artifacts(run_id).read_json(12, "evidence_pack.json")
        ids = {lim["id"] for lim in pack["limitations_seed"]}
        assert len(ids) == len(pack["limitations_seed"])
        for prefix, source_id in (
            ("L12.flag", erp["results"]["flags"][0]["flag_id"]),
            ("L14.check", erp["results"]["checks"][0]["check_id"]),
            ("L15.deviation", erp["protocol"]["deviations"][0]["deviation_id"]),
        ):
            stem = f"{prefix}.{source_id}"
            assert {stem, stem + "-2", stem + "-3", stem + "-4"} <= ids

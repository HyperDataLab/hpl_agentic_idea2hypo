"""Stage 2 over HTTP: start an experiment run, answer the plan gate, read state and events."""

from __future__ import annotations

from pathlib import Path

from idea2hypothesis.experiment.sandbox import ExecResult
from tests.fixtures.api_helpers import CALLBACK, harness
from tests.fixtures.fixture_experiment import (
    FIXTURE_HYPOTHESIS,
    FixtureExperimentLLM,
    FixtureSandbox,
)
from tests.unit.test_experiment import _good_output


def _body(platform_run_id: str = "p-exp") -> dict:
    return {
        "platform_run_id": platform_run_id,
        "callback_url": CALLBACK,
        "parent_run_id": "p-1",
        "parent_engine_run_id": "r-1",
        "topic": "Federated learning with stale clients",
        "hypothesis": FIXTURE_HYPOTHESIS,
    }


async def test_experiment_run_over_http(tmp_path: Path) -> None:
    sandbox = FixtureSandbox([ExecResult(0, False, "", "", _good_output())])
    async with harness(
        tmp_path, llm=FixtureExperimentLLM(), sandbox_factory=lambda _pid: sandbox
    ) as h:
        response = await h.client.post("/experiments", json=_body())
        assert response.status_code == 201, response.text
        run_id = response.json()["popper_run_id"]
        await h.settle()
        assert (await h.state(run_id))["status"] == "awaiting_review"
        again = await h.client.post("/experiments", json=_body())
        assert again.status_code == 200  # idempotent by platform_run_id

        answer = await h.client.post(f"/runs/{run_id}/gates/g-plan", json={"option_id": "approve"})
        assert answer.status_code == 200, answer.text
        await h.settle()
        state = await h.state(run_id)
        assert state["status"] == "completed", state

        types = [e["type"] for e in await h.events(run_id)]
        assert types.index("gate.opened") < types.index("plan.locked")
        assert types.index("plan.locked") < types.index("node.created")
        assert types[-1] == "run.completed"
        assert "verdict.written" in types
        assert len(sandbox.calls) == 1


async def test_rejected_plan_stops_the_run(tmp_path: Path) -> None:
    async with harness(
        tmp_path, llm=FixtureExperimentLLM(), sandbox_factory=lambda _pid: FixtureSandbox([])
    ) as h:
        run_id = (await h.client.post("/experiments", json=_body("p-rej"))).json()["popper_run_id"]
        await h.settle()
        answer = await h.client.post(f"/runs/{run_id}/gates/g-plan", json={"option_id": "reject"})
        assert answer.status_code == 200, answer.text
        await h.settle()
        state = await h.state(run_id)
        assert state["status"] == "failed"
        assert state["message"] == "Cancelled by user"


async def test_bad_hypothesis_is_refused(tmp_path: Path) -> None:
    async with harness(tmp_path, llm=FixtureExperimentLLM()) as h:
        body = _body("p-bad")
        body["hypothesis"] = {**FIXTURE_HYPOTHESIS, "prediction": "> 5"}
        response = await h.client.post("/experiments", json=body)
        assert response.status_code == 422

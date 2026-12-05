"""Stage 2: numbers and verdicts by code, the code check, the harness and the runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from idea2hypothesis.api.platform_events import PlatformProjector
from idea2hypothesis.experiment import analysis, design
from idea2hypothesis.experiment.harness import (
    HARNESS_SOURCE,
    CodeRejected,
    check_code,
    job_file,
)
from idea2hypothesis.experiment.runner import ExperimentRunner, create_record
from idea2hypothesis.experiment.sandbox import ExecResult, LocalDevSandbox, SandboxUnavailable
from tests.conftest import make_services
from tests.fixtures.fixture_experiment import (
    BROKEN_CODE,
    FIXTURE_HYPOTHESIS,
    GOOD_CODE,
    FixtureExperimentLLM,
    FixtureSandbox,
)

# -- analysis ----------------------------------------------------------------


def test_zone_comes_from_the_prediction_only() -> None:
    assert analysis.zone_from_prediction("> 0") == [None, 0.0]
    assert analysis.zone_from_prediction("< 0") == [0.0, None]
    assert analysis.zone_from_prediction("!= 0") == [0.0, 0.0]
    with pytest.raises(ValueError):
        analysis.zone_from_prediction("> 5")


@pytest.mark.parametrize(
    ("low", "high", "zone", "label"),
    [
        (1.0, 2.0, [None, 0.0], analysis.CONSISTENT),
        (-2.0, -1.0, [None, 0.0], analysis.CONTRADICTED),
        (-1.0, 1.0, [None, 0.0], analysis.INCONCLUSIVE),
        (-3.0, -1.0, [0.0, None], analysis.CONSISTENT),
        (1.0, 2.0, [0.0, 0.0], analysis.CONSISTENT),
        (-1.0, 1.0, [0.0, 0.0], analysis.INCONCLUSIVE),
        (0.0, 0.0, [0.0, 0.0], analysis.INCONCLUSIVE),  # a point zone is never "contradicted"
    ],
)
def test_verdict_rule(low: float, high: float, zone: list, label: str) -> None:
    assert analysis.verdict(low, high, zone)[0] == label


def _plan(**over: object) -> dict:
    plan = design.build_plan(
        {
            "simulable": True, "simulable_reason": "algorithmic", "metric": "rounds",
            "unit": "rounds", "baseline": "b", "treatment": "t", "setting": "s", "seeds": 8,
            "per_seed_budget_s": 2,
        },
        FIXTURE_HYPOTHESIS,
        "parent",
    )  # fmt: skip
    plan.update(over)
    return plan


def test_analyse_computes_interval_and_verdict() -> None:
    values = {"baseline": [10.0 + i for i in range(8)], "treatment": [8.0 + i for i in range(8)]}
    output = {"values": values, "repeat": {"baseline": 10.0, "treatment": 8.0}}
    result = analysis.analyse(_plan(), output, code_sha256="x", attempts=1)
    assert result["estimate"] == pytest.approx(-2.0)
    assert result["ci_low"] == pytest.approx(-2.0)
    assert result["verdict"] == analysis.CONSISTENT
    assert result["claim_scope"] == "simulation_only"


def test_analyse_without_values_fails_and_nondeterminism_is_inconclusive() -> None:
    empty = analysis.analyse(_plan(), {"values": {}}, code_sha256="x", attempts=4)
    assert empty["verdict"] == analysis.FAILED and empty["estimate"] is None
    values = {"baseline": [10.0] * 8, "treatment": [5.0] * 8}
    shaky = analysis.analyse(
        _plan(), {"values": values, "repeat": {"baseline": 11.0, "treatment": 5.0}},
        code_sha256="x", attempts=1,
    )  # fmt: skip
    assert shaky["verdict"] == analysis.INCONCLUSIVE
    assert "reproducible" in shaky["verdict_rule"]


def test_plan_sets_zone_hash_and_refuses_non_simulable() -> None:
    plan = _plan()
    assert plan["zone"] == [0.0, None]
    assert plan["prediction"] == "< 0"
    assert plan["plan_hash"] == design.plan_hash(plan)
    with pytest.raises(design.NotSimulable):
        design.build_plan({"simulable": False, "simulable_reason": "needs patients"},
                          FIXTURE_HYPOTHESIS, "p")  # fmt: skip


# -- code check --------------------------------------------------------------


@pytest.mark.parametrize(
    "code",
    [
        "import os\ndef run(arm, seed):\n    return 1.0\n",
        "def run(arm, seed):\n    return eval('1')\n",
        "def run(arm, seed):\n    return open('x').read()\n",
        "def run(arm, seed):\n    return ().__class__.__bases__\n",
        "def go(arm, seed):\n    return 1.0\n",
    ],
)
def test_code_check_refuses(code: str) -> None:
    with pytest.raises(CodeRejected):
        check_code(code)


def test_code_check_accepts_allowed_code() -> None:
    check_code(GOOD_CODE)


# -- harness in the local sandbox ----------------------------------------------


def _local(monkeypatch: pytest.MonkeyPatch) -> LocalDevSandbox:
    monkeypatch.setenv("I2H_SANDBOX", "local-dev")
    monkeypatch.delenv("I2H_WORKER_KEY", raising=False)
    return LocalDevSandbox()


def test_local_sandbox_refuses_without_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("I2H_SANDBOX", raising=False)
    with pytest.raises(SandboxUnavailable):
        LocalDevSandbox()
    monkeypatch.setenv("I2H_SANDBOX", "local-dev")
    monkeypatch.setenv("I2H_WORKER_KEY", "k")
    with pytest.raises(SandboxUnavailable):
        LocalDevSandbox()


async def test_harness_records_raw_values(monkeypatch: pytest.MonkeyPatch) -> None:
    sandbox = _local(monkeypatch)
    files = {"harness.py": HARNESS_SOURCE, "experiment.py": GOOD_CODE, "job.json": job_file(6, 2)}
    result = await sandbox.run(files, entry="harness.py", timeout_s=60)
    assert result.exit_code == 0, result.stderr_tail
    values = result.output["values"]
    assert len(values["baseline"]) == 6
    assert values["treatment"][0] == pytest.approx(values["baseline"][0] - 20)
    assert result.output["repeat"]["baseline"] == values["baseline"][0]


# -- runner --------------------------------------------------------------------


def _good_output(n: int = 8) -> dict:
    base = [100.0 + i for i in range(n)]
    return {
        "values": {"baseline": base, "treatment": [b - 20 for b in base]},
        "errors": [],
        "repeat": {"baseline": base[0], "treatment": base[0] - 20},
    }


def _envelopes(services, run_id: str) -> list[dict]:
    PlatformProjector(services.store).project(run_id)
    path = services.store.run_dir(run_id) / "platform_events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


async def test_runner_plans_waits_repairs_and_records(tmp_path: Path) -> None:
    llm = FixtureExperimentLLM(codes=[BROKEN_CODE, GOOD_CODE])
    services = make_services(tmp_path, llm=llm)
    crashed = ExecResult(1, False, "", "NameError: undefined_name", {
        "values": {"baseline": [None] * 8, "treatment": [None] * 8},
        "errors": [{"arm": "baseline", "seed": 0, "error": "NameError: undefined_name"}],
        "repeat": {},
    })  # fmt: skip
    sandbox = FixtureSandbox([crashed, ExecResult(0, False, "", "", _good_output())])
    run_id = "exp1"
    create_record(
        services, run_id, platform_run_id="p-exp1", parent_run_id="p-run", parent_engine_run_id="r",
        topic="Federated learning with stale clients", hypothesis=FIXTURE_HYPOTHESIS,
    )  # fmt: skip
    runner = ExperimentRunner(services, lambda _pid: sandbox)
    await runner.start(run_id)
    record = services.store.read_run(run_id)
    assert record["status"] == "awaiting_review"
    assert not sandbox.calls  # nothing runs before the plan gate

    assert await runner.answer_plan_gate(run_id, "g-plan", "approve", "")
    await runner.drive(run_id)
    record = services.store.read_run(run_id)
    assert record["status"] == "completed", record.get("error")
    result = services.store.artifacts(run_id).read_json(12, "result.json")
    assert result["verdict"] == analysis.CONSISTENT
    assert result["estimate"] == pytest.approx(-20.0)
    assert result["attempts"] == 2
    assert "undefined_name" in llm.prompts[-1]  # the repair saw the error

    types = [e["type"] for e in _envelopes(services, run_id)]
    for expected in (
        "run.started",
        "run.plan",
        "gate.opened",
        "plan.locked",
        "node.created",
        "node.finished",
        "result.recorded",
        "verdict.written",
        "run.completed",
    ):
        assert expected in types  # fmt: skip
    verdict = next(e for e in _envelopes(services, run_id) if e["type"] == "verdict.written")
    assert verdict["payload"]["label"] == analysis.CONSISTENT
    assert verdict["payload"]["verdict"] == "supported"
    assert verdict["payload"]["scope"] == "simulation"


async def test_runner_fails_honestly_when_no_version_works(tmp_path: Path) -> None:
    llm = FixtureExperimentLLM(codes=[BROKEN_CODE])
    services = make_services(tmp_path, llm=llm)
    dead = ExecResult(2, False, "", "boom", None)
    sandbox = FixtureSandbox([dead, dead, dead, dead])
    create_record(
        services, "exp2", platform_run_id="p-exp2", parent_run_id="p", parent_engine_run_id="r",
        topic="t", hypothesis=FIXTURE_HYPOTHESIS,
    )  # fmt: skip
    runner = ExperimentRunner(services, lambda _pid: sandbox)
    await runner.start("exp2")
    await runner.answer_plan_gate("exp2", "g-plan", "approve", "")
    await runner.drive("exp2")
    record = services.store.read_run("exp2")
    assert record["status"] == "failed"
    assert record["error"]["code"] == "EXPERIMENT_FAILED"
    assert len(sandbox.calls) == 4
    assert not services.store.artifacts("exp2").exists(12, "result.json")


async def test_runner_stops_on_not_simulable(tmp_path: Path) -> None:
    llm = FixtureExperimentLLM(plan={"simulable": False, "simulable_reason": "needs patients"})
    services = make_services(tmp_path, llm=llm)
    create_record(
        services, "exp3", platform_run_id="p-exp3", parent_run_id="p", parent_engine_run_id="r",
        topic="t", hypothesis=FIXTURE_HYPOTHESIS,
    )  # fmt: skip
    await ExperimentRunner(services, lambda _pid: FixtureSandbox([])).start("exp3")
    record = services.store.read_run("exp3")
    assert record["status"] == "failed"
    assert record["error"]["code"] == "NOT_SIMULABLE"


def test_dropped_seeds_cap_the_verdict() -> None:
    values = {"baseline": [10.0] * 6 + [None, None], "treatment": [5.0] * 8}
    output = {"values": values, "repeat": {"baseline": 10.0, "treatment": 5.0}}
    result = analysis.analyse(_plan(), output, code_sha256="x", attempts=4)
    assert result["n_paired"] == 6
    assert result["verdict"] == analysis.INCONCLUSIVE
    assert "bias" in result["verdict_rule"]


def test_an_attempt_with_a_failed_seed_is_repaired() -> None:
    values = {"baseline": [1.0] * 7 + [None], "treatment": [0.5] * 8}
    problem = ExperimentRunner._problem(ExecResult(0, False, "", "", {"values": values}), 8)
    assert problem and "7 of 8" in problem
    full = {"baseline": [1.0] * 8, "treatment": [0.5] * 8}
    assert ExperimentRunner._problem(ExecResult(0, False, "", "", {"values": full}), 8) is None


async def test_worker_sandbox_retries_a_cold_or_busy_sandbox() -> None:
    import httpx

    from idea2hypothesis.experiment.sandbox import WorkerSandbox

    answers = [503, 409, 200]
    seen: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["X-Service-Key"])
        code = answers.pop(0)
        if code != 200:
            return httpx.Response(code, json={"error": "sandbox_busy"})
        output = json.dumps({"values": {"baseline": [1.0], "treatment": [2.0]}})
        return httpx.Response(200, json={"exit_code": 0, "timed_out": False, "output": output})

    async def no_wait(_: float) -> None:
        return None

    sandbox = WorkerSandbox(
        "http://worker.test/internal", "k", "p-1",
        transport=httpx.MockTransport(handle), sleep=no_wait,
    )  # fmt: skip
    result = await sandbox.run({"harness.py": "x"}, entry="harness.py", timeout_s=10)
    assert result.output == {"values": {"baseline": [1.0], "treatment": [2.0]}}
    assert seen == ["k", "k", "k"]


@pytest.mark.parametrize(
    ("base", "treat", "phrase"),
    [
        ([0.0] * 8, [0.0] * 8, "same constant value"),
        ([3.0] * 8, [1.0] * 8, "one constant value"),
        ([10.0 + i for i in range(8)], [10.0 + i for i in range(8)], "changed nothing"),
    ],
)
def test_analyse_labels_a_degenerate_experiment_inconclusive(base, treat, phrase) -> None:
    output = {"values": {"baseline": base, "treatment": treat},
              "repeat": {"baseline": base[0], "treatment": treat[0]}}  # fmt: skip
    result = analysis.analyse(_plan(), output, code_sha256="x", attempts=1)
    assert result["verdict"] == analysis.INCONCLUSIVE
    assert result["verdict_rule"].startswith("degenerate experiment")
    assert phrase in result["verdict_rule"]

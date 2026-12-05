"""Stage 2: the evidence pack is built by code, and the verdict sentence reads as English."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from idea2hypothesis.experiment import analysis, design, evidence
from idea2hypothesis.experiment.evidence import build_evidence_pack, read_params
from idea2hypothesis.experiment.harness import check_code
from idea2hypothesis.experiment.runner import ExperimentRunner, create_record, verdict_sentence
from idea2hypothesis.experiment.sandbox import ExecResult
from tests.conftest import make_services
from tests.fixtures.fixture_experiment import (
    FIXTURE_HYPOTHESIS,
    GOOD_CODE,
    FixtureExperimentLLM,
    FixtureSandbox,
)


def _plan() -> dict[str, Any]:
    return design.build_plan(
        {
            "simulable": True, "simulable_reason": "r", "metric": "rounds to target",
            "unit": "rounds", "baseline": "b", "treatment": "t", "setting": "s", "seeds": 8,
            "per_seed_budget_s": 2,
        },
        FIXTURE_HYPOTHESIS,
        "parent",
    )  # fmt: skip


def _output(base: list[Any], treat: list[Any], repeat: tuple[float, float] | None = None) -> dict:
    rep = repeat or (base[0], treat[0])
    return {
        "values": {"baseline": base, "treatment": treat},
        "repeat": {"baseline": rep[0], "treatment": rep[1]},
    }


def _pack(output: dict, *, code: str = GOOD_CODE, attempts: int = 1, cards: list | None = None):
    plan = _plan()
    result = analysis.analyse(plan, output, code_sha256="abc", attempts=attempts)
    kept = {"attempt": attempts, "attempts": attempts, "code_sha256": "abc", "output": output}
    outcomes = [
        {"outcome": "crashed", "problem": "the code crashed",
         "output": {"errors": [{"arm": "baseline", "seed": 0, "error": TRACEBACK}]}}
        for _ in range(attempts - 1)
    ] + [{"outcome": "works", "problem": None, "output": output}]  # fmt: skip
    pack = build_evidence_pack(
        run_id="exp1", plan=plan, hypothesis=FIXTURE_HYPOTHESIS, kept=kept, code=code,
        outcomes=outcomes, result=result, cards=cards or [],
    )  # fmt: skip
    return plan, result, pack


TRACEBACK = (
    "Traceback (most recent call last):\n"
    '  File "experiment.py", line 3, in run\n'
    "NameError: name 'x' is not defined\n"
)
GOOD = _output([10.0 + i for i in range(8)], [8.0 + i for i in range(8)])
NOISY = _output(
    [10.0, 12.0, 9.0, 11.0, 10.0, 13.0, 8.0, 10.0], [10.5, 11.0, 9.5, 12.0, 9.0, 13.5, 8.5, 9.0]
)


# -- wording ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        (analysis.CONSISTENT, "This is consistent with H1 in simulation"),
        (analysis.CONTRADICTED, "This contradicts H1 in simulation"),
        (analysis.INCONCLUSIVE, "This is inconclusive for H1"),
        (analysis.FAILED, "The experiment failed"),
    ],
)
def test_verdict_sentence_reads_for_every_label(label: str, expected: str) -> None:
    plan = _plan()
    result = analysis.analyse(plan, GOOD, code_sha256="x", attempts=1)
    result.update(verdict=label, verdict_rule="rule")
    sentence = verdict_sentence(plan, result)
    assert f"{expected} (rule)." in sentence
    assert " is contradicts" not in sentence and " is not a test" not in sentence
    result.update(estimate=None)
    assert verdict_sentence(plan, result) == f"{expected} (rule)."


# -- PARAMS -------------------------------------------------------------------


def test_params_declared_are_read_without_running_the_code() -> None:
    params, status, issues = read_params(GOOD_CODE)
    assert status == "declared" and not issues
    assert {p["name"] for p in params} == {"baseline", "spread", "reduction"}
    assert params[0] == {
        "name": "baseline",
        "value": 100,
        "unit": "rounds",
        "provenance": "assumed",
        "rationale": params[0]["rationale"],
    }
    check_code(GOOD_CODE)  # the harness still accepts a module that declares PARAMS


def test_params_missing() -> None:
    assert read_params("def run(arm, seed):\n    return 1.0\n") == ([], "missing", [])
    assert read_params("PARAMS = {}\n") == ([], "missing", [])


ENTRY = '{"value": 1, "provenance": "assumed", "rationale": "r"}'


@pytest.mark.parametrize(
    "code",
    [
        f'PARAMS = {{"k": {ENTRY}}}\nPARAMS["k"]["value"] = 2\n',
        f'PARAMS = {{"k": {ENTRY}}}\nPARAMS.update(k=2)\n',
        f'PARAMS = {{"k": {ENTRY}}}\ndef run(arm, seed):\n    global PARAMS\n    PARAMS = {{}}\n',
    ],
)
def test_params_changed_after_declaration_are_invalid(code: str) -> None:
    assert read_params(code)[1] == "invalid"


def test_params_duplicates_and_unknown_citations_are_left_out() -> None:
    cited = '{"value": 2, "provenance": "cited:Smith2020", "rationale": "r"}'
    code = f'PARAMS = {{"k": {ENTRY}, "k": {ENTRY}, "c": {cited}, "ok": {ENTRY}}}\n'
    params, status, issues = read_params(code, {"C1", "smith2020"})
    assert status == "invalid" and [p["name"] for p in params] == ["ok"]
    assert any("duplicate" in i for i in issues) and any("Smith2020" in i for i in issues)
    good = '{"value": 2, "provenance": "cited:smith2020", "rationale": "r"}'
    assert read_params(f'PARAMS = {{"c": {good}}}\n', {"smith2020"})[1] == "declared"


@pytest.mark.parametrize(
    "code",
    [
        'PARAMS = {"k": {"value": 1, "provenance": "guessed", "rationale": "r"}}',
        'PARAMS = {"k": {"value": 1 + x, "provenance": "assumed", "rationale": "r"}}',
        "PARAMS = dict(k=1)",
        "PARAMS = {",
        'PARAMS = {"k": {"value": 1, "provenance": "cited:", "rationale": "r"}}',
    ],
)
def test_params_invalid(code: str) -> None:
    params, status, issues = read_params(code)
    assert status == "invalid" and issues and params == []


def test_params_keep_valid_entries_and_explain_the_rest() -> None:
    code = (
        'PARAMS = {"a": {"value": 2.5, "unit": None, "provenance": "cited:C1", "rationale": "r"},\n'
        '          "b": {"value": 1, "provenance": "calibrated"}}\n'
    )
    params, status, issues = read_params(code)
    assert status == "invalid"
    assert [p["name"] for p in params] == ["a"] and params[0]["provenance"] == "cited:C1"
    assert len(issues) == 1 and "'b'" in issues[0]


# -- the pack -----------------------------------------------------------------


def test_pack_from_a_consistent_run() -> None:
    plan, result, pack = _pack(GOOD)
    assert pack["schema_version"] == 1 and pack["kind"] == "evidence_pack"
    assert pack["identity"]["plan_hash"] == plan["plan_hash"]
    assert pack["identity"]["hypothesis_id"] == "H1" and pack["identity"]["deviations"] == []
    assert pack["design"]["seeds"] == list(range(8))
    assert pack["results"]["estimate"] == result["estimate"] == pytest.approx(-2.0)
    assert pack["results"]["arms"]["baseline"]["n"] == 8
    assert pack["results"]["arms"]["baseline"]["min"] == 10.0
    assert pack["results"]["paired"]["sd"] == pytest.approx(0.0)
    ids = [c["id"] for c in pack["claims_allowed"]]
    assert ids[:3] == ["R1.estimate", "R1.ci", "R1.verdict"] and "D1.seeds" in ids
    assert [c["id"] for c in pack["claims_forbidden"]] == [
        "X1.real_systems",
        "X2.causal_real_world",
        "X3.strong_verbs",
    ]
    # Few seeds only: one attempt, deterministic, PARAMS declared, a zero-width interval.
    assert [x["id"] for x in pack["limitations_seed"]] == ["L1.synthetic", "L2.few_seeds"]
    assert pack["tables"][0]["rows"][0][0] == "baseline"
    assert pack["figures"][0]["data"]["seeds"] == list(range(8))
    assert pack["data_origin"] == "synthetic" and pack["claim_scope"] == "simulation_only"


def test_pack_limitations_only_when_they_apply() -> None:
    shaky = _output(NOISY["values"]["baseline"], NOISY["values"]["treatment"], repeat=(99.0, 1.0))
    _, result, pack = _pack(shaky, code="def run(arm, seed):\n    return 1.0\n", attempts=3)
    assert result["verdict"] == analysis.INCONCLUSIVE
    ids = [x["id"] for x in pack["limitations_seed"]]
    assert ids == [
        "L1.synthetic",
        "L2.few_seeds",
        "L3.wide_ci",
        "L4.forking_paths",
        "L5.not_deterministic",
        "L6.params_unknown",
    ]
    assert pack["params_status"] == "missing"
    outcomes = pack["code"]["attempt_outcomes"]
    assert [o["outcome"] for o in outcomes] == ["failed", "failed", "ok"]
    assert outcomes[0]["summary"] == "the code crashed: NameError: name 'x' is not defined"
    assert outcomes[2]["summary"] == "8 paired seeds"
    assert [o["kept"] for o in outcomes] == [False, False, True]
    assert outcomes[2]["paired"] == 8


def test_failed_pack_has_no_estimate_claims() -> None:
    _, result, pack = _pack({"values": {}, "repeat": {}})
    assert result["verdict"] == analysis.FAILED
    ids = [c["id"] for c in pack["claims_allowed"]]
    assert "R1.estimate" not in ids and "R1.ci" not in ids and "R1.verdict" in ids
    assert pack["results"]["arms"]["treatment"] == {
        "n": 0,
        "mean": None,
        "sd": None,
        "min": None,
        "max": None,
    }


def test_values_hash_is_stable_and_evidence_refs_use_reachable_cards() -> None:
    card = {"card_id": "C1", "cite_key": "smith2020", "doi": "10.1/x", "evidence_scope": "abstract"}
    cited = GOOD_CODE.replace('"provenance": "assumed"', '"provenance": "cited:smith2020"', 1)
    assert _pack(GOOD, code=cited, cards=[card])[2]["params_status"] == "declared"
    assert _pack(GOOD, code=cited)[2]["params_status"] == "invalid"  # smith2020 is not reachable
    _, _, one = _pack(GOOD, cards=[card])
    _, _, two = _pack(GOOD)
    assert one["results"]["values_sha256"] == two["results"]["values_sha256"]
    assert one["evidence_refs"] == [
        {"card_id": "C1", "cite_key": "smith2020", "doi": "10.1/x", "abstract_only": True}
    ]
    assert two["evidence_refs"] == [
        {"card_id": "C1", "cite_key": None, "doi": None, "abstract_only": None}
    ]


async def test_runner_writes_the_pack_into_the_stage_manifest(tmp_path: Path) -> None:
    llm = FixtureExperimentLLM(codes=[GOOD_CODE])
    services = make_services(tmp_path, llm=llm)
    output = _output([100.0 + i for i in range(8)], [80.0 + i for i in range(8)])
    sandbox = FixtureSandbox([ExecResult(0, False, "", "", output)])
    create_record(
        services, "exp9", platform_run_id="p-exp9", parent_run_id="p-run", parent_engine_run_id="r",
        topic="t", hypothesis=FIXTURE_HYPOTHESIS,
    )  # fmt: skip
    runner = ExperimentRunner(services, lambda _pid: sandbox)
    await runner.start("exp9")
    await runner.answer_plan_gate("exp9", "g-plan", "approve", "")
    await runner.drive("exp9")
    assert services.store.read_run("exp9")["status"] == "completed"
    art = services.store.artifacts("exp9")
    pack = art.read_json(12, "evidence_pack.json")
    assert pack["params_status"] == "declared"
    assert pack["evidence_refs"] == [
        {"card_id": "C1", "cite_key": None, "doi": None, "abstract_only": None}
    ]
    manifest = art.read_manifest(12)
    assert manifest is not None
    assert {"evidence_pack.json", "result.json", "result.md"} <= {
        f["path"] for f in manifest["files"]
    }
    assert art.verify_manifest(12, run_id="exp9")


def test_degenerate_run_is_inconclusive_with_a_limitation() -> None:
    _, result, pack = _pack(_output([0.0] * 8, [0.0] * 8))
    assert result["verdict"] == "inconclusive" and pack["results"]["verdict"] == "inconclusive"
    assert pack["results"]["verdict_rule"].startswith("degenerate experiment")
    assert "L7.degenerate" in [x["id"] for x in pack["limitations_seed"]]


def test_few_seeds_limitation_says_only_when_seeds_were_lost() -> None:
    all_paired = {
        "n_paired": 16,
        "n_seeds": 16,
        "estimate": None,
        "attempts": 1,
        "deterministic": True,
    }
    lost = {**all_paired, "n_paired": 12}
    text = {x["id"]: x["text"] for x in evidence._limitations(all_paired, "declared")}
    assert text["L2.few_seeds"] == "The experiment used 16 paired seeds."
    text = {x["id"]: x["text"] for x in evidence._limitations(lost, "declared")}
    assert text["L2.few_seeds"] == "Only 12 of the 16 planned seeds yielded paired values."

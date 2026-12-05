"""Drive one stage-2 run: plan (gate) → write and run code (repairs) → analyse.

A stage-2 run is its own run (``kind: "experiment"``) in the run store. Its events are core
events of type :data:`EMIT` carrying ready Platform envelopes (the frontend contract), plus the
generic lifecycle events (paused, cancelled, failed, completed).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from idea2hypothesis.experiment import analysis, design, external, external_erp
from idea2hypothesis.experiment.erp_evidence import add_erp_evidence
from idea2hypothesis.experiment.evidence import (
    build_evidence_pack,
    build_external_evidence_pack,
    fmt,
    render_external_markdown,
    verdict_statement,
)
from idea2hypothesis.experiment.harness import (
    HARNESS_SOURCE,
    CodeRejected,
    check_code,
    job_file,
    sha256,
)
from idea2hypothesis.experiment.sandbox import ExecResult, SandboxPort, SandboxUnavailable
from idea2hypothesis.llm.models import LLMError, LLMResponse
from idea2hypothesis.pipeline import events as ev
from idea2hypothesis.pipeline.control import CANCEL, RunBusyError, RunInterrupted
from idea2hypothesis.pipeline.models import RunStatus, Services, Stage
from idea2hypothesis.pipeline.usage import UsageMeter
from idea2hypothesis.storage.artifacts import write_bytes_atomic
from idea2hypothesis.storage.runs import RunStore

logger = logging.getLogger(__name__)

KIND = "experiment"
EMIT = "exp.emit"
PLAN_STAGE, RUN_STAGE, ANALYSIS_STAGE = 10, 11, 12
MAX_REPAIRS = 3
PLAN_GATE = "g-plan"
EXP, INTERPRET = "experiment", "interpret"

SandboxFactory = Callable[[str], SandboxPort]


class ExperimentFailed(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# Plan of the run as the frontend reads it
# ---------------------------------------------------------------------------

_STEPS: dict[str, tuple[str, str, str]] = {
    "plan": ("Plan the test", "methodologist", "The hypothesis becomes one paired comparison."),
    "plan_gate": ("Approve the plan", "pi", "You check the plan before any code runs."),
    "code": ("Write and run the code", "methodologist",
             "The code is written, run in an isolated sandbox and fixed when it fails."),
    "analyse": ("Compute the result", "interpreter",
                "The difference, its 95% interval and the verdict are computed by code."),
}  # fmt: skip


def _step(step_id: str) -> dict[str, Any]:
    title, actor, explain = _STEPS[step_id]
    step: dict[str, Any] = {"id": step_id, "title": title, "actor": actor, "explain": explain}
    if step_id == "plan_gate":
        step["gate"] = "plan"
    return step


def _stage_plan(key: str) -> dict[str, Any]:
    if key == EXP:
        return {
            "key": EXP, "stage": EXP, "title": "Run the experiment", "has_gate": True,
            "gate": "plan", "pipeline": [PLAN_STAGE, RUN_STAGE],
            "purpose": "One hypothesis is tested by a small simulation that runs in a sandbox.",
            "reads": ["Hypothesis"], "cast": ["methodologist", "pi", "code"],
            "steps": [_step("plan"), _step("plan_gate"), _step("code")],
        }  # fmt: skip
    return {
        "key": INTERPRET, "stage": INTERPRET, "title": "Read the result", "has_gate": False,
        "pipeline": [ANALYSIS_STAGE],
        "purpose": "The engine, not the model, computes the estimate, interval and verdict.",
        "reads": ["Raw values per seed"], "cast": ["interpreter"],
        "steps": [_step("analyse")],
    }  # fmt: skip


def _planned(key: str) -> dict[str, Any]:
    full = _stage_plan(key)
    keys = ("key", "stage", "title", "has_gate", "gate", "pipeline")
    return {k: full[k] for k in keys if k in full}


def _env(type_: str, payload: dict[str, Any], stage: str | None, actor: str | None = None):
    return {"type": type_, "stage_key": stage, "actor": actor, "payload": payload}


def hypothesis_payload(h: dict[str, Any], plan: dict[str, Any] | None = None) -> dict[str, Any]:
    """The frontend's ``Hypothesis`` for one stage-8 hypothesis."""
    statement = str(h["statement"])
    return {
        "id": h["id"],
        "statement": statement,
        "short": statement if len(statement) <= 80 else statement[:79].rstrip() + "…",
        "prediction": h["prediction"],
        "outcome": h.get("outcome") or "",
        "exposure": h.get("exposure") or "",
        "estimand": (plan or {}).get("estimand") or h.get("estimand") or "",
        "method": h.get("method") or "",
        "report_key": (plan or {}).get("report_key") or f"{h['id']}.treatment_minus_baseline",
        "sub_question": (h.get("sub_question_ids") or [""])[0],
        "gap": h.get("gap_id") or "",
        "novelty": h.get("novelty") or "",
        "rationale": h.get("rationale") or "",
        "falsify": {
            "text": h.get("falsification_criteria") or "",
            "zone": analysis.zone_from_prediction(h["prediction"]),
            "unit": (plan or {}).get("unit") or h.get("outcome") or "",
        },
    }


def _zone_words(zone: list[float | None]) -> str:
    lo, hi = zone
    if lo is None:
        return "the hypothesis is contradicted if the whole 95% interval is at or below 0"
    if hi is None:
        return "the hypothesis is contradicted if the whole 95% interval is at or above 0"
    return "the hypothesis is supported only if the 95% interval excludes 0"


def _gate(plan: dict[str, Any]) -> dict[str, Any]:
    summary = [
        f"Metric: {plan['metric']} ({plan['unit']})",
        f"Baseline: {plan['arms']['baseline']}",
        f"Treatment: {plan['arms']['treatment']}",
        f"Setting: {plan['setting']}",
        f"{plan['seeds']} paired seeds, at most {plan['per_seed_budget_s']:g} s per run",
        f"Estimate: {plan['estimand']}; predicted sign {plan['prediction']}",
        f"Falsification (from the hypothesis): {plan['falsification_text']}",
        f"Falsification zone used by the code: {_zone_words(plan['zone'])}",
        "Simulation only, synthetic data: a result can be consistent with the hypothesis in "
        "simulation, never proof about real systems.",
    ]
    return {
        "id": PLAN_GATE, "kind": "plan", "title": "Approve the experiment plan",
        "why": "Every experiment stops here once, so a person checks what will be tested before "
        "any code runs.",
        "summary": summary,
        "options": [
            {"id": "approve", "label": "Approve and run", "recommended": True,
             "description": "Lock this plan; the code is written and run against it.",
             "leads_to": "Code is written and run in the sandbox.", "confirm_label": "Run it"},
            {"id": "reject", "label": "Reject", "description": "Stop this experiment.",
             "leads_to": "The experiment run is cancelled.", "confirm_label": "Reject"},
        ],
        "stop_index": 1, "stop_total": 1,
        "plan": plan,
    }  # fmt: skip


def _lines(code: str, previous: str | None) -> list[dict[str, Any]]:
    before = set((previous or "").splitlines())
    return [
        {"text": line, "added": previous is not None and line not in before}
        for line in code.splitlines()
    ]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def create_record(
    services: Services,
    run_id: str,
    *,
    platform_run_id: str,
    parent_run_id: str,
    parent_engine_run_id: str,
    topic: str,
    hypothesis: dict[str, Any],
) -> dict[str, Any]:
    """Write ``run.json`` of a new stage-2 run (no event yet)."""
    statement = str(hypothesis["statement"]).strip()
    record = {
        "kind": KIND,
        "status": RunStatus.RUNNING.value,
        "review_mode": "light",
        "attempt": 1,
        "topic": (topic or statement)[:1000],
        "domains": [],
        "platform_run_id": platform_run_id,
        "parent_run_id": parent_run_id,
        "parent_engine_run_id": parent_engine_run_id,
        "hypothesis_id": str(hypothesis["id"]),
        "hypothesis": hypothesis,
        "plan_locked": False,
        "pause_reason": None,
        "error": None,
        "gate": None,
        "worker": None,
        "usage": UsageMeter().snapshot(),
    }
    snapshot = {**services.config.snapshot(), "run": {"kind": KIND, "review_mode": "light"}}
    return services.store.create(
        run_id, record, config_snapshot=snapshot, prompts_snapshot={"experiment": "experiment.yaml"}
    )


def parent_cards(store: RunStore, record: dict[str, Any]) -> list[dict[str, Any]]:
    """Read the parent's evidence cards when available, keeping bare ids otherwise."""
    stage = Stage.KNOWLEDGE_EXTRACT
    try:
        parent_id = record.get("parent_engine_run_id") or store.find_by_platform(
            record["parent_run_id"]
        )
        if not parent_id:
            return []
        parent = store.artifacts(parent_id)
        names = parent.list_files(stage)
    except Exception:
        logger.warning("evidence pack: parent cards of %s unreachable", record.get("run_id"))
        return []
    cards = []
    for name in names:
        if name.startswith("cards/") and name.endswith(".json"):
            try:
                card = parent.read_json(stage, name)
            except (OSError, ValueError):
                continue
            if isinstance(card, dict) and isinstance(card.get("card_id"), str):
                cards.append(card)
    return cards


def result_payload(
    result: dict[str, Any], node_id: str | None, n_seeds: int | None
) -> dict[str, Any]:
    return {
        "key": result["report_key"],
        "round": 1,
        "node_id": node_id,
        "n_seeds": n_seeds,
        **{
            k: result[k]
            for k in (
                "hypothesis_id",
                "estimate",
                "ci_low",
                "ci_high",
                "ci_level",
                "data_origin",
                "claim_scope",
                "baseline_mean",
                "treatment_mean",
                "n_paired",
            )
        },
    }


def write_external_artifacts(
    store: RunStore,
    run_id: str,
    record: dict[str, Any],
    erp: dict,
    erp_bytes: bytes,
    mapped: external_erp.ComparisonResult,
    simple: external.Upload | None,
    *,
    first: bool,
    tested: set[str],
) -> None:
    art = store.artifacts(run_id)
    plan = external_erp.build_plan(
        erp, record["erp_sha256"], mapped, record["hypothesis"], record["parent_run_id"], simple
    )
    result = {
        **external.build_result(plan, mapped.outcome),
        **{k: plan[k] for k in ("erp_id", "analysis_id", "comparison_id", "erp_hypothesis_id")},
    }
    figures = []
    for i, figure in enumerate(simple.figures if simple else (), 1):
        identifier = f"U{i}"
        name = f"figures/{identifier}.{figure.extension}"
        write_bytes_atomic(art.path(ANALYSIS_STAGE, name), figure.data)
        figures.append(
            {
                "id": identifier,
                "file": f"stage-12/{name}",
                "caption": figure.caption,
                "sha256": figure.sha256,
            }
        )
    pack = build_external_evidence_pack(
        run_id=run_id,
        plan=plan,
        upload=simple,
        hypothesis=record["hypothesis"],
        outcome=mapped.outcome,
        result=result,
        uploaded_figures=figures,
        cards=parent_cards(store, record),
    )
    add_erp_evidence(
        pack, erp, mapped, first=first, hypothesis_ids=record["erp_hypothesis_ids"], tested=tested
    )
    write_bytes_atomic(art.path(PLAN_STAGE, "erp.json"), erp_bytes)
    if simple:
        art.write_json(PLAN_STAGE, "upload.json", simple.record())
    art.write_json(PLAN_STAGE, "hypothesis.json", record["hypothesis"])
    art.write_json(PLAN_STAGE, "plan.json", plan)
    art.write_json(ANALYSIS_STAGE, "result.json", result)
    art.write_text(ANALYSIS_STAGE, "result.md", render_external_markdown(plan, pack))
    art.write_json(ANALYSIS_STAGE, "evidence_pack.json", pack)
    art.write_manifest(ANALYSIS_STAGE, run_id=run_id, attempt=record["attempt"])


def record_external_events(store: RunStore, run_id: str, record: dict[str, Any]) -> None:
    """Append the lifecycle events, including on retry after an interrupted local write."""
    existing = {event.type for event in store.read_events(run_id)}
    if EMIT not in existing:
        art = store.artifacts(run_id)
        result = art.read_json(ANALYSIS_STAGE, "result.json")
        pack = art.read_json(ANALYSIS_STAGE, "evidence_pack.json")
        reason = next(c["text"] for c in pack["claims_allowed"] if c["id"] == "R1.verdict")
        store.append_event(
            run_id,
            EMIT,
            stage=ANALYSIS_STAGE,
            data={
                "envelopes": [
                    _env(
                        "run.started",
                        {"mode": "light", "topic": record["topic"], "domains": []},
                        None,
                    ),
                    _env(
                        "result.recorded",
                        {
                            "result": result_payload(result, None, result["n_seeds"]),
                            "best_node_id": None,
                        },
                        EXP,
                        "code",
                    ),
                    _env(
                        "verdict.written",
                        {
                            "hypothesis_id": record["hypothesis_id"],
                            "verdict": external.FE_VERDICT[result["verdict"]],
                            "label": result["verdict"],
                            "scope": "simulation"
                            if result["data_origin"] == "synthetic"
                            else "external_data",
                            "reason": reason,
                        },
                        INTERPRET,
                        "interpreter",
                    ),
                    _env("run.status", {"status": "completed"}, None),
                ]
            },
        )
    if ev.RUN_COMPLETED not in existing:
        store.append_event(run_id, ev.RUN_COMPLETED, data={"usage": record["usage"]})


class ExperimentRunner:
    def __init__(self, services: Services, sandbox_factory: SandboxFactory) -> None:
        self.services = services
        self.store = services.store
        self.sandbox_factory = sandbox_factory

    # -- events --------------------------------------------------------

    async def _core(self, run_id: str, type_: str, data: dict[str, Any], stage: int | None = None):
        event = self.store.append_event(run_id, type_, stage=stage, data=data)
        if self.services.events is not None:
            try:
                await self.services.events.emit(event)
            except Exception:  # noqa: BLE001 - observers must not break the run
                logger.exception("event sink failed for %s", type_)

    async def emit(self, run_id: str, *envelopes: dict[str, Any], stage: int | None = None):
        await self._core(run_id, EMIT, {"envelopes": list(envelopes)}, stage)

    async def say(self, run_id: str, stage: str, actor: str, mid: str, text: str) -> None:
        await self.emit(
            run_id,
            _env("agent.message", {"message_id": mid, "text": text, "done": True}, stage, actor),
        )

    def _usage(self, run_id: str, responses: list[LLMResponse]) -> None:
        meter = UsageMeter.from_dict(self.store.read_run(run_id).get("usage"))
        for response in responses:
            meter.record(response)
        self.store.update_run(run_id, usage=meter.snapshot())

    # -- entry points --------------------------------------------------

    async def start(self, run_id: str) -> None:
        record = self.store.read_run(run_id)
        hypothesis = record["hypothesis"]
        await self.emit(
            run_id,
            _env("run.started", {"mode": "light", "topic": record["topic"], "domains": []}, None),
            _env("run.plan", {"stages": [_planned(EXP), _planned(INTERPRET)]}, None),
            _env("experiment.hypotheses", {"hypotheses": [hypothesis_payload(hypothesis)]}, EXP),
        )
        await self.drive(run_id)

    async def answer_plan_gate(self, run_id: str, gate_id: str, option_id: str, note: str) -> bool:
        """Record the person's answer; ``True`` when the run should continue."""
        record = self.store.read_run(run_id)
        gate = record.get("gate") or {}
        if gate.get("gate_id") != gate_id or gate.get("status") != "open":
            raise ValueError("GATE_NOT_OPEN")
        if option_id not in ("approve", "reject"):
            raise ValueError(f"unknown option {option_id}")
        answer = {"option_id": option_id, **({"note": note} if note else {})}
        approved = option_id == "approve"
        summary = "Plan approved and locked." if approved else "Plan rejected."
        self.store.update_run(
            run_id,
            gate={**gate, "status": "resolved", "answer": option_id},
            status=(RunStatus.RUNNING if approved else RunStatus.CANCELLED).value,
            plan_locked=approved,
        )
        await self.emit(
            run_id,
            _env("gate.resolved", {"gate_id": gate_id, "answer": answer, "summary": summary}, EXP),
            _env("step.completed", {"step_id": "plan_gate"}, EXP),
        )
        if not approved:
            await self._core(run_id, ev.RUN_CANCELLED, {"reason": "plan rejected"})
            return False
        plan = self.store.artifacts(run_id).read_json(PLAN_STAGE, "plan.json")
        h = record["hypothesis"]
        await self.emit(
            run_id,
            _env(
                "plan.locked",
                {
                    "plan_id": plan["plan_hash"],
                    "plan": plan,
                    "hypotheses": [hypothesis_payload(h, plan)],
                    "design": {
                        "independent": [
                            f"arm: {plan['arms']['baseline']} vs {plan['arms']['treatment']}"
                        ],
                        "dependent": [f"{plan['metric']} ({plan['unit']})"],
                        "controls": [
                            f"same seed for both arms ({plan['seeds']} seeds)",
                            plan["setting"],
                        ],
                    },  # fmt: skip
                },
                EXP,
                "pi",
            ),
        )
        await self.emit(run_id, _env("run.status", {"status": "running"}, None))
        return True

    async def drive(self, run_id: str) -> None:
        """Run until the plan gate, the end, a pause or a failure; safe to call again."""
        try:
            async with self.services.control.worker(run_id):
                await self._drive(run_id)
        except RunBusyError:
            logger.info("experiment %s already has a worker", run_id)

    async def _drive(self, run_id: str) -> None:
        control = self.services.control
        try:
            art = self.store.artifacts(run_id)
            record = self.store.read_run(run_id)
            if record["status"] in ("completed", "failed", "cancelled"):
                return
            self.store.update_run(run_id, status=RunStatus.RUNNING.value)
            if not art.exists(PLAN_STAGE, "plan.json"):
                await self._plan(run_id)
                return
            if not record.get("plan_locked"):
                return  # waiting for the plan gate
            control.check(run_id)
            if not art.exists(RUN_STAGE, "values.json"):
                await self._run_code(run_id)
            control.check(run_id)
            await self._analyse(run_id)
        except RunInterrupted as exc:
            control.clear(run_id)
            if exc.kind == CANCEL:
                self.store.update_run(run_id, status=RunStatus.CANCELLED.value)
                await self._core(run_id, ev.RUN_CANCELLED, {"reason": exc.reason or "user"})
            else:
                self.store.update_run(
                    run_id, status=RunStatus.PAUSED.value, pause_reason=exc.reason
                )
                await self._core(run_id, ev.RUN_PAUSED, {"reason": exc.reason or "user"})
        except ExperimentFailed as exc:
            await self._fail(run_id, exc.code, exc.message)
        except SandboxUnavailable as exc:
            await self._fail(run_id, "SANDBOX_UNAVAILABLE", str(exc))
        except LLMError as exc:
            await self._fail(run_id, "LLM_ERROR", str(exc))
        except Exception as exc:  # noqa: BLE001 - every failure ends the run with a code
            logger.exception("experiment %s failed", run_id)
            await self._fail(run_id, "INTERNAL_ERROR", str(exc))

    async def _fail(self, run_id: str, code: str, message: str) -> None:
        self.store.update_run(
            run_id, status=RunStatus.FAILED.value, error={"code": code, "message": message}
        )
        await self._core(run_id, ev.RUN_FAILED, {"code": code, "message": message})

    # -- stage 10: plan ------------------------------------------------

    async def _plan(self, run_id: str) -> None:
        record = self.store.read_run(run_id)
        h = record["hypothesis"]
        art = self.store.artifacts(run_id)
        art.write_json(PLAN_STAGE, "hypothesis.json", h)
        await self.emit(
            run_id,
            _env("stage.started", {"plan": _stage_plan(EXP)}, EXP),
            _env("step.started", {"step_id": "plan"}, EXP),
        )
        await self.say(
            run_id, EXP, "methodologist", "m10.plan",
            f"Planning a paired simulation for {h['id']}: is it testable without real data?",
        )  # fmt: skip
        try:
            plan, responses = await design.ask_plan(
                self.services.llm, record["topic"], h, str(record.get("parent_run_id") or "")
            )
        except design.NotSimulable as exc:
            art.write_json(PLAN_STAGE, "not_simulable.json", {"reason": str(exc)})
            raise ExperimentFailed(
                "NOT_SIMULABLE",
                f"{h['id']} cannot be tested honestly by a simulation: {exc}",
            ) from exc
        except design.DesignInvalid as exc:
            raise ExperimentFailed("LLM_OUTPUT_INVALID", str(exc)) from exc
        self._usage(run_id, responses)
        art.write_json(PLAN_STAGE, "plan.json", plan)
        gate = _gate(plan)
        self.store.update_run(
            run_id,
            status=RunStatus.AWAITING_REVIEW.value,
            gate={"gate_id": PLAN_GATE, "kind": "plan", "status": "open"},
        )
        await self.emit(
            run_id,
            _env("step.completed", {"step_id": "plan"}, EXP),
            _env("step.started", {"step_id": "plan_gate"}, EXP),
            _env("gate.opened", {"gate": gate}, EXP, "pi"),
            _env("run.status", {"status": "awaiting_review"}, None),
            stage=PLAN_STAGE,
        )

    # -- stage 11: write, run, repair ----------------------------------

    async def _execute(self, run_id: str, plan: dict[str, Any], code: str) -> ExecResult:
        sandbox = self.sandbox_factory(str(self.store.read_run(run_id).get("platform_run_id")))
        files = {
            "harness.py": HARNESS_SOURCE,
            "experiment.py": code,
            "job.json": job_file(plan["seeds"], plan["per_seed_budget_s"]),
        }
        # Every seed of both arms plus the determinism rerun, with room to start Python.
        timeout = int(min(300, (plan["seeds"] + 1) * 2 * plan["per_seed_budget_s"] + 30))
        return await sandbox.run(files, entry="harness.py", timeout_s=timeout)

    @staticmethod
    def _problem(result: ExecResult, seeds: int) -> str | None:
        """What is wrong with an attempt, or ``None`` when every planned seed gave both values.

        A seed that fails or runs over its budget is not silently dropped: with a metric such as
        time to target the dropped seeds are the slow ones, so the code is repaired instead.
        """
        if result.timed_out:
            return "The whole run went over its time limit; make each run(arm, seed) faster."
        output = result.output
        if output is None:
            return f"The harness wrote no output (exit {result.exit_code}).\n{result.stderr_tail}"
        paired = len(analysis.paired_differences(output.get("values") or {}))
        if paired >= max(seeds, analysis.MIN_PAIRED):
            return None
        errors = output.get("errors") or []
        detail = "\n".join(str(e.get("error", ""))[-800:] for e in errors[:3])
        return (
            f"Only {paired} of {seeds} seeds gave a finite value for both arms; every seed must "
            f"work within its budget.\n{detail}"
        )

    async def _run_code(self, run_id: str) -> None:
        record = self.store.read_run(run_id)
        art = self.store.artifacts(run_id)
        plan = art.read_json(PLAN_STAGE, "plan.json")
        if plan["plan_hash"] != design.plan_hash(plan):
            raise ExperimentFailed("PLAN_CHANGED", "plan.json no longer matches its plan_hash")
        hid = plan["hypothesis_id"]
        await self.emit(run_id, _env("step.started", {"step_id": "code"}, EXP), stage=RUN_STAGE)
        code: str | None = None
        previous: str | None = None
        problem: str | None = None
        best: tuple[int, int, str, dict[str, Any]] | None = None  # (paired, attempt, code, output)
        for attempt in range(1, MAX_REPAIRS + 2):
            self.services.control.check(run_id)
            node = f"{hid}-v{attempt}"
            if code is None:
                code, response = await design.write_code(
                    self.services.llm,
                    plan,
                    record["hypothesis"]["statement"],
                    [
                        r
                        for r in record["hypothesis"].get("evidence_refs") or []
                        if isinstance(r, str)
                    ],
                )
            else:
                code, response = await design.repair_code(
                    self.services.llm, plan, code, problem or ""
                )
            self._usage(run_id, [response])
            kind = "draft" if attempt == 1 else "debug"
            title = "First version" if attempt == 1 else f"Fix {attempt - 1}"
            await self.emit(
                run_id,
                _env("node.created", {"node": {
                    "id": node, "hypothesis_id": hid, "version": attempt,
                    "parent_id": None if attempt == 1 else f"{hid}-v{attempt - 1}",
                    "kind": kind, "title": title}}, EXP, "methodologist"),
                _env("node.code", {"node_id": node, "lines": _lines(code, previous)}, EXP),
                stage=RUN_STAGE,
            )  # fmt: skip
            previous = code
            folder = f"attempt-{attempt}"
            art.write_text(RUN_STAGE, f"{folder}/experiment.py", code)
            try:
                check_code(code)
            except CodeRejected as exc:
                problem = f"The code was refused before running: {exc}"
                await self._finish_node(run_id, art, folder, node, "crashed", problem, None)
                continue
            await self.emit(
                run_id,
                _env("node.run_started", {"node_id": node}, EXP, "code"),
                _env("node.log", {"node_id": node, "level": "command",
                                  "text": f"python harness.py  # {plan['seeds']} seeds × 2 arms"},
                     EXP, "code"),
                stage=RUN_STAGE,
            )  # fmt: skip
            result = await self._execute(run_id, plan, code)
            problem = self._problem(result, int(plan["seeds"]))
            output = result.output or {}
            paired = len(analysis.paired_differences(output.get("values") or {}))
            if paired and (best is None or paired > best[0]):
                best = (paired, attempt, code, output)
            outcome = "works" if problem is None else "crashed"
            await self._finish_node(run_id, art, folder, node, outcome, problem, result)
            if problem is None:
                break
        if best is None:
            raise ExperimentFailed(
                "EXPERIMENT_FAILED",
                f"No version gave a value for both arms after {MAX_REPAIRS} repairs: "
                f"{(problem or '')[:500]}",
            )
        tries = attempt
        paired, attempt, kept, output = best
        art.write_json(
            RUN_STAGE,
            "values.json",
            {"attempt": attempt, "attempts": tries, "code_sha256": sha256(kept),
             "plan_hash": plan["plan_hash"], "output": output},
        )  # fmt: skip
        self.store.update_run(run_id, best_node=f"{hid}-v{attempt}")
        await self.emit(
            run_id, _env("step.completed", {"step_id": "code"}, EXP),
            _env("stage.completed", {"summary": f"Version {attempt} gave {paired} paired seeds."},
                 EXP),
            stage=RUN_STAGE,
        )  # fmt: skip

    async def _finish_node(
        self,
        run_id: str,
        art: Any,
        folder: str,
        node: str,
        outcome: str,
        problem: str | None,
        result: ExecResult | None,
    ) -> None:
        art.write_json(
            RUN_STAGE,
            f"{folder}/outcome.json",
            {
                "outcome": outcome,
                "problem": problem,
                "exit_code": None if result is None else result.exit_code,
                "timed_out": None if result is None else result.timed_out,
                "stderr_tail": None if result is None else result.stderr_tail,
                "output": None if result is None else result.output,
            },
        )
        logs = []
        if result is not None and result.output:
            values = result.output.get("values") or {}
            n = len(analysis.paired_differences(values))
            logs.append(_env("node.log", {"node_id": node, "level": "info",
                                          "text": f"{n} paired seeds with finite values"},
                             EXP, "code"))  # fmt: skip
        if problem:
            logs.append(
                _env("node.log", {"node_id": node, "level": "error", "text": problem[-1500:]},
                     EXP, "code")
            )  # fmt: skip
        payload: dict[str, Any] = {"node_id": node, "outcome": outcome}
        if problem:
            payload["error"] = problem.splitlines()[0][:300]
        await self.emit(run_id, *logs, _env("node.finished", payload, EXP, "code"), stage=RUN_STAGE)

    # -- stage 12: analyse ---------------------------------------------

    def _write_evidence_pack(
        self,
        run_id: str,
        record: dict[str, Any],
        plan: dict[str, Any],
        kept: dict[str, Any],
        result: dict[str, Any],
    ) -> None:
        """``stage-12/evidence_pack.json``. Without it a writer reads result.json, so a pack that
        cannot be built (a hand-restored run folder, say) is logged and left out, and the run
        still completes with the verdict it already has."""
        art = self.store.artifacts(run_id)
        try:
            pack = build_evidence_pack(
                run_id=run_id,
                plan=plan,
                hypothesis=art.read_json(PLAN_STAGE, "hypothesis.json"),
                kept=kept,
                result=result,
                code=art.read_text(RUN_STAGE, f"attempt-{kept['attempt']}/experiment.py"),
                outcomes=[
                    art.read_json(RUN_STAGE, f"attempt-{i}/outcome.json")
                    for i in range(1, int(kept["attempts"]) + 1)
                ],
                cards=parent_cards(self.store, record),
                plan_approved_at=record.get("plan_approved_at"),
            )
        except Exception:
            logger.exception("evidence pack of %s could not be built; result.json stands", run_id)
            return
        art.write_json(ANALYSIS_STAGE, "evidence_pack.json", pack)

    async def _analyse(self, run_id: str) -> None:
        record = self.store.read_run(run_id)
        art = self.store.artifacts(run_id)
        plan = art.read_json(PLAN_STAGE, "plan.json")
        kept = art.read_json(RUN_STAGE, "values.json")
        if kept.get("plan_hash") != plan["plan_hash"]:
            raise ExperimentFailed("PLAN_CHANGED", "the values were made under another plan")
        await self.emit(
            run_id,
            _env("stage.started", {"plan": _stage_plan(INTERPRET)}, INTERPRET),
            _env("step.started", {"step_id": "analyse"}, INTERPRET),
            stage=ANALYSIS_STAGE,
        )
        result = analysis.analyse(
            plan, kept["output"], code_sha256=kept["code_sha256"], attempts=int(kept["attempts"])
        )
        art.write_json(ANALYSIS_STAGE, "result.json", result)
        self._write_evidence_pack(run_id, record, plan, kept, result)
        h = record["hypothesis"]
        art.write_text(ANALYSIS_STAGE, "result.md", render_markdown(plan, result))
        art.write_manifest(ANALYSIS_STAGE, run_id=run_id, attempt=record["attempt"])
        recorded = result_payload(result, record.get("best_node"), result["n_paired"])
        label = result["verdict"]
        await self.emit(
            run_id,
            _env("result.recorded", {"result": recorded, "best_node_id": record.get("best_node")},
                 EXP, "code"),
            _env("evidence.row", {"hypothesis": hypothesis_payload(h, plan), "result": recorded},
                 INTERPRET, "interpreter"),
            _env("verdict.written", {
                "hypothesis_id": plan["hypothesis_id"], "verdict": analysis.FE_VERDICT[label],
                "label": label, "scope": "simulation",
                "reason": verdict_sentence(plan, result)}, INTERPRET, "interpreter"),
            _env("step.completed", {"step_id": "analyse"}, INTERPRET),
            _env("stage.completed", {"summary": verdict_sentence(plan, result)}, INTERPRET),
            stage=ANALYSIS_STAGE,
        )  # fmt: skip
        self.store.update_run(run_id, status=RunStatus.COMPLETED.value, verdict=label)
        usage = self.store.read_run(run_id).get("usage") or {}
        await self._core(run_id, ev.RUN_COMPLETED, {"usage": usage})


# ---------------------------------------------------------------------------
# Wording (code, never the model)
# ---------------------------------------------------------------------------


def verdict_sentence(plan: dict[str, Any], result: dict[str, Any]) -> str:
    statement = verdict_statement(plan, result)
    if result["estimate"] is None:
        return statement
    return (
        f"In a simulation with synthetic data ({result['n_paired']} paired seeds), treatment minus "
        f"baseline in {plan['metric']} was {fmt(result['estimate'])} {plan['unit']} (95% CI "
        f"{fmt(result['ci_low'])} to {fmt(result['ci_high'])}). {statement}"
    )


def render_markdown(plan: dict[str, Any], result: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"# Experiment result: {plan['hypothesis_id']}",
            "",
            verdict_sentence(plan, result),
            "",
            f"- Metric: {plan['metric']} ({plan['unit']})",
            f"- Baseline: {plan['arms']['baseline']}",
            f"- Treatment: {plan['arms']['treatment']}",
            f"- Setting: {plan['setting']}",
            f"- Seeds: {result['n_paired']} paired of {result['n_seeds']} planned",
            f"- Means: baseline {fmt(result['baseline_mean'])}, "
            f"treatment {fmt(result['treatment_mean'])}",
            f"- Interval: {result['ci_method']}",
            f"- Code attempts: {result['attempts']}; deterministic: {result['deterministic']}",
            f"- Plan: `{plan['plan_hash']}`; code: `sha256:{result['code_sha256']}`",
            "",
            "Simulation only, synthetic data. This is not evidence about real systems.",
            "",
        ]
    )

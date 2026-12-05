"""Application service shared by the Platform engine routes and the stage review routes.

Both route groups drive the same engine (:mod:`idea2hypothesis.pipeline.runner`) through
:class:`RunService`; the service owns background tasks, the run store, the Platform event
projection and webhook delivery, and maps HTTP-level requests onto engine operations.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hashlib
import json
import logging
import os
import re
import shutil
from collections.abc import Callable, Coroutine
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import httpx

from idea2hypothesis.api.platform_events import (
    PlatformEventLog,
    PlatformProjector,
)
from idea2hypothesis.api.schemas import (
    ExperimentCreateRequest,
    ExternalResultsRequest,
    GateAnswerRequest,
    LlmSettingsBody,
    RunCreateRequest,
    RunSourcesBody,
)
from idea2hypothesis.api.webhooks import (
    CallbackRejected,
    DeliveryManager,
    validate_callback_url,
)
from idea2hypothesis.config import Config, LLMConfig
from idea2hypothesis.experiment import external, external_erp
from idea2hypothesis.experiment import runner as experiment
from idea2hypothesis.experiment.erp import ERP_SCHEMA
from idea2hypothesis.experiment.sandbox import SandboxPort, build_sandbox
from idea2hypothesis.literature.corpus import GatewayCorpora
from idea2hypothesis.literature.credentials import WorkerAccounts, set_account_source
from idea2hypothesis.literature.fulltext import GatewayFulltext
from idea2hypothesis.literature.lab import LabGateway
from idea2hypothesis.literature.search import build_literature, build_openalex
from idea2hypothesis.llm.factory import build_llm
from idea2hypothesis.llm.models import LLMConfigError
from idea2hypothesis.llm.run_settings import (
    LLMBuilder,
    RunLLMSettings,
    build_run_llms,
    default_builder,
)
from idea2hypothesis.pipeline import events as ev
from idea2hypothesis.pipeline import gates
from idea2hypothesis.pipeline.contracts import missing_inputs, validate_stage
from idea2hypothesis.pipeline.control import RunBusyError, RunControl, RunInterrupted
from idea2hypothesis.pipeline.events import Event
from idea2hypothesis.pipeline.models import (
    GateAnswer,
    RunRequest,
    RunStatus,
    Services,
    Stage,
    StageResult,
    StageStatus,
)
from idea2hypothesis.pipeline.runner import (
    RunStateError,
    apply_gate_answer,
    build_context,
    cancel_run,
    create_run,
    execute_stage,
    new_run_id,
    pause_run,
    resume_pipeline,
    run_pipeline,
)
from idea2hypothesis.pipeline.services import build_services
from idea2hypothesis.pipeline.usage import MeteredLLM, UsageMeter
from idea2hypothesis.storage.artifacts import STAGE_COUNT
from idea2hypothesis.storage.external_uploads import ExternalUploadReceipts
from idea2hypothesis.storage.mirror import HttpRunMirror, MirrorSync, RunMirror
from idea2hypothesis.storage.runs import RunNotFoundError, RunStore, utc_now

logger = logging.getLogger(__name__)

STAGE_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{2,80}$")
STAGE_NAMES = {s.value: s.name for s in Stage}
STAGE_RUN_PAUSE = "stage_run"
_PROVIDERS = {
    "bedrock": "bedrock",
    "openai": "openai_compatible",
    "openai_compatible": "openai_compatible",
}


class ServiceError(Exception):
    """An error with an HTTP status; ``detail`` is returned as ``{"detail": ...}``."""

    def __init__(self, status: int, detail: Any) -> None:
        super().__init__(str(detail))
        self.status = status
        self.detail = detail


def _conflict(code: str, message: str = "") -> ServiceError:
    return ServiceError(409, {"code": code, "message": message} if message else code)


class RunService:
    """Owns the run store, engine services, background tasks and Platform delivery."""

    def __init__(
        self,
        config: Config,
        *,
        services: Services | None = None,
        callback_transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Coroutine[Any, Any, None]] = asyncio.sleep,
        llm_builder: LLMBuilder | None = None,
        mirror: RunMirror | None = None,
        lab_transport: httpx.AsyncBaseTransport | None = None,
        sandbox_factory: Callable[[str], SandboxPort] | None = None,
    ) -> None:
        self.config = config
        # Stage 2: where experiment code runs, per platform run id (never this container).
        self._sandbox_factory = sandbox_factory or (
            lambda platform_id: build_sandbox(
                config.api.worker_url, config.api.worker_key_env, platform_id
            )
        )
        self._lab_transport = lab_transport
        self._injected = services
        self._services: Services | None = None
        self._llm_builder = llm_builder
        # Services built from a key the person supplied, per run; memory only, gone on restart.
        self._run_services: dict[str, Services] = {}
        self.store = services.store if services else RunStore(config.runs_root)
        self.control = services.control if services else RunControl()
        self.log = PlatformEventLog(self.store)
        self.projector = PlatformProjector(self.store, self.log)
        self.deliveries = DeliveryManager(
            self.store,
            self.log,
            config.api,
            transport=callback_transport,
            sleep=sleep,
            on_platform_closed=self._platform_closed,
        )
        self.projector.listeners.append(self.deliveries.notify)
        if mirror is None and config.api.worker_url:
            mirror = HttpRunMirror(
                config.api.worker_url, os.environ.get(config.api.worker_key_env, "")
            )
        self.mirror = MirrorSync(self.store, mirror) if mirror is not None else None
        self.external_receipts = ExternalUploadReceipts(self.store, mirror)
        if services is None and config.api.worker_url:
            # The literature sources' accounts the lab entered in the app (rotated on quota).
            set_account_source(
                WorkerAccounts(
                    config.api.worker_url,
                    os.environ.get(config.api.worker_key_env, ""),
                    transport=lab_transport,
                )
            )
        self._tasks: set[asyncio.Task[Any]] = set()
        self._started: dict[str, asyncio.Event] = {}
        self._create_lock = asyncio.Lock()
        self._edit_locks: dict[str, asyncio.Lock] = {}
        # What pause/cancel need from the engine services; no LLM credentials involved.
        self._control_view = SimpleNamespace(
            store=self.store, control=self.control, events=self, config=config
        )

    # ------------------------------------------------------------------
    # Engine services and event sink
    # ------------------------------------------------------------------

    async def emit(self, event: Event) -> None:
        """Core event sink: project to Platform events, then signal run creation."""
        await self.projector.emit(event)
        if self.mirror is not None:
            self.mirror.schedule(event.run_id)
        if event.type == ev.RUN_STARTED and event.run_id in self._started:
            self._started[event.run_id].set()
        if event.type in (ev.RUN_COMPLETED, ev.RUN_CANCELLED, ev.RUN_FAILED):
            self._run_services.pop(event.run_id, None)

    def services_for_run(
        self,
        run_id: str | None,
        body: LlmSettingsBody | None,
        sources: RunSourcesBody | None = None,
    ) -> Services:
        """Services of a run: its model settings (``body``, else the run's own, else configured)
        and its lab sources (``sources``, else those recorded in ``run.json``).

        A run started with its own key never falls back to the configured key: after an engine
        restart it answers ``503 LLM_KEY_REQUIRED`` until the key is sent again.
        """
        recorded: dict[str, Any] = {}
        if run_id is not None:
            if body is None and sources is None and run_id in self._run_services:
                return self._run_services[run_id]
            if self.store.exists(run_id):
                recorded = self.record(run_id)
        if body is None and recorded.get("llm_source") == "run":
            raise ServiceError(
                503,
                {
                    "code": "LLM_KEY_REQUIRED",
                    "message": "This run uses your own model key; send it again to continue.",
                },
            )
        services = self._with_run_llm(body) if body is not None else self.services()
        if run_id is None:
            return services
        if sources is None and recorded.get("run_sources"):
            sources = RunSourcesBody.model_validate(recorded["run_sources"])
        if sources is not None:
            gateway_id = str(recorded.get("platform_run_id") or run_id)
            services = self._with_sources(services, gateway_id, sources)
        self._run_services[run_id] = services
        return services

    def _with_sources(
        self, services: Services, gateway_id: str, sources: RunSourcesBody
    ) -> Services:
        """Lab literature sources, PaperLab corpora and full text, bound to this run's Worker.

        ``gateway_id`` is the id the Worker knows the run by (its ``platform_run_id``). Corpora
        are not searched: they are read as anchor papers in stage 4 and in full text in stage 6,
        so picking one turns full text on.
        """
        corpora = sources.corpora
        fulltext = sources.fulltext or bool(corpora)
        if not (corpora or sources.lab_kg or sources.sciatlas or fulltext):
            return services
        api = self.config.api
        if not api.worker_url:
            raise ServiceError(
                422,
                {
                    "code": "LAB_SOURCES_UNAVAILABLE",
                    "message": "Lab sources need the Worker (api.worker_url is not set).",
                },
            )
        gateway = LabGateway(
            api.worker_url, os.environ.get(api.worker_key_env, ""), gateway_id,
            transport=self._lab_transport,
        )  # fmt: skip
        extra = [
            name
            for name, wanted in (("lab_kg", sources.lab_kg), ("sciatlas", sources.sciatlas))
            if wanted
        ]
        cfg = services.config
        literature_cfg = dataclasses.replace(
            cfg.literature,
            sources=tuple(dict.fromkeys((*cfg.literature.sources, *extra))),
        )
        config = dataclasses.replace(cfg, literature=literature_cfg)
        literature = services.literature
        corpus = services.corpus
        if self._injected is None:
            if extra:
                literature = build_literature(
                    literature_cfg, cache_root=config.cache_root, gateway=gateway
                )
            if corpora:
                corpus = GatewayCorpora(gateway, corpora, build_openalex(literature_cfg))
        return dataclasses.replace(
            services,
            config=config,
            literature=literature,
            corpus=corpus,
            fulltext=GatewayFulltext(gateway) if fulltext else services.fulltext,
        )

    def _with_run_llm(self, body: LlmSettingsBody) -> Services:
        if self._injected is not None and self._llm_builder is None:
            raise ServiceError(422, "llm overrides are not available with injected services")
        try:
            settings = RunLLMSettings(
                base_url=body.base_url.strip(),
                api_key=body.api_key.get_secret_value().strip(),
                model=body.model.strip(),
                role_models=dict(body.role_models),
            )
            built = build_run_llms(self.config.llm, settings, self._llm_builder or default_builder)
        except LLMConfigError as exc:
            raise ServiceError(422, {"code": "LLM_SETTINGS_INVALID", "message": str(exc)}) from exc
        config = dataclasses.replace(self.config, llm=built.config)
        if self._injected is not None:
            base = self.services()
            return dataclasses.replace(
                base, config=config, llm=built.llm, reviewer=built.reviewer,
                role_llms=built.role_llms,
            )  # fmt: skip
        services = build_services(
            config, llm=built.llm, reviewer=built.reviewer, events=self, store=self.store
        )
        services.control = self.control
        services.role_llms = built.role_llms
        return services

    @staticmethod
    def _llm_record(body: LlmSettingsBody | None) -> dict[str, Any]:
        """What run.json keeps about run-scoped models: names only, never the key."""
        if body is None:
            return {}
        return {
            "llm_source": "run",
            "llm_models": {"default": body.model, **dict(body.role_models)},
        }

    def services(self) -> Services:
        """The engine services; built from configuration on first use."""
        if self._services is not None:
            return self._services
        if self._injected is not None:
            built = self._injected
            previous = built.events
            built.events = _Fanout(self, previous) if previous is not None else self
        else:
            try:
                built = build_services(self.config, events=self, store=self.store)
            except LLMConfigError as exc:
                raise ServiceError(
                    503, {"code": "LLM_NOT_CONFIGURED", "message": str(exc)}
                ) from exc
            built.control = self.control
        self._services = built
        return built

    def _services_for(self, provider: str | None, model: str | None) -> Services:
        base = self.services()
        if not provider and not model:
            return base
        if self._injected is not None:
            raise ServiceError(422, "llm overrides are not available with injected services")
        llm_cfg: LLMConfig = base.config.llm
        if provider:
            if provider not in _PROVIDERS:
                raise ServiceError(
                    422, f"llm_provider {provider!r} is not supported; use 'bedrock' or 'openai'"
                )
            llm_cfg = dataclasses.replace(llm_cfg, provider=_PROVIDERS[provider])
        if model:
            llm_cfg = dataclasses.replace(llm_cfg, model=model)
        try:
            llm = build_llm(llm_cfg)
        except LLMConfigError as exc:
            raise ServiceError(503, {"code": "LLM_NOT_CONFIGURED", "message": str(exc)}) from exc
        cfg = dataclasses.replace(base.config, llm=llm_cfg)
        return dataclasses.replace(base, config=cfg, llm=llm)

    def spawn(self, coro: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        task = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._task_done)
        return task

    def _task_done(self, task: asyncio.Task[Any]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.error("background task failed", exc_info=task.exception())

    async def wait_idle(self) -> None:
        """Wait for background run tasks and webhook deliveries (tests and shutdown)."""
        # A completed task can still be in the set until its done callback gets a turn.
        while pending := [task for task in self._tasks if not task.done()]:
            await asyncio.gather(*pending, return_exceptions=True)
        await self.deliveries.wait_idle()
        if self.mirror is not None:
            await self.mirror.wait_idle()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def startup(self) -> dict[str, list[str]]:
        """Recover runs left ``running`` by a crash, finish projections, resume deliveries."""
        recovered = await self._recover_interrupted()
        for run_id in self.store.list_run_ids():
            self.projector.project(run_id)
        resumed = self.deliveries.resume_all()
        return {"recovered": recovered, "delivery_resumed": resumed}

    async def shutdown(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*list(self._tasks), return_exceptions=True)
        await self.deliveries.close()

    async def _recover_interrupted(self) -> list[str]:
        # Mirrors ``runner.recover_interrupted`` without needing LLM credentials.
        return [run_id for run_id in self.store.list_run_ids() if await self._recover_one(run_id)]

    async def _recover_one(self, run_id: str) -> bool:
        """Pause a run left ``running`` by a process that is gone; ``True`` when it was."""
        record = self.store.read_run(run_id)
        if record["status"] != RunStatus.RUNNING.value or self.control.is_active(run_id):
            return False
        self.store.update_run(
            run_id, status=RunStatus.PAUSED.value, pause_reason="interrupted", worker=None
        )
        event = self.store.append_event(
            run_id,
            ev.RUN_PAUSED,
            attempt=int(record["attempt"]),
            data={"reason": "interrupted"},
        )
        await self.emit(event)
        return True

    async def locate(self, identifier: str) -> str:
        """Like :meth:`resolve`, but first fetches a run missing from disk back from the mirror."""
        try:
            return self.resolve(identifier)
        except ServiceError:
            if self.mirror is None or not STAGE_RUN_ID.match(identifier):
                raise
        try:
            restored = await self.mirror.restore(identifier)
        except (httpx.HTTPError, OSError) as exc:
            raise ServiceError(
                503, {"code": "MIRROR_UNAVAILABLE", "message": f"Run storage unreachable: {exc}"}
            ) from exc
        if not restored:
            raise ServiceError(404, "Run not found")
        # The process that ran it is gone: a run still marked running is paused, not restarted.
        await self._recover_one(identifier)
        self.projector.project(identifier)
        self.deliveries.notify(identifier)
        return identifier

    async def _platform_closed(self, run_id: str) -> None:
        with contextlib.suppress(RunStateError):
            await cancel_run(run_id, self._control_view, reason="platform_closed")  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # Lookup and state
    # ------------------------------------------------------------------

    def resolve(self, identifier: str) -> str:
        """Run id for a run id or a Platform run id."""
        if self.store.exists(identifier):
            return identifier
        found = self.store.find_by_platform(identifier)
        if found:
            return found
        raise ServiceError(404, "Run not found")

    def record(self, run_id: str) -> dict[str, Any]:
        try:
            return self.store.read_run(run_id)
        except RunNotFoundError as exc:
            raise ServiceError(404, f"Run {run_id} not found") from exc

    def stage_run_id(self, run_id: str) -> str:
        if not STAGE_RUN_ID.match(run_id):
            raise ServiceError(400, f"Invalid run id: {run_id}")
        if not self.store.exists(run_id):
            raise ServiceError(404, f"Run {run_id} not found")
        return run_id

    def state(self, run_id: str) -> dict[str, Any]:
        """Wire state of a run for the Platform routes."""
        self.projector.project(run_id)
        record = self.record(run_id)
        status = RunStatus(record["status"])
        error = record.get("error")
        message: str | None = None
        api_status = status.value
        if status is RunStatus.CANCELLED:
            api_status, message = "failed", "Cancelled by user"
        elif status is RunStatus.FAILED and error:
            message = f"{error['code']}: {error['message']}"
        elif status is RunStatus.PAUSED:
            message = record.get("pause_reason")
        cost = (record.get("usage") or {}).get("cost_usd")
        return {
            "popper_run_id": run_id,
            "status": api_status,
            "cost_usd": None if cost is None else f"{float(cost):.4f}",
            "message": message,
            "last_source_seq": self.log.last_seq(run_id),
        }

    def events(self, run_id: str, after: int, limit: int) -> list[dict[str, Any]]:
        self.projector.project(run_id)
        return self.log.read(run_id, after, limit)

    # ------------------------------------------------------------------
    # Platform runs
    # ------------------------------------------------------------------

    async def create_platform_run(self, req: RunCreateRequest) -> tuple[dict[str, Any], bool]:
        """Start (or find) the run for ``req.platform_run_id``; ``True`` when newly created."""
        try:
            events_url = validate_callback_url(req.callback_url, self.config.api)
        except CallbackRejected as exc:
            raise ServiceError(422, str(exc)) from exc
        async with self._create_lock:
            existing = self.store.find_by_platform(req.platform_run_id)
            if existing:
                return self.state(existing), False
            # Model settings are checked before anything is claimed or written.
            services = self.services_for_run(None, req.llm)
            if req.sources is not None and not self.config.api.worker_url:
                self._with_sources(services, "pending", req.sources)  # raises 422 when unusable
            run_id = self.store.claim_platform_id(req.platform_run_id, new_run_id())
            if self.store.exists(run_id):
                return self.state(run_id), False
            if req.sources is not None:
                services = self._with_sources(services, req.platform_run_id, req.sources)
            if req.llm is not None or req.sources is not None:
                self._run_services[run_id] = services
            self.store.run_dir(run_id).mkdir(parents=True, exist_ok=True)
            self.deliveries.write_meta(
                run_id,
                {
                    "platform_run_id": req.platform_run_id,
                    "callback_url": req.callback_url,
                    "events_url": events_url,
                    "created_at": utc_now(),
                },
            )
            case = req.case.model_dump() if req.case is not None else None
            request = RunRequest(
                topic=req.topic,
                domains=tuple(req.domains),
                constraints=tuple(case["constraints"]) if case else (),
                case=case,
                review_mode=req.review_mode,
                run_id=run_id,
                platform_run_id=req.platform_run_id,
                budget_usd=float(req.budget_usd),
            )
            await self._start(run_pipeline(request, services), run_id)
            extra = self._llm_record(req.llm)
            if req.sources is not None:
                extra["run_sources"] = req.sources.model_dump()
            if extra:
                self.store.update_run(run_id, **extra)
        return self.state(run_id), True

    async def _start(self, coro: Coroutine[Any, Any, Any], run_id: str) -> None:
        """Run ``coro`` in the background and return once the run record exists."""
        started = self._started.setdefault(run_id, asyncio.Event())
        task = self.spawn(coro)
        waiter = asyncio.ensure_future(started.wait())
        try:
            await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            waiter.cancel()
            self._started.pop(run_id, None)
        if task.done() and not started.is_set():
            exc = task.exception()
            if isinstance(exc, ValueError):
                raise ServiceError(422, str(exc)) from exc
            if exc is not None:
                raise exc

    async def answer_gate(self, run_id: str, gate_id: str, body: GateAnswerRequest) -> str:
        record = self.record(run_id)
        if record.get("kind") == experiment.KIND:
            return await self._answer_experiment_gate(run_id, gate_id, body)
        gate = record.get("gate")
        answers: dict[str, str] = record.get("platform_gate_answers") or {}
        if not gate or gate.get("status") != "open":
            if answers.get(gate_id) == body.option_id:
                return "Gate already resolved"
            raise _conflict("GATE_NOT_OPEN")
        if gate["gate_id"] != gate_id:
            raise ServiceError(404, "Gate ID mismatch")
        answer = _core_answer(body)
        services = self.services_for_run(run_id, body.llm)
        try:
            result = await apply_gate_answer(run_id, gate_id, answer, services)
        except gates.GateError as exc:
            raise ServiceError(422, str(exc)) from exc
        self.store.update_run(run_id, platform_gate_answers={**answers, gate_id: body.option_id})
        if result.status is not RunStatus.FAILED:
            self.spawn(resume_pipeline(run_id, services))
        return "Gate answer accepted"

    async def pause(self, run_id: str) -> None:
        try:
            await pause_run(run_id, self._control_view, "user")  # type: ignore[arg-type]
        except RunStateError as exc:
            raise _conflict("RUN_FINISHED") from exc

    async def resume(self, run_id: str, llm: LlmSettingsBody | None = None) -> str:
        record = self.record(run_id)
        status = RunStatus(record["status"])
        if status in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED):
            raise _conflict("RUN_FINISHED")
        if llm is not None:
            self.services_for_run(run_id, llm)
            self.store.update_run(run_id, **self._llm_record(llm))
        if self.control.is_active(run_id):
            self.control.clear(run_id)  # a pause that was requested but not yet taken
            return "Run resumed"
        if (
            status is RunStatus.AWAITING_REVIEW
            and (record.get("gate") or {}).get("status") == "open"
        ):
            return "Run awaits a gate decision"
        if record.get("kind") == experiment.KIND:
            self.spawn(self._experiment(run_id, None).drive(run_id))
            return "Run resumed"
        self.spawn(resume_pipeline(run_id, self.services_for_run(run_id, None)))
        return "Run resumed"

    async def cancel(self, run_id: str) -> str:
        record = self.record(run_id)
        if RunStatus(record["status"]) is RunStatus.CANCELLED:
            return "Run already cancelled"
        try:
            await cancel_run(run_id, self._control_view, "user")  # type: ignore[arg-type]
        except RunStateError as exc:
            raise _conflict("RUN_FINISHED") from exc
        return "Run cancelled"

    # ------------------------------------------------------------------
    # Stage 2: experiment runs (docs/stage2-experiments.md)
    # ------------------------------------------------------------------

    def _experiment(self, run_id: str | None, llm: LlmSettingsBody | None) -> Any:
        services = self.services_for_run(run_id, llm)
        return experiment.ExperimentRunner(services, self._sandbox_factory)

    async def create_experiment_run(
        self, req: ExperimentCreateRequest
    ) -> tuple[dict[str, Any], bool]:
        """Start (or find) the stage-2 run of ``req.platform_run_id``; it stops at the plan gate."""
        try:
            events_url = validate_callback_url(req.callback_url, self.config.api)
        except CallbackRejected as exc:
            raise ServiceError(422, str(exc)) from exc
        async with self._create_lock:
            existing = self.store.find_by_platform(req.platform_run_id)
            if existing:
                return self.state(existing), False
            services = self.services_for_run(None, req.llm)
            run_id = self.store.claim_platform_id(req.platform_run_id, new_run_id())
            if self.store.exists(run_id):
                return self.state(run_id), False
            if req.llm is not None:
                self._run_services[run_id] = services
            self.store.run_dir(run_id).mkdir(parents=True, exist_ok=True)
            self.deliveries.write_meta(
                run_id,
                {
                    "platform_run_id": req.platform_run_id,
                    "callback_url": req.callback_url,
                    "events_url": events_url,
                    "created_at": utc_now(),
                },
            )
            experiment.create_record(
                services,
                run_id,
                platform_run_id=req.platform_run_id,
                parent_run_id=req.parent_run_id,
                parent_engine_run_id=req.parent_engine_run_id,
                topic=req.topic,
                hypothesis=req.hypothesis,
            )
            if req.llm is not None:
                self.store.update_run(run_id, **self._llm_record(req.llm))
            runner = experiment.ExperimentRunner(services, self._sandbox_factory)
            self.spawn(runner.start(run_id))
        return self.state(run_id), True

    async def create_external_runs(
        self, req: ExternalResultsRequest, *, hypothesis_offset: int = 0
    ) -> tuple[dict[str, Any], bool]:
        """Record each confirmatory primary comparison once per linked planned hypothesis."""
        request_key = external.digest(["request", req.parent_run_id, req.platform_run_id])
        async with self.edit_lock(f"external:{req.parent_run_id}"):
            try:
                return await self._create_external_batch(req, request_key, hypothesis_offset)
            except (httpx.HTTPError, OSError) as exc:
                raise ServiceError(503, {"code": "MIRROR_UNAVAILABLE"}) from exc

    async def _create_external_batch(
        self, req: ExternalResultsRequest, request_key: str, offset: int
    ) -> tuple[dict[str, Any], bool]:
        request_receipt = await self.external_receipts.read(request_key)
        is_erp = req.erp_json is not None or (
            isinstance(req.upload, dict) and req.upload.get("schema") == ERP_SCHEMA
        )
        if request_receipt and not is_erp:
            return await self._external_response(request_receipt), False
        try:
            events_url = validate_callback_url(req.callback_url, self.config.api)
        except ValueError as exc:
            raise external.InvalidUpload([{"field": "callback_url", "message": str(exc)}]) from exc

        erp, erp_bytes, simple = self._prepare_external(req, request_key)
        selections = (
            [external_erp.simple_selection(erp)] if simple else external_erp.validate_erp(erp)
        )
        version = erp["version"]
        version = int(version) if version == int(version) else version
        package_key = (
            request_key
            if simple
            else external.digest(["erp", req.parent_run_id, erp["erp_id"], version])
        )
        upload_digest = external.digest(simple.record() if simple else erp)
        if package_key != request_key and (
            receipt := await self.external_receipts.read(package_key)
        ):
            if "upload_digest" in receipt:
                stored_digest = receipt["upload_digest"]
                if stored_digest != upload_digest:
                    raise ServiceError(409, {"code": "erp_version_conflict"})
                state = await self._external_response(receipt)
            else:
                # Older receipts carry only the run IDs. Their records already stored the digest.
                state = await self._external_response(receipt)
                stored_digest = self.record(receipt["run_ids"][0])["upload_digest"]
                if stored_digest != upload_digest:
                    raise ServiceError(409, {"code": "erp_version_conflict"})
                receipt["upload_digest"] = stored_digest
                await self.external_receipts.write(package_key, receipt)
            await self.external_receipts.write(request_key, receipt)
            return state, False
        if request_receipt:
            return await self._external_response(request_receipt), False

        run_ids = [
            f"i2h-ext-{external.digest([package_key, i])[:32]}" for i in range(len(selections))
        ]
        existing = {}
        for run_id in run_ids:
            if self.store.exists(run_id) or (self.mirror and await self.mirror.restore(run_id)):
                record = self.record(run_id)
                if record["upload_digest"] != upload_digest:
                    raise ServiceError(409, {"code": "erp_version_conflict"})
                existing[run_id] = record
        if existing:
            # A partial retry uses the same archived bytes in every run, even if the
            # sender reserialized the same package between attempts.
            erp_bytes = self.store.artifacts(next(iter(existing))).path(10, "erp.json").read_bytes()
        elif erp_bytes is None:
            erp_bytes = self._erp_bytes(erp)

        parents = await self._external_parent_hypotheses(req.parent_engine_run_id)
        tested = {h["hypothesis_id"] for _, _, h in selections}
        hypotheses = erp["protocol"]["specification"]["hypotheses"]
        by_id = {h["hypothesis_id"]: h for h in hypotheses}
        matched = {
            identifier: parent
            for identifier, hypothesis in by_id.items()
            if (parent := external_erp.parent_hypothesis(hypothesis, parents))
        }
        if simple:
            if "id" not in simple.hypothesis:
                matched = {}
            elif not parents:
                # The internal simple route also accepts a resolved stage-8 object.
                matched = {simple.hypothesis["id"]: simple.hypothesis}
        offset_key = external.digest(["hypothesis-offset", req.parent_run_id])
        if self.mirror is not None and (reserved := await self.external_receipts.read(offset_key)):
            offset = max(offset, reserved["hypothesis_offset"])
        assigned = self._assign_external_hypothesis_ids(
            req.parent_run_id,
            offset,
            parents,
            matched,
            existing,
            [*(h["hypothesis_id"] for _, _, h in selections), *by_id],
        )
        outcomes = await asyncio.to_thread(external_erp.analyse_selections, erp, selections, simple)
        erp_sha256 = hashlib.sha256(erp_bytes).hexdigest()
        for i, (run_id, mapped) in enumerate(zip(run_ids, outcomes, strict=True)):
            if run_id in existing:
                continue
            erp_hypothesis_id = mapped.hypothesis["hypothesis_id"]
            identifier = assigned[erp_hypothesis_id]
            parent = matched.get(erp_hypothesis_id)
            if parent and parent["id"] != identifier:
                parent = None
            hypothesis = external_erp.mapped_hypothesis(
                mapped,
                identifier,
                parent,
                simple,
            )
            platform_id = (
                req.platform_run_id if simple else f"run-ext-{run_id.removeprefix('i2h-ext-')}"
            )
            record = {
                "kind": external.KIND,
                "status": RunStatus.COMPLETED.value,
                "review_mode": "light",
                "attempt": 1,
                "topic": hypothesis["statement"][:1000],
                "domains": [],
                "platform_run_id": platform_id,
                "parent_run_id": req.parent_run_id,
                "parent_engine_run_id": req.parent_engine_run_id,
                "hypothesis_id": identifier,
                "hypothesis": hypothesis,
                "erp_hypothesis_id": erp_hypothesis_id,
                "erp_hypothesis_ids": assigned,
                "analysis_id": mapped.analysis["analysis_id"],
                "verdict": mapped.outcome.verdict,
                "erp_sha256": erp_sha256,
                "upload_digest": upload_digest,
                "usage": UsageMeter().snapshot(),
            }
            experiment.write_external_artifacts(
                self.store,
                run_id,
                record,
                erp,
                erp_bytes,
                mapped,
                simple,
                first=i == 0,
                tested=tested,
            )
            if not req.inline_events:
                self.deliveries.write_meta(
                    run_id,
                    {
                        "platform_run_id": platform_id,
                        "callback_url": req.callback_url,
                        "events_url": events_url,
                        "created_at": utc_now(),
                    },
                )
            self.store.create(
                run_id,
                record,
                config_snapshot={
                    **self.config.snapshot(),
                    "run": {"kind": external.KIND, "review_mode": "light"},
                },
                prompts_snapshot={},
            )
        # The Worker can recover the offset for hypotheses with runs from D1.
        # Keep reservations for untested hypotheses across engine restarts as well.
        if self.mirror is not None:
            untested_offset = max(
                (
                    int(identifier[1:])
                    for h, identifier in assigned.items()
                    if h not in tested and re.fullmatch(r"E[0-9]+", identifier)
                ),
                default=0,
            )
            if untested_offset > offset:
                await self.external_receipts.write(
                    offset_key, {"hypothesis_offset": untested_offset}
                )
        for run_id in run_ids:
            record = self.record(run_id)
            self.store.claim_platform_id(record["platform_run_id"], run_id)
            experiment.record_external_events(self.store, run_id, record)
            self.state(run_id)
            if self.mirror is not None:
                await self.mirror.sync(run_id, record_last=True)
            if self.deliveries.read_meta(run_id):
                self.deliveries.notify(run_id)

        receipt = {"erp_id": erp["erp_id"], "run_ids": run_ids, "upload_digest": upload_digest}
        await self.external_receipts.write(package_key, receipt)
        if package_key != request_key:
            await self.external_receipts.write(request_key, receipt)
        return await self._external_response(receipt), len(existing) != len(run_ids)

    def _prepare_external(
        self, req: ExternalResultsRequest, request_key: str
    ) -> tuple[dict, bytes | None, external.Upload | None]:
        if req.erp_json is not None:
            try:
                upload = json.loads(req.erp_json.removeprefix("\ufeff"))
                erp_bytes = req.erp_json.encode("utf-8")
            except (ValueError, RecursionError) as exc:
                raise external.InvalidUpload(
                    [{"field": "erp", "message": "must be valid UTF-8 JSON"}]
                ) from exc
            if req.upload is not None:
                raise external.InvalidUpload(
                    [{"field": "erp", "message": "provide just one upload"}]
                )
            if req.files:
                raise external.InvalidUpload(
                    [{"field": "files", "message": "ERP figures are supplied in the package"}]
                )
            return upload, erp_bytes, None
        if isinstance(req.upload, dict) and req.upload.get("schema") == ERP_SCHEMA:
            if req.files:
                raise external.InvalidUpload(
                    [{"field": "files", "message": "ERP figures are supplied in the package"}]
                )
            # The Worker forwards original bytes. Internal JSON envelopes carry an object.
            return req.upload, None, None
        simple = external.validate_upload(req.upload, hypothesis=req.hypothesis, files=req.files)
        erp = external_erp.prepare_simple(simple, f"erp-ext-{request_key[:32]}", utc_now())
        return erp, self._erp_bytes(erp), simple

    @staticmethod
    def _erp_bytes(erp: dict) -> bytes:
        return (json.dumps(erp, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")

    async def _external_parent_hypotheses(self, parent_id: str) -> dict[str, dict]:
        with contextlib.suppress(RunNotFoundError, ValueError, FileNotFoundError):
            try:
                doc = self.store.artifacts(parent_id).read_json(8, "hypotheses.json")
            except FileNotFoundError:
                if self.mirror is None:
                    return {}
                try:
                    await self.locate(parent_id)
                except ServiceError as exc:
                    if exc.status == 404:
                        return {}
                    raise
                doc = self.store.artifacts(parent_id).read_json(8, "hypotheses.json")
            return {h["id"]: h for h in doc["hypotheses"]}
        return {}

    async def _external_response(self, receipt: dict) -> dict:
        result = []
        for run_id in receipt["run_ids"]:
            if not self.store.exists(run_id) and (
                self.mirror is None or not await self.mirror.restore(run_id)
            ):
                raise ServiceError(503, {"code": "EXTERNAL_RUN_UNAVAILABLE"})
            record = self.record(run_id)
            self.store.claim_platform_id(record["platform_run_id"], run_id)
            result.append(
                {
                    "run_id": record["platform_run_id"],
                    "popper_run_id": run_id,
                    **{k: record[k] for k in ("analysis_id", "hypothesis_id", "verdict", "topic")},
                    "events": self.events(run_id, 0, 100),
                }
            )
        return {"erp_id": receipt["erp_id"], "runs": result}

    def _assign_external_hypothesis_ids(
        self,
        parent_run_id: str,
        offset: int,
        parents: dict,
        matched: dict,
        existing: dict,
        erp_ids: list[str],
    ) -> dict[str, str]:
        """Allocate IDs under the parent lock and reuse the full map on a partial retry."""
        assigned = {erp_id: h["id"] for erp_id, h in matched.items()}
        for record in existing.values():
            assigned.update(record.get("erp_hypothesis_ids", {}))
            assigned[record["erp_hypothesis_id"]] = record["hypothesis_id"]
        used = set(assigned.values()) | parents.keys()
        latest = offset
        for run_id in self.store.list_run_ids():
            record = self.record(run_id)
            if record.get("kind") == external.KIND and record.get("parent_run_id") == parent_run_id:
                identifiers = record.get("erp_hypothesis_ids", {}).values()
                for identifier in (*identifiers, record["hypothesis_id"]):
                    if re.fullmatch(r"E[0-9]+", identifier):
                        latest = max(latest, int(identifier[1:]))
        for erp_id in erp_ids:
            if erp_id in assigned:
                continue
            latest += 1
            while f"E{latest}" in used:
                latest += 1
            assigned[erp_id] = f"E{latest}"
        return assigned

    async def _answer_experiment_gate(
        self, run_id: str, gate_id: str, body: GateAnswerRequest
    ) -> str:
        record = self.record(run_id)
        answers: dict[str, str] = record.get("platform_gate_answers") or {}
        gate = record.get("gate") or {}
        if gate.get("status") != "open":
            if answers.get(gate_id) == body.option_id:
                return "Gate already resolved"
            raise _conflict("GATE_NOT_OPEN")
        if gate.get("gate_id") != gate_id:
            raise ServiceError(404, "Gate ID mismatch")
        runner = self._experiment(run_id, body.llm)
        try:
            go_on = await runner.answer_plan_gate(run_id, gate_id, body.option_id, body.note or "")
        except ValueError as exc:
            raise ServiceError(422, str(exc)) from exc
        self.store.update_run(run_id, platform_gate_answers={**answers, gate_id: body.option_id})
        if go_on:
            self.spawn(runner.drive(run_id))
        return "Gate answer accepted"

    # ------------------------------------------------------------------
    # Stage API runs
    # ------------------------------------------------------------------

    async def start_phase1(
        self,
        topic: str,
        domains: list[str],
        *,
        auto_approve: bool,
        provider: str | None,
        model: str | None,
    ) -> str:
        services = self._services_for(provider, model)
        run_id = new_run_id()
        request = RunRequest(
            topic=topic,
            domains=tuple(domains),
            run_id=run_id,
            review_mode="auto" if auto_approve else "copilot",
        )
        await self._start(run_pipeline(request, services), run_id)
        return run_id

    def latest_run(self) -> str | None:
        runs = [
            (self.store.read_run(r).get("created_at", ""), r) for r in self.store.list_run_ids()
        ]
        return max(runs)[1] if runs else None

    def list_runs(self) -> list[dict[str, Any]]:
        rows = []
        for run_id in reversed(self.store.list_run_ids()):
            record = self.store.read_run(run_id)
            rows.append(
                {
                    "run_id": run_id,
                    "topic": record.get("topic", ""),
                    "status": record["status"],
                    "has_stage8_hypotheses": self.store.artifacts(run_id).exists(
                        8, "hypotheses.md"
                    ),
                }
            )
        return rows

    async def delete_run(self, run_id: str) -> None:
        record = self.record(run_id)
        if self.control.is_active(run_id):
            raise _conflict("RUN_ACTIVE", "stop the run before deleting it")
        if record.get("platform_run_id"):
            raise _conflict("PLATFORM_RUN", "runs created by the Platform cannot be deleted here")
        shutil.rmtree(self.store.run_dir(run_id))
        self.log._state.pop(run_id, None)  # noqa: SLF001 - forget cached sequence numbers
        self.store._next_seq.pop(run_id, None)  # noqa: SLF001

    async def create_stage_run(
        self, topic: str, run_id: str | None, provider: str | None, model: str | None
    ) -> tuple[str, Services]:
        """Create the run for ``POST /api/stage1/run`` (or reuse an existing one)."""
        services = self._services_for(provider, model)
        if run_id and not STAGE_RUN_ID.match(run_id):
            raise ServiceError(400, f"Invalid run id: {run_id}")
        if run_id and self.store.exists(run_id):
            self.store.update_run(run_id, topic=topic.strip())
            return run_id, services
        request = RunRequest(topic=topic, review_mode="auto", run_id=run_id or new_run_id())
        try:
            created = await create_run(request, services)
        except ValueError as exc:
            raise ServiceError(422, str(exc)) from exc
        return created, services

    async def run_stage(
        self,
        run_id: str,
        stage: Stage,
        *,
        services: Services | None = None,
        auto_approve: bool | None = None,
    ) -> dict[str, Any]:
        """Execute one stage of an existing run (the same engine code the runner uses)."""
        services = services or self.services()
        record = self.record(run_id)
        status = RunStatus(record["status"])
        if status is RunStatus.CANCELLED:
            raise _conflict("RUN_CANCELLED")
        if (
            status is RunStatus.AWAITING_REVIEW
            and (record.get("gate") or {}).get("status") == "open"
        ):
            raise _conflict("GATE_OPEN", "answer the open gate before running stages by hand")
        try:
            async with self.control.worker(run_id):
                return await self._run_stage_locked(run_id, stage, services, auto_approve)
        except RunBusyError as exc:
            raise _conflict("RUN_BUSY", "the run already has a worker") from exc

    async def _run_stage_locked(
        self, run_id: str, stage: Stage, services: Services, auto_approve: bool | None
    ) -> dict[str, Any]:
        store = self.store
        art = store.artifacts(run_id)
        missing = missing_inputs(stage, art)
        if missing:
            raise _conflict("MISSING_INPUT", f"missing upstream artifacts: {', '.join(missing)}")
        self._invalidate(run_id, int(stage))
        if auto_approve is False and store.read_run(run_id)["review_mode"] in ("auto", "light"):
            store.update_run(run_id, review_mode="copilot")
        record = store.update_run(
            run_id,
            status=RunStatus.RUNNING.value,
            pause_reason=None,
            error=None,
            current_stage=int(stage),
        )
        attempt = int(record["attempt"])
        await self._emit(run_id, ev.STAGE_STARTED, stage=int(stage), attempt=attempt)
        meter = UsageMeter.from_dict(record.get("usage"))
        llm = MeteredLLM(services.llm, meter)
        reviewer = MeteredLLM(services.reviewer, meter) if services.reviewer else None
        before = meter.snapshot()
        context = build_context(run_id, stage, services, record=record, llm=llm, reviewer=reviewer)
        try:
            result = await execute_stage(stage, context)
        except RunInterrupted as exc:
            await self._interrupted(run_id, attempt, exc)
            raise _conflict("RUN_INTERRUPTED", exc.kind) from exc
        except BaseException:
            store.update_run(run_id, status=RunStatus.PAUSED.value, pause_reason="interrupted")
            raise
        usage = meter.delta_since(before)
        store.update_run(run_id, usage=meter.snapshot())
        await self._finish_stage(run_id, stage, attempt, result, usage)
        return {
            "run_id": run_id,
            "stage": int(stage),
            "stage_name": STAGE_NAMES[int(stage)],
            "status": result.status.value,
            "artifacts": list(result.artifacts),
            "warnings": list(result.warnings),
            "error": result.error.to_dict() if result.error else None,
        }

    async def _interrupted(self, run_id: str, attempt: int, exc: RunInterrupted) -> None:
        self.control.clear(run_id)
        if exc.kind == "cancel":
            self.store.update_run(run_id, status=RunStatus.CANCELLED.value, pause_reason=None)
            await self._emit(run_id, ev.RUN_CANCELLED, attempt=attempt, data={"reason": exc.reason})
            return
        reason = exc.reason or "user"
        self.store.update_run(run_id, status=RunStatus.PAUSED.value, pause_reason=reason)
        await self._emit(run_id, ev.RUN_PAUSED, attempt=attempt, data={"reason": reason})

    async def _finish_stage(
        self, run_id: str, stage: Stage, attempt: int, result: StageResult, usage: dict[str, Any]
    ) -> None:
        store = self.store
        checkpoint = store.read_checkpoint(run_id)
        if result.status is not StageStatus.COMPLETED or result.error is not None:
            error = result.error.to_dict() if result.error else {"code": "FAILED", "message": ""}
            checkpoint["stages"][str(int(stage))] = {
                "status": "failed",
                "attempt": attempt,
                "error": error,
                "usage": usage,
            }
            store.write_checkpoint(run_id, checkpoint)
            await self._emit(
                run_id,
                ev.STAGE_FAILED,
                stage=int(stage),
                attempt=attempt,
                data={**error, "warnings": list(result.warnings), "usage": usage},
            )
            store.update_run(
                run_id, status=RunStatus.FAILED.value, error={**error, "stage": int(stage)}
            )
            await self._emit(run_id, ev.RUN_FAILED, stage=int(stage), attempt=attempt, data=error)
            return
        checkpoint["stages"][str(int(stage))] = {
            "status": "completed",
            "attempt": attempt,
            "completed_at": utc_now(),
            "artifacts": list(result.artifacts),
            "usage": usage,
        }
        store.write_checkpoint(run_id, checkpoint)
        await self._emit(
            run_id,
            ev.STAGE_COMPLETED,
            stage=int(stage),
            attempt=attempt,
            data={
                "artifacts": list(result.artifacts),
                "evidence_refs": list(result.evidence_refs),
                "warnings": list(result.warnings),
                "usage": usage,
            },
        )
        store.update_run(
            run_id, status=RunStatus.PAUSED.value, pause_reason=STAGE_RUN_PAUSE, current_stage=None
        )
        await self._emit(run_id, ev.RUN_PAUSED, attempt=attempt, data={"reason": STAGE_RUN_PAUSE})

    async def _emit(
        self,
        run_id: str,
        type_: str,
        *,
        stage: int | None = None,
        attempt: int = 1,
        data: dict[str, Any] | None = None,
    ) -> None:
        event = self.store.append_event(run_id, type_, stage=stage, attempt=attempt, data=data)
        await self.emit(event)

    # ------------------------------------------------------------------
    # Invalidation and edits
    # ------------------------------------------------------------------

    def _invalidate(self, run_id: str, from_stage: int) -> bool:
        """Archive the outputs of ``from_stage`` and later stages and drop their checkpoints.

        Returns ``True`` when something was archived. The attempt number is then incremented,
        gates of still valid stages are re-keyed so they do not reopen, and gates of
        invalidated stages are forgotten.
        """
        store = self.store
        art = store.artifacts(run_id)
        record = store.read_run(run_id)
        attempt = int(record["attempt"])
        moved = art.invalidate_from(from_stage, attempt)
        checkpoint = store.read_checkpoint(run_id)
        for n in range(from_stage, STAGE_COUNT + 1):
            checkpoint["stages"].pop(str(n), None)
        if not moved:
            store.write_checkpoint(run_id, checkpoint)
            return False
        new_attempt = attempt + 1
        kept: dict[str, Any] = {}
        for gate_id, state in (checkpoint.get("gates") or {}).items():
            if int(state["stage"]) >= from_stage:
                continue  # its stage output no longer exists
            spec = gates.gate_by_kind(state["kind"])
            moved_state = {
                **state,
                "attempt": new_attempt,
                "gate_id": gates.make_gate_id(spec, new_attempt),
            }
            kept[gate_id] = state
            kept[moved_state["gate_id"]] = moved_state
        checkpoint["gates"] = kept
        checkpoint["attempt"] = new_attempt
        store.write_checkpoint(run_id, checkpoint)
        updates: dict[str, Any] = {"attempt": new_attempt}
        gate = record.get("gate")
        if gate:
            updates["gate"] = kept.get(
                gates.make_gate_id(gates.gate_by_kind(gate["kind"]), new_attempt)
            )
        store.update_run(run_id, **updates)
        return True

    def edit_lock(self, run_id: str) -> asyncio.Lock:
        return self._edit_locks.setdefault(run_id, asyncio.Lock())

    async def edit_artifacts(
        self, run_id: str, stage: Stage, writes: dict[str, str], *, note: str = ""
    ) -> dict[str, Any]:
        """Replace artifact files of a completed stage; validate; invalidate later stages."""
        record = self.record(run_id)
        status = RunStatus(record["status"])
        if status is RunStatus.CANCELLED:
            raise _conflict("RUN_CANCELLED")
        if status.terminal and record.get("platform_run_id"):
            raise _conflict("RUN_FINISHED", "a finished Platform run is immutable")
        if self.control.is_active(run_id):
            raise _conflict("RUN_BUSY", "the run is executing; pause it before editing")
        async with self.edit_lock(run_id):
            store = self.store
            art = store.artifacts(run_id)
            entry = store.read_checkpoint(run_id)["stages"].get(str(int(stage)))
            if not entry or entry.get("status") != "completed":
                raise _conflict("STAGE_NOT_COMPLETED", f"stage {int(stage)} has not completed")
            backup: dict[str, str | None] = {}
            for name in writes:
                backup[name] = (
                    art.read_text(int(stage), name) if art.exists(int(stage), name) else None
                )
            try:
                for name, text in writes.items():
                    art.write_text(int(stage), name, text)
                findings = validate_stage(stage, art)
            except (OSError, ValueError) as exc:
                self._restore(art, int(stage), backup)
                raise ServiceError(422, {"message": str(exc), "errors": [str(exc)]}) from exc
            if not findings.ok:
                self._restore(art, int(stage), backup)
                raise ServiceError(
                    422,
                    {
                        "message": "the edited artifact violates the stage contract",
                        "errors": findings.errors[:20],
                    },
                )
            attempt = int(record["attempt"])
            files = art.list_files(int(stage))
            art.write_manifest(int(stage), run_id=run_id, attempt=attempt, files=files)
            checkpoint = store.read_checkpoint(run_id)
            checkpoint["stages"][str(int(stage))]["artifacts"] = files
            store.write_checkpoint(run_id, checkpoint)
            invalidated = self._invalidate(run_id, int(stage) + 1)
            if invalidated and status.terminal:
                store.update_run(
                    run_id, status=RunStatus.PAUSED.value, pause_reason="edited", error=None
                )
                await self._emit(
                    run_id,
                    ev.RUN_PAUSED,
                    attempt=int(store.read_run(run_id)["attempt"]),
                    data={"reason": "edited"},
                )
            edits = [
                *(store.read_run(run_id).get("human_edits") or []),
                {"stage": int(stage), "files": sorted(writes), "at": utc_now(), "note": note},
            ]
            store.update_run(run_id, human_edits=edits)
            return {
                "status": "updated",
                "run_id": run_id,
                "files": sorted(writes),
                "downstream_invalidated": invalidated,
                "warnings": findings.warnings,
            }

    @staticmethod
    def _restore(art: Any, stage: int, backup: dict[str, str | None]) -> None:
        for name, text in backup.items():
            if text is None:
                art.path(stage, name).unlink(missing_ok=True)
            else:
                art.write_text(stage, name, text)

    async def approve_open_gate(self, run_id: str, kind: str, reason: str) -> None:
        record = self.record(run_id)
        gate = record.get("gate")
        if not gate or gate.get("status") != "open" or gate.get("kind") != kind:
            raise _conflict("GATE_NOT_OPEN", f"run {run_id} has no open {kind} gate")
        services = self.services()
        result = await apply_gate_answer(
            run_id, gate["gate_id"], GateAnswer(gates.APPROVE, note=reason), services
        )
        if result.status is not RunStatus.FAILED:
            self.spawn(resume_pipeline(run_id, services))

    # ------------------------------------------------------------------
    # Status, health, decisions
    # ------------------------------------------------------------------

    def stage_status(self, run_id: str, n: int) -> str:
        record = self.record(run_id)
        entry = self.store.read_checkpoint(run_id)["stages"].get(str(n))
        if entry:
            return str(entry["status"])
        if self.control.is_active(run_id) and record.get("current_stage") == n:
            return "running"
        return "pending"

    def overview(self, run_id: str | None) -> dict[str, Any]:
        if run_id is None:
            return {
                "is_running": False,
                "run_id": None,
                "topic": None,
                "progress_percentage": 0,
                "stages": [],
                "last_log": None,
                "error": None,
            }
        record = self.record(run_id)
        art = self.store.artifacts(run_id)
        stages = [
            {
                "stage": n,
                "name": STAGE_NAMES[n],
                "status": self.stage_status(run_id, n),
                "artifacts": art.list_files(n),
            }
            for n in range(1, STAGE_COUNT + 1)
        ]
        done = sum(1 for s in stages if s["status"] == "completed")
        events = self.store.read_events(run_id)
        last = events[-1] if events else None
        error = record.get("error")
        return {
            "is_running": self.control.is_active(run_id),
            "run_id": run_id,
            "topic": record.get("topic"),
            "status": record["status"],
            "progress_percentage": int(done / STAGE_COUNT * 100),
            "stages": stages,
            "last_log": f"{last.type} (stage {last.stage})"
            if last and last.stage
            else (last.type if last else None),
            "error": f"{error['code']}: {error['message']}" if error else None,
        }

    def health(self, run_id: str, n: int) -> dict[str, Any]:
        record = self.record(run_id)
        entry = self.store.read_checkpoint(run_id)["stages"].get(str(n))
        if not entry:
            raise ServiceError(404, f"Stage {n} has not run yet")
        events = [e for e in self.store.read_events(run_id) if e.stage == n]
        started = next((e.timestamp for e in reversed(events) if e.type == ev.STAGE_STARTED), None)
        ended = entry.get("completed_at") or next(
            (e.timestamp for e in reversed(events) if e.type == ev.STAGE_FAILED), None
        )
        return {
            "stage_id": f"{n:02d}",
            "stage": n,
            "name": STAGE_NAMES[n],
            "status": entry["status"],
            "attempt": entry.get("attempt", record["attempt"]),
            "started_at": started,
            "completed_at": ended,
            "duration_sec": _duration(started, ended),
            "artifacts": entry.get("artifacts", []),
            "usage": entry.get("usage"),
            "error": entry.get("error"),
        }

    def health_overview(self, run_id: str) -> list[dict[str, Any]]:
        out = []
        for n in range(1, STAGE_COUNT + 1):
            try:
                out.append(self.health(run_id, n))
            except ServiceError:
                out.append(
                    {
                        "stage_id": f"{n:02d}",
                        "stage": n,
                        "name": STAGE_NAMES[n],
                        "status": self.stage_status(run_id, n),
                    }
                )
        return out

    def decision(self, run_id: str, n: int) -> dict[str, Any]:
        checkpoint = self.store.read_checkpoint(run_id)
        entry = checkpoint["stages"].get(str(n))
        if not entry:
            raise ServiceError(404, f"Stage {n} has not run yet")
        gate = next(
            (
                g
                for g in (checkpoint.get("gates") or {}).values()
                if int(g["stage"]) == n and int(g["attempt"]) == int(entry.get("attempt", 1))
            ),
            None,
        )
        status = {"completed": "PASSED", "failed": "FAILED"}.get(entry["status"], "PENDING")
        reason = (entry.get("error") or {}).get("message")
        timestamp = entry.get("completed_at")
        if gate:
            status = {
                "open": "AWAITING_REVIEW",
                "approved": "APPROVED",
                "rejected": "REJECTED",
            }.get(gate["status"], status)
            answer = gate.get("answer") or {}
            reason = answer.get("note") or reason
            timestamp = gate.get("resolved_at") or timestamp
        return {
            "stage": n,
            "status": status,
            "reason": reason,
            "timestamp": timestamp,
            "attempt": entry.get("attempt"),
            "gate": gate,
        }


class _Fanout:
    """Event sink forwarding to several sinks."""

    def __init__(self, *sinks: Any) -> None:
        self._sinks = sinks

    async def emit(self, event: Event) -> None:
        for sink in self._sinks:
            await sink.emit(event)


def _core_answer(body: GateAnswerRequest) -> GateAnswer:
    option = body.option_id
    dropped = tuple(body.dropped)
    note = body.note or ""
    if option in ("approve", "drop"):
        if option == "drop" and not dropped:
            raise ServiceError(422, "option 'drop' needs at least one id in 'dropped'")
        return GateAnswer(gates.APPROVE, dropped, note)
    if option == "reject":
        return GateAnswer(gates.REJECT, (), note)
    raise ServiceError(422, f"unknown option_id {option!r}; use approve, drop or reject")


def _duration(started: str | None, ended: str | None) -> float | None:
    if not started or not ended:
        return None
    try:
        return round(
            (datetime.fromisoformat(ended) - datetime.fromisoformat(started)).total_seconds(), 3
        )
    except ValueError:
        return None

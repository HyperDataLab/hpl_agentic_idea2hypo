"""Platform BE engine routes (``/runs``): start, state, events, gates and run control."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from idea2hypothesis.api.schemas import (
    EventItem,
    EventsBatchResponse,
    ExperimentCreateRequest,
    ExternalResultsRequest,
    ExternalResultsResponse,
    GateAnswerRequest,
    OkResponse,
    ResumeRequest,
    RunCreateRequest,
    RunCreateResponse,
    RunStateResponse,
)
from idea2hypothesis.api.service import RunService, ServiceError
from idea2hypothesis.experiment.external import InvalidUpload

router = APIRouter(tags=["Engine Runs (Platform BE Integration)"])


def get_service(request: Request) -> RunService:
    service: RunService = request.app.state.run_service
    return service


@router.post(
    "/runs",
    status_code=status.HTTP_201_CREATED,
    response_model=RunCreateResponse,
    summary="Start a research run (idempotent by platform_run_id)",
)
async def start_run(
    req: RunCreateRequest, response: Response, service: RunService = Depends(get_service)
) -> Any:
    """Starts the 8-stage run. A repeated ``platform_run_id`` returns the existing run (200).

    Events are delivered to ``callback_url`` (must be in ``api.callback_allowed_hosts``) with
    the server's own ``X-Service-Key``.
    """
    state, created = await service.create_platform_run(req)
    if not created:
        response.status_code = status.HTTP_200_OK
    return RunCreateResponse(**{k: v for k, v in state.items() if k != "last_source_seq"})


@router.post(
    "/experiments",
    status_code=status.HTTP_201_CREATED,
    response_model=RunCreateResponse,
    summary="Start a stage-2 experiment run for one hypothesis (idempotent by platform_run_id)",
)
async def start_experiment(
    req: ExperimentCreateRequest, response: Response, service: RunService = Depends(get_service)
) -> Any:
    """Plans a sandboxed simulation of one hypothesis; stops at the plan gate. State, events,
    gates and control use the ``/runs/{id}`` routes."""
    state, created = await service.create_experiment_run(req)
    if not created:
        response.status_code = status.HTTP_200_OK
    return RunCreateResponse(**{k: v for k, v in state.items() if k != "last_source_seq"})


@router.post(
    "/external-results",
    status_code=status.HTTP_201_CREATED,
    response_model=ExternalResultsResponse,
    summary="Record an ERP's confirmatory analyses (idempotent within the parent run)",
)
async def external_results(
    request: Request, response: Response, service: RunService = Depends(get_service)
) -> Any:
    try:
        try:
            body = await request.json()
        except (ValueError, RecursionError) as exc:
            raise InvalidUpload([{"field": "body", "message": "must be valid JSON"}]) from exc
        req = ExternalResultsRequest.model_validate(body)
        offset = request.headers.get("X-External-Hypothesis-Offset", "0")
        if not (offset.isascii() and offset.isdecimal() and len(offset) <= 15):
            raise InvalidUpload(
                [
                    {
                        "field": "X-External-Hypothesis-Offset",
                        "message": "must be a non-negative integer",
                    }
                ]
            )
        state, created = await service.create_external_runs(req, hypothesis_offset=int(offset))
    except ValidationError as exc:
        errors = [
            {"field": ".".join(map(str, error["loc"])) or "body", "message": error["msg"]}
            for error in exc.errors(include_input=False)
        ]
    except InvalidUpload as exc:
        errors = exc.errors
    except ServiceError as exc:
        if exc.status == 409 and exc.detail == {"code": "erp_version_conflict"}:
            return JSONResponse(status_code=409, content={"error": "erp_version_conflict"})
        raise
    else:
        if not created:
            response.status_code = status.HTTP_200_OK
        return ExternalResultsResponse(**state)
    return JSONResponse(status_code=422, content={"error": "invalid_upload", "errors": errors})


@router.get(
    "/runs",
    response_model=RunStateResponse,
    summary="Find a run by platform_run_id",
)
async def find_run(
    platform_run_id: str = Query(..., description="Platform run id"),
    service: RunService = Depends(get_service),
) -> Any:
    run_id = service.store.find_by_platform(platform_run_id)
    if run_id is None:
        raise ServiceError(404, "Run with given platform_run_id not found")
    return RunStateResponse(**service.state(run_id))


@router.get(
    "/runs/{popper_run_id}",
    response_model=RunStateResponse,
    summary="Run state by run id or platform_run_id",
)
async def get_run_status(popper_run_id: str, service: RunService = Depends(get_service)) -> Any:
    return RunStateResponse(**service.state(await service.locate(popper_run_id)))


@router.get(
    "/runs/{popper_run_id}/events",
    response_model=EventsBatchResponse,
    summary="Replay events after a source_seq (sync / recovery)",
)
async def get_run_events(
    popper_run_id: str,
    after_source_seq: int = Query(0, ge=0),
    limit: int = Query(500, ge=1, le=1000),
    service: RunService = Depends(get_service),
) -> EventsBatchResponse:
    run_id = await service.locate(popper_run_id)
    rows = service.events(run_id, after_source_seq, limit)
    return EventsBatchResponse(events=[EventItem(**row) for row in rows])


@router.post(
    "/runs/{popper_run_id}/gates/{gate_id}",
    response_model=OkResponse,
    summary="Submit the human decision for an open gate",
)
async def submit_gate_answer(
    popper_run_id: str,
    gate_id: str,
    answer: GateAnswerRequest,
    service: RunService = Depends(get_service),
) -> OkResponse:
    """``option_id``: ``approve``, ``drop`` (with ``dropped`` paper ids) or ``reject``."""
    run_id = await service.locate(popper_run_id)
    message = await service.answer_gate(run_id, gate_id, answer)
    return OkResponse(message=message)


@router.post(
    "/runs/{popper_run_id}/pause", response_model=OkResponse, summary="Pause at a safe point"
)
async def pause_run(popper_run_id: str, service: RunService = Depends(get_service)) -> OkResponse:
    await service.pause(await service.locate(popper_run_id))
    return OkResponse(message="Run paused")


@router.post(
    "/runs/{popper_run_id}/resume", response_model=OkResponse, summary="Resume a paused run"
)
async def resume_run(
    popper_run_id: str,
    body: ResumeRequest | None = None,
    service: RunService = Depends(get_service),
) -> OkResponse:
    """``llm`` is needed when the run uses its own key and the engine restarted since."""
    message = await service.resume(
        await service.locate(popper_run_id), body.llm if body is not None else None
    )
    return OkResponse(message=message)


@router.post("/runs/{popper_run_id}/cancel", response_model=OkResponse, summary="Cancel a run")
async def cancel_run(popper_run_id: str, service: RunService = Depends(get_service)) -> OkResponse:
    message = await service.cancel(await service.locate(popper_run_id))
    return OkResponse(message=message)

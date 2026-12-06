"""The PaperLab queue for full texts missing from the lab."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

from idea2hypothesis.literature.lab import LabGateway, LabUnavailable
from idea2hypothesis.literature.models import normalise_doi
from idea2hypothesis.literature.providers.http import ProviderError

MAX_REQUEST_DOIS = 200
_ROUTE = "/v1/fulltext/requests"
_REQUEST_ID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.I)
_MODEL_ID = re.compile(r"sha256-[0-9a-f]{64}")


class ItemState(StrEnum):
    QUEUED = "queued"
    DOWNLOADING = "downloading"
    ANALYSING = "analysing"
    READY = "ready"
    FAILED = "failed"
    NOT_FOUND = "not_found"

    @property
    def pending(self) -> bool:
        return self in (self.QUEUED, self.DOWNLOADING, self.ANALYSING)


_ITEM_STATES = frozenset(ItemState)


@dataclass(frozen=True)
class RequestItem:
    doi: str
    doi_key: str
    state: ItemState
    paper_id: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class RequestState:
    request_id: str
    items: tuple[RequestItem, ...]
    invalid: tuple[str, ...] = ()


class FulltextRequestNotFound(ProviderError):
    """PaperLab no longer has the recorded queue request."""


class FulltextRequestsPort(Protocol):
    async def request(
        self, run_id: str, dois: Sequence[str], required: Sequence[str]
    ) -> RequestState: ...

    async def status(self, request_id: str) -> RequestState: ...


def _string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _request_id(value: Any) -> str:
    if not isinstance(value, str) or not _REQUEST_ID.fullmatch(value):
        raise ValueError("requestId must be a UUID")
    return value


def _item(data: Any) -> RequestItem:
    if not isinstance(data, dict):
        raise ValueError("each item must be an object")
    state = ItemState(data.get("state"))
    paper_id = data.get("paperId")
    if (state == ItemState.READY or paper_id is not None) and (
        not isinstance(paper_id, str) or not _MODEL_ID.fullmatch(paper_id)
    ):
        raise ValueError("paperId must be a sha256 paper model id")
    reason = data.get("reason")
    if reason is not None and not isinstance(reason, str):
        raise ValueError("reason must be a string or null")
    return RequestItem(
        normalise_doi(_string(data.get("doi"), "doi")),
        _string(data.get("doiKey"), "doiKey"),
        state,
        paper_id,
        reason,
    )


def _parse(data: Any, *, expected_id: str | None = None) -> RequestState:
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError("expected an object with an items array")
    request_id = _request_id(data.get("requestId"))
    items = tuple(_item(item) for item in data["items"])
    if len({item.doi for item in items}) != len(items):
        raise ValueError("items contain a duplicate DOI")
    if expected_id is None:
        invalid = data.get("invalid")
        if not isinstance(invalid, list):
            raise ValueError("invalid must be an array of DOIs")
        return RequestState(
            request_id, items, tuple(normalise_doi(_string(doi, "invalid DOI")) for doi in invalid)
        )
    if request_id != expected_id:
        raise ValueError("requestId does not match the requested id")
    _string(data.get("runId"), "runId")
    _string(data.get("createdAt"), "createdAt")
    counts, share = data.get("counts"), data.get("readyShare")
    if not isinstance(counts, dict) or any(
        key not in _ITEM_STATES or type(count) is not int or count < 0
        for key, count in counts.items()
    ):
        raise ValueError("counts must map item states to non-negative integers")
    if type(share) not in (float, int) or not 0 <= share <= 1:
        raise ValueError("readyShare must be a number between 0 and 1")
    return RequestState(request_id, items)


class GatewayFulltextRequests:
    def __init__(self, gateway: LabGateway) -> None:
        self._gateway = gateway

    async def request(
        self, run_id: str, dois: Sequence[str], required: Sequence[str]
    ) -> RequestState:
        if not 1 <= len(dois) <= MAX_REQUEST_DOIS:
            raise ValueError(f"send 1 to {MAX_REQUEST_DOIS} DOIs per full-text request")
        try:
            data = await self._gateway.post_json(
                _ROUTE, {"runId": run_id, "dois": list(dois), "required": list(required)}
            )
            state = _parse(data)
            accepted = {item.doi for item in state.items}
            invalid = set(state.invalid)
            if accepted & invalid or accepted | invalid != {normalise_doi(doi) for doi in dois}:
                raise ValueError("items and invalid must account for the submitted DOIs")
            return state
        except ValueError as exc:
            raise ProviderError(f"invalid PaperLab full-text request response: {exc}") from exc

    async def status(self, request_id: str) -> RequestState:
        path = f"{_ROUTE}/{_request_id(request_id)}"
        try:
            data = await self._gateway.get_json(path, missing_statuses=())
            return _parse(data, expected_id=request_id)
        except LabUnavailable as exc:
            if exc.status_code == 404:
                raise FulltextRequestNotFound(str(exc)) from exc
            raise
        except ValueError as exc:
            raise ProviderError(
                f"invalid PaperLab full-text status for {request_id}: {exc}"
            ) from exc

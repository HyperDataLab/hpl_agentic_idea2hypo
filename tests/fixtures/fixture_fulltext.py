"""Full-text and clock fixtures for the PaperLab queue tests."""

from __future__ import annotations

from collections.abc import Sequence

import httpx

from idea2hypothesis.literature.fulltext import FullText, Section
from idea2hypothesis.literature.fulltext_requests import (
    FulltextRequestNotFound,
    ItemState,
    RequestItem,
    RequestState,
)

MODEL_ID = f"sha256-{'a' * 64}"
REQUEST_ID = "0f8e2a4c-1b3d-4e5f-8a9b-0c1d2e3f4a5b"
TEXT = FullText("Model abstract", (Section("Results", "Model body with the measured outcome"),))


class FixtureClock:
    def __init__(self) -> None:
        self.seconds = 0.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.seconds

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.seconds += seconds


class FixtureFulltext:
    def __init__(self) -> None:
        self.pdf_dois: set[str] = set()
        self.invalid: set[str] = set()
        self.items: dict[str, tuple[ItemState, str | None]] = {}
        self.status_items: dict[str, tuple[ItemState, str | None]] = {}
        self.requests: list[tuple[str, list[str], list[str]]] = []
        self.batches: dict[str, tuple[str, ...]] = {}
        self.status_calls: list[str] = []
        self.model_reads: list[str] = []

    async def fetch(self, doi: str) -> FullText | None:
        return TEXT if doi in self.pdf_dois else None

    async def fetch_model(self, paper_id: str) -> FullText | None:
        self.model_reads.append(paper_id)
        return TEXT if paper_id == MODEL_ID else None

    def _state(self, request_id: str, *, status: bool = False) -> RequestState:
        items = []
        for doi in self.batches[request_id]:
            state, reason = self.items.get(doi, (ItemState.QUEUED, None))
            if status:
                state, reason = self.status_items.get(doi, (state, reason))
            items.append(RequestItem(
                doi, f"key-{doi}", state, MODEL_ID if state == ItemState.READY else None, reason
            ))
        return RequestState(request_id, tuple(items))

    async def request(
        self, run_id: str, dois: Sequence[str], required: Sequence[str]
    ) -> RequestState:
        self.requests.append((run_id, list(dois), list(required)))
        request_id = f"{len(self.requests):08x}-1b3d-4e5f-8a9b-0c1d2e3f4a5b"
        self.batches[request_id] = tuple(doi for doi in dois if doi not in self.invalid)
        state = self._state(request_id)
        return RequestState(state.request_id, state.items, tuple(sorted(set(dois) & self.invalid)))

    async def status(self, request_id: str) -> RequestState:
        self.status_calls.append(request_id)
        if request_id not in self.batches:
            raise FulltextRequestNotFound(f"PaperLab request {request_id} is missing")
        return self._state(request_id, status=True)


class FixtureFulltextTransport(httpx.MockTransport):
    def __init__(self) -> None:
        self.calls: list[httpx.Request] = []
        self.post = httpx.Response(201, json={"requestId": REQUEST_ID, "items": [], "invalid": []})
        self.get = httpx.Response(404)
        super().__init__(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        route = "/internal/runs/platform-run/lab/v1/fulltext/requests"
        if request.method == "POST":
            assert request.url.path == route
            return self.post
        assert request.method == "GET"
        assert request.url.path == f"{route}/{REQUEST_ID}"
        return self.get

"""Accounts (API key and contact email) of the literature sources, with rotation on quota.

The lab enters its accounts in the app (Settings › Literature sources); the Worker keeps them in
D1 and serves the enabled ones to the engine at ``GET {api.worker_url}/settings/sources``. Every
source can have several accounts: a provider tries them in order and moves to the next one when
an account's quota is spent (see ``providers/http.py``). Accounts from the environment
(``OPENALEX_API_KEY``, ``OPENALEX_MAILTO``, ``S2_API_KEY``) come after the app's; the keyless
public pool is used only when no account has a key.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

logger = logging.getLogger(__name__)

#: Seconds the Worker's answer is reused before it is asked again.
CACHE_TTL_SEC = 120.0
#: Sources whose accounts the engine uses.
ACCOUNT_SOURCES = ("openalex", "semantic_scholar", "crossref")


@dataclass(frozen=True)
class SourceAccount:
    """One account of a source; ``id`` names it in logs and quota blocks, never the key."""

    id: str
    api_key: str = ""
    email: str = ""


ANONYMOUS = SourceAccount("public")


class AccountSource(Protocol):
    async def accounts(self, source: str) -> list[SourceAccount]: ...


@dataclass(frozen=True)
class EnvAccounts:
    """Accounts from the engine's environment and config (the fallback of the app's accounts)."""

    openalex_api_key: str = ""
    openalex_email: str = ""
    s2_api_key: str = ""

    @classmethod
    def from_env(
        cls, *, openalex_key_env: str = "", openalex_email: str = "", s2_key_env: str = ""
    ) -> EnvAccounts:
        return cls(
            openalex_api_key=os.environ.get(openalex_key_env, "") if openalex_key_env else "",
            openalex_email=openalex_email or os.environ.get("OPENALEX_MAILTO", ""),
            s2_api_key=os.environ.get(s2_key_env, "") if s2_key_env else "",
        )

    def for_source(self, source: str) -> list[SourceAccount]:
        if source == "openalex" and (self.openalex_api_key or self.openalex_email):
            return [SourceAccount("env", self.openalex_api_key, self.openalex_email)]
        if source == "semantic_scholar" and self.s2_api_key:
            return [SourceAccount("env", self.s2_api_key)]
        if source == "crossref" and self.openalex_email:
            return [SourceAccount("env", email=self.openalex_email)]
        return []


class WorkerAccounts:
    """The app's accounts, read from the Worker and cached for :data:`CACHE_TTL_SEC`.

    A failed read keeps the last good answer (or none), so a Worker hiccup never fails a search.
    """

    def __init__(
        self,
        worker_url: str,
        service_key: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        ttl: float = CACHE_TTL_SEC,
    ) -> None:
        self._url = worker_url.rstrip("/") + "/settings/sources"
        self._key = service_key
        self._transport = transport
        self._ttl = ttl
        self._data: dict[str, list[SourceAccount]] = {}
        self._fetched = -1e9
        self._lock = asyncio.Lock()

    async def accounts(self, source: str) -> list[SourceAccount]:
        async with self._lock:
            if time.monotonic() - self._fetched >= self._ttl:
                await self._refresh()
        return list(self._data.get(source, []))

    async def _refresh(self) -> None:
        self._fetched = time.monotonic()
        try:
            async with httpx.AsyncClient(
                transport=self._transport, timeout=10.0, headers={"X-Service-Key": self._key}
            ) as client:
                response = await client.get(self._url)
            response.raise_for_status()
            data = parse_accounts(response.json())
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            logger.warning("source accounts not read from the Worker: %s", type(exc).__name__)
            return
        if data != self._data:
            from idea2hypothesis.literature.providers.http import clear_provider_blocks

            # New or changed accounts: forget quota blocks so they are tried at once.
            clear_provider_blocks()
        self._data = data


def parse_accounts(body: Any) -> dict[str, list[SourceAccount]]:
    sources = body.get("sources") if isinstance(body, dict) else None
    if not isinstance(sources, dict):
        raise ValueError("sources missing")
    out: dict[str, list[SourceAccount]] = {}
    for source in ACCOUNT_SOURCES:
        rows = sources.get(source) or []
        out[source] = [
            SourceAccount(
                id=f"app:{row.get('id', i)}",
                api_key=str(row.get("api_key") or "").strip(),
                email=str(row.get("email") or "").strip(),
            )
            for i, row in enumerate(rows if isinstance(rows, list) else [])
            if isinstance(row, dict)
        ]
    return out


_source: AccountSource | None = None


def set_account_source(source: AccountSource | None) -> None:
    """Install the process-wide source of the app's accounts (the API service does this)."""
    global _source
    _source = source


async def accounts_for(source: str, env: EnvAccounts) -> list[SourceAccount]:
    """The accounts a provider tries in order: the app's, then the environment's.

    Duplicates are tried once. Without any API key the keyless public pool comes last (after
    email-only accounts); with keys it is left out, since it shares one small quota per IP.
    """
    found: list[SourceAccount] = []
    if _source is not None:
        try:
            found += await _source.accounts(source)
        except Exception:  # noqa: BLE001 - accounts are optional; search goes on without them
            logger.warning("source accounts unavailable for %s", source, exc_info=True)
    found += env.for_source(source)
    seen: set[tuple[str, str]] = set()
    out: list[SourceAccount] = []
    for account in found:
        mark = (account.api_key, account.email)
        if mark in seen or not any(mark):
            continue
        seen.add(mark)
        out.append(account)
    if not any(a.api_key for a in out):
        out.append(ANONYMOUS)
    return out

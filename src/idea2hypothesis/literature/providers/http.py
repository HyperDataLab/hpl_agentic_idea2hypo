"""Shared HTTP plumbing for literature providers: retry, rate spacing, circuit breaker."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from idea2hypothesis.literature.credentials import SourceAccount

logger = logging.getLogger(__name__)

Sleep = Callable[[float], Awaitable[None]]
MAX_WAIT_SEC = 60.0
LONG_RETRY_AFTER_SEC = 300.0
_RETRYABLE_STATUS = frozenset({500, 502, 503, 504})


class ProviderError(Exception):
    """A provider request failed after bounded retries."""


class RateLimited(ProviderError):
    """The provider kept answering 429 (or its circuit breaker is open) for one account."""


class AccountRejected(ProviderError):
    """The provider refused one account's credentials (HTTP 401/403): try the next account."""


class QuotaExhausted(RateLimited):
    """The provider asked us to wait longer than a run can (daily quota spent, Retry-After hours).

    ``until`` is a wall-clock UNIX time; ``retry_after`` the seconds left when raised.
    """

    def __init__(self, message: str, *, retry_after: float, until: float) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.until = until


#: provider -> (monotonic deadline, wall-clock deadline). Process-wide: a quota is per IP or key,
#: so every run in this engine process skips the provider until the deadline instead of sending
#: requests that are bound to fail.
_QUOTA_BLOCKS: dict[str, tuple[float, float]] = {}


def block_provider(provider: str, seconds: float) -> float:
    """Skip ``provider`` for ``seconds``; returns the wall-clock deadline."""
    until = time.time() + seconds
    _QUOTA_BLOCKS[provider] = (time.monotonic() + seconds, until)
    logger.warning("%s quota exhausted; skipped for %.0fs", provider, seconds)
    return until


def provider_blocked(provider: str) -> QuotaExhausted | None:
    """The error to raise if ``provider`` is still blocked, else None."""
    entry = _QUOTA_BLOCKS.get(provider)
    if entry is None:
        return None
    left = entry[0] - time.monotonic()
    if left <= 0:
        _QUOTA_BLOCKS.pop(provider, None)
        return None
    return QuotaExhausted(
        f"{provider}: rate limit quota exhausted; skipped until {_clock(entry[1])}",
        retry_after=left,
        until=entry[1],
    )


def clear_provider_blocks() -> None:
    """Forget every quota block (tests, or after a key was configured)."""
    _QUOTA_BLOCKS.clear()


def _clock(unix: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(unix))


class CircuitBreaker:
    """Three-state breaker (closed, open, half-open) that stops hammering a limited API."""

    def __init__(
        self,
        name: str,
        *,
        threshold: int = 3,
        cooldown_sec: float = 120.0,
        max_cooldown: float = 600.0,
    ) -> None:
        self.name = name
        self._threshold = threshold
        self._initial_cooldown = cooldown_sec
        self._cooldown = cooldown_sec
        self._max_cooldown = max_cooldown
        self._state = "closed"
        self._failures = 0
        self._opened_at = 0.0

    @property
    def state(self) -> str:
        return self._state

    def allow(self) -> bool:
        if self._state == "closed":
            return True
        if self._state == "open":
            if time.monotonic() - self._opened_at >= self._cooldown:
                self._state = "half_open"
                return True
            return False
        return True

    def on_success(self) -> None:
        self._failures = 0
        if self._state != "closed":
            logger.info("%s circuit breaker closed", self.name)
            self._state = "closed"
            self._cooldown = self._initial_cooldown

    def on_failure(self) -> bool:
        """Record a throttling failure; returns True if the breaker is now open."""
        self._failures += 1
        if self._state == "half_open":
            self._cooldown = min(self._cooldown * 2, self._max_cooldown)
            self._trip()
            return True
        if self._failures >= self._threshold:
            self._trip()
            return True
        return False

    def _trip(self) -> None:
        self._state = "open"
        self._opened_at = time.monotonic()
        logger.warning("%s circuit breaker open for %.0fs", self.name, self._cooldown)


class RateSpacer:
    """Enforces a minimum interval between consecutive requests of one provider."""

    def __init__(self, min_interval: float, sleep: Sleep = asyncio.sleep) -> None:
        self._interval = min_interval
        self._sleep = sleep
        self._last = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            elapsed = time.monotonic() - self._last
            if elapsed < self._interval:
                await self._sleep(self._interval - elapsed)
            self._last = time.monotonic()


def _retry_after(response: httpx.Response, attempt: int) -> float:
    header = response.headers.get("Retry-After")
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    return float(2 ** (attempt + 1))


async def request_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    provider: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    json_body: Any = None,
    max_retries: int = 3,
    timeout: float = 30.0,  # noqa: ASYNC109 - forwarded to httpx, not an asyncio timeout
    breaker: CircuitBreaker | None = None,
    spacer: RateSpacer | None = None,
    sleep: Sleep = asyncio.sleep,
    account: str = "",
) -> httpx.Response:
    """Send a request with bounded retries on 429/5xx/transport errors.

    ``account`` names the account used (never its key): a quota block (a Retry-After longer than
    :data:`LONG_RETRY_AFTER_SEC`) then applies to that account only, so another one can be tried.

    Raises :class:`ProviderError` when retries are exhausted or the error is not retryable.
    API keys must never be placed in ``url`` so error messages stay free of secrets.
    """
    block_key = f"{provider}:{account}" if account else provider
    label = f"{provider} [{account}]" if account else provider
    blocked = provider_blocked(block_key)
    if blocked is not None:
        raise blocked
    last_error = "no attempt made"
    for attempt in range(max(1, max_retries)):
        if breaker is not None and not breaker.allow():
            raise RateLimited(f"{label}: circuit breaker open")
        if spacer is not None:
            await spacer.wait()
        try:
            response = await client.request(
                method, url, params=params, headers=headers, json=json_body, timeout=timeout
            )
        except httpx.TimeoutException:
            last_error = f"timeout after {timeout:.0f}s"
        except httpx.TransportError as exc:
            last_error = f"transport error: {type(exc).__name__}"
        else:
            status = response.status_code
            if status < 400:
                if breaker is not None:
                    breaker.on_success()
                return response
            if status == 429:
                last_error = "HTTP 429 (rate limited)"
                wait = _retry_after(response, attempt)
                if wait > LONG_RETRY_AFTER_SEC:
                    until = block_provider(block_key, wait)
                    raise QuotaExhausted(
                        f"{label}: {last_error}; quota exhausted until {_clock(until)}",
                        retry_after=wait,
                        until=until,
                    )
                if breaker is not None and breaker.on_failure():
                    raise RateLimited(f"{label}: {last_error}; circuit breaker opened")
                if attempt < max_retries - 1:
                    await sleep(min(wait, MAX_WAIT_SEC) + random.uniform(0, 0.2 * wait))
                continue
            if status in _RETRYABLE_STATUS:
                last_error = f"HTTP {status}"
            elif status in (401, 403) and account:
                raise AccountRejected(f"{label}: HTTP {status} (credentials rejected)")
            else:
                raise ProviderError(f"{label}: HTTP {status}")
        if attempt < max_retries - 1:
            wait = min(2.0**attempt, MAX_WAIT_SEC)
            await sleep(wait + random.uniform(0, wait * 0.2))
    message = f"{label}: {last_error} after {max_retries} attempts"
    if last_error.startswith("HTTP 429"):
        raise RateLimited(message)
    raise ProviderError(message)


Prepare = Callable[["SourceAccount"], dict[str, Any]]


async def request_rotating(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    provider: str,
    accounts: list[SourceAccount],
    prepare: Prepare,
    **common: Any,
) -> httpx.Response:
    """:func:`request_with_retry` with each account in turn until one is not rate limited.

    An account whose credentials the provider refuses (HTTP 401/403) is skipped the same way.

    ``prepare(account)`` returns the keyword arguments of that account (``params``, ``headers``,
    and optionally ``breaker`` or ``max_retries``), merged over ``common``. When every account is
    rate limited the error says so; it is a :class:`QuotaExhausted` (with the earliest time any
    account frees up) when every account's quota is spent.
    """
    failures: list[ProviderError] = []
    for account in accounts:
        kwargs = {**common, **prepare(account)}
        try:
            return await request_with_retry(
                client, method, url, provider=provider, account=account.id, **kwargs
            )
        except (RateLimited, AccountRejected) as exc:
            failures.append(exc)
            logger.info("%s account %s failed (%s); trying the next one", provider, account.id, exc)
    if not failures:
        raise ProviderError(f"{provider}: no account to use")
    if len(failures) == 1:
        raise failures[0]
    detail = "; ".join(str(f) for f in failures[:4])
    limited = [f for f in failures if isinstance(f, RateLimited)]
    if len(limited) < len(failures):
        # At least one account's credentials were refused: not a quota the run can wait out.
        raise ProviderError(f"{provider}: no account worked ({detail})")
    quotas = [f for f in failures if isinstance(f, QuotaExhausted)]
    if len(quotas) == len(failures):
        first = min(quotas, key=lambda f: f.until)
        raise QuotaExhausted(
            f"{provider}: all {len(failures)} accounts rate limited, the first frees up at "
            f"{_clock(first.until)} ({detail})",
            retry_after=first.retry_after,
            until=first.until,
        )
    raise RateLimited(f"{provider}: all {len(failures)} accounts rate limited ({detail})")

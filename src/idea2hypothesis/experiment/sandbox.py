"""Where the model's experiment code runs: never in this process or this container.

``WorkerSandbox`` sends the files to the Worker, which runs them in ``SandboxContainer`` (no
secrets, no internet). ``LocalDevSandbox`` runs them in a subprocess for tests and local
development only; it refuses to start when the engine runs behind the Worker.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx

#: Set to ``local-dev`` to allow :class:`LocalDevSandbox` (never in the Cloudflare container).
LOCAL_ENV = "I2H_SANDBOX"
TAIL = 4000
#: Waits before retrying a sandbox that is starting or busy (409/5xx).
RETRY_DELAYS_S = (5, 15, 30)


class SandboxUnavailable(RuntimeError):
    """No sandbox can run experiment code here."""


@dataclass(frozen=True)
class ExecResult:
    exit_code: int | None
    timed_out: bool
    stdout_tail: str
    stderr_tail: str
    #: The parsed ``output.json`` the harness wrote, or ``None``.
    output: dict[str, Any] | None


class SandboxPort(Protocol):
    async def run(self, files: dict[str, str], *, entry: str, timeout_s: int) -> ExecResult: ...


def _parse_output(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None
    return raw if isinstance(raw, dict) else None


class WorkerSandbox:
    """``POST <worker internal>/runs/<platform run id>/sandbox/exec``."""

    def __init__(
        self,
        base_url: str,
        key: str,
        platform_run_id: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Any = asyncio.sleep,
    ) -> None:
        self._sleep = sleep
        if not key:
            raise SandboxUnavailable("the Worker key for the sandbox is not set")
        self._url = f"{base_url.rstrip('/')}/runs/{platform_run_id}/sandbox/exec"
        self._key = key
        self._transport = transport

    async def run(self, files: dict[str, str], *, entry: str, timeout_s: int) -> ExecResult:
        body = {"files": files, "entry": entry, "timeout_s": timeout_s}
        response: httpx.Response | None = None
        async with httpx.AsyncClient(transport=self._transport, timeout=timeout_s + 60) as client:
            # A cold sandbox (large image) or a job still finishing answers 503/409: wait and retry.
            for delay in (*RETRY_DELAYS_S, None):
                try:
                    response = await client.post(
                        self._url, json=body, headers={"X-Service-Key": self._key}
                    )
                except httpx.HTTPError as exc:
                    if delay is None:
                        raise SandboxUnavailable(f"sandbox request failed: {exc}") from exc
                    response = None
                if response is not None and response.status_code not in (409, 502, 503, 504):
                    break
                if delay is not None:
                    await self._sleep(delay)
        assert response is not None
        if response.status_code != 200:
            raise SandboxUnavailable(
                f"sandbox answered {response.status_code}: {response.text[:300]}"
            )
        data = response.json()
        return ExecResult(
            exit_code=data.get("exit_code"),
            timed_out=bool(data.get("timed_out")),
            stdout_tail=str(data.get("stdout_tail") or "")[-TAIL:],
            stderr_tail=str(data.get("stderr_tail") or "")[-TAIL:],
            output=_parse_output(data.get("output")),
        )


class LocalDevSandbox:
    """Subprocess runner for tests and local development; not an isolation boundary."""

    def __init__(self) -> None:
        if os.environ.get(LOCAL_ENV) != "local-dev":
            raise SandboxUnavailable(f"set {LOCAL_ENV}=local-dev to run experiments locally")
        if os.environ.get("CLOUDFLARE_DEPLOYMENT_ID") or os.environ.get("I2H_WORKER_KEY"):
            raise SandboxUnavailable("the local sandbox never runs behind the Worker")

    async def run(self, files: dict[str, str], *, entry: str, timeout_s: int) -> ExecResult:
        return await asyncio.to_thread(self._run, files, entry, timeout_s)

    @staticmethod
    def _run(files: dict[str, str], entry: str, timeout_s: int) -> ExecResult:
        with tempfile.TemporaryDirectory(prefix="i2h-exp-") as tmp:
            for name, text in files.items():
                (Path(tmp) / Path(name).name).write_text(text, encoding="utf-8")
            env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"}
            if os.name == "nt":
                env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
            try:
                done = subprocess.run(  # noqa: S603 - local development only
                    [sys.executable, "-I", entry],
                    cwd=tmp,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                code, out, err, timed_out = done.returncode, done.stdout, done.stderr, False
            except subprocess.TimeoutExpired as exc:
                code, timed_out = None, True
                out = exc.stdout if isinstance(exc.stdout, str) else ""
                err = exc.stderr if isinstance(exc.stderr, str) else ""
            output_path = Path(tmp) / "output.json"
            output = (
                _parse_output(output_path.read_text(encoding="utf-8"))
                if output_path.exists()
                else None
            )
        return ExecResult(code, timed_out, out[-TAIL:], err[-TAIL:], output)


def build_sandbox(worker_url: str, worker_key_env: str, platform_run_id: str) -> SandboxPort:
    """The Worker sandbox when the engine runs behind the Worker, else the local one if allowed."""
    if worker_url:
        return WorkerSandbox(worker_url, os.environ.get(worker_key_env, ""), platform_run_id)
    return LocalDevSandbox()

"""Sandbox job server: runs one model-written Python job at a time, in a fresh folder, with limits.

`POST /exec {files: {name: text}, entry, timeout_s}` writes the files into a new temporary
folder, runs `python -I <entry>` there and answers
`{exit_code, timed_out, stdout_tail, stderr_tail, output}` (`output` is the text of the
`output.json` the job wrote, or null). `GET /health` answers `{status: ok, busy}`.
The container (sandbox/Dockerfile, worker class SandboxContainer) has no secrets and no internet;
this server adds per-job limits (address space, CPU time, file size, no core files) and a hard
timeout. Standard library only. Contract: docs/stage2-experiments.md, "Sandbox exchange".
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:  # POSIX only; the container always has it (main() refuses to serve without it).
    import resource
except ImportError:  # Windows, for the local tests only.
    resource = None  # type: ignore[assignment]

PORT = 8080
MAX_FILES = 8
MAX_FILE_BYTES = 200 * 1024
MAX_BODY_BYTES = 4 * 1024 * 1024
MAX_TIMEOUT_S = 300
TAIL_CHARS = 4000
MAX_OUTPUT_BYTES = 1024 * 1024
ADDRESS_SPACE_BYTES = 1536 * 1024 * 1024
FILE_SIZE_BYTES = 64 * 1024 * 1024
MAX_PROCESSES = 128
OUTPUT_FILE = "output.json"
# A plain file name: no folder, no leading dot (so never "." or "..").
NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}$")

_job_lock = threading.Lock()


class JobError(ValueError):
    """A request the sandbox refuses (answered 400)."""


def check_job(body: object) -> tuple[dict[str, str], str, int]:
    """The job's files, entry and timeout, checked; raises JobError."""
    if not isinstance(body, dict):
        raise JobError("body must be a JSON object")
    files = body.get("files")
    if not isinstance(files, dict) or not files:
        raise JobError("files must be a non-empty object")
    if len(files) > MAX_FILES:
        raise JobError(f"at most {MAX_FILES} files")
    for name, text in files.items():
        if not isinstance(name, str) or not NAME.match(name) or name == OUTPUT_FILE:
            raise JobError(f"bad file name {name!r}")
        if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_FILE_BYTES:
            raise JobError(f"{name} must be text of at most {MAX_FILE_BYTES} bytes")
    entry = body.get("entry")
    if not isinstance(entry, str) or entry not in files or not entry.endswith(".py"):
        raise JobError("entry must name one of the .py files")
    timeout = body.get("timeout_s")
    if isinstance(timeout, bool) or not isinstance(timeout, int):
        raise JobError("timeout_s must be an integer")
    if not 1 <= timeout <= MAX_TIMEOUT_S:
        raise JobError(f"timeout_s must be between 1 and {MAX_TIMEOUT_S}")
    return files, entry, timeout


def _limits(timeout_s: int):
    """preexec_fn for the job (POSIX): resource limits, set in the child before exec."""

    def apply() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (ADDRESS_SPACE_BYTES, ADDRESS_SPACE_BYTES))
        resource.setrlimit(resource.RLIMIT_CPU, (timeout_s + 5, timeout_s + 10))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_SIZE_BYTES, FILE_SIZE_BYTES))
        resource.setrlimit(resource.RLIMIT_NPROC, (MAX_PROCESSES, MAX_PROCESSES))

    return apply


def _tail(path: str) -> str:
    with open(path, "rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        # UTF-8 is at most 4 bytes a character: read enough bytes for TAIL_CHARS characters.
        handle.seek(max(0, size - TAIL_CHARS * 4))
        data = handle.read()
    return data.decode("utf-8", errors="replace")[-TAIL_CHARS:]


def _read_output(folder: str) -> tuple[str | None, str]:
    """The job's output.json text (a regular file of at most 1 MB) and a note when it is refused."""
    path = os.path.join(folder, OUTPUT_FILE)
    refused = f"[sandbox] {OUTPUT_FILE} is not a regular file, ignored"
    try:
        # Never follow a link out of the folder, never block on a FIFO.
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None, ""
    except OSError:
        return None, refused
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None, refused
        data = handle.read(MAX_OUTPUT_BYTES + 1)
    if len(data) > MAX_OUTPUT_BYTES:
        return None, f"[sandbox] {OUTPUT_FILE} is larger than {MAX_OUTPUT_BYTES} bytes, ignored"
    return data.decode("utf-8", errors="replace"), ""


def _kill(process: subprocess.Popen) -> None:
    """Stop the job and anything it started in its session."""
    if os.name == "posix":
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
    elif process.poll() is None:
        process.kill()


def run_job(files: dict[str, str], entry: str, timeout_s: int) -> dict[str, object]:
    """Run one checked job in a fresh folder and return the answer; the folder is deleted after."""
    if os.name == "posix" and resource is None:
        raise RuntimeError("POSIX resource limits are unavailable")
    timeout_s = max(1, min(int(timeout_s), MAX_TIMEOUT_S))
    folder = tempfile.mkdtemp(prefix="job-")
    logs = tempfile.mkdtemp(prefix="logs-")
    try:
        for name, text in files.items():
            with open(os.path.join(folder, name), "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": folder,
            "LANG": "C.UTF-8",
            # One thread per numeric library: OpenBLAS reserves memory per thread, which would
            # break numpy's import under the address-space limit on a many-core host.
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        if os.name == "nt":  # Windows needs SYSTEMROOT to start Python at all (local tests).
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
        out_path = os.path.join(logs, "stdout")
        err_path = os.path.join(logs, "stderr")
        posix = os.name == "posix"
        with open(out_path, "wb") as out, open(err_path, "wb") as err:
            process = subprocess.Popen(
                [sys.executable, "-I", entry],
                cwd=folder,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                start_new_session=posix,
                preexec_fn=_limits(timeout_s) if posix else None,
            )
            timed_out = False
            try:
                exit_code = process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill(process)
                exit_code = process.wait()
            # Whatever the job left running in its session goes too.
            _kill(process)
        output, note = _read_output(folder)
        stderr_tail = _tail(err_path)
        if note:
            stderr_tail = (stderr_tail + "\n" + note)[-TAIL_CHARS:]
        return {
            "exit_code": exit_code,
            "timed_out": timed_out,
            "stdout_tail": _tail(out_path),
            "stderr_tail": stderr_tail,
            "output": output,
        }
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        shutil.rmtree(logs, ignore_errors=True)


class Handler(BaseHTTPRequestHandler):
    server_version = "sandbox"

    def _answer(self, status: int, body: dict[str, object]) -> None:
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._answer(200, {"status": "ok", "busy": _job_lock.locked()})
        else:
            self._answer(404, {"error": "not_found"})

    def do_POST(self) -> None:
        if self.path != "/exec":
            self._answer(404, {"error": "not_found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if not 0 < length <= MAX_BODY_BYTES:
            self._answer(413 if length > 0 else 400, {"error": "bad_request", "message": "size"})
            return
        try:
            files, entry, timeout = check_job(json.loads(self.rfile.read(length)))
        except (ValueError, UnicodeDecodeError) as error:
            self._answer(400, {"error": "bad_request", "message": str(error)})
            return
        if not _job_lock.acquire(blocking=False):
            self._answer(409, {"error": "busy", "message": "a job is already running"})
            return
        try:
            self._answer(200, run_job(files, entry, timeout))
        except Exception as error:  # answered, never a crashed server
            self._answer(500, {"error": "sandbox_error", "message": type(error).__name__})
        finally:
            _job_lock.release()

    def log_message(self, *args: object) -> None:
        # Method and path only: never the body (it is model-written code).
        sys.stderr.write(f"{getattr(self, 'command', '')} {getattr(self, 'path', '')}\n")


def main() -> None:
    if resource is None:
        sys.exit("the sandbox server needs POSIX resource limits")
    if os.geteuid() == 0:
        sys.exit("the sandbox server does not run as root")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()

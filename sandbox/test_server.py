"""Tests for the sandbox job server's checks and run function (real subprocesses, no network).

Not under tests/ (pytest's testpaths): run with `python -m pytest sandbox -q`. On Windows the
POSIX resource limits are skipped; the container always applies them.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

import server  # noqa: E402


def test_runs_entry_and_returns_output_text() -> None:
    files = {
        "harness.py": (
            "import importlib.util, json\n"
            "spec = importlib.util.spec_from_file_location('experiment', 'experiment.py')\n"
            "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
            "print('hello'); import sys; print('warn', file=sys.stderr)\n"
            "json.dump({'values': {'a': [mod.run('a', 0)]}}, open('output.json', 'w'))\n"
        ),
        "experiment.py": "def run(arm, seed):\n    return 1.5\n",
    }
    result = server.run_job(files, "harness.py", 30)
    assert result["exit_code"] == 0
    assert result["timed_out"] is False
    assert result["stdout_tail"].strip() == "hello"
    assert "warn" in result["stderr_tail"]
    assert isinstance(result["output"], str)
    assert json.loads(result["output"]) == {"values": {"a": [1.5]}}


def test_isolated_mode_does_not_put_the_job_folder_on_sys_path() -> None:
    # `python -I` leaves the script's folder off sys.path: a harness loads experiment.py by path.
    files = {"harness.py": "import experiment\n", "experiment.py": "X = 1\n"}
    result = server.run_job(files, "harness.py", 30)
    assert result["exit_code"] != 0
    assert "ModuleNotFoundError" in result["stderr_tail"]


def test_environment_is_stripped() -> None:
    os.environ["SANDBOX_TEST_SECRET"] = "s3cret"
    try:
        files = {
            "main.py": (
                "import os, json\njson.dump(sorted(os.environ), open('output.json', 'w'))\n"
            )
        }
        result = server.run_job(files, "main.py", 30)
    finally:
        del os.environ["SANDBOX_TEST_SECRET"]
    names = set(json.loads(result["output"]))
    assert "SANDBOX_TEST_SECRET" not in names
    assert {"PATH", "HOME", "LANG"} <= names


def test_timeout_kills_the_job_and_cleans_up(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(server.tempfile, "tempdir", str(tmp_path))
    result = server.run_job(
        {"main.py": "import time\nprint('start', flush=True)\ntime.sleep(60)\n"}, "main.py", 1
    )
    assert result["timed_out"] is True
    assert result["exit_code"] != 0
    assert "start" in result["stdout_tail"]
    assert result["output"] is None
    assert list(tmp_path.iterdir()) == []


def test_tails_keep_the_end_and_large_output_is_dropped() -> None:
    files = {
        "main.py": (
            "print('x' * 10000 + 'END')\n"
            "open('output.json', 'w').write('[' + '0,' * 600000 + '0]')\n"
        )
    }
    result = server.run_job(files, "main.py", 30)
    assert len(result["stdout_tail"]) <= server.TAIL_CHARS
    assert result["stdout_tail"].rstrip().endswith("END")
    assert result["output"] is None
    assert "larger than" in result["stderr_tail"]


@pytest.mark.parametrize(
    "body",
    [
        [],
        {"files": {}, "entry": "a.py", "timeout_s": 5},
        {"files": {"../a.py": "x"}, "entry": "../a.py", "timeout_s": 5},
        {"files": {"sub/a.py": "x"}, "entry": "sub/a.py", "timeout_s": 5},
        {"files": {".a.py": "x"}, "entry": ".a.py", "timeout_s": 5},
        {"files": {"output.json": "{}", "a.py": "x"}, "entry": "a.py", "timeout_s": 5},
        {"files": {"a.py": "x"}, "entry": "b.py", "timeout_s": 5},
        {"files": {"a.py": "x"}, "entry": "a.py", "timeout_s": 0},
        {"files": {"a.py": "x"}, "entry": "a.py", "timeout_s": 301},
        {"files": {"a.py": "x"}, "entry": "a.py", "timeout_s": True},
        {"files": {"a.py": "x" * (200 * 1024 + 1)}, "entry": "a.py", "timeout_s": 5},
        {"files": {f"f{i}.py": "x" for i in range(9)}, "entry": "f0.py", "timeout_s": 5},
    ],
)
def test_check_job_refuses_bad_requests(body: object) -> None:
    with pytest.raises(server.JobError):
        server.check_job(body)


def test_check_job_accepts_the_contract_shape() -> None:
    files, entry, timeout = server.check_job(
        {
            "files": {"harness.py": "", "experiment.py": "", "job.json": "{}"},
            "entry": "harness.py",
            "timeout_s": 150,
        }
    )
    assert entry == "harness.py" and timeout == 150 and len(files) == 3

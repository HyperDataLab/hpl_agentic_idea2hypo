"""The fixed harness the sandbox runs, and the static check of the model's ``experiment.py``.

The harness, not the model's code, loops over arms and seeds, enforces the per-call budget,
reruns seed 0 to check determinism and writes ``output.json``. It only records raw values: the
estimate, interval and verdict are computed by the engine (``analysis.py``).
"""

from __future__ import annotations

import ast
import hashlib
import json

ARMS = ("baseline", "treatment")

ALLOWED_IMPORTS = frozenset(
    {
        "math", "random", "statistics", "itertools", "functools", "collections", "heapq",
        "dataclasses", "typing", "numpy", "scipy", "pandas", "sklearn",
    }
)  # fmt: skip
_BANNED_NAMES = frozenset(
    {"open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "globals", "vars"}
)
MAX_CODE_CHARS = 60_000

HARNESS_SOURCE = r'''
"""Stage-2 harness (fixed by the engine). Runs experiment.run(arm, seed) and writes output.json."""
import json, math, os, signal, sys, time, traceback

# python -I does not put the script's folder on sys.path; experiment.py sits next to this file.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
job = json.load(open("job.json", encoding="utf-8"))
budget = float(job["per_seed_budget_s"])


class Budget(Exception):
    pass


def _alarm(signum, frame):
    raise Budget("over the per-seed budget of %ss" % budget)


has_alarm = hasattr(signal, "SIGALRM")
if has_alarm:
    signal.signal(signal.SIGALRM, _alarm)


def call(fn, arm, seed):
    if has_alarm:
        signal.setitimer(signal.ITIMER_REAL, budget)
    try:
        value = fn(arm, seed)
    finally:
        if has_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("run() must return a number, got %s" % type(value).__name__)
    value = float(value)
    return value if math.isfinite(value) else None


out = {"values": {a: [] for a in job["arms"]}, "errors": [], "repeat": {}, "elapsed_s": None}
start = time.monotonic()
try:
    import experiment
    fn = experiment.run
except Exception:
    out["errors"].append({"arm": None, "seed": None, "error": traceback.format_exc(limit=3)})
    json.dump(out, open("output.json", "w", encoding="utf-8"))
    sys.exit(2)

for seed in range(int(job["seeds"])):
    for arm in job["arms"]:
        try:
            out["values"][arm].append(call(fn, arm, seed))
        except Exception:
            out["values"][arm].append(None)
            out["errors"].append({"arm": arm, "seed": seed, "error": traceback.format_exc(limit=3)})
for arm in job["arms"]:
    try:
        out["repeat"][arm] = call(fn, arm, 0)
    except Exception:
        out["repeat"][arm] = None
out["elapsed_s"] = round(time.monotonic() - start, 3)
json.dump(out, open("output.json", "w", encoding="utf-8"))
'''


class CodeRejected(ValueError):
    """The model's experiment code breaks a rule the sandbox must not rely on alone."""


def check_code(source: str) -> None:
    """Refuse code that imports outside the allow-list, touches files or builds code at run time."""
    if len(source) > MAX_CODE_CHARS:
        raise CodeRejected(f"experiment.py is longer than {MAX_CODE_CHARS} characters")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise CodeRejected(f"syntax error: {exc}") from exc
    has_run = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check_module(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise CodeRejected("relative imports are not allowed")
            _check_module(node.module or "")
        elif isinstance(node, ast.Name) and node.id in _BANNED_NAMES:
            raise CodeRejected(f"{node.id} is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr not in (
            "__init__", "__name__", "__class__", "__len__", "__iter__", "__next__", "__repr__",
        ):  # fmt: skip
            raise CodeRejected(f"attribute {node.attr} is not allowed")
        elif isinstance(node, ast.FunctionDef) and node.name == "run" and node in tree.body:
            has_run = len(node.args.args) == 2
    if not has_run:
        raise CodeRejected("experiment.py must define run(arm, seed) at module level")


def _check_module(name: str) -> None:
    root = name.split(".")[0]
    if root not in ALLOWED_IMPORTS:
        raise CodeRejected(f"import of {name} is not allowed")


def job_file(seeds: int, per_seed_budget_s: float) -> str:
    return json.dumps(
        {"arms": list(ARMS), "seeds": int(seeds), "per_seed_budget_s": float(per_seed_budget_s)}
    )


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

"""Test doubles for stage 2: a scripted model and canned sandbox answers."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from idea2hypothesis.experiment.sandbox import ExecResult
from idea2hypothesis.llm.models import ChatMessage, LLMResponse

FIXTURE_HYPOTHESIS: dict[str, Any] = {
    "id": "H1",
    "statement": "Under matched asynchronous training, staleness-aware aggregation reduces the "
    "wall-clock time to a validation target relative to staleness-agnostic aggregation.",
    "gap_id": "G1",
    "sub_question_ids": ["SQ1"],
    "evidence_refs": ["C1"],
    "exposure": "staleness-aware aggregation",
    "outcome": "wall-clock time to target",
    "estimand": "difference in mean time to target",
    "method": "simulation",
    "conditions": "heterogeneous clients",
    "prediction": "< 0",
    "falsification_criteria": "The hypothesis is wrong if the time difference is not below 0.",
    "limitations": "toy model",
    "rationale": "stale updates hurt",
    "novelty": "new",
    "risk": "low",
}

FIXTURE_PLAN = {
    "simulable": True,
    "simulable_reason": "it is about an algorithm's behaviour under stated conditions",
    "metric": "rounds to reach the target",
    "unit": "rounds",
    "baseline": "constant mixing weight",
    "treatment": "mixing weight that decays with staleness",
    "setting": "a toy quadratic objective with random delays",
    "seeds": 8,
    "per_seed_budget_s": 2,
}

#: The treatment converges faster on every seed (deterministic per seed).
GOOD_CODE = """
import random

PARAMS = {
    "baseline": {"value": 100, "unit": "rounds", "provenance": "assumed",
                 "rationale": "Nominal baseline duration for the fixture."},
    "spread": {"value": 10, "unit": "rounds", "provenance": "assumed",
               "rationale": "Range of variation across seeds."},
    "reduction": {"value": 20, "unit": "rounds", "provenance": "assumed",
                  "rationale": "Fixed treatment difference for testing the analysis."},
}

def run(arm, seed):
    rng = random.Random(seed)
    base = PARAMS["baseline"]["value"] + rng.random() * PARAMS["spread"]["value"]
    return base - PARAMS["reduction"]["value"] if arm == "treatment" else base
"""

#: Fails at import, so the harness writes no values.
BROKEN_CODE = """
import random

def run(arm, seed):
    return undefined_name + 1
"""


def fenced(code: str) -> str:
    return f"```python\n{code}\n```"


@dataclass
class FixtureExperimentLLM:
    """Answers the plan prompt with ``plan`` and code prompts with ``codes`` in order."""

    plan: dict[str, Any] = field(default_factory=lambda: dict(FIXTURE_PLAN))
    codes: list[str] = field(default_factory=lambda: [GOOD_CODE])
    prompts: list[str] = field(default_factory=list)

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        system: str | None = None,
        json_mode: bool = False,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        user = "\n".join(m.content for m in messages)
        self.prompts.append(user)
        if json_mode:
            text = json.dumps(self.plan)
        else:
            text = fenced(self.codes.pop(0) if len(self.codes) > 1 else self.codes[0])
        return LLMResponse(text=text, model="fixture", prompt_tokens=10, completion_tokens=10)


@dataclass
class FixtureSandbox:
    """Returns canned results in order; records what it was asked to run."""

    results: list[ExecResult]
    calls: list[dict[str, str]] = field(default_factory=list)

    async def run(self, files: dict[str, str], *, entry: str, timeout_s: int) -> ExecResult:
        self.calls.append(files)
        return self.results.pop(0)

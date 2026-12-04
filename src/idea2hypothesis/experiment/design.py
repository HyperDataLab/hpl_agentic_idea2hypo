"""The model's two jobs in stage 2: plan the test and write (or repair) ``experiment.py``."""

from __future__ import annotations

import hashlib
import json
import re
from importlib import resources
from typing import Any

import yaml

from idea2hypothesis.experiment.analysis import zone_from_prediction
from idea2hypothesis.llm.models import ChatMessage, LLMPort, LLMResponse
from idea2hypothesis.llm.parsing import extract_json_object

PLAN_ATTEMPTS = 2
_CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


class NotSimulable(ValueError):
    """The plan says this hypothesis cannot be tested honestly by a simulation."""


class DesignInvalid(ValueError):
    """The model's plan or code could not be used."""


def _prompts() -> dict[str, Any]:
    text = (resources.files("idea2hypothesis.prompts") / "experiment.yaml").read_text("utf-8")
    return yaml.safe_load(text)


def render(key: str, **values: Any) -> tuple[str, str]:
    entry = _prompts()[key]

    def fill(template: str) -> str:
        def sub(match: re.Match[str]) -> str:
            name = match.group(1)
            if name not in values:
                raise KeyError(f"prompt {key} needs {name}")
            return str(values[name])

        return re.sub(r"\{\{(\w+)\}\}", sub, template)

    return fill(entry["system"]), fill(entry["user"])


async def _ask(llm: LLMPort, key: str, *, json_mode: bool, **values: Any) -> LLMResponse:
    system, user = render(key, **values)
    return await llm.chat(
        [ChatMessage.user(user)], system=system, json_mode=json_mode, max_tokens=6000
    )


def _text(value: Any, field: str, limit: int = 600) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DesignInvalid(f"plan field {field} is missing")
    return value.strip()[:limit]


def plan_hash(plan: dict[str, Any]) -> str:
    body = {k: v for k, v in plan.items() if k != "plan_hash"}
    raw = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def build_plan(
    raw: dict[str, Any], hypothesis: dict[str, Any], parent_run_id: str
) -> dict[str, Any]:
    """Validate the model's answer and add what only code may set (zone, labels, hash)."""
    if raw.get("simulable") is not True:
        reason = str(raw.get("simulable_reason") or "the plan gives no reason").strip()
        raise NotSimulable(reason[:600])
    try:
        seeds = int(raw.get("seeds"))
        budget = float(raw.get("per_seed_budget_s"))
    except (TypeError, ValueError) as exc:
        raise DesignInvalid("seeds and per_seed_budget_s must be numbers") from exc
    hid = str(hypothesis["id"])
    plan: dict[str, Any] = {
        "schema_version": 1,
        "hypothesis_id": hid,
        "parent_run_id": parent_run_id,
        "report_key": f"{hid}.treatment_minus_baseline",
        "metric": _text(raw.get("metric"), "metric", 300),
        "unit": _text(raw.get("unit"), "unit", 40),
        "arms": {
            "baseline": _text(raw.get("baseline"), "baseline"),
            "treatment": _text(raw.get("treatment"), "treatment"),
        },
        "estimand": "mean over seeds of (treatment − baseline)",
        "prediction": hypothesis["prediction"],
        "zone": zone_from_prediction(hypothesis["prediction"]),
        "falsification_text": str(hypothesis.get("falsification_criteria") or ""),
        "setting": _text(raw.get("setting"), "setting", 1200),
        "seeds": max(5, min(30, seeds)),
        "per_seed_budget_s": max(1.0, min(8.0, budget)),
        "simulable": True,
        "simulable_reason": _text(raw.get("simulable_reason"), "simulable_reason"),
        "data_origin": "synthetic",
        "claim_scope": "simulation_only",
    }
    plan["plan_hash"] = plan_hash(plan)
    return plan


def _hypothesis_values(topic: str, h: dict[str, Any]) -> dict[str, Any]:
    return {
        "topic": topic,
        "hypothesis_id": h["id"],
        "statement": h["statement"],
        "exposure": h.get("exposure") or "",
        "outcome": h.get("outcome") or "",
        "estimand": h.get("estimand") or "",
        "method": h.get("method") or "",
        "conditions": h.get("conditions") or "",
        "prediction": h["prediction"],
        "falsification": h.get("falsification_criteria") or "",
    }


async def ask_plan(
    llm: LLMPort, topic: str, hypothesis: dict[str, Any], parent_run_id: str
) -> tuple[dict[str, Any], list[LLMResponse]]:
    """The locked-to-be plan; raises :class:`NotSimulable` or :class:`DesignInvalid`."""
    responses: list[LLMResponse] = []
    error: Exception | None = None
    for _ in range(PLAN_ATTEMPTS):
        response = await _ask(
            llm, "experiment_plan", json_mode=True, **_hypothesis_values(topic, hypothesis)
        )
        responses.append(response)
        try:
            return build_plan(extract_json_object(response.text), hypothesis, parent_run_id), (
                responses
            )
        except NotSimulable:
            raise
        except (ValueError, DesignInvalid) as exc:
            error = exc
    raise DesignInvalid(f"the plan stayed invalid: {error}")


def extract_code(text: str) -> str:
    blocks = _CODE_RE.findall(text)
    code = max(blocks, key=len) if blocks else text
    code = code.strip()
    if "def run" not in code:
        raise DesignInvalid("the answer holds no run(arm, seed) function")
    return code + "\n"


def _plan_values(plan: dict[str, Any], statement: str) -> dict[str, Any]:
    return {
        "hypothesis_id": plan["hypothesis_id"],
        "statement": statement,
        "metric": plan["metric"],
        "unit": plan["unit"],
        "baseline": plan["arms"]["baseline"],
        "treatment": plan["arms"]["treatment"],
        "setting": plan["setting"],
        "per_seed_budget_s": plan["per_seed_budget_s"],
    }


async def write_code(
    llm: LLMPort, plan: dict[str, Any], statement: str, sources: list[str] | None = None
) -> tuple[str, LLMResponse]:
    # PARAMS may cite only these ids; the evidence pack rejects any other ``cited:`` id.
    known = ", ".join(sources or []) or "none"
    response = await _ask(
        llm, "experiment_code", json_mode=False, sources=known, **_plan_values(plan, statement)
    )
    return extract_code(response.text), response


async def repair_code(
    llm: LLMPort, plan: dict[str, Any], code: str, problem: str
) -> tuple[str, LLMResponse]:
    response = await _ask(
        llm,
        "experiment_repair",
        json_mode=False,
        per_seed_budget_s=plan["per_seed_budget_s"],
        problem=problem[-3000:],
        code=code,
    )
    return extract_code(response.text), response

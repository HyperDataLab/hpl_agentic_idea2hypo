"""Version 1 of the evidence pack shared with research-writer."""

from __future__ import annotations

import ast
import json
import re
import statistics
from collections.abc import Sequence
from typing import Any

from idea2hypothesis.experiment import analysis
from idea2hypothesis.experiment.harness import ARMS, sha256

_PROVENANCE = re.compile(r"assumed|calibrated|cited:\S+")
_LABEL_WORDS = {
    analysis.CONSISTENT: "{s} is consistent with {h} in simulation",
    analysis.CONTRADICTED: "{s} contradicts {h} in simulation",
    analysis.INCONCLUSIVE: "{s} is inconclusive for {h}",
    analysis.FAILED: "The experiment failed",
}
_FORBIDDEN = (
    ("X1.real_systems", "Do not generalise the simulation result to real systems or real data."),
    ("X2.causal_real_world", "Do not make causal claims about the real world."),
    (
        "X3.strong_verbs",
        'Do not describe a simulation result with "supported", "proves" or "demonstrates".',
    ),
)


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4g}"


def verdict_statement(plan: dict[str, Any], result: dict[str, Any], subject: str = "This") -> str:
    """The verdict as a sentence; ``subject`` lets a claim stand alone ("The simulation result")."""
    clause = _LABEL_WORDS[result["verdict"]].format(h=plan["hypothesis_id"], s=subject)
    return f"{clause} ({result['verdict_rule']})."


def _param(name: Any, entry: Any) -> dict[str, Any]:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("the parameter name must be a non-empty string")
    if not isinstance(entry, dict) or not {"value", "provenance", "rationale"} <= entry.keys():
        raise ValueError("expected a dictionary with value, provenance and rationale")
    if entry.keys() - {"value", "unit", "provenance", "rationale"}:
        raise ValueError("unrecognised parameter fields")
    provenance, rationale, unit = entry["provenance"], entry["rationale"], entry.get("unit")
    if not isinstance(provenance, str) or not _PROVENANCE.fullmatch(provenance):
        raise ValueError("provenance must be assumed, calibrated or cited:<id>")
    if not isinstance(rationale, str) or not rationale.strip() or len(rationale.splitlines()) != 1:
        raise ValueError("rationale must be one non-empty line")
    if unit is not None and not isinstance(unit, str):
        raise ValueError("unit must be a string or null")
    value = entry["value"]
    # Python literals also include tuples, sets, bytes and non-string dictionary keys.
    if json.loads(json.dumps(value, allow_nan=False)) != value:
        raise ValueError("value must be a JSON literal")
    return {
        "name": name,
        "value": value,
        "unit": unit,
        "provenance": provenance,
        "rationale": rationale,
    }


def _changes_params(tree: ast.Module, declaration: ast.AST) -> bool:
    """Whether the code rebinds or mutates PARAMS anywhere besides its one declaration."""
    own = {id(t) for t in ast.walk(declaration)}  # the declaration's own target and value
    for node in ast.walk(tree):
        if id(node) in own:
            continue
        if (
            isinstance(node, ast.Name)
            and node.id == "PARAMS"
            and not isinstance(node.ctx, ast.Load)
        ):
            return True
        if isinstance(node, (ast.Subscript, ast.Attribute)) and not isinstance(node.ctx, ast.Load):
            root = node.value
            while isinstance(root, (ast.Subscript, ast.Attribute)):
                root = root.value
            if isinstance(root, ast.Name) and root.id == "PARAMS":
                return True
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "PARAMS"
            and node.func.attr in {"update", "pop", "popitem", "setdefault", "clear", "__setitem__"}
        ):
            return True
        if isinstance(node, (ast.Global, ast.Nonlocal)) and "PARAMS" in node.names:
            return True
    return False


def read_params(
    code: str, known_sources: set[str] | None = None
) -> tuple[list[dict[str, Any]], str, list[str]]:
    """Read one module-level PARAMS dictionary without importing the experiment.

    ``declared`` means the generated code declared its parameters; nothing checks that ``run`` uses
    them as declared. A ``cited:<id>`` must name one of ``known_sources`` (when given).
    """
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError) as exc:
        return [], "invalid", [f"Could not parse experiment.py: {exc}"]
    statements = [
        node
        for node in tree.body
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and any(
            isinstance(t, ast.Name) and t.id == "PARAMS"
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target])
        )
    ]
    if not statements:
        return [], "missing", []
    declaration = statements[0].value
    if len(statements) != 1 or not isinstance(declaration, ast.Dict):
        return [], "invalid", ["PARAMS must be assigned one dictionary literal."]
    if _changes_params(tree, statements[0]):
        return [], "invalid", ["PARAMS is changed after its declaration."]
    if not declaration.keys:
        return [], "missing", []
    entries: list[tuple[str, dict[str, Any]]] = []
    issues = []
    for index, (key, entry) in enumerate(zip(declaration.keys, declaration.values, strict=True), 1):
        label = f"entry {index}"
        try:
            if key is None:
                raise ValueError("** unpacking is not a literal")
            name = ast.literal_eval(key)
            label = repr(name)
            item = _param(name, ast.literal_eval(entry))
            cited = item["provenance"].removeprefix("cited:")
            if (
                known_sources is not None
                and cited != item["provenance"]
                and cited not in known_sources
            ):
                raise ValueError(f"cited source {cited!r} is not a card of the hypothesis")
            entries.append((name, item))
        except (ValueError, TypeError, SyntaxError, RecursionError) as exc:
            issues.append(f"PARAMS {label}: {exc}")
    names = [name for name, _ in entries]
    # Python keeps the last of two equal keys; neither copy is trustworthy here.
    duplicates = {name for name in names if names.count(name) > 1}
    issues.extend(f"PARAMS {name!r}: duplicate parameter name" for name in sorted(duplicates))
    params = [item for name, item in entries if name not in duplicates]
    return params, "invalid" if issues else "declared", issues


def _references(hypothesis: dict[str, Any], cards: Sequence[dict[str, Any]]) -> list[dict]:
    by_id = {
        c[key]: c for c in cards for key in ("paper_id", "card_id") if isinstance(c.get(key), str)
    }
    refs = []
    for ref in hypothesis.get("evidence_refs") or []:
        if not isinstance(ref, str):
            continue
        card = by_id.get(ref, {})
        scope = card.get("evidence_scope")
        refs.append(
            {
                "card_id": card.get("card_id") or ref,
                "cite_key": card.get("cite_key") or None,
                "doi": card.get("doi") or None,
                "abstract_only": scope == "abstract"
                if scope in ("abstract", "full_text")
                else None,
            }
        )
    return refs


def _first_line(text: Any) -> str:
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    return lines[0] if lines else ""


def _last_line(text: Any) -> str:
    """A traceback's last line names the exception; its first is always "Traceback ..."."""
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _known_sources(hypothesis: dict[str, Any], cards: Sequence[dict[str, Any]]) -> set[str]:
    """Ids a PARAMS entry may cite: the hypothesis's evidence and its cards' ids and cite keys."""
    refs = {r for r in hypothesis.get("evidence_refs") or [] if isinstance(r, str)}
    known = set(refs)
    for card in cards:
        ids = {card.get(k) for k in ("card_id", "paper_id")}
        if refs & ids:
            known |= {v for v in (*ids, card.get("cite_key")) if isinstance(v, str) and v}
    return known


def _attempt_outcome(attempt: int, record: dict[str, Any], kept: int) -> dict[str, Any]:
    output = record.get("output") or {}
    paired = len(analysis.paired_differences(output.get("values") or {}))
    base = {"attempt": attempt, "kept": attempt == kept, "paired": paired}
    if record.get("outcome") == "works":
        return {**base, "outcome": "ok", "summary": f"{paired} paired seeds"}
    errors = output.get("errors") or []
    error = _last_line(errors[0].get("error")) if errors and isinstance(errors[0], dict) else ""
    problem = _first_line(record.get("problem")) or "unknown error"
    summary = f"{problem}: {error}" if error and error not in problem else problem
    return {**base, "outcome": "failed", "summary": summary}


def _stats(values: list[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "mean": analysis.mean(values),
        "sd": statistics.stdev(values) if len(values) >= 2 else None,
    }


def _claims(plan: dict[str, Any], result: dict[str, Any]) -> list[dict[str, str]]:
    claims = []
    if result["verdict"] != analysis.FAILED:
        claims.extend(
            [
                (
                    "R1.estimate",
                    f"The mean paired difference (treatment minus baseline) was "
                    f"{fmt(result['estimate'])} {plan['unit']} over {result['n_paired']} "
                    "paired seeds.",
                ),
                (
                    "R1.ci",
                    f"The {fmt(100 * result['ci_level'])}% confidence interval was "
                    f"{fmt(result['ci_low'])} to {fmt(result['ci_high'])} {plan['unit']}.",
                ),
            ]
        )
    claims.extend(
        [
            ("R1.verdict", verdict_statement(plan, result, "The simulation result")),
            ("D1.seeds", f"The plan specified {plan['seeds']} seeds shared by both arms."),
            (
                "D1.arms",
                f"The plan compared the baseline ({plan['arms']['baseline']}) with the "
                f"treatment ({plan['arms']['treatment']}).",
            ),
            ("D1.metric", f"The planned metric was {plan['metric']} ({plan['unit']})."),
        ]
    )
    return [{"id": key, "text": text} for key, text in claims]


def _limitations(result: dict[str, Any], params_status: str) -> list[dict[str, str]]:
    facts = [("L1.synthetic", "The experiment used synthetic data in a simulation.")]
    if result["n_paired"] < 20:
        facts.append(("L2.few_seeds", f"Only {result['n_paired']} seeds yielded paired values."))
    estimate = result["estimate"]
    if estimate is not None and (
        estimate == 0 or result["ci_high"] - result["ci_low"] > 2 * abs(estimate)
    ):
        facts.append(
            (
                "L3.wide_ci",
                "The estimate was zero or the confidence interval was wider "
                "than twice the magnitude of the estimate.",
            )
        )
    if result["attempts"] > 1:
        facts.append(
            (
                "L4.forking_paths",
                f"The experiment code underwent repairs across {result['attempts']} attempts.",
            )
        )
    if not result["deterministic"]:
        facts.append(
            (
                "L5.not_deterministic",
                "The seed 0 repeat did not confirm reproducibility for both arms.",
            )
        )
    if str(result.get("verdict_rule") or "").startswith("degenerate experiment"):
        facts.append(
            (
                "L7.degenerate",
                "The metric carried no variation across seeds, so the experiment was "
                "uninformative about the hypothesis.",
            )
        )
    if params_status != "declared":
        facts.append(
            (
                "L6.params_unknown",
                "The kept code did not give a complete, valid parameter declaration, so the "
                "provenance of its parameter values is unknown.",
            )
        )
    return [{"id": key, "text": text} for key, text in facts]


def build_evidence_pack(
    *,
    run_id: str,
    plan: dict[str, Any],
    hypothesis: dict[str, Any],
    kept: dict[str, Any],
    code: str,
    outcomes: Sequence[dict[str, Any]],
    result: dict[str, Any],
    cards: Sequence[dict[str, Any]] = (),
    plan_approved_at: str | None = None,
) -> dict[str, Any]:
    """Build the writer contract from the locked design and the recorded execution artifacts."""
    sources = _known_sources(hypothesis, cards)
    params, status, issues = read_params(code, sources)
    output = kept["output"]
    raw = output.get("values") or {}
    values = {arm: raw.get(arm, []) for arm in ARMS}
    pairs = analysis.differences_by_seed(values)
    arms = {}
    for arm in ARMS:
        xs = analysis.finite_arm_values(values, arm)
        arms[arm] = {**_stats(xs), "min": min(xs, default=None), "max": max(xs, default=None)}

    columns = ["arm", "n", "mean", "sd", "min", "max"]
    table = {
        "id": "T1",
        "kind": "descriptives",
        "title": "Simulated outcomes by arm",
        "columns": columns,
        "rows": [[arm, *(arms[arm][k] for k in columns[1:])] for arm in ARMS],
        "caption_facts": [
            f"Each arm summarises finite values in {plan['unit']}.",
            "Standard deviations use the sample denominator.",
        ],
    }
    interval = {key: result[key] for key in ("estimate", "ci_low", "ci_high", "ci_level", "zone")}
    claims = _claims(plan, result)
    figures = [
        {
            "id": "F1",
            "kind": "paired_differences",
            "data": {"seeds": list(pairs), "differences": list(pairs.values())},
            "caption_facts": [
                "Each difference is the treatment value minus the baseline value for the same seed."
            ],
        },
        {
            "id": "F2",
            "kind": "estimate_ci",
            "data": interval,
            "caption_facts": [c["text"] for c in claims if c["id"] in ("R1.estimate", "R1.ci")]
            or ["No paired estimate or confidence interval was available."],
        },
    ]
    return {
        "schema_version": 1,
        "kind": "evidence_pack",
        "identity": {
            "run_id": run_id,
            "parent_run_id": plan.get("parent_run_id") or None,
            "hypothesis_id": plan["hypothesis_id"],
            "report_key": plan["report_key"],
            "plan_hash": plan["plan_hash"],
            "plan_approved_at": plan_approved_at,
            "deviations": [],
        },
        "hypothesis": {
            "statement": hypothesis["statement"],
            "estimand": plan["estimand"],
            "prediction": plan["prediction"].strip().replace("!=", "≠"),
            "falsification_text": plan["falsification_text"],
            "zone": plan["zone"],
        },
        "design": {
            "arms": plan["arms"],
            "setting": plan["setting"],
            "metric": plan["metric"],
            "unit": plan["unit"],
            "seeds": list(range(plan["seeds"])),
            "per_seed_budget_s": plan.get("per_seed_budget_s"),
        },
        "params": params,
        "params_status": status,
        "params_issues": issues,
        "code": {
            "sha256": result["code_sha256"],
            "attempts": kept["attempts"],
            "kept_attempt": kept["attempt"],
            "attempt_outcomes": [
                _attempt_outcome(i, rec, kept["attempt"]) for i, rec in enumerate(outcomes, 1)
            ],
            "python_version": output.get("python_version"),
            "numpy_version": output.get("numpy_version"),
        },
        "results": {
            "arms": arms,
            "paired": _stats(list(pairs.values())),
            **{
                k: result[k]
                for k in (
                    "estimate",
                    "ci_low",
                    "ci_high",
                    "ci_level",
                    "ci_method",
                    "verdict",
                    "verdict_rule",
                    "deterministic",
                )
            },
            "values_sha256": sha256(json.dumps(values, sort_keys=True, separators=(",", ":"))),
        },
        "tables": [table],
        "figures": figures,
        "claims_allowed": claims,
        "claims_forbidden": [{"id": key, "text": text} for key, text in _FORBIDDEN],
        "limitations_seed": _limitations(result, status),
        "evidence_refs": _references(hypothesis, cards),
        "data_origin": result["data_origin"],
        "claim_scope": result["claim_scope"],
    }

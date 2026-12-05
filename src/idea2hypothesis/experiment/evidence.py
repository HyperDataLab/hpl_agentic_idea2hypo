"""Version 1 of the evidence pack shared with research-writer."""

from __future__ import annotations

import ast
import json
import re
import statistics
from collections.abc import Sequence
from typing import Any

from idea2hypothesis.experiment import analysis
from idea2hypothesis.experiment.external import Outcomes, Upload, digest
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
    paired, planned = result["n_paired"], result.get("n_seeds")
    if isinstance(planned, int) and paired < planned:
        facts.append(
            ("L2.few_seeds", f"Only {paired} of the {planned} planned seeds yielded paired values.")
        )
    elif paired < 20:
        facts.append(("L2.few_seeds", f"The experiment used {paired} paired seeds."))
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


def _external_units(plan: dict[str, Any], outcome: Outcomes) -> str:
    if plan["design"] == "paired":
        return f"{outcome.n_total} paired units" if outcome.n_total is not None else "paired units"
    if outcome.arms:
        n, m = (outcome.arms[a]["n"] for a in ARMS)
        return f"{n} and {m} observations"
    if outcome.n_total is not None:
        return f"{outcome.n_total} observations total"
    return "independent observations"


def _external_claims(plan: dict[str, Any], outcome: Outcomes) -> list[dict[str, str]]:
    synthetic = plan["data_origin"] == "synthetic"
    units = _external_units(plan, outcome)
    if plan["design"] == "paired":
        comparison = "mean paired difference"
        if outcome.n_total is not None:
            comparison += f" over {outcome.n_total} units"
    else:
        comparison = f"difference in means ({units})"
    if plan.get("comparison_label"):
        comparison = f"contrast ‘{plan['comparison_label']}’"
    else:
        comparison += ", treatment minus baseline,"
    attribution = ", as reported by the authors" if outcome.source == "author_reported" else ""
    unit = plan["unit"]
    label = {
        analysis.CONSISTENT: "is consistent with",
        analysis.CONTRADICTED: "contradicts",
        analysis.INCONCLUSIVE: "is inconclusive for",
        "supported": "supports",
        "not_supported": "does not support",
    }[outcome.verdict]
    scope = "in simulation" if synthetic else "on the described data"
    facts = [
        (
            "R1.estimate",
            f"The {comparison} was {fmt(outcome.estimate)} {unit}{attribution}.",
        ),
        (
            "R1.ci",
            f"The {fmt(outcome.ci_level * 100)}% confidence interval was "
            f"{fmt(outcome.ci_low)} to {fmt(outcome.ci_high)} {unit}."
            if outcome.ci_level is not None
            else "No confidence interval is available.",
        ),
        (
            "R1.verdict",
            f"The uploaded result {label} {plan['hypothesis_id']} {scope} "
            f"({outcome.verdict_rule}).",
        ),
        ("D1.units", f"The {plan['design']} design used {units}."),
        (
            "D1.arms",
            f"The experiment compared the baseline ({plan['arms']['baseline']}) "
            f"with the treatment ({plan['arms']['treatment']}).",
        ),
        ("D1.metric", f"The metric was {plan['metric']} ({unit})."),
    ]
    return [{"id": key, "text": text} for key, text in facts]


def _external_limitations(plan: dict[str, Any], outcome: Outcomes) -> list[dict[str, str]]:
    facts = []
    if plan["data_origin"] == "synthetic":
        facts.append(("L1.synthetic", "The experiment used synthetic data in a simulation."))
    if (outcome.n_min is not None and outcome.n_min < 20) or (
        plan["design"] == "independent"
        and outcome.n_min is None
        and outcome.n_total is not None
        and outcome.n_total < 40
    ):
        facts.append(("L2.few_seeds", f"The experiment used {_external_units(plan, outcome)}."))
    wide = (
        outcome.ci_high is not None
        and outcome.ci_low is not None
        and outcome.ci_high - outcome.ci_low > 2 * abs(outcome.estimate)
    )
    if outcome.estimate == 0 or wide:
        facts.append(
            (
                "L3.wide_ci",
                "The estimate was zero or the confidence interval was wider "
                "than twice the magnitude of the estimate.",
            )
        )
    if outcome.verdict_rule.startswith(analysis.DEGENERATE):
        explanation = outcome.verdict_rule.removeprefix("degenerate experiment: ").capitalize()
        facts.append(("L7.degenerate", f"{explanation}."))
    if outcome.source == "author_reported":
        facts.append(
            (
                "L8.author_reported",
                "The platform did not recompute these statistics from raw values.",
            )
        )
    facts.append(
        (
            "L9.external_run",
            "The experiment ran outside the platform. "
            "The platform did not check the code, the data or the analysis pipeline beyond "
            "the uploaded values.",
        )
    )
    return [{"id": key, "text": text} for key, text in facts]


def build_external_evidence_pack(
    *,
    run_id: str,
    plan: dict[str, Any],
    upload: Upload | None = None,
    hypothesis: dict[str, Any] | None = None,
    outcome: Outcomes,
    result: dict[str, Any],
    uploaded_figures: list[dict[str, str]],
    cards: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Build evidence from the uploaded observations or the authors' statistics."""
    if hypothesis is None:
        if upload is None:
            raise ValueError("the evidence pack needs a hypothesis")
        hypothesis = upload.hypothesis
    claims = _external_claims(plan, outcome)
    tables = []
    if outcome.arms:
        columns = ["arm", "n", "mean", "sd", "min", "max"]
        tables.append(
            {
                "id": "T1",
                "kind": "descriptives",
                "title": "External outcomes by arm",
                "columns": columns,
                "rows": [[a, *(outcome.arms[a][k] for k in columns[1:])] for a in ARMS],
                "caption_facts": [f"The arm outcomes are measured in {plan['unit']}."],
            }
        )
    figures = []
    paired = None
    if outcome.differences is not None:
        paired = {
            "n": len(outcome.differences),
            "mean": outcome.estimate,
            "sd": statistics.stdev(outcome.differences) if len(outcome.differences) > 1 else None,
        }
        figures.append(
            {
                "id": "F1",
                "kind": "paired_differences",
                "data": {"seeds": outcome.units, "differences": outcome.differences},
                "caption_facts": ["Each difference is treatment minus baseline for the same unit."],
            }
        )
    if outcome.ci_level is not None:
        figures.append(
            {
                "id": "F2",
                "kind": "estimate_ci",
                "data": {
                    k: result[k] for k in ("estimate", "ci_low", "ci_high", "ci_level", "zone")
                },
                "caption_facts": [c["text"] for c in claims[:2]],
            }
        )
    forbidden = (
        _FORBIDDEN
        if plan["data_origin"] == "synthetic"
        else (
            ("X1.real_systems", "Do not generalise beyond the described data and population."),
            (
                "X2.causal_real_world",
                "Do not make causal real-world claims beyond what the design supports.",
            ),
            ("X3.strong_verbs", 'Do not use "proves", "demonstrates" or "confirms".'),
        )
    )
    return {
        "schema_version": 1,
        "kind": "evidence_pack",
        "identity": {
            "run_id": run_id,
            **{k: plan[k] for k in ("parent_run_id", "hypothesis_id", "report_key", "plan_hash")},
            "plan_approved_at": None,
            "deviations": [],
        },
        "hypothesis": {
            "statement": hypothesis["statement"],
            **{k: plan[k] for k in ("estimand", "prediction", "falsification_text", "zone")},
        },
        "design": {
            **{k: plan[k] for k in ("arms", "setting", "metric", "unit", "per_seed_budget_s")},
            "seeds": outcome.units,
            "design": plan["design"],
        },
        "params": [],
        "params_status": "not_applicable",
        "params_issues": [],
        "code": {"url": plan["code_url"], "tool": plan["tool"]}
        if plan["code_url"] or plan["tool"]
        else None,
        "results": {
            "arms": outcome.arms,
            "paired": paired,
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
            "values_sha256": digest(upload.data["values"])
            if upload and "values" in upload.data
            else None,
        },
        "tables": tables,
        "figures": figures,
        "uploaded_figures": uploaded_figures,
        "claims_allowed": claims,
        "claims_forbidden": [{"id": key, "text": text} for key, text in forbidden],
        "limitations_seed": _external_limitations(plan, outcome),
        "evidence_refs": _references(hypothesis, cards),
        **{
            k: plan[k]
            for k in (
                "data_origin",
                "claim_scope",
                "dataset_description",
                "method_description",
                "code_url",
                "tool",
            )
        },
        "source": result["source"],
    }


def render_external_markdown(plan: dict[str, Any], pack: dict[str, Any]) -> str:
    claims = [claim["text"] for claim in pack["claims_allowed"]]
    limitations = [f"- {item['text']}" for item in pack["limitations_seed"]]
    return "\n".join(
        [
            f"# Uploaded experiment result · {plan['hypothesis_id']}",
            "",
            "The authors uploaded these results from an experiment run outside the platform.",
            "",
            *claims[:3],
            "",
            *[f"- {claim}" for claim in claims[3:]],
            "",
            f"**Dataset** · {plan['dataset_description']}",
            "",
            f"**Method** · {plan['method_description']}",
            "",
            f"**Interval method** · {pack['results']['ci_method']}",
            "",
            f"**Plan hash** · `{plan['plan_hash']}`",
            "",
            "## Limitations",
            "",
            *limitations,
            "",
        ]
    )

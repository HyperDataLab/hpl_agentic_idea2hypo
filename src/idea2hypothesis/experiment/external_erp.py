"""Convert simple uploads and interpret confirmatory comparisons from ERP v1."""

from __future__ import annotations

import math
import statistics
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlsplit

from idea2hypothesis.experiment import analysis, external
from idea2hypothesis.experiment.erp import ERP_SCHEMA, check_erp, shape_errors
from idea2hypothesis.experiment.harness import ARMS

_CI = ("estimate", "ci_low", "ci_high", "ci_level")
BOOTSTRAP_SUFFIX = f", {analysis.BOOTSTRAP_RESAMPLES} resamples, seed 0"
MAX_BOOTSTRAP_VALUES = 2_000


def _interval_method(paired: bool, n: int) -> str:
    if n > MAX_BOOTSTRAP_VALUES:
        return "paired Student t interval" if paired else "Welch t interval"
    estimand = "paired differences" if paired else "the difference in means"
    return f"percentile bootstrap of {estimand}" + BOOTSTRAP_SUFFIX


def convert_simple(upload: external.Upload, erp_id: str, generated_at: str) -> dict:
    """Represent the simple contract in ERP, keeping unreported metadata empty."""
    data, h = upload.data, upload.hypothesis
    hypothesis_id = h.get("id", "H1")
    prediction = h["prediction"].strip().replace("!=", "≠")
    direction = "less" if prediction == "< 0" else "greater"
    paired = data["design"] == "paired"
    estimand = (
        "mean over units of (treatment − baseline)"
        if paired
        else "difference in means (treatment − baseline)"
    )
    records = _simple_records(data)
    comparison = _simple_comparison(data, records["runs"])
    spec = {
        "ees_id": f"{erp_id}.spec",
        "version": 1,
        "document_artifact_id": None,
        "title": h["statement"],
        "question": h["statement"],
        "objective": "",
        "population": "",
        "claim_kind": "descriptive",
        "assurance_target": "E1",
        "classification": {
            "objectives": ["comparison"],
            "methods": ["simulation"] if data["data_origin"] == "synthetic" else [],
            "strategy": "confirmatory",
            "result_kinds": ["empirical_finding"],
            "templates": [],
        },
        "units": [
            {
                "unit_id": "U1",
                "name": "paired unit" if paired else "observation",
                "definition": "",
                "nested_in": None,
            }
        ],
        "factors": [],
        "inputs": [],
        "treatments": [
            {
                "treatment_id": arm,
                "name": data["arms"][arm],
                "role": "baseline" if arm == "baseline" else "proposed",
                "model": "",
                "inputs": [],
                "grid": {},
            }
            for arm in ARMS
        ],
        "metrics": [
            {
                "metric_id": "M1",
                "name": data["metric"],
                "definition": "",
                "unit": data["unit"],
                "direction": "lower" if direction == "less" else "higher",
                "aggregation": "mean",
                "granularity": "unit",
                "primary": True,
                "valid_min": None,
                "valid_max": None,
            }
        ],
        "hypotheses": [
            {
                "hypothesis_id": hypothesis_id,
                "statement": h["statement"],
                "priority": "primary",
                "status": "planned",
                "reason": None,
                "metric_ids": ["M1"],
            }
        ],
        "analyses": [
            {
                "analysis_id": "A1",
                "analysis_class": "confirmatory",
                "hypothesis_ids": [hypothesis_id],
                "metric_id": "M1",
                "estimand": estimand,
                "comparison": data["design"],
                "method": data["method_description"],
                "interval": comparison["method"],
                "unit_of_analysis": "unit",
                "multiplicity": None,
                "failure_policy": "",
                "decision": None
                if prediction == "≠ 0"
                else {
                    "null_value": 0,
                    "direction": direction,
                    "min_effect": None,
                },
            }
        ],
        "decision_rule": h["falsification_criteria"],
        "exclusion_rule": "",
        "prior_knowledge": [],
    }
    spec["sha256"] = external.digest(spec)
    design = {
        "matrix_id": f"{erp_id}.matrix",
        "ees_version": 1,
        "generation_mode": "full",
        "jobs": records["jobs"],
        "randomization": {
            "method": "",
            "seeds": _seeds(records["jobs"]),
            "splits": [],
        },
    }
    design["sha256"] = external.digest(design)
    summary = data.get("summary", {})
    source = {
        "data_id": "DATA1",
        "name": data["dataset_description"],
        "version": "",
        "uri": "",
        "sha256": "",
        "license": "",
        "citation": "",
        "personal_data": False,
        "rows": sum(len(data.get("values", {}).get(arm, [])) for arm in ARMS),
        "columns": 0,
        "classes": {},
        "facts": {},
    }
    artifacts = []
    if code_url := data.get("code_url"):
        artifacts.append(
            {
                "artifact_id": "CODE1",
                "kind": "other",
                "uri": code_url,
                "sha256": "",
                "size_bytes": 0,
                "media_type": "",
                "run_id": None,
                "deviation_id": None,
                "access": "open",
                "included": False,
                "withheld_reason": "Only a code URL was supplied",
                "checksum_verified": False,
            }
        )
    return {
        "schema": ERP_SCHEMA,
        "erp_id": erp_id,
        "version": 1,
        "supersedes_version": None,
        "status": "partial",
        "generated_at": generated_at,
        "generated_by": "idea2hypothesis",
        "conventions": {"timezone": "UTC", "notes": []},
        "protocol": {"specification": spec, "lock": None, "amendments": [], "deviations": []},
        "design": design,
        "execution": {
            "started_at": "",
            "runs": records["runs"],
            "attempts": records["attempts"],
            "resource_usage": [],
        },
        "results": {
            "observations": records["observations"],
            "descriptives": _simple_descriptives(summary, records["runs"]),
            "comparisons": [comparison],
            "checks": [],
            "flags": [],
            "failures": [],
            "added_analyses": [],
        },
        "artifacts": artifacts,
        "figures": [],
        "provenance": {"data": [source], "code": [], "environments": []},
        "quality": {
            "gates": [],
            "assurance": {"target": "E1", "achieved": None, "unmet": [], "conditions": []},
            "validation": {
                "missing_items": [],
                "checksum_failures": [],
                "warnings": [
                    "Converted from the simple external results upload contract v1.",
                ],
            },
        },
    }


def _simple_records(data: dict) -> dict[str, list[dict]]:
    records: dict[str, list[dict]] = {k: [] for k in ("jobs", "runs", "attempts", "observations")}
    values = data.get("values")
    for arm in ARMS:
        # A summary identifies the two arms but supplies no individual run records.
        for i, value in enumerate(values[arm] if values else [None]):
            identifier = f"{arm[0]}{i}"
            seed = (
                None if value is None else i if data["design"] == "paired" else len(records["jobs"])
            )
            records["jobs"].append(
                {
                    "job_id": identifier,
                    "treatment_id": arm,
                    "levels": {},
                    "seed": seed,
                    "split_id": None,
                }
            )
            records["runs"].append(
                {
                    "run_id": identifier,
                    "job_id": identifier,
                    "ees_version": 1,
                    "phase": "confirmatory",
                    "status": "completed",
                    "status_reason": None,
                }
            )
            if value is not None:
                attempt = f"{identifier}.0"
                records["attempts"].append(
                    {
                        "attempt_id": attempt,
                        "run_id": identifier,
                        "retry_index": 0,
                        "exit_reason": "succeeded",
                        "environment_id": None,
                        "worker": None,
                    }
                )
                records["observations"].append(
                    {
                        "observation_id": f"{identifier}.M1",
                        "run_id": identifier,
                        "attempt_id": attempt,
                        "metric_id": "M1",
                        "status": "recorded",
                        "value": value,
                    }
                )
    return records


def _simple_comparison(data: dict, runs: list[dict]) -> dict:
    values, summary = data.get("values"), data.get("summary", {})
    low = high = level = differences = None
    method = "reported by the authors"
    if values:
        base, treat = (values[a] for a in ARMS)
        if data["design"] == "paired":
            differences = [t - b for b, t in zip(base, treat, strict=True)]
            estimate = statistics.mean(differences)
            method = _interval_method(True, len(differences))
        else:
            estimate = statistics.mean(treat) - statistics.mean(base)
            method = _interval_method(False, max(len(base), len(treat)))
    elif "estimate" in summary:
        estimate, low, high, level = (summary[k] for k in _CI)
    else:
        base, treat = (summary[a] for a in ARMS)
        estimate = treat["mean"] - base["mean"]
        low, high = external.welch_interval(base, treat)
        level, method = analysis.CI_LEVEL, "Welch t interval from reported n, mean and sd"
    if not all(v is None or math.isfinite(v) for v in (estimate, low, high, level)):
        raise ValueError("statistics exceed numeric range")
    return {
        "comparison_id": "C1",
        "analysis_id": "A1",
        "role": "primary",
        "label": "Treatment minus baseline",
        "metric_id": "M1",
        "target_treatment_id": "treatment",
        "control_treatment_id": "baseline",
        "run_ids": [r["run_id"] for r in runs],
        "excluded": [],
        "estimate": estimate,
        "ci_low": low,
        "ci_high": high,
        "ci_level": level,
        "method": method,
        "per_seed": differences,
        "note": None,
    }


def _simple_descriptives(summary: dict, runs: list[dict]) -> list[dict]:
    if "estimate" in summary:
        fields = [("total.n", summary["n"], "count", runs)] if "n" in summary else []
    else:
        fields = [
            (f"{arm}.{k}", summary[arm][k], "count" if k == "n" else "", [runs[i]])
            for i, arm in enumerate(ARMS)
            if arm in summary
            for k in ("n", "mean", "sd")
        ]
    return [
        {
            "descriptive_id": name,
            "analysis_id": "A1",
            "metric_id": "M1",
            "label": name,
            "value": value,
            "n": None,
            "unit": unit,
            "run_ids": [r["run_id"] for r in records],
        }
        for name, value, unit, records in fields
    ]


def prepare_simple(upload: external.Upload, erp_id: str, generated_at: str) -> dict:
    try:
        return convert_simple(upload, erp_id, generated_at)
    except (ValueError, ArithmeticError) as exc:
        path = "values" if "values" in upload.data else "summary"
        raise external.InvalidUpload(
            [{"field": path, "message": "statistics exceed numeric range"}]
        ) from exc


def _observation_limit_errors(erp: dict) -> list[dict[str, str]]:
    jobs = {j["job_id"]: j["treatment_id"] for j in erp["design"]["jobs"]}
    arms = {r["run_id"]: jobs.get(r["job_id"]) for r in erp["execution"]["runs"]}
    counts = Counter(
        arms[o["run_id"]]
        for o in erp["results"]["observations"]
        if o["status"] == "recorded" and o["run_id"] in arms
    )
    return [
        {
            "field": "results.observations",
            "message": f"arm {arm} must contain at most {external.MAX_VALUES} recorded values",
        }
        for arm, count in counts.items()
        if arm is not None and count > external.MAX_VALUES
    ]


def validate_erp(erp: Any) -> list[tuple[dict, dict, dict]]:
    if errors := shape_errors(erp):
        raise external.InvalidUpload(errors)
    errors = _observation_limit_errors(erp)
    errors.extend(
        {"field": "erp", "message": message} for message in check_erp(erp, external_results=True)
    )
    if erp["status"] == "blocked":
        errors.append({"field": "status", "message": "blocked packages cannot be uploaded"})
    analyses = erp["protocol"]["specification"]["analyses"]
    hypotheses = {h["hypothesis_id"]: h for h in erp["protocol"]["specification"]["hypotheses"]}
    primary = defaultdict(list)
    for i, comparison in enumerate(erp["results"]["comparisons"]):
        field = f"results.comparisons[{i}]"
        if comparison["ci_level"] is not None and not 0 < comparison["ci_level"] < 1:
            errors.append({"field": f"{field}.ci_level", "message": "must be between 0 and 1"})
        if len(comparison["per_seed"] or []) > external.MAX_VALUES:
            errors.append(
                {
                    "field": f"{field}.per_seed",
                    "message": f"must contain at most {external.MAX_VALUES} paired values",
                }
            )
        if comparison["role"] == "primary":
            primary[comparison["analysis_id"]].append((field, comparison))
    selected = []
    for i, plan in enumerate(analyses):
        comparisons = primary[plan["analysis_id"]]
        if plan["analysis_class"] != "confirmatory" or not comparisons:
            continue
        if len(comparisons) > 1:
            errors.append(
                {"field": comparisons[1][0], "message": "analysis has multiple primary comparisons"}
            )
        linked = [
            hypotheses[h]
            for h in dict.fromkeys(plan["hypothesis_ids"])
            if h in hypotheses and hypotheses[h]["status"] == "planned"
        ]
        if linked:
            selected.extend((plan, comparisons[0][1], h) for h in linked)
        else:
            errors.append(
                {
                    "field": f"protocol.specification.analyses[{i}].hypothesis_ids",
                    "message": "confirmatory result must name a planned hypothesis",
                }
            )
    if not selected and not errors:
        errors.append(
            {
                "field": "results.comparisons",
                "message": "provide a confirmatory analysis with a primary comparison",
            }
        )
    if errors:
        raise external.InvalidUpload(errors)
    return selected


def simple_selection(erp: dict) -> tuple[dict, dict, dict]:
    """Select the single comparison constructed from an already validated simple upload."""
    spec = erp["protocol"]["specification"]
    return spec["analyses"][0], erp["results"]["comparisons"][0], spec["hypotheses"][0]


def _seeds(jobs: list[dict]) -> list[float]:
    return list(dict.fromkeys(j["seed"] for j in jobs if j["seed"] is not None))


def _http_url(uri: str) -> bool:
    try:
        parts = urlsplit(uri)
        return parts.scheme in ("http", "https") and bool(parts.hostname) and parts.username is None
    except ValueError:
        return False


def data_origin(erp: dict) -> str:
    sources = erp["provenance"]["data"]
    if any(d["personal_data"] for d in sources):
        return "real"
    if set(erp["protocol"]["specification"]["classification"]["methods"]) == {"simulation"}:
        return "synthetic"
    if sources and all(_http_url(d["uri"]) or d["citation"].strip() for d in sources):
        return "public_dataset"
    return "real"


def _observation_values(erp: dict, comparison: dict, jobs: dict[str, dict]) -> dict:
    retries = {a["attempt_id"]: a["retry_index"] for a in erp["execution"]["attempts"]}
    recorded: dict[str, tuple[float, set[float]]] = {}
    for obs in erp["results"]["observations"]:
        run_id = obs["run_id"]
        if (
            run_id not in jobs
            or obs["metric_id"] != comparison["metric_id"]
            or obs["status"] != "recorded"
        ):
            continue
        index = retries[obs["attempt_id"]]
        if run_id not in recorded or index > recorded[run_id][0]:
            recorded[run_id] = index, {obs["value"]}
        elif index == recorded[run_id][0]:
            recorded[run_id][1].add(obs["value"])
    ids = {
        "baseline": comparison["control_treatment_id"],
        "treatment": comparison["target_treatment_id"],
    }
    if ids["baseline"] == ids["treatment"]:
        return {arm: [] for arm in ARMS}
    return {
        arm: [
            (job, next(iter(recorded[run_id][1])))
            for run_id, job in jobs.items()
            if job["treatment_id"] == ids[arm]
            and run_id in recorded
            and len(recorded[run_id][1]) == 1
        ]
        for arm in ARMS
    }


def _pair(values: dict) -> tuple[list, list, list] | None:
    for key in ("seed", "split_id"):
        base, treat = ({j[key]: v for j, v in values[arm]} for arm in ARMS)
        if (
            base
            and None not in base
            and base.keys() == treat.keys()
            and len(base) == len(values["baseline"])
            and len(treat) == len(values["treatment"])
        ):
            return list(base.values()), [treat[k] for k in base], list(base)
    return None


@dataclass(frozen=True)
class ComparisonResult:
    hypothesis: dict
    analysis: dict
    comparison: dict
    metric: dict
    treatments: dict
    seeds: list[float] | None
    decision: dict
    recomputation: dict | None
    data_origin: str
    design: str
    outcome: external.Outcomes


def _computed_interval(
    arms: dict | None, base: list, treat: list, differences: list | None
) -> tuple[dict, str]:
    level = analysis.CI_LEVEL
    if differences is not None:
        estimate = statistics.mean(differences)
        n = len(differences)
        sd = statistics.stdev(differences) if n > 1 else 0.0
        if not math.isfinite(sd):
            raise ValueError("paired standard deviation exceeds numeric range")
        if n > MAX_BOOTSTRAP_VALUES:
            margin = external.student_t_quantile((1 + level) / 2, n - 1) * (sd / math.sqrt(n))
            low, high = estimate - margin, estimate + margin
        else:
            scaled, scale = external._bootstrap_scale(differences)
            low, high = (bound * scale for bound in analysis.bootstrap_ci(scaled))
    else:
        estimate = arms["treatment"]["mean"] - arms["baseline"]["mean"]
        n = max(len(base), len(treat))
        if n > MAX_BOOTSTRAP_VALUES:
            if min(len(base), len(treat)) < 2:
                low = high = level = None
            else:
                low, high = external.welch_interval(arms["baseline"], arms["treatment"])
        else:
            scaled, scale = external._bootstrap_scale(base + treat)
            low, high = (
                bound * scale
                for bound in external.bootstrap_independent(
                    scaled[: len(base)], scaled[len(base) :]
                )
            )
    method = _interval_method(differences is not None, n)
    return dict(zip(_CI, (estimate, low, high, level), strict=True)), method


def _recomputation(reported: dict, computed: dict, basis: str) -> dict:
    estimate_differs = abs(computed["estimate"] - reported["estimate"]) > (
        1e-6 + 0.01 * abs(reported["estimate"])
    )
    intervals_differ = False
    if reported["ci_low"] is not None and computed["ci_low"] is not None:
        width_tolerance = max(1e-6, 0.05 * reported["ci_high"] - 0.05 * reported["ci_low"])
        intervals_differ = any(
            abs(computed[k] - reported[k]) > width_tolerance for k in ("ci_low", "ci_high")
        )
    mismatch = estimate_differs or intervals_differ
    note = f"Recomputed from {basis}."
    if mismatch:
        note += " The recomputed estimate or interval differs from the reported statistics."
    return {"reported": reported, "computed": computed, "mismatch": mismatch, "note": note}


def _erp_verdict(
    stats: dict,
    decision: dict,
    origin: str,
    degenerate: str | None,
    *,
    paired: bool,
    n_min: int | None,
) -> tuple[str, str]:
    reason = (
        _reported_level_rule(stats["ci_level"])
        or external.small_sample_rule(paired, n_min)
        or degenerate
    )
    if reason:
        return analysis.INCONCLUSIVE, reason
    if stats["ci_low"] is None:
        return analysis.INCONCLUSIVE, "no confidence interval was reported or could be recomputed"
    greater = decision["direction"] == "greater"
    null, minimum = decision["null_value"], decision["min_effect"]
    low, high = stats["ci_low"], stats["ci_high"]
    predicted_side = low > null if greater else high < null
    other_side = high < null if greater else low > null
    distance = stats["estimate"] - null if greater else null - stats["estimate"]
    if predicted_side and (minimum is None or distance >= minimum):
        return (
            analysis.CONSISTENT if origin == "synthetic" else external.SUPPORTED,
            "CI entirely on the predicted side of the null and estimate passes the decision rule",
        )
    if other_side:
        return (
            analysis.CONTRADICTED if origin == "synthetic" else external.NOT_SUPPORTED,
            "CI entirely on the opposite side of the null",
        )
    if predicted_side:
        return analysis.INCONCLUSIVE, "the estimate does not reach the minimum effect"
    return analysis.INCONCLUSIVE, "CI touches or crosses the null value"


def _reported_level_rule(level: float | None) -> str | None:
    if level is not None and level < external.MIN_REPORTED_CI_LEVEL:
        return external.LOW_REPORTED_CI
    return None


def analyse_comparison(
    erp: dict, selection: tuple[dict, dict, dict], simple: external.Upload | None = None
) -> ComparisonResult:
    plan, comparison, hypothesis = selection
    spec = erp["protocol"]["specification"]
    metric = next(m for m in spec["metrics"] if m["metric_id"] == comparison["metric_id"])
    treatments = {t["treatment_id"]: t for t in spec["treatments"]}
    jobs = {}
    if simple is None:
        jobs_by_id = {j["job_id"]: j for j in erp["design"]["jobs"]}
        run_ids = set(comparison["run_ids"])
        jobs = {
            r["run_id"]: jobs_by_id[r["job_id"]]
            for r in erp["execution"]["runs"]
            if r["run_id"] in run_ids
        }
    seeds = None if simple else _seeds(list(jobs.values()))
    direction = "greater" if metric["direction"] == "higher" else "less"
    if simple and analysis.zone_from_prediction(simple.hypothesis["prediction"]) == [0, 0]:
        direction = "two_sided"
    decision = plan["decision"] or {
        "null_value": 0,
        "direction": direction,
        "min_effect": None,
    }
    origin = simple.data["data_origin"] if simple else data_origin(erp)
    try:
        design, outcome, recomputation = _outcome(
            erp, comparison, jobs, seeds, decision, origin, simple
        )
    except (ValueError, ArithmeticError) as exc:
        path = (
            ("values" if "values" in simple.data else "summary")
            if simple
            else "results.comparisons"
        )
        raise external.InvalidUpload(
            [{"field": path, "message": "statistics exceed numeric range"}]
        ) from exc
    return ComparisonResult(
        hypothesis,
        plan,
        comparison,
        metric,
        treatments,
        seeds,
        decision,
        recomputation,
        origin,
        design,
        outcome,
    )


def analyse_selections(
    erp: dict, selections: list[tuple[dict, dict, dict]], simple: external.Upload | None
) -> list[ComparisonResult]:
    results = {}
    outcomes = []
    for selection in selections:
        _, comparison, hypothesis = selection
        identifier = comparison["comparison_id"]
        if identifier not in results:
            results[identifier] = analyse_comparison(erp, selection, simple)
        outcomes.append(replace(results[identifier], hypothesis=hypothesis))
    return outcomes


def _outcome(
    erp: dict,
    comparison: dict,
    jobs: dict,
    seeds: list | None,
    decision: dict,
    origin: str,
    simple: external.Upload | None,
) -> tuple[str, external.Outcomes, dict | None]:
    pairs = units = None
    if simple:
        values = simple.data.get("values", {})
        base, treat = (values.get(arm, []) for arm in ARMS)
        units = values.get("units")
    else:
        values = _observation_values(erp, comparison, jobs)
        pairs = _pair(values)
        base, treat = ([v for _, v in values[a]] for a in ARMS)
        if pairs:
            base, treat, units = pairs
    differences = comparison["per_seed"] or None
    # Component comparisons can define a contrast of effects (such as a subgroup interaction).
    # Aggregate arm observations alone cannot recreate the components of that contrast.
    components = sum(
        c["role"] == "component"
        and all(
            c[key] == comparison[key]
            for key in ("analysis_id", "metric_id", "target_treatment_id", "control_treatment_id")
        )
        for c in erp["results"]["comparisons"]
    )
    use_observations = bool(base and treat and components < 2)
    paired = (
        simple.data["design"] == "paired"
        if simple
        else differences is not None or pairs is not None
    )
    arms = (
        {a: external._descriptives(xs) for a, xs in zip(ARMS, (base, treat), strict=True)}
        if base and treat
        else None
    )
    n_min = min(len(base), len(treat)) if arms else None
    n_total = (n_min if paired else len(base) + len(treat)) if arms else None
    reported = {k: comparison[k] for k in _CI}
    stats, method, source = reported, comparison["method"], "author_reported"
    recomputation = degenerate = None
    if differences is not None or use_observations:
        basis = "recorded arm observations"
        if differences is not None:
            basis = "reported per-seed differences"
            if units is None or len(units) != len(differences):
                units = seeds
                if not units or len(units) != len(differences):
                    units = list(range(len(differences)))
        elif pairs:
            basis = "paired observations"
            differences = [t - b for b, t in zip(base, treat, strict=True)]
        if differences is not None:
            n_min = n_total = len(differences)
            if not all(map(math.isfinite, differences)):
                raise ValueError("paired differences exceed numeric range")
        degenerate = analysis.degenerate_rule(base, treat, differences or [])
        if simple and not paired and degenerate:
            degenerate = degenerate.replace(" on every seed", "")
        stats, method = _computed_interval(arms, base, treat, differences)
        recomputation, source = _recomputation(reported, stats, basis), "computed"
    elif simple:
        summary = simple.data["summary"]
        if "estimate" in summary:
            n_total = summary.get("n")
            n_min = n_total if paired else None
        else:
            arms = {a: {**summary[a], "min": None, "max": None} for a in ARMS}
            n_min = min(arms[a]["n"] for a in ARMS)
            n_total = n_min if paired else sum(arms[a]["n"] for a in ARMS)
    if not all(v is None or math.isfinite(v) for v in stats.values()):
        raise ValueError("estimate or interval exceeds numeric range")
    if simple:
        zone = analysis.zone_from_prediction(simple.hypothesis["prediction"])
        reason = (
            _reported_level_rule(stats["ci_level"])
            or external.small_sample_rule(paired, n_min, n_total)
            or degenerate
        )
        verdict, rule = external._verdict(stats["ci_low"], stats["ci_high"], zone, origin, reason)
    else:
        verdict, rule = _erp_verdict(
            stats, decision, origin, degenerate, paired=paired, n_min=n_min
        )
    return (
        "paired" if paired else "independent",
        external.Outcomes(
            arms,
            units,
            differences,
            **stats,
            ci_method=method,
            n_total=n_total,
            n_min=n_min,
            source=source,
            verdict=verdict,
            verdict_rule=rule,
        ),
        recomputation,
    )


def _normal_statement(statement: str) -> str:
    text = unicodedata.normalize("NFKC", statement).casefold()
    return " ".join(
        "".join(" " if unicodedata.category(c).startswith("P") else c for c in text).split()
    )


def parent_hypothesis(hypothesis: dict, parent_hypotheses: dict[str, dict]) -> dict | None:
    parent = parent_hypotheses.get(hypothesis["hypothesis_id"])
    if (
        parent
        and isinstance(parent.get("statement"), str)
        and _normal_statement(parent["statement"]) == _normal_statement(hypothesis["statement"])
    ):
        return parent
    return None


def _method_description(analysis: dict) -> str:
    """Method and comparison as sentences, then the unit (the interval is the CI method)."""
    parts = [analysis.get("method"), analysis.get("comparison")]
    if analysis.get("unit_of_analysis"):
        parts.append(f"Unit of analysis: {analysis['unit_of_analysis']}")
    return " ".join(f"{p.strip().rstrip('.')}." for p in parts if isinstance(p, str) and p.strip())


def _decision_text(mapped: ComparisonResult) -> dict[str, str]:
    direction, null = mapped.decision["direction"], mapped.decision["null_value"]
    op, other = (">", "below") if direction == "greater" else ("<", "above")
    return {
        "prediction": f"{op} {null}",
        "falsification_criteria": f"The confidence interval lies wholly {other} {null}.",
    }


def build_plan(
    erp: dict,
    erp_sha256: str,
    mapped: ComparisonResult,
    hypothesis: dict,
    parent_run_id: str,
    simple: external.Upload | None,
) -> dict:
    if simple:
        plan = external.build_plan(simple, hypothesis["id"], parent_run_id, mapped.outcome)
    else:
        comparison, metric, spec = mapped.comparison, mapped.metric, mapped.analysis
        target, control = (
            mapped.treatments[comparison[k]]
            for k in ("target_treatment_id", "control_treatment_id")
        )
        greater, null = mapped.decision["direction"] == "greater", mapped.decision["null_value"]
        decision_text = _decision_text(mapped)
        sources = [c["entrypoint"] for c in erp["provenance"]["code"]]
        sources.extend(a["uri"] for a in erp["artifacts"])
        code_url = next((uri for uri in sources if _http_url(uri)), None)
        dataset = "; ".join(
            f"{d['name']} ({d['citation']})" if d["citation"] else d["name"]
            for d in erp["provenance"]["data"]
        )
        plan = {
            "schema_version": 1,
            "plan_hash": f"sha256:{erp_sha256}",
            "hypothesis_id": hypothesis["id"],
            "parent_run_id": parent_run_id,
            "report_key": f"{hypothesis['id']}.treatment_minus_baseline",
            "metric": metric["name"],
            "unit": metric["unit"],
            "arms": {"treatment": target["name"], "baseline": control["name"]},
            "estimand": spec["estimand"],
            "comparison_label": comparison["label"],
            "prediction": decision_text["prediction"],
            "zone": [None, null] if greater else [null, None],
            "falsification_text": decision_text["falsification_criteria"],
            "setting": erp["protocol"]["specification"]["population"],
            "seeds": mapped.outcome.n_total,
            "per_seed_budget_s": None,
            "simulable": None,
            "simulable_reason": None,
            "data_origin": mapped.data_origin,
            "source": external.KIND,
            "claim_scope": "simulation_only"
            if mapped.data_origin == "synthetic"
            else "external_data",
            "design": mapped.design,
            "dataset_description": dataset,
            "code_url": code_url,
            "tool": None,
            "method_description": _method_description(spec),
        }
    return {
        **plan,
        "erp_id": erp["erp_id"],
        "erp_version": erp["version"],
        "erp_sha256": erp_sha256,
        "analysis_id": mapped.analysis["analysis_id"],
        "comparison_id": mapped.comparison["comparison_id"],
        "erp_hypothesis_id": mapped.hypothesis["hypothesis_id"],
    }


def mapped_hypothesis(
    mapped: ComparisonResult, identifier: str, parent: dict | None, simple: external.Upload | None
) -> dict:
    if parent:
        hypothesis = parent
    elif simple:
        hypothesis = {**simple.hypothesis, "evidence_refs": []}
    else:
        hypothesis = {
            "statement": mapped.hypothesis["statement"],
            **_decision_text(mapped),
            "evidence_refs": [],
        }
    return {**hypothesis, "id": identifier, "erp_hypothesis_id": mapped.hypothesis["hypothesis_id"]}

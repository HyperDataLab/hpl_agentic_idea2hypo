"""ERP v1 wire validation and the reference reader from the Platform FE writing stage."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

ERP_SCHEMA = "platform.experiment_result/v1"
RUN_STATUSES = ("queued", "running", "completed", "failed", "skipped", "censored", "cancelled")
_ASSURANCE = ("E1", "E2", "E3", "E4")
_ANALYSIS_CLASS = ("confirmatory", "exploratory")
_GATE_CLEARS = ("passed", "not_applicable", "waived")
_UNFINISHED = ("failed", "skipped", "censored", "cancelled")

# Every interface property is required. Tuples are unions, lists describe arrays, and
# an ellipsis key describes a Record<string, T>. TypeScript `number` means a finite JSON number.
_CLASSIFICATION = dict(
    objectives=[
        (
            "prediction",
            "comparison",
            "optimization",
            "ablation",
            "robustness",
            "causal_effect",
            "system_performance",
        )
    ],
    methods=[
        (
            "offline_evaluation",
            "controlled_experiment",
            "benchmark",
            "simulation",
            "online_ab",
            "observational_evaluation",
        )
    ],
    strategy=("exploratory", "confirmatory", "sequential", "iterative"),
    result_kinds=[
        (
            "model",
            "algorithm",
            "benchmark",
            "empirical_finding",
            "decision_policy",
            "system_evaluation",
        )
    ],
    templates=[str],
)
_ANALYSIS = dict(
    analysis_id=str,
    analysis_class=_ANALYSIS_CLASS,
    hypothesis_ids=[str],
    metric_id=str,
    estimand=str,
    comparison=str,
    method=str,
    interval=(str, None),
    unit_of_analysis=str,
    multiplicity=(str, None),
    failure_policy=str,
    decision=(
        dict(null_value=float, direction=("greater", "less"), min_effect=(float, None)),
        None,
    ),
)
_SPECIFICATION = dict(
    ees_id=str,
    version=float,
    sha256=str,
    document_artifact_id=(str, None),
    title=str,
    question=str,
    objective=str,
    population=str,
    claim_kind=("predictive", "descriptive", "explanatory", "causal"),
    classification=_CLASSIFICATION,
    assurance_target=_ASSURANCE,
    units=[dict(unit_id=str, name=str, definition=str, nested_in=(str, None))],
    factors=[
        dict(
            factor_id=str,
            name=str,
            role=("treatment", "control", "nuisance", "block", "scenario"),
            levels=[str],
        )
    ],
    inputs=[
        dict(
            group_id=str, name=str, columns=float, known_at=(str, None), used=bool, note=(str, None)
        )
    ],
    treatments=[
        dict(
            treatment_id=str,
            name=str,
            role=("proposed", "baseline", "control", "ablation", "sensitivity"),
            model=str,
            inputs=[str],
            grid={...: [float]},
        )
    ],
    metrics=[
        dict(
            metric_id=str,
            name=str,
            definition=str,
            unit=str,
            direction=("higher", "lower"),
            aggregation=str,
            granularity=str,
            primary=bool,
            valid_min=(float, None),
            valid_max=(float, None),
        )
    ],
    hypotheses=[
        dict(
            hypothesis_id=str,
            statement=str,
            priority=("primary", "secondary"),
            status=("planned", "deferred"),
            reason=(str, None),
            metric_ids=[str],
        )
    ],
    analyses=[_ANALYSIS],
    decision_rule=str,
    exclusion_rule=str,
    prior_knowledge=[str],
)
_PROTOCOL = dict(
    specification=_SPECIFICATION,
    lock=(
        dict(ees_version=float, ees_sha256=str, matrix_sha256=str, frozen_at=str, frozen_by=str),
        None,
    ),
    amendments=[
        dict(
            amendment_id=str,
            from_version=float,
            to_version=float,
            reason=str,
            impact=str,
            outcome_accessed=bool,
            at=str,
        )
    ],
    deviations=[
        dict(
            deviation_id=str,
            kind=("error", "adjustment"),
            description=str,
            planned=str,
            ran=str,
            found=str,
            declared_at=str,
            severity=("minor", "major", "critical"),
            affected_run_ids=[str],
            remediation=(str, None),
            check=(
                dict(
                    artifact_ids=[str],
                    results=[dict(analysis_id=str, estimate=float, ci_low=float, ci_high=float)],
                    verdicts_unchanged=bool,
                ),
                None,
            ),
        )
    ],
)
_DESIGN = dict(
    matrix_id=str,
    ees_version=float,
    sha256=str,
    generation_mode=("full", "sampled", "adaptive"),
    jobs=[
        dict(
            job_id=str,
            treatment_id=str,
            levels={...: str},
            seed=(float, None),
            split_id=(str, None),
        )
    ],
    randomization=dict(
        method=str,
        seeds=[float],
        splits=[
            dict(
                split_id=str,
                seed=float,
                method=str,
                hash=str,
                n_train=float,
                n_test=float,
                facts={...: float},
            )
        ],
    ),
)
_EXECUTION = dict(
    started_at=str,
    runs=[
        dict(
            run_id=str,
            job_id=str,
            ees_version=float,
            phase=_ANALYSIS_CLASS,
            status=RUN_STATUSES,
            status_reason=(str, None),
        )
    ],
    attempts=[
        dict(
            attempt_id=str,
            run_id=str,
            retry_index=float,
            exit_reason=(
                "succeeded",
                "error",
                "timeout",
                "out_of_memory",
                "preempted",
                "cancelled",
                "lost_heartbeat",
            ),
            environment_id=(str, None),
            worker=(str, None),
        )
    ],
    resource_usage=[dict(attempt_id=str, resource=str, amount=float, unit=str)],
)
_RESULTS = dict(
    observations=[
        dict(
            observation_id=str,
            run_id=str,
            attempt_id=str,
            metric_id=str,
            status=("recorded", "not_recorded", "failed", "censored"),
            value=(float, None),
        )
    ],
    descriptives=[
        dict(
            descriptive_id=str,
            analysis_id=(str, None),
            metric_id=(str, None),
            label=str,
            value=float,
            n=(float, None),
            unit=str,
            run_ids=[str],
        )
    ],
    comparisons=[
        dict(
            comparison_id=str,
            analysis_id=str,
            role=("primary", "robustness", "component"),
            label=str,
            metric_id=str,
            target_treatment_id=str,
            control_treatment_id=str,
            run_ids=[str],
            excluded=[dict(run_id=str, reason=str, rule=(str, None))],
            estimate=float,
            ci_low=(float, None),
            ci_high=(float, None),
            ci_level=(float, None),
            method=str,
            per_seed=([float], None),
            note=(str, None),
        )
    ],
    checks=[
        dict(
            check_id=str,
            analysis_id=str,
            assumption=str,
            status=("met", "violated", "not_checked"),
            evidence=str,
        )
    ],
    flags=[
        dict(
            flag_id=str, affected_ids=[str], severity=("info", "warning", "serious"), rationale=str
        )
    ],
    failures=[
        dict(
            run_id=str,
            failure_id=str,
            attempt_id=(str, None),
            detail=str,
            category=("error", "timeout", "non_convergence", "resource", "data", "censored"),
            handling=("retried", "kept_as_failed", "kept_as_censored", "excluded_by_rule"),
        )
    ],
    added_analyses=[dict(_ANALYSIS, added_at=str, reason=str)],
)
_ARTIFACT = dict(
    artifact_id=str,
    kind=("protocol", "model", "trace", "predictions", "figure", "log", "config", "table", "other"),
    uri=str,
    sha256=str,
    size_bytes=float,
    media_type=str,
    run_id=(str, None),
    deviation_id=(str, None),
    access=("open", "restricted", "private"),
    included=bool,
    withheld_reason=(str, None),
    checksum_verified=bool,
)
_AXIS = dict(field=str, label=str, unit=(str, None))
_FIGURE = dict(
    figure_id=str,
    title=str,
    chart=("bar", "line", "scatter", "box", "interval", "table"),
    x=_AXIS,
    y=_AXIS,
    group=(str, None),
    rows=[{...: (str, float, None)}],
    source_ids=[str],
)
_PROVENANCE = dict(
    data=[
        dict(
            data_id=str,
            name=str,
            version=str,
            uri=str,
            sha256=str,
            license=str,
            citation=str,
            personal_data=bool,
            rows=float,
            columns=float,
            classes={...: float},
            facts={...: float},
        )
    ],
    code=[dict(code_id=str, entrypoint=str, command=str, sha256=str)],
    environments=[
        dict(
            environment_id=str,
            runtime=str,
            lockfile=str,
            lockfile_sha256=str,
            packages=float,
            hardware=str,
            os=(str, None),
        )
    ],
)
_QUALITY = dict(
    gates=[
        dict(
            gate_id=str,
            name=str,
            status=("pending", "failed", *_GATE_CLEARS),
            evidence_refs=[str],
            rationale=(str, None),
            reviewer=(str, None),
            decided_at=(str, None),
        )
    ],
    assurance=dict(target=_ASSURANCE, achieved=(*_ASSURANCE, None), unmet=[str], conditions=[str]),
    validation=dict(
        missing_items=[dict(item=str, required_by=str, action=str)],
        checksum_failures=[str],
        warnings=[str],
    ),
)
_PACKAGE = dict(
    schema=(ERP_SCHEMA,),
    erp_id=str,
    version=float,
    supersedes_version=(float, None),
    status=("complete", "partial", "blocked"),
    generated_at=str,
    generated_by=str,
    conventions=dict(timezone=str, notes=[str]),
    protocol=_PROTOCOL,
    design=_DESIGN,
    execution=_EXECUTION,
    results=_RESULTS,
    artifacts=[_ARTIFACT],
    figures=[_FIGURE],
    provenance=_PROVENANCE,
    quality=_QUALITY,
)


def _matches(value: Any, schema: Any) -> bool:
    if schema is float:
        try:
            return type(value) in (int, float) and math.isfinite(value)
        except OverflowError:
            return False
    if schema is str:
        return isinstance(value, str) and all(not 0xD800 <= ord(c) <= 0xDFFF for c in value)
    if schema is bool:
        return type(value) is bool
    if schema is None:
        return value is None
    if isinstance(schema, dict):
        return isinstance(value, dict)
    if isinstance(schema, list):
        return isinstance(value, list)
    return value == schema


def _label(schema: Any) -> str:
    if isinstance(schema, dict):
        return "an object"
    if isinstance(schema, list):
        return "an array"
    if schema is str:
        return "a string"
    if schema is float:
        return "a finite number"
    if schema is bool:
        return "a boolean"
    return "null" if schema is None else repr(schema)


def shape_errors(erp: Any) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []

    def add(field: str, message: str) -> None:
        errors.append({"field": field, "message": message})

    def walk(value: Any, schema: Any, path: str) -> None:
        choices = schema if isinstance(schema, tuple) else (schema,)
        matched = next((part for part in choices if _matches(value, part)), ...)
        if matched is ...:
            add(path or "erp", "must be " + " or ".join(map(_label, choices)))
        elif isinstance(matched, list):
            for index, item in enumerate(value):
                walk(item, matched[0], f"{path}[{index}]")
        elif isinstance(matched, dict):
            prefix = f"{path}." if path else ""
            for key in value:
                if not _matches(key, str):
                    add(path or "erp", "object keys must be valid strings")
                elif ... not in matched and key not in matched:
                    add(prefix + key, "unknown field")
            fields = dict.fromkeys(value, matched[...]) if ... in matched else matched
            for key, child in fields.items():
                if not _matches(key, str):
                    continue
                if key not in value:
                    add(prefix + key, "is required")
                else:
                    walk(value[key], child, prefix + key)

    walk(erp, _PACKAGE, "")
    return errors


def erp_analyses(erp: dict) -> list[dict]:
    return erp["protocol"]["specification"]["analyses"] + erp["results"]["added_analyses"]


def erp_counts(erp: dict) -> dict:
    runs, jobs, attempts = (
        erp["execution"]["runs"],
        erp["design"]["jobs"],
        erp["execution"]["attempts"],
    )
    counts = Counter(r["status"] for r in runs)
    started = {r["job_id"] for r in runs}
    return {
        "planned": len(jobs),
        "byStatus": {status: counts[status] for status in RUN_STATUSES},
        "notStarted": sum(j["job_id"] not in started for j in jobs),
        "attempts": len(attempts),
        "retries": sum(a["retry_index"] > 0 for a in attempts),
    }


def check_erp(erp: dict, *, external_results: bool = False) -> list[str]:
    """Port of checkErp. Call after validating the wire shape."""
    problems: list[str] = []

    def ids(what: str, records: list[dict], key: str | None = None) -> set[str]:
        seen: set[str] = set()
        twice: dict[str, None] = {}
        for record in records:
            identifier = record[key or f"{what}_id"]
            if identifier in seen:
                twice[identifier] = None
            seen.add(identifier)
        if twice:
            problems.append(f"duplicate {what} ids: {', '.join(twice)}")
        return seen

    def known(where: str, what: str, refs: Any, allowed: set[str]) -> None:
        missing = dict.fromkeys(ref for ref in refs if ref is not None and ref not in allowed)
        if missing:
            problems.append(f"{where} names unknown {what}: {', '.join(missing)}")

    if erp["schema"] != ERP_SCHEMA:
        problems.append(f"schema {erp['schema']} is not {ERP_SCHEMA}")
    protocol, design, execution = (erp[k] for k in ("protocol", "design", "execution"))
    spec, results, quality = protocol["specification"], erp["results"], erp["quality"]
    units = ids("unit", spec["units"])
    factors = ids("factor", spec["factors"])
    inputs = ids("input group", spec["inputs"], "group_id")
    treatments = ids("treatment", spec["treatments"])
    metrics = ids("metric", spec["metrics"])
    hypotheses = ids("hypothesis", spec["hypotheses"])
    analyses = ids("analysis", erp_analyses(erp))
    splits = ids("split", design["randomization"]["splits"])
    jobs = ids("job", design["jobs"])
    runs = ids("run", execution["runs"])
    attempts = ids("attempt", execution["attempts"])
    observations = ids("observation", results["observations"])
    descriptives = ids("descriptive", results["descriptives"])
    comparisons = ids("comparison", results["comparisons"])
    if external_results:
        checks = {c["check_id"] for c in results["checks"]}
        deviations = {d["deviation_id"] for d in protocol["deviations"]}
    else:
        checks = ids("check", results["checks"])
        deviations = ids("deviation", protocol["deviations"])
    artifacts = ids("artifact", erp["artifacts"])
    environments = ids("environment", erp["provenance"]["environments"])
    everything = {
        design["matrix_id"],
        *units,
        *factors,
        *treatments,
        *metrics,
        *hypotheses,
        *analyses,
        *jobs,
        *runs,
        *observations,
        *descriptives,
        *comparisons,
        *checks,
        *deviations,
        *artifacts,
        *environments,
        *(d["data_id"] for d in erp["provenance"]["data"]),
        *(c["code_id"] for c in erp["provenance"]["code"]),
    }
    versions = {
        spec["version"],
        *(a[k] for a in protocol["amendments"] for k in ("from_version", "to_version")),
    }
    if spec["version"] != max(versions):
        problems.append(f"specification v{_number_text(spec['version'])} is not the latest version")
    for u in spec["units"]:
        known(f"unit {u['unit_id']}", "unit", [u["nested_in"]], units)
    for t in spec["treatments"]:
        known(f"treatment {t['treatment_id']}", "input group", t["inputs"], inputs)
    for h in spec["hypotheses"]:
        where = f"hypothesis {h['hypothesis_id']}"
        known(where, "metric", h["metric_ids"], metrics)
        if h["status"] == "deferred" and not (h["reason"] or "").strip():
            problems.append(f"{where} is deferred without a reason")
    for a in erp_analyses(erp):
        where = f"analysis {a['analysis_id']}"
        known(where, "metric", [a["metric_id"]], metrics)
        known(where, "hypothesis", a["hypothesis_ids"], hypotheses)
    for a in results["added_analyses"]:
        if a["analysis_class"] == "confirmatory":
            problems.append(
                f"analysis {a['analysis_id']} was added after the lock, so it is exploratory"
            )
    planned = dict.fromkeys(
        h["hypothesis_id"]
        for h in spec["hypotheses"]
        if h["status"] == "planned" and h["priority"] == "primary"
    )
    tested = {
        h
        for a in spec["analyses"]
        if a["analysis_class"] == "confirmatory"
        for h in a["hypothesis_ids"]
    }
    if not external_results:
        for h in planned:
            if h not in tested:
                problems.append(f"primary hypothesis {h} has no confirmatory analysis")
    known("specification", "artifact", [spec["document_artifact_id"]], artifacts)

    if design["ees_version"] not in versions:
        problems.append(
            f"the matrix names unknown specification v{_number_text(design['ees_version'])}"
        )
    for j in design["jobs"]:
        where = f"job {j['job_id']}"
        known(where, "treatment", [j["treatment_id"]], treatments)
        known(where, "factor", j["levels"], factors)
        known(where, "split", [j["split_id"]], splits)

    run_of = {a["attempt_id"]: a["run_id"] for a in execution["attempts"]}
    per_job: Counter[str] = Counter()
    for r in execution["runs"]:
        where, version = f"run {r['run_id']}", _number_text(r["ees_version"])
        known(where, "job", [r["job_id"]], jobs)
        if r["ees_version"] not in versions:
            problems.append(f"{where} names unknown specification v{version}")
        if r["status"] in _UNFINISHED and not (r["status_reason"] or "").strip():
            problems.append(f"{where} is {r['status']} without a reason")
        per_job[f"{r['job_id']} v{version}"] += 1
    for key, n in per_job.items():
        if n > 1:
            problems.append(
                f"job {key} has {n} runs; a retry is an attempt of the same run, never a new run"
            )
    retry: set[str] = set()
    for a in execution["attempts"]:
        where, index = f"attempt {a['attempt_id']}", _number_text(a["retry_index"])
        known(where, "run", [a["run_id"]], runs)
        known(where, "environment", [a["environment_id"]], environments)
        key = f"{a['run_id']}#{index}"
        if key in retry:
            problems.append(f"run {a['run_id']} has two attempts with retry index {index}")
        retry.add(key)
    for u in execution["resource_usage"]:
        known("resource usage", "attempt", [u["attempt_id"]], attempts)

    def same_run(where: str, run_id: str, attempt_id: str | None) -> None:
        known(where, "run", [run_id], runs)
        if attempt_id is not None:
            known(where, "attempt", [attempt_id], attempts)
            owner = run_of.get(attempt_id)
            if owner and owner != run_id:
                problems.append(f"{where}: attempt {attempt_id} belongs to run {owner}")

    for o in results["observations"]:
        where = f"observation {o['observation_id']}"
        same_run(where, o["run_id"], o["attempt_id"])
        known(where, "metric", [o["metric_id"]], metrics)
        if (o["status"] == "recorded") != (o["value"] is not None):
            problems.append(f"{where} has a value exactly when it is recorded")
    for d in results["descriptives"]:
        where = f"descriptive {d['descriptive_id']}"
        known(where, "analysis", [d["analysis_id"]], analyses)
        known(where, "metric", [d["metric_id"]], metrics)
        known(where, "run", d["run_ids"], runs)
    for c in results["comparisons"]:
        where = f"comparison {c['comparison_id']}"
        known(where, "analysis", [c["analysis_id"]], analyses)
        known(where, "metric", [c["metric_id"]], metrics)
        known(where, "treatment", [c["target_treatment_id"], c["control_treatment_id"]], treatments)
        run_ids = set(c["run_ids"])
        excluded = [e["run_id"] for e in c["excluded"]]
        known(where, "run", [*c["run_ids"], *excluded], runs)
        if not run_ids:
            problems.append(f"{where} names no runs")
        both = [r for r in excluded if r in run_ids]
        if both:
            problems.append(f"{where} both uses and excludes {', '.join(both)}")
        low, high, level = (c[k] for k in ("ci_low", "ci_high", "ci_level"))
        filled = sum(b is not None for b in (low, high, level))
        if filled in (1, 2):
            problems.append(f"{where} gives part of an interval")
        elif filled and not low <= c["estimate"] <= high:
            problems.append(f"{where}: the estimate lies outside its interval")
    for c in results["checks"]:
        known(f"check {c['check_id']}", "analysis", [c["analysis_id"]], analyses)
    for f in results["flags"]:
        known(f"flag {f['flag_id']}", "record", f["affected_ids"], everything)
    for f in results["failures"]:
        same_run(f"failure {f['failure_id']}", f["run_id"], f["attempt_id"])
    for d in protocol["deviations"]:
        where, check = f"deviation {d['deviation_id']}", d["check"]
        known(where, "run", d["affected_run_ids"], runs)
        if check is not None:
            known(where, "artifact", check["artifact_ids"], artifacts)
            known(where, "analysis", (r["analysis_id"] for r in check["results"]), analyses)

    for a in erp["artifacts"]:
        where = f"artifact {a['artifact_id']}"
        known(where, "run", [a["run_id"]], runs)
        known(where, "deviation", [a["deviation_id"]], deviations)
        if not a["included"] and not (a["withheld_reason"] or "").strip():
            problems.append(f"{where} is withheld without a reason")
    for f in erp["figures"]:
        known(f"figure {f['figure_id']}", "source", f["source_ids"], everything)
    for g in quality["gates"]:
        where, status = f"gate {g['gate_id']}", g["status"]
        known(where, "evidence", g["evidence_refs"], everything)
        if status in ("not_applicable", "waived") and not (g["rationale"] or "").strip():
            problems.append(f"{where} is {status.replace('_', ' ')} without a rationale")
    known("validation", "artifact", quality["validation"]["checksum_failures"], artifacts)

    lock = protocol["lock"]
    if lock and lock["ees_version"] == spec["version"] and lock["ees_sha256"] != spec["sha256"]:
        problems.append("the lock is bound to another specification")
    if lock and lock["matrix_sha256"] != design["sha256"]:
        problems.append("the lock is bound to another matrix")
    if erp["status"] == "complete":
        _check_complete(erp, problems)
    return problems


def _number_text(value: float) -> str:
    if value == int(value) and abs(value) < 1e21:
        return str(int(value))
    return str(value)


def _check_complete(erp: dict, problems: list[str]) -> None:
    quality, runs = erp["quality"], erp["execution"]["runs"]
    if quality["validation"]["missing_items"]:
        problems.append("a complete package has no missing items")
    if quality["validation"]["checksum_failures"]:
        problems.append("a complete package has no checksum failures")
    unverified = [
        a["artifact_id"] for a in erp["artifacts"] if a["included"] and not a["checksum_verified"]
    ]
    if unverified:
        problems.append(f"a complete package verifies every checksum: {', '.join(unverified)}")
    if not quality["gates"]:
        problems.append("a complete package carries its quality gates")
    held = [g["gate_id"] for g in quality["gates"] if g["status"] not in _GATE_CLEARS]
    if held:
        problems.append(f"a complete package has no pending or failed gate: {', '.join(held)}")
    if quality["assurance"]["achieved"] is None:
        problems.append("a complete package states the assurance achieved")
    if any(r["status"] in ("queued", "running") for r in runs):
        problems.append("a complete package has no queued or running run")
    if not erp["protocol"]["lock"] and any(r["phase"] == "confirmatory" for r in runs):
        problems.append("confirmatory runs need a protocol lock")

"""Project ERP records into the writer's evidence pack."""

from __future__ import annotations

from collections import Counter

from idea2hypothesis.experiment.erp import erp_analyses, erp_counts
from idea2hypothesis.experiment.evidence import fmt
from idea2hypothesis.experiment.external_erp import ComparisonResult


def _fields(value: dict, keys: str) -> dict:
    return {key: value[key] for key in keys.split()}


def _not_tested(erp: dict, hypothesis_ids: dict[str, str], tested: set[str]) -> list[dict]:
    spec = erp["protocol"]["specification"]
    return [
        {
            "hypothesis_id": hypothesis_ids[h["hypothesis_id"]],
            "erp_hypothesis_id": h["hypothesis_id"],
            "statement": h["statement"],
            "reason": h["reason"]
            if h["status"] == "deferred"
            else "no confirmatory analysis with a primary comparison",
        }
        for h in spec["hypotheses"]
        if h["hypothesis_id"] not in tested
    ]


def _secondary(erp: dict, first: bool) -> list[dict]:
    results = erp["results"]
    metrics = {m["metric_id"]: m for m in erp["protocol"]["specification"]["metrics"]}
    secondary = []
    for plan in sorted(erp_analyses(erp), key=lambda a: a["analysis_id"]):
        identifier, cls = plan["analysis_id"], plan["analysis_class"]
        for c in results["comparisons"]:
            if c["analysis_id"] != identifier or (c["role"] == "primary" and cls == "confirmatory"):
                continue
            metric = metrics[c["metric_id"]]
            secondary.append(
                {
                    "analysis_class": cls,
                    "metric": metric["name"],
                    "unit": metric["unit"],
                    **_fields(
                        c,
                        "analysis_id comparison_id role label estimate "
                        "ci_low ci_high ci_level method note",
                    ),
                }
            )
        if cls == "exploratory":
            for d in results["descriptives"]:
                if d["analysis_id"] == identifier:
                    secondary.append(
                        {
                            "analysis_id": identifier,
                            "analysis_class": cls,
                            "comparison_id": None,
                            "descriptive_id": d["descriptive_id"],
                            "role": "descriptive",
                            "label": d["label"],
                            "metric": metrics[d["metric_id"]]["name"]
                            if d["metric_id"] is not None
                            else None,
                            "unit": d["unit"],
                            "estimate": d["value"],
                            "ci_low": None,
                            "ci_high": None,
                            "ci_level": None,
                            "method": plan["method"],
                            "note": None,
                        }
                    )
    return [
        {"id": f"S{i}", **s}
        for i, s in enumerate(secondary, 1)
        if first or s["analysis_class"] != "exploratory"
    ]


def _secondary_claim(result: dict) -> dict:
    if result["analysis_class"] == "exploratory":
        qualifier = "exploratory analysis"
    elif result["role"] == "component":
        qualifier = "component result (exploratory interpretation)"
    else:
        qualifier = "robustness check"
    return {
        "id": f"{result['id']}.estimate",
        "text": f"The {qualifier} ‘{result['label']}’ reported "
        f"{fmt(result['estimate'])} {result['unit']}.",
    }


def _limitations(erp: dict, mapped: ComparisonResult) -> list[dict]:
    limits = []
    used = set()
    occurrences: Counter[str] = Counter()

    def add(identifier: str, text: str) -> None:
        unique = identifier
        n = max(1, occurrences[identifier])
        while unique in used:
            n += 1
            unique = f"{identifier}-{n}"
        occurrences[identifier] = n
        used.add(unique)
        limits.append({"id": unique, "text": text})

    quality, results = erp["quality"], erp["results"]
    for i, item in enumerate(quality["assurance"]["unmet"], 1):
        add(f"L10.assurance_unmet.{i}", f"Unmet assurance requirement — {item}")
    for i, item in enumerate(quality["assurance"]["conditions"], 1):
        add(f"L11.assurance_condition.{i}", f"Assurance condition — {item}")
    for flag in results["flags"]:
        if flag["severity"] in ("warning", "serious"):
            add(f"L12.flag.{flag['flag_id']}", flag["rationale"])
    if failures := Counter(f["category"] for f in results["failures"]):
        categories = ", ".join(f"{name} ({n})" for name, n in sorted(failures.items()))
        add("L13.failures", f"The package records failures by category — {categories}.")
    for check in results["checks"]:
        if check["status"] in ("violated", "not_checked"):
            status = check["status"].replace("_", " ")
            add(
                f"L14.check.{check['check_id']}",
                f"{check['assumption']} ({status}). {check['evidence']}",
            )
    for deviation in erp["protocol"]["deviations"]:
        if deviation["severity"] in ("major", "critical"):
            add(f"L15.deviation.{deviation['deviation_id']}", deviation["description"])
    if mapped.recomputation and mapped.recomputation["mismatch"]:
        add("L16.recomputation_mismatch", mapped.recomputation["note"])
    if erp["status"] == "partial":
        validation = quality["validation"]
        for i, item in enumerate(validation["missing_items"], 1):
            add(
                f"L17.missing_item.{i}",
                f"Missing {item['item']} (required by {item['required_by']}). {item['action']}",
            )
        for i, item in enumerate(validation["warnings"], 1):
            add(f"L18.validation_warning.{i}", item)
        for artifact in validation["checksum_failures"]:
            add(
                f"L19.checksum_failure.{artifact}",
                f"Checksum verification failed for artifact {artifact}.",
            )
    return limits


def add_erp_evidence(
    pack: dict,
    erp: dict,
    mapped: ComparisonResult,
    *,
    first: bool,
    hypothesis_ids: dict[str, str],
    tested: set[str],
) -> None:
    protocol = erp["protocol"]
    pack["erp"] = {
        **_fields(erp, "erp_id version status"),
        "analysis_id": mapped.analysis["analysis_id"],
        "comparison_id": mapped.comparison["comparison_id"],
        "assurance": erp["quality"]["assurance"],
        "counts": erp_counts(erp),
        "hypothesis_ids": hypothesis_ids,
        "first_run": first,
    }
    pack["identity"].update(
        erp_hypothesis_id=mapped.hypothesis["hypothesis_id"],
        plan_approved_at=protocol["lock"]["frozen_at"] if protocol["lock"] else None,
        deviations=[
            {
                "id": d["deviation_id"],
                **_fields(d, "kind severity description planned ran found remediation"),
                "verdicts_unchanged": d["check"]["verdicts_unchanged"] if d["check"] else None,
            }
            for d in protocol["deviations"]
        ],
    )
    pack["erp_hypothesis_id"] = mapped.hypothesis["hypothesis_id"]
    pack["amendments"] = [
        {
            "id": a["amendment_id"],
            **_fields(a, "from_version to_version reason impact outcome_accessed"),
        }
        for a in protocol["amendments"]
    ]
    pack["design"].update(
        metric_definition=mapped.metric["definition"],
        models={
            "treatment": mapped.treatments[mapped.comparison["target_treatment_id"]]["model"],
            "baseline": mapped.treatments[mapped.comparison["control_treatment_id"]]["model"],
        },
    )
    if mapped.seeds is not None:
        pack["design"]["seeds"] = mapped.seeds
    pack["figures"].extend(
        {
            "id": f"F{i}",
            "kind": "erp_chart",
            "erp_figure_id": f["figure_id"],
            **_fields(f, "title chart x y group rows source_ids"),
        }
        for i, f in enumerate(erp["figures"], 3)
    )
    pack["not_tested"] = _not_tested(erp, hypothesis_ids, tested)
    pack["secondary_results"] = secondary = _secondary(erp, first)
    pack["claims_allowed"].extend(_secondary_claim(s) for s in secondary)
    pack["limitations_seed"].extend(_limitations(erp, mapped))
    pack["recomputation"] = mapped.recomputation
    pack["decision"] = mapped.decision
    provenance = erp["provenance"]
    pack["provenance"] = {
        "data": [
            _fields(d, "name version uri license citation sha256 rows columns")
            for d in provenance["data"]
        ],
        "code": [_fields(c, "entrypoint command sha256") for c in provenance["code"]],
        "environments": [
            _fields(e, "runtime hardware os lockfile") for e in provenance["environments"]
        ],
    }

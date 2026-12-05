from __future__ import annotations

from collections import Counter

import pytest

from idea2hypothesis.experiment import analysis, external, external_erp
from idea2hypothesis.experiment.erp import check_erp, erp_analyses, erp_counts, shape_errors
from idea2hypothesis.experiment.external import InvalidUpload
from tests.fixtures.fixture_external import external_example


@pytest.mark.parametrize("name", ["erp-dropout", "erp-fl"])
def test_erp_examples(name: str) -> None:
    erp = external_example(name)
    assert shape_errors(erp) == []
    assert check_erp(erp) == []
    assert len(external_erp.validate_erp(erp)) == (3 if name == "erp-dropout" else 1)
    counts = erp_counts(erp)
    assert (
        counts["planned"]
        == counts["byStatus"]["completed"]
        == counts["attempts"]
        == (20 if name == "erp-dropout" else 32)
    )
    assert counts["retries"] == counts["notStarted"] == 0
    if name == "erp-fl":
        (selection,) = external_erp.validate_erp(erp)
        mapped = external_erp.analyse_comparison(erp, selection)
        assert mapped.outcome.differences == [0] * 16
        assert (mapped.outcome.estimate, mapped.outcome.ci_low, mapped.outcome.ci_high) == (0, 0, 0)
        assert mapped.data_origin == "synthetic"
        assert mapped.outcome.verdict == "inconclusive"
        assert mapped.outcome.verdict_rule.startswith(analysis.DEGENERATE)


def _replace(erp: dict, path: str, value: object) -> None:
    item = erp
    *keys, key = path.split(".")
    for part in keys:
        item = item[int(part) if isinstance(item, list) else part]
    item[key] = value


@pytest.mark.parametrize(
    ("path", "value", "problem"),
    [
        ("results.comparisons.0.analysis_id", "A9", "comparison A1 names unknown analysis: A9"),
        ("execution.runs.0.job_id", "XX/1", "run t01 names unknown job: XX/1"),
        (
            "results.observations.0.attempt_id",
            "t02.1",
            "observation t01.recall_at_20: attempt t02.1 belongs to run t02",
        ),
        (
            "results.observations.0.status",
            "not_recorded",
            "observation t01.recall_at_20 has a value exactly when it is recorded",
        ),
        ("execution.runs.0.status", "failed", "run t01 is failed without a reason"),
        (
            "results.added_analyses.0.analysis_class",
            "confirmatory",
            "analysis A5 was added after the lock, so it is exploratory",
        ),
        (
            "protocol.specification.analyses.0.hypothesis_ids",
            [],
            "primary hypothesis H1 has no confirmatory analysis",
        ),
        (
            "results.comparisons.0.estimate",
            0.2,
            "comparison A1: the estimate lies outside its interval",
        ),
        ("protocol.lock.matrix_sha256", "0" * 64, "the lock is bound to another matrix"),
        ("artifacts.1.included", False, "artifact trace-t01 is withheld without a reason"),
        ("schema", "rrp/v2", "schema rrp/v2 is not platform.experiment_result/v1"),
        ("protocol.lock", None, "confirmatory runs need a protocol lock"),
    ],
)
def test_reference_check_erp_messages(path: str, value: object, problem: str) -> None:
    erp = external_example("erp-dropout")
    _replace(erp, path, value)
    assert check_erp(erp) == [problem]


def test_reference_unknown_run_and_retry_counted_as_a_run() -> None:
    erp = external_example("erp-dropout")
    erp["results"]["comparisons"][0]["run_ids"].append("t99")
    assert check_erp(erp) == ["comparison A1 names unknown run: t99"]
    erp["results"]["comparisons"][0]["run_ids"].pop()
    runs = erp["execution"]["runs"]
    runs.append({**runs[0], "run_id": "t01b"})
    assert check_erp(erp) == [
        "job LR-E/1 v1 has 2 runs; a retry is an attempt of the same run, never a new run",
    ]


def test_reference_quality_failures_are_allowed_in_partial_package() -> None:
    erp = external_example("erp-dropout")
    erp["quality"]["gates"][3]["status"] = "failed"
    erp["quality"]["validation"]["missing_items"].append(
        {
            "item": "entry year",
            "required_by": "H3",
            "action": "add the column",
        }
    )
    erp["artifacts"][0]["checksum_verified"] = False
    assert check_erp(erp) == [
        "a complete package has no missing items",
        "a complete package verifies every checksum: plan",
        "a complete package has no pending or failed gate: QG04",
    ]
    erp["status"] = "partial"
    assert check_erp(erp) == []


def test_reference_version_two_extends_analyses() -> None:
    erp = external_example("erp-dropout")
    erp.update(version=2, supersedes_version=1)
    erp["results"]["added_analyses"].append(
        {**erp["results"]["added_analyses"][0], "analysis_id": "R1"}
    )
    erp["results"]["comparisons"].append(
        {
            **erp["results"]["comparisons"][0],
            "analysis_id": "R1",
            "comparison_id": "R1",
            "estimate": 0.121633,
            "ci_low": 0.10026,
            "ci_high": 0.143256,
        }
    )
    assert check_erp(erp) == []
    assert [a["analysis_id"] for a in erp_analyses(erp)] == [
        "A1",
        "A2",
        "A3",
        "A4",
        "SA",
        "A5",
        "R1",
    ]


@pytest.mark.parametrize(
    ("methods", "uri", "citation", "personal", "expected"),
    [
        (["simulation"], "", "", False, "synthetic"),
        (["simulation"], "https://public.example", "Citation", True, "real"),
        (["simulation", "benchmark"], "https://public.example", "", False, "public_dataset"),
        (["benchmark"], "data.csv", "Citation", False, "public_dataset"),
        (["benchmark"], "data.csv", "", False, "real"),
    ],
)
def test_data_origin(methods: list, uri: str, citation: str, personal: bool, expected: str) -> None:
    erp = external_example("erp-dropout")
    erp["protocol"]["specification"]["classification"]["methods"] = methods
    erp["provenance"]["data"][0].update(uri=uri, citation=citation, personal_data=personal)
    assert external_erp.data_origin(erp) == expected


def test_recomputation_uses_fixed_confidence_level_and_changes_verdict() -> None:
    erp = external_example("erp-dropout")
    comparison = erp["results"]["comparisons"][0]
    differences = [-0.10, -0.13, -0.12, -0.15, -0.11]
    comparison.update(ci_level=0.8, per_seed=differences)
    result = external_erp.analyse_comparison(erp, external_erp.validate_erp(erp)[0])
    assert result.outcome.source == "computed"
    assert result.outcome.verdict == "not_supported"
    assert result.outcome.ci_level == 0.95
    assert (result.outcome.ci_low, result.outcome.ci_high) == analysis.bootstrap_ci(differences)
    assert result.recomputation is not None
    assert result.recomputation["reported"]["estimate"] == 0.111268
    assert result.recomputation["reported"]["ci_level"] == 0.8
    assert result.recomputation["computed"]["ci_level"] == 0.95
    assert result.recomputation["computed"]["estimate"] == pytest.approx(-0.122)
    assert result.recomputation["mismatch"] is True


@pytest.mark.parametrize(("key", "paired"), [("seed", True), ("split_id", True), (None, False)])
def test_recompute_observations(key: str | None, paired: bool) -> None:
    erp = external_example("erp-dropout")
    comparison = erp["results"]["comparisons"][0]
    comparison["per_seed"] = None
    for job in erp["design"]["jobs"]:
        for field in ("seed", "split_id"):
            if key != field:
                job[field] = None
    result = external_erp.analyse_comparison(erp, external_erp.validate_erp(erp)[0])
    assert result.outcome.source == "computed"
    assert result.outcome.estimate == pytest.approx(0.11124)
    assert (result.design == "paired") is paired
    assert (result.outcome.differences is not None) is paired


@pytest.mark.parametrize("paired", [True, False])
def test_small_erp_sample_is_inconclusive(paired: bool) -> None:
    erp = external_example("erp-dropout")
    primary = erp["results"]["comparisons"][0]
    if paired:
        primary["per_seed"] = [0.1, 0.2, 0.2, 0.3]
        reason = "only 4 paired units; at least 5 paired units are needed"
    else:
        primary["per_seed"] = None
        primary["run_ids"].remove(primary["run_ids"][0])
        reason = "only 4 observations in the smaller arm; at least 5 per arm are needed"
    result = external_erp.analyse_comparison(erp, external_erp.validate_erp(erp)[0])
    assert result.outcome.verdict == "inconclusive"
    assert result.outcome.verdict_rule == reason


@pytest.mark.parametrize(("level", "verdict"), [(0.4, "inconclusive"), (0.90, "supported")])
def test_reported_erp_interval_requires_at_least_90_percent(level: float, verdict: str) -> None:
    erp = external_example("erp-dropout")
    for obs in erp["results"]["observations"]:
        obs.update(status="not_recorded", value=None)
    primary = erp["results"]["comparisons"][0]
    primary.update(per_seed=None, ci_level=level)
    result = external_erp.analyse_comparison(erp, external_erp.validate_erp(erp)[0]).outcome
    assert (result.source, result.ci_level, result.verdict) == ("author_reported", level, verdict)
    if level < 0.90:
        assert result.verdict_rule == "the reported interval level is below 0.90"


@pytest.mark.parametrize("level", [0, 1, -0.1, 1.1])
def test_erp_rejects_out_of_range_interval_level(level: float) -> None:
    erp = external_example("erp-dropout")
    erp["results"]["comparisons"][0]["ci_level"] = level
    with pytest.raises(InvalidUpload) as error:
        external_erp.validate_erp(erp)
    assert error.value.errors[0]["field"] == "results.comparisons[0].ci_level"


def test_large_erp_per_seed_uses_paired_t_interval() -> None:
    erp = external_example("erp-dropout")
    erp["results"]["comparisons"][0]["per_seed"] = [1, 3] * 1_000 + [2]
    outcome = external_erp.analyse_comparison(erp, external_erp.validate_erp(erp)[0]).outcome
    assert outcome.ci_method == "paired Student t interval"
    assert outcome.ci_low == pytest.approx(2 - 1.961151 / 2001**0.5)
    assert outcome.ci_high == pytest.approx(2 + 1.961151 / 2001**0.5)


def test_erp_rejects_more_than_100000_per_seed_values() -> None:
    erp = external_example("erp-dropout")
    erp["results"]["comparisons"][0]["per_seed"] = [1] * 100_001
    with pytest.raises(InvalidUpload) as error:
        external_erp.validate_erp(erp)
    assert error.value.errors[0]["field"] == "results.comparisons[0].per_seed"


def test_erp_observations_limit_is_per_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    erp = external_example("erp-fl")
    erp["results"]["comparisons"][0]["per_seed"] = None
    counts = Counter(obs["run_id"] for obs in erp["results"]["observations"])
    limit = sum(list(counts.values())[:16])
    monkeypatch.setattr(external, "MAX_VALUES", limit)
    assert external_erp.validate_erp(erp)
    erp["results"]["observations"].append(
        {**erp["results"]["observations"][0], "observation_id": "additional"}
    )
    with pytest.raises(InvalidUpload) as error:
        external_erp.validate_erp(erp)
    assert error.value.errors[0]["field"] == "results.observations"


def test_decision_boundary_minimum_and_missing_interval() -> None:
    erp = external_example("erp-dropout")
    erp["results"]["observations"] = []
    for flag in erp["results"]["flags"]:
        flag["affected_ids"] = []
    erp["figures"] = []
    primary = erp["results"]["comparisons"][0]
    primary.update(per_seed=None, estimate=0.03, ci_low=0.01, ci_high=0.04)
    mapped = external_erp.analyse_comparison(erp, external_erp.validate_erp(erp)[0])
    assert "minimum effect" in mapped.outcome.verdict_rule
    primary.update(estimate=-0.03, ci_low=-0.06, ci_high=0)
    mapped = external_erp.analyse_comparison(erp, external_erp.validate_erp(erp)[0])
    assert mapped.outcome.verdict == "inconclusive"
    primary.update(ci_low=None, ci_high=None, ci_level=None)
    mapped = external_erp.analyse_comparison(erp, external_erp.validate_erp(erp)[0])
    assert mapped.outcome.verdict == "inconclusive"
    assert "no confidence interval" in mapped.outcome.verdict_rule
    for comparison in erp["results"]["comparisons"]:
        comparison["role"] = "robustness"
    with pytest.raises(InvalidUpload, match="invalid external results upload") as error:
        external_erp.validate_erp(erp)
    assert error.value.errors[0]["field"] == "results.comparisons"


def test_method_description_reads_as_sentences() -> None:
    text = external_erp._method_description(
        {
            "method": "Paired runs, counting non-reaching runs.",
            "comparison": "Aware versus standard aggregation.",
            "unit_of_analysis": "simulation seed",
            "interval": "percentile bootstrap, seed 0",
        }
    )
    assert text == (
        "Paired runs, counting non-reaching runs. Aware versus standard aggregation. "
        "Unit of analysis: simulation seed."
    )
    assert ".." not in text and "bootstrap" not in text

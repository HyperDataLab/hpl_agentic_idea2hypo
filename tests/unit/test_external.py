from __future__ import annotations

import base64
import hashlib
import statistics

import pytest

from idea2hypothesis.experiment import analysis, external, external_erp
from idea2hypothesis.experiment.evidence import build_external_evidence_pack
from tests.fixtures.fixture_external import (
    EXAMPLES,
    FIXTURE_EXTERNAL_HYPOTHESIS,
    FIXTURE_SVG,
    external_example,
)


def validate(body: dict, **files: object) -> external.Upload:
    return external.validate_upload(body, hypothesis=FIXTURE_EXTERNAL_HYPOTHESIS, files=files)


def test_examples() -> None:
    raw = validate(external_example("paired-raw"))
    csv = (EXAMPLES / "paired-raw.csv").read_bytes()
    from_csv = validate(external_example("paired-raw.header"), csv=csv.decode())
    assert raw.data == from_csv.data
    assert from_csv.record()["files"]["csv"]["sha256"] == hashlib.sha256(csv).hexdigest()
    assert external.analyse(raw).verdict == "supported"
    assert external.analyse(validate(external_example("independent-raw"))).verdict == (
        "consistent_in_simulation"
    )
    assert external.analyse(validate(external_example("summary-only"))).verdict == "supported"
    for upload in (
        raw,
        from_csv,
        validate(external_example("independent-raw")),
        validate(external_example("summary-only")),
    ):
        erp = external_erp.convert_simple(upload, "upload-1", "2026-12-05T00:00:00Z")
        (selection,) = external_erp.validate_erp(erp)
        assert erp["status"] == "partial"
        assert erp["quality"]["validation"]["warnings"]
        observations = erp["results"]["observations"]
        assert len(observations) == sum(
            len(upload.data.get("values", {}).get(a, [])) for a in ("baseline", "treatment")
        )
        assert len(erp["execution"]["attempts"]) == len(observations)
        mapped = external_erp.analyse_comparison(erp, selection, upload)
        assert mapped.outcome == external.analyse(upload)
    assert {p.name for p in EXAMPLES.iterdir()} == {
        "paired-raw.json",
        "paired-raw.header.json",
        "paired-raw.csv",
        "independent-raw.json",
        "summary-only.json",
        "erp-dropout.json",
        "erp-fl.json",
    }


def test_validation_collects_field_paths() -> None:
    body = external_example("paired-raw")
    body.update(
        schema_version=True,
        unit=None,
        unexpected=2,
        method_description="short",
        code_url="http://example.com",
        arms={"baseline": "", "extra": "unknown"},
        values={
            "baseline": [1, 2],
            "treatment": [None, "2", float("nan"), True],
            "units": ["same", "same", 2],
        },
        summary={"estimate": 1, "ci_low": 2, "ci_high": 0, "ci_level": 1, "n": 2.5},
    )
    with pytest.raises(external.InvalidUpload) as error:
        validate(body)
    fields = {e["field"] for e in error.value.errors}
    assert fields == {
        "schema_version",
        "unit",
        "unexpected",
        "method_description",
        "code_url",
        "arms.extra",
        "arms.baseline",
        "arms.treatment",
        "values",
        "values.treatment",
        "values.treatment[0]",
        "values.treatment[1]",
        "values.treatment[2]",
        "values.treatment[3]",
        "values.units",
        "values.units[1]",
        "values.units[2]",
        "summary.ci_low",
        "summary.ci_high",
        "summary.ci_level",
        "summary.n",
    }


def test_csv_independent_and_paired_without_units() -> None:
    header = external_example("paired-raw.header")
    values = validate(header, csv="\ufeffbaseline,treatment\r\n1,2\r\n3,4\r\n").data["values"]
    assert values == {"baseline": [1, 3], "treatment": [2, 4]}
    header["design"] = "independent"
    raw = "arm,value\nbaseline,1\ntreatment,1e1\nbaseline,-2\ntreatment,.5\ntreatment,5.\n"
    assert validate(header, csv=raw).data["values"] == {
        "baseline": [1, -2],
        "treatment": [10, 0.5, 5],
    }
    with pytest.raises(external.InvalidUpload) as error:
        validate(header, csv=raw + "BASELINE,12\nbaseline,INF\n")
    assert {e["field"] for e in error.value.errors} == {"files.csv[6].arm", "values.baseline[2]"}


def test_csv_limits() -> None:
    header = external_example("paired-raw.header")
    for csv in ("x" * (external.FILE_LIMIT + 1), "baseline,treatment\n" + "1,2\n" * 100_001):
        with pytest.raises(external.InvalidUpload) as error:
            validate(header, csv=csv)
        assert error.value.errors[0]["field"] == "files.csv"


def test_json_values_limit_is_per_arm() -> None:
    body = external_example("independent-raw")
    body["values"] = {"baseline": [1] * 100_000, "treatment": [2] * 100_001}
    with pytest.raises(external.InvalidUpload) as error:
        validate(body)
    assert error.value.errors == [
        {"field": "values.treatment", "message": "must contain at most 100000 values"}
    ]


@pytest.mark.parametrize(
    ("p", "df", "expected"),
    [
        (0.975, 1, 12.7062),
        (0.975, 10, 2.2281),
        (0.95, 30, 1.6973),
        (0.025, 10, -2.2281),
        (0.975, 1e8, 1.959964),
    ],
)
def test_student_t_quantile(p: float, df: float, expected: float) -> None:
    assert external.student_t_quantile(p, df) == pytest.approx(expected, abs=0.0001)


def test_welch_summary() -> None:
    body = external_example("summary-only")
    body["design"] = "independent"
    body["summary"] = {
        "baseline": {"n": 6, "mean": 10, "sd": 2},
        "treatment": {"n": 6, "mean": 13, "sd": 2},
    }
    outcome = external.analyse(validate(body))
    assert outcome.source == "author_reported"
    assert outcome.ci_method == "Welch t interval from reported n, mean and sd"
    assert outcome.estimate == 3
    assert outcome.n_total == 12 and outcome.n_min == 6
    assert outcome.ci_low == pytest.approx(3 - 2.228139 * (4 / 3) ** 0.5)
    assert outcome.ci_high == pytest.approx(3 + 2.228139 * (4 / 3) ** 0.5)
    # Unequal arm sizes and sample variances give noninteger degrees of freedom.
    lo, hi = external.welch_interval({"n": 10, "mean": 0, "sd": 1}, {"n": 17, "mean": 4, "sd": 2})
    assert (lo, hi) == pytest.approx((2.806431, 5.193569), abs=0.000001)


def test_bootstrap_is_reproducible_and_uses_paired_rng() -> None:
    raw = validate(external_example("paired-raw"))
    outcome = external.analyse(raw)
    assert (outcome.ci_low, outcome.ci_high) == analysis.bootstrap_ci(
        analysis.paired_differences(raw.data["values"])
    )
    lo, hi = external.bootstrap_independent([1, 2, 3], [3, 4, 5, 6])
    assert (lo, hi) == pytest.approx((13 / 12, 47 / 12))
    assert (lo, hi) == external.bootstrap_independent([1, 2, 3], [3, 4, 5, 6])


def test_independent_switches_to_welch_above_2000_in_either_arm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(analysis, "BOOTSTRAP_RESAMPLES", 10)
    body = external_example("independent-raw")
    base, treat = [1, 3] * 1_000, [4, 8] * 100
    body["values"] = {"baseline": base, "treatment": treat}
    assert external.analyse(validate(body)).ci_method.startswith("percentile bootstrap")
    base.append(2)
    expected = external.welch_interval(
        *(
            {"n": len(xs), "mean": statistics.mean(xs), "sd": statistics.stdev(xs)}
            for xs in (base, treat)
        )
    )
    outcome = external.analyse(validate(body))
    assert outcome.ci_method == "Welch t interval"
    assert outcome.ci_level == 0.95
    assert (outcome.ci_low, outcome.ci_high) == pytest.approx(expected)


def test_simple_reported_interval_below_90_percent_is_inconclusive() -> None:
    body = external_example("summary-only")
    body["summary"]["ci_level"] = 0.4
    outcome = external.analyse(validate(body))
    assert outcome.verdict == "inconclusive"
    assert outcome.verdict_rule == "the reported interval level is below 0.90"


@pytest.mark.parametrize(
    ("origin", "positive", "negative"),
    [
        ("real", "supported", "not_supported"),
        ("public_dataset", "supported", "not_supported"),
        ("synthetic", "consistent_in_simulation", "contradicted_in_simulation"),
    ],
)
def test_origin_and_verdict_labels(origin: str, positive: str, negative: str) -> None:
    body = {**external_example("summary-only"), "data_origin": origin}
    assert external.analyse(validate(body)).verdict == positive
    body["summary"].update(ci_low=-2, estimate=-1, ci_high=0)
    assert external.analyse(validate(body)).verdict == negative
    body["summary"]["ci_high"] = 2
    assert external.analyse(validate(body)).verdict == "inconclusive"
    assert external.FE_VERDICT[positive] == "supported"
    assert external.FE_VERDICT[negative] == "not_supported"
    assert external.FE_VERDICT["inconclusive"] == "insufficient"


@pytest.mark.parametrize(
    ("design", "base", "treat", "reason"),
    [
        ("paired", [1] * 5, [1] * 5, "same constant"),
        ("paired", [1] * 5, [2] * 5, "each arm"),
        ("paired", [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], "exactly the baseline"),
        ("independent", [1] * 5, [1] * 6, "same constant"),
        ("independent", [1] * 5, [2] * 6, "each arm"),
        ("paired", [1, 2], [3, 4], "at least 5"),
        ("independent", [1, 2], [3, 4, 5], "at least 5"),
    ],
)
def test_raw_verdict_guards(design: str, base: list[int], treat: list[int], reason: str) -> None:
    body = {
        **external_example("paired-raw"),
        "design": design,
        "values": {"baseline": base, "treatment": treat},
    }
    outcome = external.analyse(validate(body))
    assert outcome.verdict == "inconclusive" and reason in outcome.verdict_rule


def test_constant_paired_shift_and_two_sided_prediction() -> None:
    body = external_example("paired-raw")
    body["values"] = {"baseline": [1, 2, 3, 4, 5], "treatment": [3, 4, 5, 6, 7]}
    h = {**FIXTURE_EXTERNAL_HYPOTHESIS, "prediction": "!= 0"}
    upload = external.validate_upload(body, hypothesis=h)
    assert external.analyse(upload).verdict == "supported"
    body = external_example("summary-only")
    body["summary"].update(ci_low=0, estimate=0, ci_high=0)
    assert external.analyse(external.validate_upload(body, hypothesis=h)).verdict == "inconclusive"


@pytest.mark.parametrize(
    "payload",
    [
        b"<script/>",
        b'<g onclick="alert(1)"/>',
        b'<use href="https://example.org/image"/>',
        b'<use href="java&#x73;cript:alert(1)"/>',
        b'<rect fill="url(https://example.org/p)"/>',
        b"<foreignObject/>",
        b"<style/>",
        b'<g xml:base="https://example.org/"/>',
    ],
)
def test_svg_refuses_active_content(payload: bytes) -> None:
    svg = b'<svg xmlns="http://www.w3.org/2000/svg">' + payload + b"</svg>"
    with pytest.raises(external.InvalidUpload) as error:
        validate(
            external_example("summary-only"),
            figures=[
                {
                    "name": "plot.svg",
                    "content_type": "image/svg+xml",
                    "caption": "Plot",
                    "base64": base64.b64encode(svg).decode(),
                }
            ],
        )
    assert error.value.errors[0]["field"] == "files.figures[0].base64"


@pytest.mark.parametrize(
    ("example", "origin", "figures", "limitations"),
    [
        ("paired-raw", "real", ["F1", "F2"], {"L2.few_seeds", "L9.external_run"}),
        (
            "independent-raw",
            "synthetic",
            ["F2"],
            {"L1.synthetic", "L2.few_seeds", "L9.external_run"},
        ),
        (
            "summary-only",
            "public_dataset",
            ["F2"],
            {"L2.few_seeds", "L8.author_reported", "L9.external_run"},
        ),
    ],
)
def test_evidence_pack(
    example: str, origin: str, figures: list[str], limitations: set[str]
) -> None:
    body = {**external_example(example), "data_origin": origin}
    figure = {
        "name": "plot.svg",
        "content_type": "image/svg+xml",
        "caption": "Effects by seed",
        "base64": base64.b64encode(FIXTURE_SVG).decode(),
    }
    upload = validate(body, figures=[figure])
    outcome = external.analyse(upload)
    plan = external.build_plan(upload, body.get("hypothesis_id", "E1"), "parent", outcome)
    result = external.build_result(plan, outcome)
    file = {
        "id": "U1",
        "file": "stage-12/figures/U1.svg",
        "caption": figure["caption"],
        "sha256": upload.figures[0].sha256,
    }
    pack = build_external_evidence_pack(
        run_id="engine",
        plan=plan,
        upload=upload,
        outcome=outcome,
        result=result,
        uploaded_figures=[file],
        cards=[{"card_id": "C1", "cite_key": "Example", "evidence_scope": "abstract"}],
    )
    assert pack["identity"]["run_id"] == "engine"
    assert pack["params_status"] == "not_applicable" and pack["params"] == []
    assert pack["design"]["design"] == body["design"]
    assert pack["uploaded_figures"] == [file]
    assert [f["id"] for f in pack["figures"]] == figures
    assert {item["id"] for item in pack["limitations_seed"]} == limitations
    claims = {item["id"]: item["text"] for item in pack["claims_allowed"]}
    assert ("in simulation" if origin == "synthetic" else "on the described data") in (
        claims["R1.verdict"]
    )
    assert set(claims) == {"R1.estimate", "R1.ci", "R1.verdict", "D1.units", "D1.arms", "D1.metric"}
    assert ("as reported by the authors" in claims["R1.estimate"]) == ("summary" in body)
    assert ("supported" in pack["claims_forbidden"][2]["text"]) == (origin == "synthetic")
    assert bool(pack["results"]["values_sha256"]) == ("values" in body)
    assert len(pack["tables"]) == int("values" in body)
    if "hypothesis_id" in body:
        assert pack["evidence_refs"] == [
            {"card_id": "C1", "cite_key": "Example", "doi": None, "abstract_only": True},
        ]

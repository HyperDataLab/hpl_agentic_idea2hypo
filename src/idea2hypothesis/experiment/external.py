"""Validate external uploads and compute their results without model or filesystem access."""

from __future__ import annotations

import base64
import binascii
import csv
import hashlib
import io
import json
import math
import random
import re
import statistics
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit
from xml.etree import ElementTree

from idea2hypothesis.experiment import analysis
from idea2hypothesis.experiment.harness import ARMS

KIND = "external"
SUPPORTED = "supported"
NOT_SUPPORTED = "not_supported"
FE_VERDICT = {**analysis.FE_VERDICT, SUPPORTED: SUPPORTED, NOT_SUPPORTED: NOT_SUPPORTED}
FILE_LIMIT = 2 * 1024 * 1024
CSV_ROWS = 100_000
_MISSING = object()
_HYPOTHESIS_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")
_FIELDS = {
    "schema_version",
    "kind",
    "hypothesis_id",
    "hypothesis",
    "metric",
    "unit",
    "arms",
    "design",
    "method_description",
    "data_origin",
    "dataset_description",
    "tool",
    "code_url",
    "values",
    "summary",
}
_ARM_STATS = ("n", "mean", "sd")
_CI = ("estimate", "ci_low", "ci_high", "ci_level")
_SVG_NS = "{http://www.w3.org/2000/svg}"
_SVG_TAGS = frozenset(
    [
        "svg",
        "g",
        "defs",
        "title",
        "desc",
        "metadata",
        "symbol",
        "use",
        "path",
        "rect",
        "circle",
        "ellipse",
        "line",
        "polyline",
        "polygon",
        "text",
        "tspan",
        "textPath",
        "clipPath",
        "mask",
        "pattern",
        "linearGradient",
        "radialGradient",
        "stop",
        "marker",
    ]
)
_FRAGMENT = re.compile(r"#[\w.-]+")


class InvalidUpload(ValueError):
    def __init__(self, errors: list[dict[str, str]]) -> None:
        super().__init__("invalid external results upload")
        self.errors = errors


def digest(value: Any) -> str:
    """SHA-256 of compact key-sorted UTF-8 JSON."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


@dataclass(frozen=True)
class Figure:
    name: str
    extension: str
    caption: str
    data: bytes

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()

    @property
    def content_type(self) -> str:
        return "image/png" if self.extension == "png" else "image/svg+xml"


@dataclass(frozen=True)
class Upload:
    data: dict[str, Any]
    hypothesis: dict[str, Any]
    csv_sha256: str | None
    figures: list[Figure]

    def record(self) -> dict[str, Any]:
        return {
            **self.data,
            "files": {
                "csv": {"sha256": self.csv_sha256} if self.csv_sha256 else None,
                "figures": [
                    {
                        "name": f.name,
                        "content_type": f.content_type,
                        "caption": f.caption,
                        "sha256": f.sha256,
                    }
                    for f in self.figures
                ],
            },
        }


class _Validation:
    def __init__(self) -> None:
        self.errors: list[dict[str, str]] = []

    def add(self, field: str, message: str) -> None:
        self.errors.append({"field": field.encode(errors="replace").decode(), "message": message})

    def object(self, value: Any, path: str, fields: set[str]) -> dict[str, Any]:
        if not isinstance(value, dict):
            self.add(path, "must be an object")
            return {}
        for key in value:
            if key not in fields:
                self.add(f"{path}.{key}" if path else key, "unknown field")
        return value

    def text(self, value: Any, path: str, minimum: int = 1, maximum: int | None = None) -> str:
        if isinstance(value, str):
            value = value.strip()
            if (
                len(value) >= minimum
                and (maximum is None or len(value) <= maximum)
                and not any(0xD800 <= ord(c) <= 0xDFFF or c == "\0" for c in value)
            ):
                return value
        size = f"{minimum} to {maximum}" if maximum is not None else f"at least {minimum}"
        noun = "character" if maximum is None and minimum == 1 else "characters"
        self.add(path, f"must be text with {size} {noun}")
        return ""

    def choice(self, value: Any, path: str, choices: tuple[str, ...]) -> None:
        if value not in choices:
            self.add(path, f"must be one of {', '.join(choices)}")

    def number(self, value: Any, path: str) -> float | None:
        if type(value) in (int, float):
            try:
                if math.isfinite(value):
                    return float(value)
            except OverflowError:
                pass
        self.add(path, "must be a finite number")
        return None

    def count(self, value: Any, path: str, minimum: int = 2) -> int | None:
        if type(value) is int and value >= minimum:
            if self.number(value, path) is not None:
                return value
        else:
            self.add(path, f"must be an integer of at least {minimum}")
        return None

    def prediction(self, value: Any, path: str) -> str:
        if isinstance(value, str):
            value = value.strip().replace("!=", "≠")
            try:
                analysis.zone_from_prediction(value)
                return value
            except ValueError:
                pass
        self.add(path, "must be > 0, < 0, ≠ 0, or != 0")
        return ""


def _hypothesis(
    check: _Validation, body: dict[str, Any], existing: Any
) -> tuple[str | None, dict[str, Any]]:
    has_id, has_new = "hypothesis_id" in body, "hypothesis" in body
    if has_id == has_new:
        check.add("hypothesis", "provide exactly one of hypothesis_id or hypothesis")
    if has_id:
        identifier = body["hypothesis_id"]
        if not isinstance(identifier, str) or not _HYPOTHESIS_ID.fullmatch(identifier):
            check.add("hypothesis_id", "must be a valid hypothesis id")
        elif not isinstance(existing, dict) or existing.get("id") != identifier:
            check.add("hypothesis_id", "must refer to a hypothesis of the parent run")
        else:
            check.text(existing.get("statement"), "hypothesis.statement")
            check.prediction(existing.get("prediction"), "hypothesis.prediction")
            check.text(existing.get("falsification_criteria"), "hypothesis.falsification_criteria")
            if not has_new:
                return identifier, existing
    if has_new:
        path = "hypothesis"
        fields = {"statement", "prediction", "falsification_text"}
        data = check.object(body[path], path, fields)
        return None, {
            "statement": check.text(data.get("statement"), f"{path}.statement"),
            "prediction": check.prediction(data.get("prediction"), f"{path}.prediction"),
            "falsification_criteria": check.text(
                data.get("falsification_text"), f"{path}.falsification_text"
            ),
            "evidence_refs": [],
        }
    return None, {}


def _values(check: _Validation, value: Any, design: Any) -> dict[str, Any]:
    fields = set(ARMS) if design == "independent" else {*ARMS, "units"}
    data = check.object(value, "values", fields)
    normal: dict[str, Any] = {}
    for arm in ARMS:
        xs = data.get(arm)
        path = f"values.{arm}"
        if not isinstance(xs, list):
            check.add(path, "must be an array")
            continue
        if len(xs) < 2:
            check.add(path, "must contain at least 2 values")
        normal[arm] = [check.number(x, f"{path}[{i}]") for i, x in enumerate(xs)]
    base, treat = normal.get("baseline"), normal.get("treatment")
    if design == "paired" and base is not None and treat is not None and len(base) != len(treat):
        check.add("values.treatment", "must have the same length as baseline")
    if "units" in data and design != "independent":
        units = data["units"]
        if not isinstance(units, list):
            check.add("values.units", "must be an array of unique strings")
        else:
            if base is not None and len(units) != len(base):
                check.add("values.units", "must have one entry per pair")
            seen: set[str] = set()
            for i, unit in enumerate(units):
                path = f"values.units[{i}]"
                if not isinstance(unit, str):
                    check.add(path, "must be a string")
                else:
                    check.text(unit, path, 0)
                    if unit in seen:
                        check.add(path, "must be unique")
                    seen.add(unit)
            normal["units"] = units
    return normal


def _summary(check: _Validation, value: Any, design: Any) -> dict[str, Any]:
    fields = {*ARMS, *_CI, "n"}
    data = check.object(value, "summary", fields)
    has_arms, has_ci = bool(data.keys() & set(ARMS)), bool(data.keys() & {*_CI, "n"})
    if has_arms and has_ci:
        check.add("summary", "provide per-arm statistics or a reported interval")
    normal: dict[str, Any] = {}
    if has_arms:
        for arm in ARMS:
            path = f"summary.{arm}"
            stats = check.object(data.get(arm), path, set(_ARM_STATS))
            sd = check.number(stats.get("sd"), f"{path}.sd")
            if sd is not None and sd < 0:
                check.add(f"{path}.sd", "must be non-negative")
            normal[arm] = {
                "n": check.count(stats.get("n"), f"{path}.n"),
                "mean": check.number(stats.get("mean"), f"{path}.mean"),
                "sd": sd,
            }
        if (
            design == "paired"
            and all(normal[a]["n"] is not None for a in ARMS)
            and normal["baseline"]["n"] != normal["treatment"]["n"]
        ):
            check.add("summary.treatment.n", "must match baseline n for a paired design")
    if has_ci or not has_arms:
        normal.update({k: check.number(data.get(k), f"summary.{k}") for k in _CI})
        lo, est, hi, level = (normal[k] for k in ("ci_low", "estimate", "ci_high", "ci_level"))
        if lo is not None and est is not None and lo > est:
            check.add("summary.ci_low", "must be at or below the estimate")
        if hi is not None and est is not None and hi < est:
            check.add("summary.ci_high", "must be at or above the estimate")
        if lo is not None and hi is not None and lo > hi:
            check.add("summary.ci_high", "must be at or above ci_low")
        if level is not None and not 0.5 < level < 1:
            check.add("summary.ci_level", "must be between 0.5 and 1, exclusive")
        if "n" in data:
            normal["n"] = check.count(data["n"], "summary.n", minimum=1)
    return normal


def _csv_number(cell: str) -> float | None:
    try:
        return (
            float(cell)
            if re.fullmatch(
                r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", cell.strip()
            )
            else None
        )
    except ValueError:
        return None


def _csv_values(check: _Validation, text: str, design: str) -> dict[str, Any] | None:
    reader = csv.reader(io.StringIO(text.removeprefix("\ufeff"), newline=""), strict=True)
    headers = [["baseline", "treatment"], ["unit", "baseline", "treatment"]]
    if design == "independent":
        headers = [["arm", "value"]]
    values: dict[str, Any] = {arm: [] for arm in ARMS}
    try:
        header = next(reader, [])
        if header not in headers:
            check.add(
                "files.csv", f"expected CSV header {' or '.join(','.join(h) for h in headers)}"
            )
            return None
        if "unit" in header:
            values["units"] = []
        for i, row in enumerate(reader, 1):
            if i > CSV_ROWS:
                check.add("files.csv", f"must contain at most {CSV_ROWS} data rows")
                break
            if len(row) != len(header):
                check.add(f"files.csv[{i}]", f"expected {len(header)} columns")
                continue
            if design == "independent":
                arm, value = row
                if arm in ARMS:
                    values[arm].append(_csv_number(value))
                else:
                    check.add(f"files.csv[{i}].arm", "must be baseline or treatment")
            else:
                if "units" in values:
                    values["units"].append(row[0])
                for arm, value in zip(ARMS, row[-2:], strict=True):
                    values[arm].append(_csv_number(value))
    except csv.Error:
        check.add(f"files.csv[{reader.line_num}]", "invalid CSV row")
    return values


def _safe_svg(data: bytes) -> bool:
    try:
        text = data.decode("utf-8-sig")
        # Reject declarations (including entities) and processing instructions other than XML.
        text = re.sub(r"^<\?xml\s[^?]*\?>", "", text, count=1)
        if re.search(r"<[!?]|javascript\s*:|\x00", text, re.IGNORECASE):
            return False
        root = ElementTree.fromstring(text)
    except (UnicodeError, ElementTree.ParseError, ValueError):
        return False
    if root.tag not in ("svg", f"{_SVG_NS}svg"):
        return False
    for node in root.iter():
        if node.tag.removeprefix(_SVG_NS) not in _SVG_TAGS:
            return False
        for qualified, value in node.attrib.items():
            key = qualified.rsplit("}", 1)[-1].lower()
            if key.startswith("on") or key in {"style", "base"}:
                return False
            if key == "href" and not _FRAGMENT.fullmatch(value):
                return False
            if re.search(r"javascript\s*:|[\\]", value, re.IGNORECASE):
                return False
            if re.search(r"url\s*\(", value, re.IGNORECASE) and not re.fullmatch(
                r"url\(\s*#[\w.-]+\s*\)", value, re.IGNORECASE
            ):
                return False
    return True


def _figures(check: _Validation, items: Any) -> list[Figure]:
    if not isinstance(items, list):
        check.add("files.figures", "must be an array")
        return []
    if len(items) > 4:
        check.add("files.figures", "must contain at most 4 figures")
    figures = []
    extensions = {"image/png": "png", "image/svg+xml": "svg"}
    for i, item in enumerate(items):
        path = f"files.figures[{i}]"
        figure = check.object(item, path, {"name", "content_type", "base64", "caption"})
        name = check.text(figure.get("name"), f"{path}.name")
        caption = check.text(figure.get("caption"), f"{path}.caption", 1, 300)
        content_type = figure.get("content_type")
        extension = extensions.get(content_type) if isinstance(content_type, str) else None
        if extension is None:
            check.add(f"{path}.content_type", "must be image/png or image/svg+xml")
        encoded = figure.get("base64")
        try:
            if not isinstance(encoded, str):
                raise ValueError
            if len(encoded) > 4 * ((FILE_LIMIT + 2) // 3):
                check.add(f"{path}.base64", "figure exceeds 2 MB")
                continue
            data = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error):
            check.add(f"{path}.base64", "must be valid base64")
            continue
        if len(data) > FILE_LIMIT:
            check.add(f"{path}.base64", "figure exceeds 2 MB")
        elif extension == "png":
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                check.add(f"{path}.base64", "must contain a PNG")
            else:
                figures.append(Figure(name, extension, caption, data))
        elif extension == "svg":
            if not _safe_svg(data):
                check.add(f"{path}.base64", "must contain a safe SVG")
            else:
                figures.append(Figure(name, extension, caption, data))
    return figures


def validate_upload(upload: Any, *, hypothesis: Any = None, files: Any = None) -> Upload:
    check = _Validation()
    body = check.object(upload, "", _FIELDS)
    if not isinstance(upload, dict):
        check.errors[0]["field"] = "upload"
    sources = check.object({} if files is None else files, "files", {"csv", "figures"})
    if type(body.get("schema_version")) is not int or body["schema_version"] != 1:
        check.add("schema_version", "must be 1")
    check.choice(body.get("kind"), "kind", ("external_results",))
    identifier, resolved = _hypothesis(check, body, hypothesis)
    design, origin = body.get("design"), body.get("data_origin")
    check.choice(design, "design", ("paired", "independent"))
    check.choice(origin, "data_origin", ("real", "public_dataset", "synthetic"))
    arms = check.object(body.get("arms"), "arms", set(ARMS))
    normal: dict[str, Any] = {
        "schema_version": 1,
        "kind": "external_results",
        "metric": check.text(body.get("metric"), "metric"),
        "unit": check.text(body.get("unit"), "unit"),
        "arms": {a: check.text(arms.get(a), f"arms.{a}") for a in ARMS},
        "design": design,
        "data_origin": origin,
        "method_description": check.text(
            body.get("method_description"), "method_description", 20, 4000
        ),
        "dataset_description": check.text(
            body.get("dataset_description"), "dataset_description", 10, 2000
        ),
    }
    if identifier:
        normal["hypothesis_id"] = identifier
    elif resolved:
        normal["hypothesis"] = {
            "statement": resolved["statement"],
            "prediction": resolved["prediction"],
            "falsification_text": resolved["falsification_criteria"],
        }
    if "tool" in body:
        normal["tool"] = check.text(body["tool"], "tool", 0, 200)
    if "code_url" in body:
        url = normal["code_url"] = check.text(body["code_url"], "code_url")
        try:
            parsed = urlsplit(url)
            if (
                parsed.scheme != "https"
                or not parsed.hostname
                or parsed.username is not None
                or any(c.isspace() or ord(c) < 32 for c in url)
                or "\\" in url
            ):
                raise ValueError
        except ValueError:
            check.add("code_url", "must be an HTTPS URL")

    has_values, has_summary, has_csv = "values" in body, "summary" in body, "csv" in sources
    if has_values + has_summary + has_csv != 1:
        check.add("values", "provide exactly one of values, summary, or a CSV file")
    csv_sha256 = None
    if has_csv:
        csv_text = sources["csv"]
        try:
            csv_bytes = csv_text.encode() if isinstance(csv_text, str) else None
        except UnicodeError:
            csv_bytes = None
        if csv_bytes is None:
            check.add("files.csv", "must be UTF-8 CSV text")
        elif len(csv_bytes) > FILE_LIMIT:
            check.add("files.csv", "CSV exceeds 2 MB")
        elif design in ("paired", "independent"):
            csv_sha256 = hashlib.sha256(csv_bytes).hexdigest()
            csv_values = _csv_values(check, csv_text, design)
            if csv_values is not None:
                normal["values"] = _values(check, csv_values, design)
    if has_values:
        normal["values"] = _values(check, body["values"], design)
    if has_summary:
        normal["summary"] = _summary(check, body["summary"], design)
    figures = _figures(check, sources.get("figures", []))
    if check.errors:
        raise InvalidUpload(check.errors)
    return Upload(normal, resolved, csv_sha256, figures)


def bootstrap_independent(base: list[float], treat: list[float]) -> tuple[float, float]:
    """Resample each arm with replacement at its original sample size."""
    rng = random.Random(0)
    n, m = len(base), len(treat)
    draws = []
    for _ in range(analysis.BOOTSTRAP_RESAMPLES):
        base_mean = sum(rng.choices(base, k=n)) / n
        treat_mean = sum(rng.choices(treat, k=m)) / m
        draws.append(treat_mean - base_mean)
    return analysis.percentile_interval(sorted(draws))


def _beta_fraction(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta function."""
    tiny = 1e-300

    def nonzero(value: float) -> float:
        return math.copysign(tiny, value) if abs(value) < tiny else value

    c = 1.0
    d = 1 / nonzero(1 - (a + b) * x / (a + 1))
    fraction = d
    for m in range(1, 201):
        m2 = 2 * m
        step = m * (b - m) * x / ((a + m2 - 1) * (a + m2))
        d = 1 / nonzero(1 + step * d)
        c = nonzero(1 + step / c)
        fraction *= d * c
        step = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1))
        d = 1 / nonzero(1 + step * d)
        c = nonzero(1 + step / c)
        fraction *= d * c
        if abs(d * c - 1) < 1e-13:
            break
    return fraction


def _regularized_beta(a: float, b: float, x: float) -> float:
    if x <= 0 or x >= 1:
        return x
    factor = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1) / (a + b + 2):
        return factor * _beta_fraction(a, b, x) / a
    return 1 - factor * _beta_fraction(b, a, 1 - x) / b


def student_t_quantile(probability: float, df: float) -> float:
    """Invert the Student t tail by bisection, including fractional degrees of freedom."""
    if not 0 < probability < 1 or not df > 0:
        raise ValueError("probability must be in (0, 1) and df must be positive")
    if probability == 0.5:
        return 0.0
    tail = min(probability, 1 - probability)
    if df >= 1e7:
        # The first two terms of the large-df expansion avoid cancellation in the beta function.
        z = -statistics.NormalDist().inv_cdf(tail)
        quantile = z + ((z**3 + z) / 4 + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df)) / df
    else:
        lo, hi = 0.0, 1.0

        def upper(t: float) -> float:
            return _regularized_beta(df / 2, 0.5, df / (df + t * t)) / 2

        while upper(hi) > tail:
            hi *= 2
        for _ in range(60):
            mid = (lo + hi) / 2
            if upper(mid) > tail:
                lo = mid
            else:
                hi = mid
        quantile = (lo + hi) / 2
    return quantile if probability > 0.5 else -quantile


def welch_interval(base: dict[str, Any], treat: dict[str, Any]) -> tuple[float, float]:
    """95% Welch–Satterthwaite interval from reported arm summaries."""
    n, m = base["n"], treat["n"]
    base_se, treat_se = base["sd"] / math.sqrt(n), treat["sd"] / math.sqrt(m)
    se = math.hypot(base_se, treat_se)
    estimate = treat["mean"] - base["mean"]
    if se == 0:
        return estimate, estimate
    # Use relative contributions so squaring a very large or very small SD is unnecessary.
    df = 1 / ((base_se / se) ** 4 / (n - 1) + (treat_se / se) ** 4 / (m - 1))
    margin = student_t_quantile((1 + analysis.CI_LEVEL) / 2, df) * se
    return estimate - margin, estimate + margin


@dataclass(frozen=True)
class Outcomes:
    arms: dict[str, dict[str, Any]] | None
    units: list[int | str] | None
    differences: list[float] | None
    estimate: float
    ci_low: float
    ci_high: float
    ci_level: float
    ci_method: str
    n_total: int | None
    n_min: int | None
    source: str
    verdict: str
    verdict_rule: str


def _descriptives(xs: list[float]) -> dict[str, Any]:
    sd = statistics.stdev(xs)
    if not math.isfinite(sd):
        raise ValueError("arm standard deviation exceeds numeric range")
    return {
        "n": len(xs),
        "mean": statistics.mean(xs),
        "sd": sd,
        "min": min(xs),
        "max": max(xs),
    }


def _raw(
    values: dict[str, Any], paired: bool
) -> tuple[
    dict[str, dict[str, Any]],
    list[int | str] | None,
    list[float] | None,
    float,
    float,
    float,
    str,
    str | None,
]:
    base, treat = (values[a] for a in ARMS)
    arms = {a: _descriptives(values[a]) for a in ARMS}
    differences = analysis.paired_differences(values) if paired else None
    if differences is not None and not all(map(math.isfinite, differences)):
        raise ValueError("paired differences exceed numeric range")
    unit_ids = values.get("units", list(range(len(base)))) if paired else None
    degenerate = analysis.degenerate_rule(base, treat, differences or [])
    if paired:
        estimate = statistics.mean(differences)
        scaled, scale = _bootstrap_scale(differences)
        low, high = analysis.bootstrap_ci(scaled)
        method = "percentile bootstrap of paired differences"
    else:
        estimate = arms["treatment"]["mean"] - arms["baseline"]["mean"]
        scaled, scale = _bootstrap_scale(base + treat)
        low, high = bootstrap_independent(scaled[: len(base)], scaled[len(base) :])
        method = "percentile bootstrap of the difference in means"
        if degenerate:
            degenerate = degenerate.replace(" on every seed", "")
    method += f", {analysis.BOOTSTRAP_RESAMPLES} resamples, seed 0"
    return arms, unit_ids, differences, estimate, low * scale, high * scale, method, degenerate


def _bootstrap_scale(xs: list[float]) -> tuple[list[float], float]:
    """Keep intermediate sums finite for values near the floating point limit."""
    scale = max(map(abs, xs))
    if scale > 1e308 / len(xs):
        return [x / scale for x in xs], scale
    return xs, 1.0


def _verdict(
    low: float,
    high: float,
    zone: list[float | None],
    origin: str,
    paired: bool,
    n_min: int | None,
    n_total: int | None,
    degenerate: str | None,
) -> tuple[str, str]:
    minimum = analysis.MIN_PAIRED
    if n_min is not None and n_min < minimum:
        units = "paired units" if paired else "observations in the smaller arm"
        required = "paired units" if paired else "per arm"
        return (
            analysis.INCONCLUSIVE,
            f"only {n_min} {units}; at least {minimum} {required} are needed",
        )
    if not paired and n_min is None and n_total is not None and n_total < 2 * minimum:
        return (
            analysis.INCONCLUSIVE,
            f"only {n_total} observations total; at least {minimum} per arm are needed",
        )
    if degenerate:
        return analysis.INCONCLUSIVE, degenerate
    label, rule = analysis.verdict(low, high, zone)
    if origin != "synthetic" and label != analysis.INCONCLUSIVE:
        label = FE_VERDICT[label]
    return label, rule


def analyse(upload: Upload) -> Outcomes:
    """Compute the interval and verdict from a validated upload."""
    data = upload.data
    paired = data["design"] == "paired"
    level = analysis.CI_LEVEL
    arms = units = differences = degenerate = n_total = n_min = None
    source = "computed" if "values" in data else "author_reported"
    try:
        if source == "computed":
            arms, units, differences, estimate, low, high, method, degenerate = _raw(
                data["values"], paired
            )
        elif "estimate" in data["summary"]:
            summary = data["summary"]
            estimate, low, high, level = (summary[k] for k in _CI)
            method = "reported by the authors"
            n_total = summary.get("n")
            n_min = n_total if paired else None
        else:
            arms = {a: {**data["summary"][a], "min": None, "max": None} for a in ARMS}
            base, treat = (arms[a] for a in ARMS)
            estimate = treat["mean"] - base["mean"]
            low, high = welch_interval(base, treat)
            method = "Welch t interval from reported n, mean and sd"
        if arms is not None:
            n_min = min(arms[a]["n"] for a in ARMS)
            n_total = n_min if paired else sum(arms[a]["n"] for a in ARMS)
        if not all(map(math.isfinite, (estimate, low, high))):
            raise ValueError("estimate or interval exceeds numeric range")
        if differences is not None and not math.isfinite(statistics.stdev(differences)):
            raise ValueError("paired standard deviation exceeds numeric range")
    except (ArithmeticError, ValueError) as exc:
        path = "values" if source == "computed" else "summary"
        raise InvalidUpload(
            [{"field": path, "message": "statistics exceed numeric range"}]
        ) from exc
    zone = analysis.zone_from_prediction(upload.hypothesis["prediction"])
    label, rule = _verdict(low, high, zone, data["data_origin"], paired, n_min, n_total, degenerate)
    return Outcomes(
        arms,
        units,
        differences,
        estimate,
        low,
        high,
        level,
        method,
        n_total,
        n_min,
        source,
        label,
        rule,
    )


def build_plan(upload: Upload, hypothesis_id: str, parent_run_id: str, outcome: Outcomes) -> dict:
    h, data = upload.hypothesis, upload.data
    paired = data["design"] == "paired"
    prediction = h["prediction"].strip().replace("!=", "≠")
    return {
        "schema_version": 1,
        "plan_hash": f"sha256:{digest(upload.record())}",
        "hypothesis_id": hypothesis_id,
        "parent_run_id": parent_run_id,
        "report_key": f"{hypothesis_id}.treatment_minus_baseline",
        "metric": data["metric"],
        "unit": data["unit"],
        "arms": data["arms"],
        "estimand": (
            "mean over units of (treatment − baseline)"
            if paired
            else "difference in means (treatment − baseline)"
        ),
        "prediction": prediction,
        "zone": analysis.zone_from_prediction(prediction),
        "falsification_text": h["falsification_criteria"],
        "setting": data["dataset_description"],
        "seeds": outcome.n_total,
        "per_seed_budget_s": None,
        "simulable": None,
        "simulable_reason": None,
        "data_origin": data["data_origin"],
        "claim_scope": "simulation_only" if data["data_origin"] == "synthetic" else "external_data",
        "source": KIND,
        "design": data["design"],
        **{
            k: data.get(k)
            for k in ("method_description", "dataset_description", "tool", "code_url")
        },
    }


def build_result(plan: dict[str, Any], outcome: Outcomes) -> dict[str, Any]:
    return {
        "schema_version": 1,
        **{
            k: plan[k]
            for k in (
                "plan_hash",
                "hypothesis_id",
                "report_key",
                "metric",
                "unit",
                "zone",
                "design",
                "data_origin",
                "claim_scope",
            )
        },
        "n_seeds": outcome.n_min,
        "n_paired": outcome.n_min if plan["design"] == "paired" else None,
        "baseline_mean": outcome.arms["baseline"]["mean"] if outcome.arms else None,
        "treatment_mean": outcome.arms["treatment"]["mean"] if outcome.arms else None,
        **{
            k: getattr(outcome, k)
            for k in (
                "estimate",
                "ci_low",
                "ci_high",
                "ci_level",
                "ci_method",
                "verdict",
                "verdict_rule",
                "source",
            )
        },
        "deterministic": None,
        "attempts": 0,
        "code_sha256": None,
    }

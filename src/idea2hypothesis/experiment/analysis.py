"""Estimate, bootstrap interval and verdict, computed here and never by the model."""

from __future__ import annotations

import math
import random
from typing import Any

MIN_PAIRED = 5
BOOTSTRAP_RESAMPLES = 10_000
CI_LEVEL = 0.95

CONSISTENT = "consistent_in_simulation"
CONTRADICTED = "contradicted_in_simulation"
INCONCLUSIVE = "inconclusive"
FAILED = "failed"
LABELS = (CONSISTENT, CONTRADICTED, INCONCLUSIVE, FAILED)

#: The frontend's ``Verdict`` for each honest label; the label itself travels with it.
FE_VERDICT = {
    CONSISTENT: "supported",
    CONTRADICTED: "not_supported",
    INCONCLUSIVE: "insufficient",
    FAILED: "insufficient",
}

_ZONES: dict[str, list[float | None]] = {
    "> 0": [None, 0.0],
    "< 0": [0.0, None],
    "≠ 0": [0.0, 0.0],
}


def zone_from_prediction(prediction: str) -> list[float | None]:
    """The falsification zone implied by the hypothesis's predicted sign; ``None`` is open."""
    key = prediction.strip().replace("!=", "≠")
    if key not in _ZONES:
        raise ValueError(f"unknown prediction {prediction!r}; expected > 0, < 0 or ≠ 0")
    return list(_ZONES[key])


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def finite_arm_values(values: dict[str, list[Any]], arm: str) -> list[float]:
    return [float(v) for v in values.get(arm) or [] if _finite(v)]


def differences_by_seed(values: dict[str, list[Any]]) -> dict[int, float]:
    """Keep the harness seed indices even when an intervening pair is incomplete."""
    base = values.get("baseline") or []
    treat = values.get("treatment") or []
    return {
        seed: float(t) - float(b)
        for seed, (b, t) in enumerate(zip(base, treat, strict=False))
        if _finite(b) and _finite(t)
    }


def paired_differences(values: dict[str, list[Any]]) -> list[float]:
    return list(differences_by_seed(values).values())


def bootstrap_ci(
    diffs: list[float], *, seed: int = 0, level: float = CI_LEVEL
) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean difference (fixed RNG, reproducible)."""
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOTSTRAP_RESAMPLES)
    )
    return percentile_interval(means, level=level)


def percentile_interval(means: list[float], *, level: float = CI_LEVEL) -> tuple[float, float]:
    """Use the same percentile indices for both bootstrap designs."""
    alpha = (1 - level) / 2
    low = means[int(math.floor(alpha * len(means)))]
    top = int(math.ceil((1 - alpha) * len(means))) - 1
    high = means[min(len(means) - 1, top)]
    return low, high


def _inside(low: float, high: float, zone: list[float | None]) -> bool:
    lo, hi = zone
    return (lo is None or low >= lo) and (hi is None or high <= hi)


def _outside(low: float, high: float, zone: list[float | None]) -> bool:
    lo, hi = zone
    return (hi is not None and low > hi) or (lo is not None and high < lo)


def verdict(low: float, high: float, zone: list[float | None]) -> tuple[str, str]:
    """``(label, rule)`` for an interval against the falsification zone."""
    if _outside(low, high, zone):
        return CONSISTENT, "CI entirely outside the falsification zone, on the predicted side"
    if _inside(low, high, zone) and zone[0] != zone[1]:
        return CONTRADICTED, "CI entirely inside the falsification zone"
    return INCONCLUSIVE, "CI overlaps the edge of the falsification zone"


def mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def analyse(
    plan: dict[str, Any], output: dict[str, Any], *, code_sha256: str, attempts: int
) -> dict[str, Any]:
    """``stage-12/result.json`` from the locked plan and the harness output of the kept attempt."""
    values = output.get("values") or {}
    diffs = paired_differences(values)
    base = finite_arm_values(values, "baseline")
    treat = finite_arm_values(values, "treatment")
    repeat = output.get("repeat") or {}
    deterministic = all(
        _finite(repeat.get(arm)) and _finite((values.get(arm) or [None])[0])
        and math.isclose(float(repeat[arm]), float(values[arm][0]), rel_tol=1e-9, abs_tol=1e-12)
        for arm in ("baseline", "treatment")
    )  # fmt: skip
    result: dict[str, Any] = {
        "schema_version": 1,
        "plan_hash": plan["plan_hash"],
        "code_sha256": code_sha256,
        "hypothesis_id": plan["hypothesis_id"],
        "report_key": plan["report_key"],
        "metric": plan["metric"],
        "unit": plan["unit"],
        "n_seeds": int(plan["seeds"]),
        "n_paired": len(diffs),
        "baseline_mean": mean(base),
        "treatment_mean": mean(treat),
        "estimate": None,
        "ci_low": None,
        "ci_high": None,
        "ci_level": CI_LEVEL,
        "ci_method": (
            f"percentile bootstrap of paired differences, {BOOTSTRAP_RESAMPLES} resamples, seed 0"
        ),
        "zone": plan["zone"],
        "deterministic": deterministic,
        "attempts": attempts,
        "data_origin": plan["data_origin"],
        "claim_scope": plan["claim_scope"],
    }
    if not diffs:
        result.update(verdict=FAILED, verdict_rule="no seed gave a finite value for both arms")
        return result
    estimate = sum(diffs) / len(diffs)
    low, high = bootstrap_ci(diffs)
    result.update(estimate=estimate, ci_low=low, ci_high=high)
    if len(diffs) < MIN_PAIRED:
        result.update(
            verdict=INCONCLUSIVE,
            verdict_rule=f"only {len(diffs)} paired seeds; at least {MIN_PAIRED} are needed",
        )
    elif len(diffs) < int(plan["seeds"]):
        result.update(
            verdict=INCONCLUSIVE,
            verdict_rule=f"{int(plan['seeds']) - len(diffs)} of {plan['seeds']} seeds gave no "
            "value; dropping them could bias the result",
        )
    elif not deterministic:
        result.update(
            verdict=INCONCLUSIVE,
            verdict_rule="seed 0 gave a different value when run twice: the experiment is not "
            "reproducible",
        )
    elif degenerate := degenerate_rule(base, treat, diffs):
        result.update(verdict=INCONCLUSIVE, verdict_rule=degenerate)
    else:
        label, rule = verdict(low, high, plan["zone"])
        result.update(verdict=label, verdict_rule=rule)
    return result


DEGENERATE = "degenerate experiment"


def degenerate_rule(base: list[float], treat: list[float], diffs: list[float]) -> str | None:
    """A metric that never varies, or a treatment that changed nothing on any seed, gives a point
    interval: a verdict would rest on no variation at all. A constant non-zero shift between arms
    whose values do vary is a real, if noiseless, effect and keeps its verdict."""

    def same(x: float, y: float) -> bool:
        return math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)

    def constant(xs: list[float]) -> bool:
        return bool(xs) and all(same(x, xs[0]) for x in xs)

    if constant(base) and constant(treat):
        if same(base[0], treat[0]):
            return (
                f"{DEGENERATE}: both arms gave the same constant value on every seed "
                "(metric never varied)"
            )
        return f"{DEGENERATE}: each arm gave one constant value on every seed (metric never varied)"
    if diffs and all(same(d, 0.0) for d in diffs):
        return (
            f"{DEGENERATE}: the treatment gave exactly the baseline value on every seed "
            "(the treatment changed nothing)"
        )
    return None

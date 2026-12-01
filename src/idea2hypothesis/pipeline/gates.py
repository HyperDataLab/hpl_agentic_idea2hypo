"""Review modes, gates, human screening decisions and light-mode quality advisories."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from idea2hypothesis.pipeline.models import Stage
from idea2hypothesis.storage.artifacts import ArtifactStore

SCREEN = "screen"
SCOPE = "scope"
APPROVE = "approve"
REJECT = "reject"


class GateError(Exception):
    """The gate answer is invalid or does not match the open gate."""


@dataclass(frozen=True)
class GateSpec:
    kind: str
    after_stage: Stage
    rollback_to: Stage
    feedback_stages: tuple[Stage, ...]


SCREEN_GATE = GateSpec(
    SCREEN, Stage.LITERATURE_SCREEN, Stage.SEARCH_STRATEGY, (Stage.SEARCH_STRATEGY,)
)
SCOPE_GATE = GateSpec(
    SCOPE, Stage.PROBLEM_DECOMPOSE, Stage.TOPIC_INIT, (Stage.TOPIC_INIT, Stage.PROBLEM_DECOMPOSE)
)

_MODE_GATES: dict[str, tuple[GateSpec, ...]] = {
    "auto": (),
    "light": (),
    "copilot": (SCREEN_GATE,),
    "full": (SCOPE_GATE, SCREEN_GATE),
}


def gates_for(mode: str) -> tuple[GateSpec, ...]:
    return _MODE_GATES[mode]


def gate_after(mode: str, stage: Stage) -> GateSpec | None:
    return next((g for g in gates_for(mode) if g.after_stage == stage), None)


def gate_by_kind(kind: str) -> GateSpec:
    return {SCREEN: SCREEN_GATE, SCOPE: SCOPE_GATE}[kind]


def make_gate_id(spec: GateSpec, attempt: int) -> str:
    return f"gate-s{int(spec.after_stage):02d}-a{attempt}"


def gate_payload(spec: GateSpec, artifacts: ArtifactStore) -> dict[str, Any]:
    """Information a reviewer needs to decide (included in the ``gate.opened`` event)."""
    if spec.kind == SCREEN:
        shortlist = artifacts.read_jsonl(5, "shortlist.jsonl")
        review = artifacts.read_json(5, "review.json")
        return {
            "shortlist": [
                {
                    "paper_id": r["paper_id"], "title": r.get("title"), "year": r.get("year"),
                    "relevance_score": r.get("relevance_score"),
                    "quality_score": r.get("quality_score"), "reason": r.get("keep_reason"),
                }
                for r in shortlist
            ],
            "summary": review.get("summary", {}),
        }  # fmt: skip
    goal = artifacts.read_json(1, "goal.json")
    tree = artifacts.read_json(2, "problem_tree.json")
    evaluation = artifacts.read_json(2, "topic_evaluation.json")
    return {
        "goal": {k: goal.get(k) for k in ("working_title", "problem", "objective", "scope")},
        "sub_questions": [{"id": q["id"], "text": q["text"]} for q in tree["sub_questions"]],
        "topic_evaluation": evaluation,
    }


def apply_screen_drops(
    artifacts: ArtifactStore, *, run_id: str, attempt: int, dropped: tuple[str, ...], note: str
) -> int:
    """Remove reviewer-dropped papers from the stage 5 outputs; returns remaining shortlist size."""
    shortlist = artifacts.read_jsonl(5, "shortlist.jsonl")
    ids = {str(r["paper_id"]) for r in shortlist}
    unknown = sorted(set(dropped) - ids)
    if unknown:
        raise GateError(f"dropped papers are not in the shortlist: {unknown}")
    remaining = [r for r in shortlist if str(r["paper_id"]) not in set(dropped)]
    review = artifacts.read_json(5, "review.json")
    for decision in review["decisions"]:
        if str(decision["paper_id"]) in set(dropped):
            decision["decision"] = "dropped_by_reviewer"
            decision["reason"] = f"{decision['reason']} | dropped by reviewer"
    review["summary"]["kept"] = len(remaining)
    review["summary"]["dropped_by_reviewer"] = len(dropped)
    if isinstance(review["summary"].get("anchors"), dict):  # runs with PaperLab anchor papers
        anchors = review["summary"]["anchors"]
        anchors["kept"] = sum(1 for r in remaining if r.get("anchor"))
        anchors["dropped_by_reviewer"] = sum(
            1 for d in review["decisions"]
            if d.get("anchor") and d["decision"] == "dropped_by_reviewer"
        )  # fmt: skip
    review["human_review"] = {"decision": APPROVE, "dropped": list(dropped), "note": note}
    artifacts.write_jsonl(5, "shortlist.jsonl", remaining)
    artifacts.write_json(5, "review.json", review)
    meta = artifacts.read_json(5, "screen_meta.json")
    meta["kept"] = len(remaining)
    meta["dropped_by_reviewer"] = len(dropped)
    artifacts.write_json(5, "screen_meta.json", meta)
    artifacts.write_manifest(5, run_id=run_id, attempt=attempt)
    return len(remaining)


# -- light mode ----------------------------------------------------------


def quality_advisories(stage: Stage, artifacts: ArtifactStore) -> list[str]:
    """Advisory quality checks run after a stage in ``light`` review mode."""
    notes: list[str] = []
    n = int(stage)
    if stage == Stage.LITERATURE_COLLECT:
        meta = artifacts.read_json(n, "search_meta.json")
        if meta.get("unique", 0) < 20:
            notes.append(f"only {meta.get('unique', 0)} unique papers were retrieved")
        failed = [s for s, v in meta.get("per_source", {}).items() if v.get("errors")]
        if failed:
            notes.append(f"sources with errors: {', '.join(sorted(failed))}")
    elif stage == Stage.LITERATURE_SCREEN:
        shortlist = artifacts.read_jsonl(n, "shortlist.jsonl")
        if len(shortlist) < 5:
            notes.append(f"the shortlist has only {len(shortlist)} papers")
        if shortlist:
            mean = sum(r["relevance_score"] for r in shortlist) / len(shortlist)
            if mean < 0.75:
                notes.append(f"mean relevance of the shortlist is {mean:.2f}")
    elif stage == Stage.KNOWLEDGE_EXTRACT:
        meta = artifacts.read_json(n, "knowledge_meta.json")
        if meta.get("skipped"):
            notes.append(f"{len(meta['skipped'])} shortlisted papers had no abstract")
    elif stage == Stage.SYNTHESIS:
        synthesis = artifacts.read_json(n, "synthesis.json")
        thin = [g["id"] for g in synthesis["gaps"] if len(g.get("card_ids", [])) < 2]
        if thin:
            notes.append(f"gaps supported by a single card: {', '.join(thin)}")
    elif stage == Stage.HYPOTHESIS_GEN and artifacts.exists(n, "novelty_report.json"):
        report = artifacts.read_json(n, "novelty_report.json")
        if report.get("assessment") in ("low", "critical"):
            notes.append(f"novelty assessment is {report['assessment']} (heuristic)")
    return notes

"""Inputs for offline external-result tests."""

from __future__ import annotations

import json
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "external-results"
FIXTURE_EXTERNAL_HYPOTHESIS = {
    "id": "H1",
    "statement": "FedProx improves top-1 accuracy under label skew.",
    "prediction": "> 0",
    "falsification_criteria": "The interval is at or below zero percentage points.",
    "evidence_refs": ["C1"],
}
FIXTURE_SVG = b'<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0 L10 10"/></svg>'


def external_example(name: str) -> dict:
    return json.loads((EXAMPLES / f"{name}.json").read_text(encoding="utf-8"))

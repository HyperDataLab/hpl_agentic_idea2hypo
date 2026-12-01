"""Build the smoke-test job for the sandbox image (CI: .github/workflows/sandbox.yml).

Writes a /exec body with the engine's fixed harness and an experiment that imports numpy, scipy,
pandas and sklearn, so the image build, the memory cap and `python -I` are checked together.
Run on the CI host (needs the engine package): `python sandbox/smoke_job.py job.json`.
"""

from __future__ import annotations

import json
import sys

from idea2hypothesis.experiment.harness import HARNESS_SOURCE, check_code, job_file

EXPERIMENT = """
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression


def run(arm, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(200, 3))
    y = x @ np.array([1.0, -2.0, 0.5]) + rng.normal(size=200)
    if arm == "treatment":
        y = y + 0.1 * stats.norm.ppf(0.9)
    frame = pd.DataFrame(x)
    return float(LinearRegression().fit(frame, y).score(frame, y))
"""


def main(path: str) -> None:
    check_code(EXPERIMENT)
    body = {
        "files": {"harness.py": HARNESS_SOURCE, "experiment.py": EXPERIMENT,
                  "job.json": job_file(6, 5)},
        "entry": "harness.py",
        "timeout_s": 120,
    }  # fmt: skip
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(body, handle)


if __name__ == "__main__":
    main(sys.argv[1])

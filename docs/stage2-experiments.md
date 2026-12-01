# Stage 2: from a hypothesis to a tested result

Stage 1 (this engine's stages 1 to 9) ends at falsifiable hypotheses. Stage 2 takes **one** hypothesis
of a completed stage-1 run, plans a computational test, has the model write the experiment, runs it in
an isolated sandbox, and computes the estimate, its confidence interval and the verdict in trusted
code. Stage 3 (hpl_agentic_writer) writes the Results from what stage 2 recorded.

Design decided on 2026-12-01 after a debate (infrastructure, methodology, product, critic). Inspired by
AutoResearchClaw stages 9 to 15 (see [INSPIRE.md](../INSPIRE.md)), without its simulated mode, stdout
parsing or forced PROCEED.

## Rules

1. **The model writes code, never numbers.** It writes `experiment.py`; the sandbox returns raw
   per-seed values; the engine computes estimate, CI and verdict. Nothing the model says can change
   a number or a verdict.
2. **The plan is locked before code runs.** `plan.json` carries a `plan_hash`; the run refuses a
   result whose plan hash differs.
3. **No result without values.** Zero finite values for an arm means `failed`, never a default.
4. **Honest vocabulary.** A simulation written by the same model that wrote the method cannot
   "support" a hypothesis. Verdicts are `consistent_in_simulation`, `contradicted_in_simulation`,
   `inconclusive`, `failed`. Plain "supported" is reserved for real data (not in this version).
5. **The falsification zone comes from the hypothesis's `prediction` by code**, never from the
   model: `> 0` → zone `(-inf, 0]`, `< 0` → `[0, +inf)`, `≠ 0` → `[0, 0]`. The original
   `falsification_criteria` text is shown beside it at the plan gate.
6. **LLM code never runs in the engine container.** The engine container holds the person's model
   key and has internet. Code runs in `SandboxContainer`: no secrets, no internet, CPU only, time
   and output limits. A local subprocess backend exists for tests and local development only and
   refuses to start inside the Cloudflare container.

## Run identity

A stage-2 run is its own run (`kind: "experiment"`) with its own id, events, gates and files. It
references the stage-1 run (`parent_run_id`, the platform id; `parent_engine_run_id`) and one
`hypothesis_id`. Stage 1 is never modified.

## Stages and files (run folder, mirrored to R2 `i2h/runs/<engine run id>/`)

| # | Stage key | Files | Fails with |
| --- | --- | --- | --- |
| 10 | `EXPERIMENT_PLAN` | `stage-10/plan.json`, `stage-10/hypothesis.json` | `NOT_SIMULABLE` (plan says it cannot be simulated), `LLM_OUTPUT_INVALID` |
| — | plan gate | person approves or rejects the plan (always, every review mode) | rejected → run `cancelled` |
| 11 | `EXPERIMENT_RUN` | `stage-11/attempt-N/experiment.py`, `stage-11/attempt-N/outcome.json`, `stage-11/values.json` | `EXPERIMENT_FAILED` (no attempt produced values after 3 repairs), `SANDBOX_UNAVAILABLE` |
| 12 | `RESULT_ANALYSIS` | `stage-12/result.json`, `stage-12/result.md` | `NO_VALUES` |

### `stage-10/plan.json`

```json
{
  "schema_version": 1,
  "plan_hash": "sha256:…",            // over every field below except plan_hash
  "hypothesis_id": "H1",
  "parent_run_id": "…",
  "report_key": "H1.treatment_minus_baseline",
  "metric": "wall-clock seconds to reach 80% validation accuracy",
  "unit": "s",
  "arms": {
    "baseline":  "staleness-agnostic aggregation (FedAsync with constant mixing weight)",
    "treatment": "staleness-aware aggregation (mixing weight decays with staleness)"
  },
  "estimand": "mean over seeds of (treatment − baseline)",
  "prediction": "< 0",                 // copied from the hypothesis, never from the model
  "zone": [0, null],                   // derived by code from prediction; null = open end
  "falsification_text": "…",           // the hypothesis's own falsification_criteria
  "setting": "20 simulated clients, Dirichlet(0.3) label skew, delays ~ LogNormal(…)",
  "seeds": 12,                          // 5 to 30
  "per_seed_budget_s": 4,              // the harness stops a call that takes longer
  "simulable": true,
  "simulable_reason": "the claim is about an algorithm's behaviour under stated conditions",
  "data_origin": "synthetic",          // only "synthetic" in this version
  "claim_scope": "simulation_only"
}
```

### Sandbox exchange

The engine sends `harness.py` (fixed text in `experiment/harness.py`, never model-written) and the
model's `experiment.py`. `experiment.py` must define `run(arm: str, seed: int) -> float` and may import
only `math, random, statistics, itertools, functools, collections, heapq, dataclasses, typing,
numpy, scipy, pandas, sklearn`. A static check refuses other imports, `open`, `eval`, `exec`,
`__import__`, `os`, `sys`, `subprocess`, `socket`.

`POST <worker internal>/runs/<platform run id>/sandbox/exec` (header `X-Service-Key`)

```json
{"files": {"harness.py": "…", "experiment.py": "…", "job.json": "{\"arms\":[\"baseline\",\"treatment\"],\"seeds\":12,\"per_seed_budget_s\":4}"},
 "entry": "harness.py", "timeout_s": 150}
```
→ `200`
```json
{"exit_code": 0, "timed_out": false, "stdout_tail": "…", "stderr_tail": "…",
 "output": "{…harness output, see below…}" }
```
`output` is the content of `output.json` the harness wrote (or `null`). Harness output:

```json
{"values": {"baseline": [41.2, 39.8, …], "treatment": [30.1, …]},
 "errors": [{"arm": "treatment", "seed": 3, "error": "ValueError: …"}],
 "repeat": {"baseline": 41.2, "treatment": 30.1},   // seed 0 run a second time (determinism check)
 "elapsed_s": 37.5}
```
Non-finite values are recorded as `null`. The engine trusts nothing else in the output.

### `stage-12/result.json`

```json
{
  "schema_version": 1, "plan_hash": "sha256:…", "code_sha256": "…",
  "hypothesis_id": "H1", "report_key": "H1.treatment_minus_baseline",
  "n_seeds": 12, "n_paired": 12,
  "baseline_mean": 41.0, "treatment_mean": 30.3,
  "estimate": -10.7, "ci_low": -13.1, "ci_high": -8.2, "ci_level": 0.95,
  "ci_method": "percentile bootstrap of paired differences, 10000 resamples, seed 0",
  "zone": [0, null],
  "verdict": "consistent_in_simulation",
  "verdict_rule": "CI entirely outside the falsification zone and on the predicted side",
  "deterministic": true,
  "attempts": 2,
  "data_origin": "synthetic", "claim_scope": "simulation_only"
}
```

Verdict rule (code, `experiment/analysis.py`): CI entirely inside the zone → `contradicted_in_simulation`;
CI entirely outside the zone → `consistent_in_simulation`; otherwise `inconclusive`. Fewer than 5
paired seeds, a planned seed that gave no value (dropping seeds could bias the result; an attempt
with a missing seed is repaired first) or a failed determinism check → `inconclusive` with the reason. For `≠ 0` the zone is a
point, so `contradicted_in_simulation` cannot be reached.

## Engine API (container, `X-Service-Key`)

* `POST /experiments` `{platform_run_id, callback_url, parent_run_id, parent_engine_run_id, hypothesis, topic, llm}`
  → `201 {popper_run_id, status}` (`200` when the platform id already exists). `hypothesis` is the stage-8 hypothesis object (the Worker reads it from
  R2 `i2h/runs/<parent engine run>/stage-08/hypotheses.json`).
* State, events, pause, resume, cancel and gate answers use the existing `/runs/{id}…` routes.
* Plan gate: `gate.opened` with `kind: "plan"` (the gate carries `plan`, the whole plan.json), options
  `approve` / `reject`. `approve` locks the plan (`plan.locked`, then `run.status` running). `reject`
  cancels the run: the state API reports `failed` with message `Cancelled by user`, the stream
  `run.status {status: failed, reason: "cancelled: plan rejected"}`.

## Worker API (public, Firebase token, project member)

* `POST /v1/projects/:p/runs/:r/experiments` `{hypothesis_id, llm}` → `201 {run_id, status}`;
  `:r` must be a completed stage-1 run of the project. D1 `runs` gains `kind` (`research` |
  `experiment`), `parent_run_id`, `hypothesis_id` (migration `0002_experiment_runs.sql`).
* `GET /v1/projects/:p/runs?kind=experiment&parent=<run>`.
* Everything else (`/runs/:x`, `/events`, `/gates/:g`, `/artifacts/stage-1N/...`) is unchanged; the
  artifact pattern accepts stages 01 to 12.

## Events (Platform envelopes, the FE contract `src/lib/run-stream/contract.ts`)

`run.started` · `run.plan` (stages `experiment`, `interpret`) · `stage.started` / `step.started` /
`step.completed` / `stage.completed` · `agent.message` · `experiment.hypotheses` · `gate.opened`
(kind `plan`) / `gate.resolved` · `plan.locked` · `node.created` (one node per attempt; kind `draft`
then `debug`) · `node.code` · `node.run_started` · `node.log` · `node.finished` · `node.scored` (not sent) ·
`result.recorded` · `evidence.row` · `verdict.written` · `run.status` · `run.completed`.

`verdict.written` keeps the FE `Verdict` values and adds the honest label:
`{hypothesis_id, verdict: supported|not_supported|insufficient, reason, label:
consistent_in_simulation|contradicted_in_simulation|inconclusive|failed, scope: "simulation"}`
(`consistent_in_simulation` → `supported`, `contradicted_in_simulation` → `not_supported`, the rest →
`insufficient`). The FE shows `label`, never the bare word "Supported", when `scope` is `simulation`.
`result.recorded.result` adds `n_seeds`, `data_origin`, `claim_scope`.

## Not in this version

Real or public datasets, user CSV, refine (more seeds) and pivot loops, the PI service, tree search,
several hypotheses in one run, GPU.

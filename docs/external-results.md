# Upload external experiment results

An `external` run records results from an experiment carried out outside the platform. It belongs to
one completed research run and tests one existing hypothesis or a new hypothesis that the authors
supply. It has its own platform and engine IDs and is created in the completed state. The engine
uses trusted code for validation, analysis and the verdict. The writer reads the same plan, result
and evidence pack paths it uses for a sandbox experiment.

## Upload contract v1

The body is a JSON object. Include either the ID of a hypothesis from the parent's
`stage-08/hypotheses.json` or a new `hypothesis` with `statement`, `prediction` and
`falsification_text`. New hypotheses are assigned IDs `E1`, `E2`, and so on within the parent run.
Predictions refer to treatment minus baseline and accept `> 0`, `< 0`, `≠ 0`, or `!= 0`.

These fields are required in every upload.

| Field | Value |
| --- | --- |
| `schema_version`, `kind` | `1` and `"external_results"` |
| `hypothesis_id` or `hypothesis` | Exactly one of the existing and new hypothesis forms |
| `metric`, `unit` | Nonempty text. Use `"unitless"` for a metric without a unit |
| `arms` | Text labels for `baseline` and `treatment` |
| `design` | `paired` or `independent` |
| `method_description` | 20 to 4,000 characters |
| `data_origin` | `real`, `public_dataset` or `synthetic` |
| `dataset_description` | 10 to 2,000 characters |

`tool` is optional text up to 200 characters. `code_url` is optional and must be an HTTPS URL.
Supply one of `values`, `summary` or a multipart CSV. Unknown fields are validation errors.

### Paired raw values

Each baseline entry corresponds to the treatment entry at the same index. Supply at least two
pairs of finite numbers. `units` is optional and supplies one unique string per pair.

```json
{
  "schema_version": 1,
  "kind": "external_results",
  "hypothesis_id": "H1",
  "metric": "top-1 test accuracy",
  "unit": "percentage points",
  "arms": {"baseline": "FedAvg", "treatment": "FedProx"},
  "design": "paired",
  "method_description": "Train each arm on the same partition and initialization within each seed, then score held-out accuracy.",
  "data_origin": "public_dataset",
  "dataset_description": "CIFAR-10 with a Dirichlet(0.3) client label split.",
  "tool": "Flower 1.9 + PyTorch 2.3",
  "values": {
    "units": ["seed-0", "seed-1", "seed-2", "seed-3", "seed-4"],
    "baseline": [67.2, 65.8, 68.1, 66.4, 69.0],
    "treatment": [68.1, 67.6, 68.0, 67.9, 70.2]
  }
}
```

### Independent raw values

Each arm must have at least two finite numbers. Arm sizes can differ.

```json
{
  "schema_version": 1,
  "kind": "external_results",
  "hypothesis": {
    "statement": "Batching reduces median latency under the simulated request load.",
    "prediction": "< 0",
    "falsification_text": "The confidence interval for treatment minus baseline lies entirely at or above zero."
  },
  "metric": "median request latency per workload",
  "unit": "ms",
  "arms": {"baseline": "no batching", "treatment": "batches of up to eight"},
  "design": "independent",
  "method_description": "Measure latency on independently generated workloads assigned to the two configurations.",
  "data_origin": "synthetic",
  "dataset_description": "Simulated request streams with independently seeded arrivals.",
  "values": {"baseline": [43, 40, 42, 39, 41], "treatment": [35, 38, 36, 37, 35, 39]}
}
```

### Reported interval

The confidence level must be strictly between 0.5 and 1. The interval bounds must contain the
estimate. The optional integer `n` is the number of pairs for a paired design and the total number
of observations for an independent design. A total alone leaves the individual arm sizes unknown.

```json
{
  "schema_version": 1,
  "kind": "external_results",
  "hypothesis_id": "H1",
  "metric": "top-1 test accuracy",
  "unit": "percentage points",
  "arms": {"baseline": "FedAvg", "treatment": "FedProx"},
  "design": "paired",
  "method_description": "Train both arms on matching splits and report the difference with a paired confidence interval.",
  "data_origin": "public_dataset",
  "dataset_description": "CIFAR-10 with label skew across 20 clients.",
  "summary": {"estimate": 1.1, "ci_low": 0.4, "ci_high": 1.8, "ci_level": 0.95, "n": 10}
}
```

### Reported arm statistics

Each arm supplies an integer `n` of at least two, a finite mean and a finite nonnegative sample
standard deviation. A paired design requires matching counts.

```json
{
  "schema_version": 1,
  "kind": "external_results",
  "hypothesis_id": "H1",
  "metric": "task completion time",
  "unit": "s",
  "arms": {"baseline": "current interface", "treatment": "revised interface"},
  "design": "independent",
  "method_description": "Assign participants to a single interface and measure completion time on the same task.",
  "data_origin": "real",
  "dataset_description": "Participants recruited for a lab study of a navigation task.",
  "summary": {
    "baseline": {"n": 24, "mean": 62.5, "sd": 10.2},
    "treatment": {"n": 25, "mean": 56.8, "sd": 9.4}
  }
}
```

### CSV and figures

For multipart uploads, send the JSON as `upload` without `values` or `summary` and the CSV file
as `values`. CSV is UTF-8, at most 2 MiB and 100,000 data rows. Paired CSV uses
`unit,baseline,treatment` or `baseline,treatment`. Each row is one pair. Independent CSV uses
`arm,value` with `baseline` or `treatment` in the first column.

```csv
arm,value
baseline,43
treatment,35
baseline,40
treatment,38
```

Attach up to four files using repeated `figures` parts. Send a JSON array in `captions` with one
caption of at most 300 characters per figure. Each figure must be at most 2 MiB and use
`image/png` or `image/svg+xml`. SVG accepts static drawing elements and local fragment references.
Active elements, scripts, event attributes, stylesheets, inline styles, external references,
and XML entities are refused.

The [example directory](../examples/external-results/) includes complete JSON uploads and a
matching paired CSV with its JSON header. This command uploads the CSV and its header together.

```bash
curl -X POST "$BASE/v1/projects/$PROJECT/runs/$PARENT/external-results" \
  -H "Authorization: Bearer $TOKEN" \
  -F 'upload=<examples/external-results/paired-raw.header.json' \
  -F 'values=@examples/external-results/paired-raw.csv;type=text/csv'
```

## Analysis and verdicts

The effect is treatment minus baseline. For paired values it is the mean of the paired differences.
For independent values it is the difference in means. Raw values use a 95% percentile bootstrap
with 10,000 replicates and seed 0. Paired resampling preserves the pairing. Independent resampling
draws each arm separately at its own sample size. These results have source `computed`.

A reported interval is used as supplied. Arm summaries yield a 95% Welch t interval with
Welch–Satterthwaite degrees of freedom. Arm summaries contain no paired covariance, so the Welch
calculation uses only the marginal statistics even for a paired design. Both summary forms have
source `author_reported`. Upload raw paired values or a reported paired interval to preserve the
paired uncertainty.

| Prediction | Falsification zone |
| --- | --- |
| `> 0` | At or below zero |
| `< 0` | At or above zero |
| `≠ 0` | Zero |

An interval entirely outside the zone on the predicted side supports the prediction on the
described data. An interval entirely inside a one-sided zone yields `not_supported`. Other
intervals yield `inconclusive`. For a two-sided prediction, a point interval at zero is also
`inconclusive`. Synthetic data instead use `consistent_in_simulation`,
`contradicted_in_simulation` or `inconclusive`. Verdicts are also inconclusive when known
sample sizes fall below five pairs or five observations per arm, or when raw data are degenerate.
Degenerate raw comparisons include two constant arms and, for paired values, identical outcomes
within every pair. An independent total below ten necessarily puts one arm below five.

## Files and events

The engine writes these files and mirrors them to R2 under `i2h/runs/<engine run id>/`.

| Path | Contents |
| --- | --- |
| `stage-10/upload.json` | Normalised upload, with CSV converted to `values` and SHA-256 digests for the original CSV and figures |
| `stage-10/hypothesis.json` | Existing stage-8 hypothesis or the new hypothesis with its assigned ID |
| `stage-10/plan.json` | Writer-compatible plan, annotated with the external design and methods |
| `stage-12/result.json`, `stage-12/result.md` | Estimate, interval, verdict and provenance |
| `stage-12/evidence_pack.json` | Writer contract v1 with claims, limitations, tables and figure references |
| `stage-12/manifest.json` | Filenames, byte counts and SHA-256 digests for stage 12 |
| `stage-12/figures/U1.png` or `U1.svg`, etc. | Original figure bytes in upload order |

`plan_hash` covers compact key-sorted UTF-8 JSON of the normalised upload record, including file
metadata and digests. The figure bytes live in their own files. The evidence pack's `code`
is `{"url": code_url, "tool": tool}` with null for an omitted field, or null when both fields
are absent. Its `design` object uses `design.design` for the paired or
independent label and `design.seeds` for raw pair IDs or index positions when available. Its
`uploaded_figures` references the stored file, caption and digest. The verdict wording and claims
reflect either simulation or the described data. Author-reported statistics carry a limitation
about recomputation, and every pack discloses that the experiment ran outside the platform.

Platform events are `run.started`, `result.recorded`, `verdict.written`, `run.status` and
`run.completed`. The verdict event carries a scope of `simulation` or `external_data` and maps
the label to `supported`, `not_supported`, or `insufficient` for the UI.

## API

The public Worker routes require a Firebase token and project membership.

- `POST /v1/projects/:p/runs/:r/external-results` accepts `application/json` or
  `multipart/form-data`. The parent `:r` must be a completed research run. Returns
  `201 {"run_id":"run-…","status":"completed","verdict":"supported"}`.
- `GET /v1/projects/:p/runs/:r/external-results` returns `{"runs":[…]}`. The equivalent list
  filter is `GET /v1/projects/:p/runs?kind=external&parent=:r`.
- `GET /v1/projects/:p/runs/:x/artifacts/stage-12/result.json` and the other artifact paths
  serve the external run `:x`, including figures with their image content types.

The service-key-protected engine route `POST /external-results` accepts `platform_run_id`,
`callback_url`, `parent_run_id`, `parent_engine_run_id`, `hypothesis` (the resolved stage-8
object or null), `upload` and `files`. `files.csv` is UTF-8 text and `files.figures` is an
array of objects with `name`, `content_type`, `base64` and `caption`. The engine returns
`201 {"popper_run_id":"i2h-ext-…","status":"completed"}` or returns the same run with `200`
for a repeated platform ID. The Worker forwards the highest existing external hypothesis number
in the internal `X-External-Hypothesis-Offset` header so numbering can continue after a restart.

### Errors

Invalid uploads return HTTP 422 with field paths. JSON values must be actual finite numbers,
including in summary fields. Boolean values, numeric strings and nulls are invalid.

```json
{
  "error": "invalid_upload",
  "errors": [
    {"field": "unit", "message": "must be text with at least 1 character"},
    {"field": "values.treatment[3]", "message": "must be a finite number"}
  ]
}
```

The Worker also returns `404 hypothesis_not_found` for a missing parent hypothesis,
`409 run_not_completed` or `409 not_a_research_run` for an unsuitable parent, and
`413 upload_too_large` for a request exceeding 8 MiB, including multipart overhead.

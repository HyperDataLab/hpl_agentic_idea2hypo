# Upload external experiment results

An external upload records an experiment carried out outside the platform. Its parent is a
completed research run. The engine creates one completed `external` run per planned hypothesis
linked to a confirmatory analysis with a primary comparison and mirrors the run artifacts for the
writer. A comparison linked to several planned hypotheses produces a run and verdict line for each.

## Experiment Result Package v1

Send an ERP with `schema: "platform.experiment_result/v1"` as the JSON body or as the `erp` part
of a multipart upload. The wire types and reference checks live in the
[Platform FE ERP type file](https://github.com/openai-scientist/ai-research-platform-fe/blob/dev/src/lib/erp/erp.ts).
The required top-level fields are listed below. Supply the arrays even when they are empty, and
use JSON null for nullable fields whose values are unavailable.

| Part | Contents |
| --- | --- |
| Package identity | `schema`, `erp_id`, `version`, `supersedes_version`, `status`, `generated_at`, `generated_by`, `conventions` |
| `protocol` | Specification with hypotheses, treatments, metrics and analyses, plus the lock, amendments and deviations |
| `design` | Matrix, jobs and randomization with seeds and splits |
| `execution` | Start time, runs, attempts and resource usage |
| `results` | Observations, descriptives, comparisons, checks, flags, failures and post-lock analyses |
| `artifacts`, `figures` | File references with checksums and chart data with source IDs |
| `provenance` | Data, code and execution environments |
| `quality` | Quality gates, assurance and validation |

The engine rejects invalid shapes, broken references, blocked packages, and packages without a
confirmatory primary comparison. A partial package can be uploaded with its validation items.
The engine reuses a parent hypothesis only if both its ID and statement match
`stage-08/hypotheses.json` after normalizing case, whitespace and punctuation in the statement.
Otherwise the engine assigns the next available `E<n>` under that parent. Each evidence pack in the
upload carries the same ERP-to-platform ID map in `erp.hypothesis_ids`, such as `{"H1": "E1"}`.
The run stores the original ID as `erp_hypothesis_id`. Every hypothesis without a run appears in
`not_tested` with its platform `hypothesis_id` and original `erp_hypothesis_id`. Deferred hypotheses
retain their stated reason. Other entries use `no confirmatory analysis with a primary comparison`.

Start with the [dropout ERP](../examples/external-results/erp-dropout.json), which yields three
external runs, or the [federated learning ERP](../examples/external-results/erp-fl.json), which
records one simulation and two deferred hypotheses.

### ERP estimates and verdicts

The engine recomputes the estimate and interval from `per_seed` differences when supplied.
Otherwise it uses recorded observations of the comparison metric from the referenced runs.
Complete pairs by job seed or split yield paired differences. Unpaired arms yield a difference
in means. An interaction such as dropout analysis A2 needs its component observations, so it
retains the author-reported statistics when only aggregate arm observations are available.
The engine computes 95% intervals. It uses a percentile bootstrap with 10,000 resamples and seed 0
for up to 2,000 pairs or 2,000 observations in each independent arm. Above that threshold, it uses
a paired Student t interval on the differences or a Welch t interval for independent arms.
`ci_method` names the method and `source` is `computed` or `author_reported`. ERP comparisons
accept up to 100,000 `per_seed` values, and each treatment arm can have up to 100,000 recorded
observations in the package.

For a recomputed result, the pack records both sets of statistics, including the supplied level in
`recomputation.reported.ci_level`. An estimate discrepancy exceeds
`1e-6 + 0.01 × abs(reported estimate)`. An interval discrepancy exceeds the larger of `1e-6` and
5% of the reported width at either endpoint. Discrepancies appear in the limitations, and the
verdict uses the recomputed numbers.

The decision uses the analysis's `null_value`, `direction` and optional `min_effect`. With no
decision rule, the null is zero and the direction follows the metric. Support requires the
entire interval on the predicted side of the null and an estimate that meets the minimum effect
when given. An interval wholly on the opposite side yields `not_supported`. An interval
that touches or crosses the null, a missing interval, or degenerate raw results yield
`inconclusive`. A known sample below five pairs or five observations in the smaller arm also yields
`inconclusive`. Author-reported intervals below 90% yield `inconclusive` with the reason
`the reported interval level is below 0.90`. Reported levels must be strictly between 0 and 1.
The falsification zone includes the null and the opposite side.

A data source marked `personal_data: true` makes the origin `real`. A package whose only method is
simulation has origin `synthetic`. Otherwise, when all data sources have a public HTTP(S) URI or a
citation, the origin is `public_dataset`. All other packages have origin `real`. A synthetic result
uses `consistent_in_simulation`, `contradicted_in_simulation` or `inconclusive` and has
`claim_scope: "simulation_only"`. Real and public dataset results have `claim_scope: "external_data"`.

## Simple upload v1 converter

The engine converts the simple JSON or JSON-plus-CSV upload to a partial ERP with one confirmatory
analysis, one primary comparison and two arms. Raw uploads become jobs, runs, attempts and
observations. Summary uploads carry the reported comparison and any supplied aggregate statistics.
The converter records a warning in `quality.validation`. Free-text hypotheses always get a new
`E<n>` under the parent.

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
pairs of finite numbers, up to 100,000. `units` is optional and supplies one unique string per
pair. The evidence pack uses those names in `design.seeds`. Summary uploads use `null` there.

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

Each arm must have between two and 100,000 finite numbers. Arm sizes can differ.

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

The confidence level must be strictly between 0 and 1. Levels below 0.90 yield an `inconclusive`
verdict. The interval bounds must contain the estimate. The optional integer `n` is the number of
pairs for a paired design and the total number of observations for an independent design. A total
alone leaves the individual arm sizes unknown.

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

### CSV and attached figures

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

### Simple input analysis and verdicts

The effect is treatment minus baseline. For paired values it is the mean of the paired differences.
For independent values it is the difference in means. Raw values use the same 95% interval methods
and 2,000-value threshold as ERP. Paired bootstrap resampling preserves the pairing. Independent
bootstrap resampling draws each arm separately at its own sample size. These results have source
`computed`.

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
For `≠ 0`, the pack records `{"null_value": 0, "direction": "two_sided", "min_effect": null}`.
`two_sided` is an engine-only decision direction for the simple upload contract.

## Files and events

The engine writes these files and mirrors them to R2 under `i2h/runs/<engine run id>/`.

| Path | Contents |
| --- | --- |
| `stage-10/erp.json` | Uploaded ERP JSON or the converted simple upload |
| `stage-10/upload.json` | Simple uploads only. Normalised upload with SHA-256 digests for the original CSV and attached figures |
| `stage-10/hypothesis.json` | Existing stage-8 hypothesis or the new hypothesis with its assigned ID |
| `stage-10/plan.json` | Writer-compatible plan, annotated with the external design and methods |
| `stage-12/result.json`, `stage-12/result.md` | Estimate, interval, verdict and provenance |
| `stage-12/evidence_pack.json` | Writer contract v1 with claims, limitations, tables and figure references |
| `stage-12/manifest.json` | Filenames, byte counts and SHA-256 digests for stage 12 |
| `stage-12/figures/U1.png` or `U1.svg`, etc. | Original figure bytes in upload order |

`plan.json` includes the SHA-256 of the stored ERP bytes as `erp_sha256`. Simple uploads keep
their original `plan_hash`, computed from compact key-sorted UTF-8 JSON of `upload.json`. Attached
simple-upload figures have their own files, captions and digests.

The evidence pack carries ERP identity, counts and assurance, the decision and recomputation,
deferred and untested hypotheses, deviations, amendments, provenance, and figures. ERP chart data
start at F3. F1 and F2 retain their paired-difference and estimate-interval meanings when available.
Secondary comparisons have stable S IDs across the upload and never determine a verdict. Each run
carries the same non-exploratory secondary results, ERP figures and deviations. The first run in
protocol order also carries exploratory and added analyses in analysis ID order, including
exploratory descriptives such as the dropout package's A4 course breakdown. Each pack provides
`erp.first_run` so readers can identify the first pack and deduplicate the shared records.

### Limitation IDs

ERP packs retain the standard applicable limitations and add the following IDs. Numbered suffixes
are one-based positions within the corresponding ERP list. Record-ID suffixes use the ID from
the package. Repeated limitation IDs get numeric suffixes such as `-2` and `-3`.

| ID | Trigger |
| --- | --- |
| `L1.synthetic` | Synthetic data |
| `L2.few_seeds` | Small known sample |
| `L3.wide_ci` | Zero estimate or wide interval |
| `L7.degenerate` | Degenerate raw outcomes |
| `L8.author_reported` | Statistics supplied by the authors |
| `L9.external_run` | Experiment ran outside the platform |
| `L10.assurance_unmet.<n>` | Unmet assurance requirement |
| `L11.assurance_condition.<n>` | Assurance condition |
| `L12.flag.<flag_id>` | Warning or serious flag |
| `L13.failures` | Failure counts grouped by category |
| `L14.check.<check_id>` | Violated or unchecked assumption |
| `L15.deviation.<deviation_id>` | Major or critical deviation |
| `L16.recomputation_mismatch` | Computed and reported statistics differ beyond tolerance |
| `L17.missing_item.<n>` | Partial package missing item |
| `L18.validation_warning.<n>` | Partial package validation warning |
| `L19.checksum_failure.<artifact_id>` | Partial package checksum failure |

Platform events are `run.started`, `result.recorded`, `verdict.written`, `run.status` and
`run.completed`. The verdict event carries a scope of `simulation` or `external_data` and maps
the label to `supported`, `not_supported` or `insufficient` for the UI.

## API

The public Worker routes require a Firebase token and project membership.

- `POST /v1/projects/:p/runs/:r/external-results` accepts `application/json` or
  `multipart/form-data` and requires a completed research parent.
- `GET /v1/projects/:p/runs/:r/external-results` returns `{"runs":[?]}`. The equivalent list
  filter is `GET /v1/projects/:p/runs?kind=external&parent=:r`.
- `GET /v1/projects/:p/runs/:x/artifacts/stage-12/result.json` and the other artifact paths
  serve the external run `:x`, including figures with their image content types.

The POST returns HTTP 201 with the upload's ERP ID and runs in protocol order, then in each
analysis's linked hypothesis order. A simple upload returns the same shape with one run.

```json
{
  "erp_id": "example-erp",
  "runs": [
    {"run_id": "run-ext-?", "analysis_id": "A1", "hypothesis_id": "E1", "verdict": "supported"}
  ]
}
```

Retrying the same ERP ID and version under the same parent with identical JSON content returns
HTTP 200 with its existing runs. Whitespace and object key order leave the digest unchanged.
Different content for that ID and version returns HTTP 409 with
`{"error": "erp_version_conflict"}`. An optional `Idempotency-Key` header (1 to 128 characters)
also makes an upload request idempotent within its parent, including simple uploads.

The internal `POST /external-results` route accepts `platform_run_id` (the platform request ID),
`callback_url`, `parent_run_id`, `parent_engine_run_id`, and either `erp_json` (the original ERP
JSON text forwarded by the Worker) or `upload` (an ERP or a simple upload object). Simple uploads
can include the resolved stage-8 `hypothesis` and `files` with CSV or figure attachments. The
engine response includes each run's `popper_run_id`, topic and events for Worker registration.
The Worker sends `inline_events: true` to register those events and sends the highest existing
external hypothesis number in `X-External-Hypothesis-Offset`.

### Errors

Invalid uploads, including those over a value or CSV row limit, return HTTP 422 with field paths.
JSON values must be actual finite numbers,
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

The Worker also returns `404 hypothesis_not_found` for an unknown parent hypothesis ID in a simple upload,
`409 run_not_completed` or `409 not_a_research_run` for an unsuitable parent, and
`413 upload_too_large` for a request exceeding 8 MiB, including multipart overhead.

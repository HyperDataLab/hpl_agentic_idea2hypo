# idea2hypothesis on Firebase and Cloudflare

The deployment the lab uses, in the style of PaperLab and Paper Fetch Hub: no server of our own,
no .NET backend. The engine (this package) runs unchanged inside a Cloudflare Container; a Worker
is the only public API; Firebase serves the app and holds the project list.

```text
Browser (Next.js static export of hpl_agentic_platform_fe, Firebase Hosting hyperdatalab-idea2hypo)
  │  Google sign-in, verified @hyperdatalab.org only (Firebase Auth) → ID token
  ▼
i2h-worker (worker/)                         Authorization: Bearer <ID token>; the caller must be a
  ├─ D1 `i2h` (worker/migrations)            member of the project (project_members)
  │    projects, project_members, runs: the project list, its members and its run list
  ├─ RunObject (Durable Object per run)
  │    event log (SQLite), live SSE, newest token of a follower (memory only)
  ├─ EngineContainer (Dockerfile, configs/cloudflare.yaml)
  │    FastAPI engine; one instance for every run
  ├─ SandboxContainer (sandbox/Dockerfile), one instance per stage-2 run
  │    runs model-written experiment code; no secrets, no internet (docs/stage2-experiments.md)
  └─ R2 bucket paper-fetch (shared with Paper Fetch Hub and PaperLab)
       i2h/runs/<engine run id>/…   run folders (mirror of the container's disk)
       papers/<doiKey>.pdf          PDFs fetched by Paper Fetch Hub (read only)
PaperLab worker (paperlab-pdf-worker): Lab KG, SciAtlas, corpora, paper models, GROBID, full-text queue
```

## Who holds which secret

| Secret | Where | Never |
| --- | --- | --- |
| The person's 9router key | the app's Settings (`localStorage`), sent with start / resume / gate and with a narration script request (used for that one call, never cached or hashed); the engine keeps it in memory for the run | stored by the Worker, written to `run.json`, `config.snapshot.json`, events, R2 or logs (tests: `tests/contracts/test_api_run_llm.py`) |
| The lab's shared 9router key | D1 `shared_llm` (migration 0004), set in the app (Settings › Language model) like the source accounts; the Worker fills it into `llm` of a start / experiment / resume / gate answer / narration that carries no key of its own, and writer-worker reads it over the `SharedLlm` RPC entrypoint (service binding `SHARED_LLM`) | returned to the browser (only `key_hint`), echoed by the model test, logged, exposed on any HTTP route |
| Firebase ID token | the browser; the run's Durable Object keeps the newest one in memory to call lab services for the engine | written to storage, sent to the engine |
| `ELEVENLABS_API_KEY` (optional) | Worker secret; only the narration routes use it to make audio | the browser, the engine, R2 or logs |
| `ENGINE_KEY` | Worker secret; given to the container as `I2H_SERVICE_KEY`, `I2H_CALLBACK_KEY`, `I2H_WORKER_KEY` | the browser |
| R2 access | the Worker's R2 binding | the container (it writes run files through the Worker) |
| none | `SandboxContainer` holds no secret: no `envVars`, `enableInternet = false`; the engine's code reaches it only through the Worker | any key, token or the person's model key |

After an engine restart a run that used a person's key answers `503 LLM_KEY_REQUIRED` until the app
sends the key again (resume or gate answer with `llm`).

Which key a request uses: an `llm` with a non-empty `api_key` is the person's and is forwarded unchanged
(even when the lab has a shared model). Otherwise, when the shared model is stored and enabled, the Worker
forwards `{base_url, api_key, model, role_models}` from D1 instead. With neither, the body goes on as it came
and the engine (or narration, `400 llm_required`) answers as before. A resume or gate answer without `llm`
therefore switches a run to the shared model when one is set, as the engine replaces a run's model whenever
`llm` is sent.

## Public API (the app)

Every route needs `Authorization: Bearer <Firebase ID token>`; `401 unauthenticated`, `403 forbidden`
(another domain, or no access to the project), `404 not_found` (unknown run, or a run of another
project). Errors are `{ "error": code, "message": text }`.

| Method | Route | Body / answer |
| --- | --- | --- |
| GET | `/v1/projects` | `{projects: Project[]}`, the caller's projects, newest first. `Project` is `{id, name, description, owner_email, member_emails, status: researching\|completed\|archived, created_at, updated_at}` |
| POST | `/v1/projects` | `{name (3–200), description?}` → `201 Project`; the caller owns it and is its first member |
| GET / PATCH / DELETE | `/v1/projects/:p` | members read and edit `{name?, description?, status?}`; only the owner sends `owner_email` (a member) or deletes (`204`, runs go with it) |
| POST | `/v1/projects/:p/members` | owner only: `{email}` of a verified-domain account → `Project` |
| DELETE | `/v1/projects/:p/members/:email` | owner only; the owner can't be removed (`409`) → `Project` |
| GET | `/v1/projects/:p/runs?limit=&kind=&parent=` | `{runs: [{run_id, project_id, kind: research|experiment, parent_run_id, hypothesis_id, topic, review_mode, domains, status, message, last_seq, cost_usd, created_by, created_at, updated_at}]}`, newest first; `kind` and `parent` (a stage-1 run id) narrow the list; written by the Worker at start and kept in step by `GET …/runs/:r` and the run's Durable Object |
| POST | `/v1/projects/:p/runs` | `{topic, domains?, review_mode?, budget_usd?, llm: {base_url, api_key, model, role_models?: {theorist?, methodologist?, skeptic?, judge?}}, sources?: {corpus_id?, lab_kg?, sciatlas?, fulltext?}, case?: {intent: {kind: test\|compare\|explain\|explore_dataset, text (12-500)}, context? (≤4000), constraints? (≤20 × ≤500), references? (≤30 × {citation (3-500)})}}` → `201 {run_id, status}`; a malformed `case` is `400 bad_request`. `case` is optional; the Worker checks and trims it, drops empty parts and forwards it to the engine, but does not store it in D1 (the engine keeps it with the run) |
| POST | `/v1/projects/:p/runs/:r/experiments` | `{hypothesis_id, llm}` → `201 {run_id, status}`: a stage-2 run (`kind: experiment`, docs/stage2-experiments.md) on one hypothesis of `:r`, read from R2 `i2h/runs/<engine run>/stage-08/hypotheses.json`. `409 run_not_completed` (`:r` is not `completed`), `409 not_a_research_run`, `404 hypothesis_not_found`. Its topic in the run list is the hypothesis statement |
| GET | `/v1/projects/:p/runs/:r` | `{run_id, status, message, cost_usd, last_seq}` plus the run list record (`topic, review_mode, domains, created_by, created_at, …`); `status` is `starting`, `running`, `paused`, `awaiting_review`, `completed` or `failed` |
| GET | `/v1/projects/:p/runs/:r/events` | `Accept: text/event-stream`: SSE from `after` / `Last-Event-ID` (`event: run-event`, `id` = `seq`; `event: run-ended` when the run is over; `: keep-alive` every 20 s). Otherwise `?after=&limit=` → `{events, last_seq}` |
| POST | `/v1/projects/:p/runs/:r/pause`, `/cancel` | — |
| POST | `/v1/projects/:p/runs/:r/resume` | `{llm?}`. A run that failed with `FULLTEXT_COVERAGE` checks the saved PaperLab requests again |
| POST | `/v1/projects/:p/runs/:r/gates/:gateId` | `{option_id: approve\|drop\|reject, dropped?, note?, llm?}` |
| GET | `/v1/projects/:p/runs/:r/artifacts/stage-NN/<file>` | a stage artifact from the mirror (JSON / Markdown); stages 01 to 12 |
| POST | `/v1/projects/:p/runs/:r/narration` | `{stage_key, mode: explain\|dialogue, digest (the step's content, ≤48k chars), cast?, llm?}` → `{script_key, segments: [{speaker, text}], dropped_numbers, cached, tts}`: a Vietnamese script grounded in `digest` (`worker/src/narration.ts`); cached in R2 `i2h/narration/<runId>/`, so `llm` is needed only the first time (`400 llm_required`) |
| POST | `/v1/projects/:p/runs/:r/narration/:scriptKey/audio/:i` | `{voices?: {narrator?, <role>?}}` → `audio/mpeg` of segment `i` (ElevenLabs `ELEVENLABS_MODEL`, voice from `voices`, `AGENT_VOICES`, then `NARRATOR_VOICE`; an id or a voice name); made only when the person turns audio on, stored in R2 as `i2h/narration/<runId>/<stage>/<mode>/<voiceId>/<NN>-<speaker>-<hash>.mp3` and reused. `503 tts_not_configured` without the `ELEVENLABS_API_KEY` secret. Nothing is made unless the person asks |
| GET | `/v1/settings/sources` | lab-wide, any lab member: `{sources: [{id: openalex\|semantic_scholar\|crossref\|arxiv, name, fields: [api_key\|email], required, key_url, info_url, help, accounts_allowed, accounts: [Account]}]}`. `Account` is `{id, label, email, key_hint ("••••" + last 4, "" without a key), has_key, enabled, position, created_at, created_by, updated_at, updated_by}`; the key itself is never returned. D1 `source_accounts` (migration 0003), `worker/src/sourceSettings.ts` |
| POST | `/v1/settings/sources/:source/accounts` | `{label? (≤80), email?, api_key? (≤200, printable, no spaces), enabled?, position?}` → `201 Account`, placed after the source's others. `422 invalid` (bad field; Semantic Scholar needs `api_key`, Crossref `email`, OpenAlex either), `422 no_accounts` (arXiv), `422 too_many_accounts` (10 per source), `404` unknown source |
| PATCH / DELETE | `/v1/settings/sources/:source/accounts/:id` | PATCH the same fields, all optional; `api_key` left out keeps the key, `""` clears it → `Account`. DELETE → `204` |
| GET | `/v1/settings/llm` | lab-wide, any lab member: `SharedLlm` = `{configured, enabled, base_url, model, role_models: {theorist?, methodologist?, skeptic?, judge?}, key_hint ("••••" + last 4; only "••••" for a key of 8 characters or fewer), updated_by, updated_at}`; with nothing stored `{configured: false, enabled: false, base_url: null, model: null, role_models: {}, key_hint: null, updated_by: null, updated_at: null}`. D1 `shared_llm` (migration 0004), `worker/src/sharedLlm.ts` |
| PUT | `/v1/settings/llm` | `{base_url (https, or http://localhost / 127.0.0.1; no credentials, query or fragment; ≤500), model (1-200), role_models? (keys theorist\|methodologist\|skeptic\|judge, a "" value unsets the role), api_key? (≤500, printable, no spaces), enabled?}` → `SharedLlm`. `api_key` left out or `""` keeps the stored key; it is required when nothing is stored and when `base_url` changes (the stored key never goes to a new host). `role_models` and `enabled` left out keep the stored values. `422 invalid` |
| DELETE | `/v1/settings/llm` | → `204` |
| POST | `/v1/settings/llm/test` | `{base_url?, model?, api_key?}` (optional; left out = stored, same key rule as PUT) → `200 {ok: true, model}` or `200 {ok: false, model, error}` after one short streamed chat completion ("Reply with OK.", 20 s timeout). `error` names only the upstream status, a timeout or a non-chat answer, never the upstream body or the key |

An event is `{seq, run_id, ts, type, stage_key?, actor?, payload}`: the engine's Platform event
(`docs/platform-integration.md`) with `source_seq` as `seq`, the shape the run studio's
`parseRunEvent` reads. `seq` is contiguous from 1.

Multi-agent: `role_models` gives the Theorist, Methodologist and Skeptic (stage 8 perspectives and
their rebuttals) and the judge their own model; an unset role uses `model`. A judge model different
from `model` makes the debate judge independent (`debate_record.json` `independent_judge`).

## Internal API (engine container → Worker)

`X-Service-Key: ENGINE_KEY` on every call.

| Route | Used by |
| --- | --- |
| `POST /internal/runs/:r/events` | `api/webhooks.py` event delivery (`callback_url` = `/internal/runs/:r`); 422 on a gap, repeats dropped |
| `GET /internal/runs/:engineRunId/files`, `GET\|PUT …/files/<path>` | `storage/mirror.py`; `PUT` carries `X-Content-SHA256`, checked |
| `POST /internal/runs/:r/lab/v1/kg/search`, `…/v1/sciatlas/search`, `GET …/corpora/:id`, `GET …/v1/papers/:id/model` | `literature/providers/lab_sources.py`, forwarded to PaperLab with the run's newest token; `409 no_token` when nobody signed in follows the run |
| `POST /internal/runs/:r/lab/fulltext` `{doi}` | `literature/fulltext.py`: `papers/<doiKey>.pdf` → PaperLab GROBID → TEI; 404 when the lab has no PDF |
| `POST /internal/runs/:r/lab/v1/fulltext/requests` | `literature/fulltext_requests.py` submits up to 200 DOIs to the PaperLab queue. The Worker forwards the request with the run's newest token |
| `GET /internal/runs/:r/lab/v1/fulltext/requests/:id` | `literature/fulltext_requests.py` reads the status of a queue request by UUID, with the run's newest token |
| `POST /internal/runs/:r/sandbox/exec` `{files, entry, timeout_s}` | stage 2: runs `python -I <entry>` in the run's `SandboxContainer` (`sandbox/server.py`) → `{exit_code, timed_out, stdout_tail, stderr_tail, output}`. At most 8 files of 200 KB with plain names, `timeout_s` 1 to 300; `400` for a bad job, `404` for an unknown run, `409 sandbox_busy`, `503 sandbox_unavailable` (no instance free: `max_instances = 2`) |
| `GET /internal/settings/sources` | literature providers: `{sources: {openalex: [{id, email, api_key}], semantic_scholar: [...], crossref: [...]}}`, the enabled accounts set in the app, in `position` then creation order; the engine tries them in turn when one is rate limited and adds its own env accounts (`OPENALEX_API_KEY`, `OPENALEX_MAILTO`, `S2_API_KEY`) after them |

writer-worker reads the shared model over RPC, not HTTP: `export class SharedLlm extends WorkerEntrypoint`
(`worker/src/index.ts`) with `resolve(): Promise<{base_url, api_key, model, role_models} | null>` (null when
nothing is stored or it is disabled). Only a Worker of this account with a service binding to it can call it
(writer's `wrangler.toml`: `[[services]] binding = "SHARED_LLM", service = "i2h-worker", entrypoint = "SharedLlm"`).

## Paper sources

| Source | Records | Notes |
| --- | --- | --- |
| OpenAlex, Semantic Scholar, arXiv | as before | configured in `literature.sources` |
| `lab_kg` | the lab KG's own OpenAlex copy | `sources.lab_kg` |
| `sciatlas` | **ids only**, records from OpenAlex | SciAtlas's licence is not stated; as in PaperLab, nothing else of its answer is kept |
| PaperLab corpora (anchors, not a search source) | members resolved in OpenAlex by DOI / OpenAlex id; read in full text in stage 6 from `/v1/papers/sha256-<hex>/model` | `sources.corpus_id` / `corpus_ids`; turns full text on; `anchors.jsonl` and `search_meta.json` `anchors` |
| full text (stage 6) | GROBID TEI of lab PDFs and published models from the PaperLab queue | `sources.fulltext` enables retrieval. The run options `fulltext_wait_seconds` (default `600`) and `fulltext_required` (default `false`) control polling and the coverage requirement. `knowledge_meta.json` records the request IDs and unresolved DOIs |

A lab search source that fails (no token, quota, KG setup) is recorded per source in
`search_meta.json`. Stage 6 can use an abstract while full text is unavailable. Required coverage
is checked against the full texts actually read.

## Run storage

The container's disk is temporary. After every event the changed files of the run folder are sent
to the Worker (`storage/mirror.py`), which keeps them in R2 under `i2h/runs/<engine run id>/`. A
route that names a run missing from disk fetches it back first (`RunService.locate`); a run that was
`running` when the old container stopped is then `paused` (`interrupted`) and continues on resume.

## Deploy (owner)

1. Firebase: create project `hyperdatalab-idea2hypo` (Spark) and enable Google sign-in. Firebase only signs
   people in and hosts the app; Hosting is deployed from `hpl_agentic_platform_fe` (`firebase.json` there).
2. PaperLab: add `hyperdatalab-idea2hypo` to `ACCEPTED_PROJECT_IDS` in `paper-lab/worker/wrangler.toml`
   (its routes accept this app's tokens) and deploy that worker.
3. Worker (Workers Paid plan, Docker for the image build), from `worker/`:
   `npm ci`; once, `npx wrangler d1 create i2h` and put its `database_id` in `wrangler.toml`;
   `npx wrangler d1 migrations apply i2h --remote` (again after a new migration; 0004 adds `shared_llm`, and
   i2h-worker with the `SharedLlm` entrypoint must be deployed before writer-worker's `SHARED_LLM` binding);
   `npx wrangler secret put ENGINE_KEY` (and `S2_API_KEY`, `ELEVENLABS_API_KEY` if any), `npx wrangler deploy`.
   Without Docker on the machine, deploy through GitHub Actions instead (`.github/workflows/deploy-engine.yml`):
   once, add the repository secret `CLOUDFLARE_API_TOKEN` (HyperDataLab account; Workers Scripts, Containers,
   D1 and Workers R2 Storage edit). Then, on "Deploy now", push `main` to `deploy/engine`
   (`git push origin origin/main:refs/heads/deploy/engine`) or run the workflow by hand. It refuses a commit
   whose `ci` run did not succeed, runs the Worker tests, applies D1 migrations, builds the image and deploys.
4. App: build the static export of `hpl_agentic_platform_fe` with `NEXT_PUBLIC_I2H_WORKER_URL` and
   deploy Hosting from that repo.

## Local development

* Engine: `I2H_CONFIG=configs/cloudflare-local.yaml` and `I2H_SERVICE_KEY`, `I2H_CALLBACK_KEY`,
  `I2H_WORKER_KEY` = the same dev key; `python tools/serve_api.py` (port 8080).
* Worker: `worker/.dev.vars` with `ENGINE_KEY=<dev key>` and `ENGINE_URL=http://localhost:8080`
  (the Worker then calls that engine instead of the container), `INTERNAL_BASE_URL=http://localhost:8787/internal`;
  `npm run dev`.
* Tests: `python -m pytest -q` (engine), `python -m pytest sandbox -q` (sandbox server; outside `testpaths`),
  `cd worker && npm test && npm run typecheck`.

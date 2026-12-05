// Request handling with injected dependencies, so tests need no Cloudflare runtime.
//
// Public routes (the app; Firebase ID token of a verified @hyperdatalab.org Google account; a project and its
// runs are reached only by its members, kept in D1 — see store.ts):
//   GET  /v1/projects                              the caller's projects
//   POST /v1/projects                              create one (the caller owns it)
//   GET|PATCH|DELETE /v1/projects/:p               read, edit (owner: owner_email, delete)
//   POST /v1/projects/:p/members, DELETE /v1/projects/:p/members/:email   (owner only)
//   GET  /v1/projects/:p/runs[?kind=&parent=]      the project's runs, newest first
//   POST /v1/projects/:p/runs                      start a run
//   POST /v1/projects/:p/runs/:r/experiments       start a stage-2 run on one hypothesis of completed run :r
//   GET  /v1/projects/:p/runs/:r                   state
//   GET  /v1/projects/:p/runs/:r/events            SSE (Accept: text/event-stream) or a JSON page
//   POST /v1/projects/:p/runs/:r/{pause|resume|cancel}
//   POST /v1/projects/:p/runs/:r/gates/:gateId
//   GET  /v1/projects/:p/runs/:r/artifacts/<stage-NN/...>
//   POST /v1/projects/:p/runs/:r/narration[/:scriptKey/audio/:i]   spoken explanation of a step (narration.ts)
// Lab-wide settings (any signed-in lab member reads and edits them; sourceSettings.ts):
//   GET  /v1/settings/sources                      literature sources with their accounts (keys only as a hint)
//   POST /v1/settings/sources/:source/accounts     add an account (API key / email)
//   PATCH|DELETE /v1/settings/sources/:source/accounts/:id
//   GET|PUT|DELETE /v1/settings/llm                the lab's shared model (key only as a hint; sharedLlm.ts)
//   POST /v1/settings/llm/test                     one tiny chat completion with the stored (or given) settings
// A run start, experiment, resume, gate answer or narration whose `llm` has no key gets the shared model filled
// in when it is stored and enabled; a personal key always wins.
// Internal routes (the engine container; X-Service-Key = ENGINE_KEY):
//   POST /internal/runs/:r/events                  event delivery (DeliveryManager)
//   GET|PUT /internal/runs/:engineRunId/files[/<path>]   run-file mirror in R2
//   *    /internal/runs/:r/lab/<route>             lab services with the newest token of the run
//   POST /internal/runs/:r/sandbox/exec            run experiment code in the run's SandboxContainer
//   GET  /internal/settings/sources                the enabled source accounts, keys included, in rotation order
// writer-worker reads the shared model through the SharedLlm RPC entrypoint (index.ts), never over HTTP.
import { emailAllowed, sameSecret, NotAllowedError, type Identity } from './auth';
import { doiKey } from './doiKey';
import { FINISHED, type RunMeta } from './runLog';
import { narrationRoute, type NarrationDeps } from './narration';
import {
  MAX_BASE_URL,
  MAX_LLM_KEY,
  MAX_MODEL,
  MODEL_ROLES,
  publicSharedLlm,
  resolveLlm,
  sharedLlmSettings,
  validBaseUrl,
} from './sharedLlm';
import {
  MAX_ACCOUNTS_PER_SOURCE,
  MAX_API_KEY,
  MAX_EMAIL,
  MAX_LABEL,
  SOURCES,
  publicAccount,
  sourceInfo,
  type SourceInfo,
} from './sourceSettings';
import { PROJECT_STATUSES, RUN_KINDS, normalEmail, type ProjectStatus, type RunKind, type Store } from './store';

export interface StoredObject {
  arrayBuffer(): Promise<ArrayBuffer>;
  text(): Promise<string>;
  customMetadata?: Record<string, string>;
}
export interface Bucket {
  get(key: string): Promise<StoredObject | null>;
  put(
    key: string,
    value: ArrayBuffer | string,
    options?: { customMetadata?: Record<string, string>; httpMetadata?: { contentType?: string } },
  ): Promise<unknown>;
  list(options: {
    prefix: string;
    cursor?: string;
    include?: ('customMetadata' | 'httpMetadata')[];
  }): Promise<{ objects: { key: string; customMetadata?: Record<string, string> }[]; truncated: boolean; cursor?: string }>;
}

/** Fetch into a binding (a Durable Object stub or the engine container) by path. */
export type Fetch = (path: string, init?: RequestInit) => Promise<Response>;

export interface Deps {
  allowedOrigins: string[];
  verifyToken(token: string): Promise<Identity>;
  /** Projects, members and run records (D1). */
  store: Store;
  /** The lab's email domain: only its accounts can be added to a project. */
  allowedDomain: string;
  run(runId: string): Fetch;
  engine: Fetch;
  /** The sandbox container instance of a run (no secrets, no internet): model-written code runs only there. */
  sandbox(runId: string): Fetch;
  /** PaperLab's worker, called with a person's token. */
  paperlab: Fetch;
  bucket: Bucket;
  engineKey: string;
  /** This Worker's internal base URL as the engine reaches it, e.g. https://i2h-worker…/internal. */
  internalBase: string;
  newId(): string;
  newProjectId(): string;
  /** Ids of literature source accounts; by default `acct-<uuid>`. */
  newAccountId?(): string;
  wait?(ms: number): Promise<void>;
  keepEngineAwake?(): void;
  /** Spoken explanations of a run's steps (narration.ts); absent, the routes answer 404. */
  narration?: Omit<NarrationDeps, 'bucket' | 'sharedLlm'>;
  /** Outbound fetch for POST /v1/settings/llm/test (the shared model's endpoint); absent, that route answers 503. */
  fetch?: typeof fetch;
  /** How long the model test waits; 20 s by default. */
  llmTestTimeoutMs?: number;
}

class HttpError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message = code,
    readonly headers: Record<string, string> = {},
  ) {
    super(message);
  }
}

const ID = /^[A-Za-z0-9][A-Za-z0-9_-]{2,80}$/;
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const MIRROR_PATH = /^(?!.*\.\.)[A-Za-z0-9._\-/ ]{1,300}$/;
const ERP_SCHEMA = 'platform.experiment_result/v1';
// Stages 01-09 (stage 1) and 10-12 (stage 2, docs/stage2-experiments.md).
const ARTIFACT_PATH = /^stage-(0[1-9]|1[0-2])\/(?!.*\.\.)[A-Za-z0-9._\-/]{1,200}$/;

function cors(origin: string | null, allowed: string[]): Record<string, string> {
  if (!origin || !allowed.includes(origin)) return {};
  return {
    'Access-Control-Allow-Origin': origin,
    'Access-Control-Allow-Headers': 'authorization, content-type, idempotency-key, last-event-id',
    'Access-Control-Allow-Methods': 'GET, POST, PUT, PATCH, DELETE, OPTIONS',
    'Access-Control-Max-Age': '600',
    Vary: 'Origin',
  };
}

const json = (status: number, body: unknown, headers: Record<string, string> = {}) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-store', ...headers },
  });

async function readJson(request: Request): Promise<Record<string, unknown>> {
  const body = await request.json().catch(() => null);
  if (typeof body !== 'object' || body === null || Array.isArray(body))
    throw new HttpError(400, 'bad_request', 'body must be a JSON object');
  return body as Record<string, unknown>;
}

/** An engine answer passed on: its status and JSON body, errors in the app's `{error, message}` shape. */
async function relay(response: Response): Promise<Response> {
  const body = (await response.json().catch(() => ({}))) as Record<string, unknown>;
  if (response.ok) return json(response.status, body);
  const detail = body.detail;
  if (Array.isArray(detail)) {
    // FastAPI validation errors: name the fields, never echo `input` (it can hold the API key).
    const parts = detail.slice(0, 3).flatMap((item) => {
      if (typeof item !== 'object' || !item) return [];
      const { loc, msg } = item as { loc?: unknown; msg?: unknown };
      const path = (Array.isArray(loc) ? loc : []).map(String).filter((p, i) => !(i === 0 && p === 'body')).join('.');
      const text = typeof msg === 'string' ? msg : 'invalid';
      return [path ? `${path}: ${text}` : text];
    });
    return json(response.status >= 500 ? 503 : response.status, {
      error: 'invalid_request',
      message: parts.join('; ') || `engine answered ${response.status}`,
    });
  }
  const code =
    typeof detail === 'object' && detail && 'code' in detail ? String((detail as { code: unknown }).code) : 'engine_error';
  const message =
    typeof detail === 'object' && detail && 'message' in detail
      ? String((detail as { message: unknown }).message)
      : typeof detail === 'string'
        ? detail
        : `engine answered ${response.status}`;
  return json(response.status >= 500 ? 503 : response.status, { error: code, message });
}

// ---------------------------------------------------------------------------------------------------
// Public routes
// ---------------------------------------------------------------------------------------------------

async function caller(deps: Deps, request: Request): Promise<Identity & { token: string }> {
  const match = /^Bearer (.+)$/.exec(request.headers.get('authorization') ?? '');
  if (!match?.[1]) throw new HttpError(401, 'unauthenticated', 'sign in required');
  try {
    return { ...(await deps.verifyToken(match[1])), token: match[1] };
  } catch (error) {
    if (error instanceof NotAllowedError) throw new HttpError(403, 'forbidden', 'lab accounts only');
    throw new HttpError(401, 'unauthenticated', 'invalid or expired sign-in');
  }
}

async function runMeta(deps: Deps, runId: string): Promise<RunMeta & { lastSeq: number }> {
  const response = await deps.run(runId)('/meta');
  if (response.status === 404) throw new HttpError(404, 'not_found', 'run not found');
  return (await response.json()) as RunMeta & { lastSeq: number };
}

const RUN_FIELDS = ['topic', 'domains', 'review_mode', 'budget_usd', 'llm', 'sources'] as const;

const INTENT_KINDS = ['test', 'compare', 'explain', 'explore_dataset'] as const;

function bad(message: string): never {
  throw new HttpError(400, 'bad_request', message);
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function caseText(value: unknown, field: string, min: number, max: number): string {
  if (typeof value !== 'string') return bad(`${field} must be text`);
  const trimmed = value.trim();
  if (trimmed.length < min) return bad(`${field} must have at least ${min} characters`);
  if (trimmed.length > max) return bad(`${field} is longer than ${max} characters`);
  return trimmed;
}

function caseList(value: unknown, field: string, maxItems: number): unknown[] {
  if (value === undefined) return [];
  if (!Array.isArray(value)) return bad(`${field} must be a list`);
  if (value.length > maxItems) return bad(`${field} has more than ${maxItems} items`);
  return value;
}

/** The user's case for a run (intent, context, constraints, references), checked and trimmed; nothing is invented. */
export function parseCase(value: unknown) {
  if (!isObject(value)) return bad('case must be an object');
  const intent = value.intent;
  if (!isObject(intent)) return bad('case.intent is required');
  if (!INTENT_KINDS.includes(intent.kind as (typeof INTENT_KINDS)[number]))
    return bad(`case.intent.kind is one of ${INTENT_KINDS.join(', ')}`);
  const parsed: {
    intent: { kind: string; text: string };
    context?: string;
    constraints?: string[];
    references?: { citation: string }[];
  } = { intent: { kind: intent.kind as string, text: caseText(intent.text, 'case.intent.text', 12, 500) } };
  if (value.context !== undefined) {
    if (typeof value.context !== 'string') return bad('case.context must be text');
    const context = caseText(value.context, 'case.context', 0, 4000);
    if (context) parsed.context = context;
  }
  const constraints = caseList(value.constraints, 'case.constraints', 20)
    .map((item) => caseText(item, 'case.constraints item', 0, 500))
    .filter(Boolean);
  if (constraints.length) parsed.constraints = constraints;
  const references = caseList(value.references, 'case.references', 30).map((item) => {
    if (!isObject(item)) return bad('case.references items must be objects');
    return { citation: caseText(item.citation, 'case.references citation', 3, 500) };
  });
  if (references.length) parsed.references = references;
  return parsed;
}

/**
 * A new run: its Durable Object, then the engine's start at `path` with its id and callback added to `fields`.
 * A refused start leaves the run `failed` and answers the engine's error.
 */
async function launch(
  deps: Deps,
  projectId: string,
  who: Identity,
  path: string,
  fields: Record<string, unknown>,
): Promise<{ runId: string; engineRunId: string; status: string } | Response> {
  const runId = deps.newId();
  const stub = deps.run(runId);
  await stub('/init', {
    method: 'POST',
    body: JSON.stringify({ runId, projectId, createdBy: who.email }),
  });
  const response = await deps.engine(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-Service-Key': deps.engineKey },
    body: JSON.stringify({ platform_run_id: runId, callback_url: `${deps.internalBase}/runs/${runId}`, ...fields }),
  });
  if (!response.ok) {
    await stub('/meta', {
      method: 'PATCH',
      body: JSON.stringify({ status: 'failed', message: `start refused (${response.status})` }),
    });
    return relay(response);
  }
  const started = (await response.json()) as { popper_run_id: string; status: string };
  await stub('/meta', { method: 'PATCH', body: JSON.stringify({ engineRunId: started.popper_run_id }) });
  return { runId, engineRunId: started.popper_run_id, status: started.status };
}

async function startRun(deps: Deps, projectId: string, who: Identity, request: Request) {
  const body = await readJson(request);
  // Checked before the run exists, so a bad case leaves nothing behind. The run record (D1) has no column
  // for it, so it is only forwarded to the engine, which keeps it with the run.
  const runCase = body.case === undefined || body.case === null ? undefined : parseCase(body.case);
  const fields: Record<string, unknown> = {};
  for (const key of RUN_FIELDS) if (key in body) fields[key] = body[key];
  const llm = await resolveLlm(deps.store, body.llm);
  if (llm !== undefined) fields.llm = llm;
  if (runCase) fields.case = runCase;
  const started = await launch(deps, projectId, who, '/runs', fields);
  if (started instanceof Response) return started;
  await deps.store.insertRun({
    runId: started.runId,
    projectId,
    topic: typeof body.topic === 'string' ? body.topic : '',
    reviewMode: typeof body.review_mode === 'string' ? body.review_mode : 'light',
    domains: Array.isArray(body.domains) ? body.domains.map(String) : [],
    status: started.status,
    createdBy: who.email,
  });
  return json(201, { run_id: started.runId, status: started.status });
}

const HYPOTHESIS_ID = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$/;

/** One hypothesis of a stage-1 run, from its stage-8 file in the R2 mirror. */
async function findHypothesis(deps: Deps, engineRunId: string, id: string): Promise<Record<string, unknown>> {
  const object = await deps.bucket.get(`i2h/runs/${engineRunId}/stage-08/hypotheses.json`);
  let items: unknown;
  if (object) {
    const doc: unknown = await object.text().then(JSON.parse).catch(() => null);
    items = isObject(doc) ? doc.hypotheses : undefined;
  }
  const found = Array.isArray(items) ? items.find((item) => isObject(item) && item.id === id) : undefined;
  if (!isObject(found)) throw new HttpError(404, 'hypothesis_not_found', `the run has no hypothesis ${id}`);
  return found;
}

async function experimentParent(deps: Deps, parent: RunMeta) {
  const record = await deps.store.getRun(parent.runId);
  if (record && record.kind !== 'research')
    throw new HttpError(409, 'not_a_research_run', 'an experiment starts from a stage-1 run');
  if (parent.status !== 'completed' || !parent.engineRunId)
    throw new HttpError(409, 'run_not_completed', 'the run has not completed');
  return { record, engineRunId: parent.engineRunId };
}

/**
 * Stage 2 (docs/stage2-experiments.md): a new run of kind `experiment` that tests one hypothesis of the
 * completed stage-1 run `parent`. Everything is checked before the new run exists, so a refusal leaves
 * nothing behind; the stage-1 run is never changed.
 */
async function startExperiment(deps: Deps, projectId: string, who: Identity, parent: RunMeta, request: Request) {
  const body = await readJson(request);
  const hypothesisId = text(body.hypothesis_id, 'hypothesis_id', 80, true) as string;
  if (!HYPOTHESIS_ID.test(hypothesisId)) bad('hypothesis_id is not a hypothesis id');
  const { record, engineRunId } = await experimentParent(deps, parent);
  const hypothesis = await findHypothesis(deps, engineRunId, hypothesisId);
  const llm = await resolveLlm(deps.store, body.llm);
  const started = await launch(deps, projectId, who, '/experiments', {
    parent_run_id: parent.runId,
    parent_engine_run_id: engineRunId,
    hypothesis,
    topic: record?.topic ?? '',
    ...(llm !== undefined ? { llm } : {}),
  });
  if (started instanceof Response) return started;
  const statement = typeof hypothesis.statement === 'string' ? hypothesis.statement.trim() : '';
  await deps.store.insertRun({
    runId: started.runId,
    projectId,
    kind: 'experiment',
    parentRunId: parent.runId,
    hypothesisId,
    topic: (statement || hypothesisId).slice(0, 500),
    reviewMode: record?.review_mode ?? 'light',
    domains: record?.domains ?? [],
    status: started.status,
    createdBy: who.email,
  });
  return json(201, { run_id: started.runId, status: started.status });
}

const EXTERNAL_BODY_LIMIT = 8 * 1024 * 1024;

async function boundedUpload(request: Request): Promise<ArrayBuffer> {
  const tooLarge = () => new HttpError(413, 'upload_too_large', 'the upload exceeds 8 MB');
  if (Number(request.headers.get('content-length')) > EXTERNAL_BODY_LIMIT) throw tooLarge();
  const reader = request.body?.getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  if (reader) {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > EXTERNAL_BODY_LIMIT) {
        await reader.cancel().catch(() => undefined);
        throw tooLarge();
      }
      chunks.push(value);
    }
  }
  const data = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) {
    data.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return data.buffer;
}

function encodeBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  const chunks = [];
  for (let i = 0; i < bytes.length; i += 0x8000)
    chunks.push(String.fromCharCode(...bytes.subarray(i, i + 0x8000)));
  return btoa(chunks.join(''));
}

async function parseExternalUpload(request: Request) {
  const errors: { field: string; message: string }[] = [];
  const add = (field: string, message: string) => errors.push({ field, message });
  const parse = (value: string, field: string): unknown => {
    try {
      return JSON.parse(value.replace(/^\uFEFF/, ''));
    } catch {
      add(field, 'must be valid JSON');
    }
  };
  const decode = (buffer: ArrayBuffer, field: string) => {
    try {
      return new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(buffer);
    } catch {
      add(field, 'must contain UTF-8 JSON');
    }
  };
  const readPart = async (part: string | File, field: string) =>
    typeof part === 'string' ? part : decode(await part.arrayBuffer(), field);
  const data = await boundedUpload(request);
  const type = request.headers.get('content-type') ?? '';
  const mime = type.split(';', 1)[0]?.trim().toLowerCase();
  const files: Record<string, unknown> = {};
  let upload: unknown;
  let erpJson: string | undefined;
  if (mime === 'application/json') {
    const raw = decode(data, 'upload');
    if (typeof raw === 'string') {
      upload = parse(raw, 'upload');
      if (isObject(upload) && upload.schema === ERP_SCHEMA) erpJson = raw;
    }
  } else if (mime === 'multipart/form-data') {
    const form = await new Response(data, { headers: { 'Content-Type': type } }).formData().catch(() => null);
    if (!form) {
      add('upload', 'must be valid multipart form data');
    } else {
      const erpPart = form.get('erp');
      const allowed = erpPart === null ? ['upload', 'values', 'figures', 'captions'] : ['erp'];
      for (const key of new Set(form.keys())) if (!allowed.includes(key)) add(key, 'unknown part');
      for (const key of ['erp', 'upload', 'values', 'captions'])
        if (form.getAll(key).length > 1) add(key, 'must appear at most once');
      if (erpPart !== null) {
        const raw = await readPart(erpPart, 'erp');
        if (errors.length) return json(422, { error: 'invalid_upload', errors });
        return { erp_json: raw };
      }
      const part = form.get('upload');
      if (part === null) add('upload', 'is required');
      else {
        const raw = await readPart(part, 'upload');
        if (typeof raw === 'string') upload = parse(raw, 'upload');
      }
      const values = form.get('values');
      if (typeof values === 'string') add('files.csv', 'must be a CSV file');
      else if (values) {
        try {
          // Keep the BOM and original line endings for the engine's digest.
          files.csv = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(await values.arrayBuffer());
        } catch {
          add('files.csv', 'must contain UTF-8 CSV text');
        }
      }
      const figures = form.getAll('figures');
      const captionPart = form.get('captions');
      const captionJson = captionPart === null ? '[]' : await readPart(captionPart, 'captions');
      const captions = typeof captionJson === 'string' ? parse(captionJson, 'captions') : null;
      if (!Array.isArray(captions) || captions.length !== figures.length)
        add('captions', 'provide one caption per figure');
      files.figures = await Promise.all(figures.map(async (file, i) => {
        if (typeof file === 'string') {
          add(`files.figures[${i}]`, 'must be a file');
          return null;
        }
        return { name: file.name, content_type: file.type, base64: encodeBase64(await file.arrayBuffer()),
          caption: Array.isArray(captions) ? captions[i] : undefined };
      }));
    }
  } else {
    throw new HttpError(415, 'unsupported_media_type', 'use application/json or multipart/form-data');
  }
  if (errors.length) return json(422, { error: 'invalid_upload', errors });
  return erpJson === undefined ? { upload, files } : { erp_json: erpJson };
}

async function externalRequestId(deps: Deps, parent: RunMeta, request: Request) {
  const key = request.headers.get('Idempotency-Key');
  if (key === null) return deps.newId();
  if (!key || key.length > 128) bad('Idempotency-Key must contain 1 to 128 characters');
  const data = new TextEncoder().encode(JSON.stringify([parent.projectId, parent.runId, key]));
  const hash = await crypto.subtle.digest('SHA-256', data);
  return 'run-' + Array.from(new Uint8Array(hash), (b) => b.toString(16).padStart(2, '0')).join('');
}

interface ExternalRun {
  run_id: string;
  popper_run_id: string;
  analysis_id: string;
  hypothesis_id: string;
  verdict: string;
  topic: string;
  events: unknown[];
}

async function startExternalResults(deps: Deps, projectId: string, who: Identity, parent: RunMeta, request: Request) {
  const { record, engineRunId } = await experimentParent(deps, parent);
  const parsed = await parseExternalUpload(request);
  if (parsed instanceof Response) return parsed;
  const upload = isObject(parsed.upload) ? parsed.upload : {};
  const id = upload.hypothesis_id;
  const hypothesis = typeof id === 'string' && HYPOTHESIS_ID.test(id) && !('hypothesis' in upload)
    ? await findHypothesis(deps, engineRunId, id) : null;
  const offset = await deps.store.externalHypothesisOffset(projectId, parent.runId);
  const requestId = await externalRequestId(deps, parent, request);
  const response = await deps.engine('/external-results', {
    method: 'POST', headers: {
      'Content-Type': 'application/json', 'X-Service-Key': deps.engineKey,
      'X-External-Hypothesis-Offset': String(offset),
    },
    body: JSON.stringify({
      platform_run_id: requestId, callback_url: `${deps.internalBase}/runs/${requestId}`,
      parent_run_id: parent.runId, parent_engine_run_id: engineRunId, hypothesis,
      inline_events: true, ...parsed,
    }),
  });
  if (!response.ok) return [409, 422].includes(response.status) ? response : relay(response);
  const batch = await response.json() as { erp_id: string; runs: ExternalRun[] };
  for (const run of batch.runs) {
    const stub = deps.run(run.run_id);
    const init = await stub('/init', {
      method: 'POST', body: JSON.stringify({ runId: run.run_id, projectId, createdBy: who.email }),
    });
    if (!init.ok)
      throw new HttpError(503, 'external_result_unavailable', 'the external run could not be registered');
    await deps.store.insertRun({
      runId: run.run_id, projectId, kind: 'external', parentRunId: parent.runId,
      hypothesisId: run.hypothesis_id, topic: run.topic.slice(0, 500),
      reviewMode: record?.review_mode ?? 'light', domains: record?.domains ?? [],
      status: 'completed', createdBy: who.email,
    });
    const events = await stub('/events', { method: 'POST', body: JSON.stringify({ events: run.events }) });
    const meta = await stub('/meta', {
      method: 'PATCH', body: JSON.stringify({ engineRunId: run.popper_run_id, status: 'completed' }),
    });
    if (!events.ok || !meta.ok)
      throw new HttpError(503, 'external_result_unavailable', 'the external run events could not be registered');
  }
  return json(response.status, {
    erp_id: batch.erp_id,
    runs: batch.runs.map(({ run_id, analysis_id, hypothesis_id, verdict }) => ({
      run_id, analysis_id, hypothesis_id, verdict,
    })),
  });
}

async function runState(deps: Deps, meta: RunMeta & { lastSeq: number }) {
  const external = await deps.store.getRun(meta.runId).catch(() => null);
  if (external?.kind === 'external') {
    // The D1 row is committed after mirroring. The Durable Object finishes when it receives
    // the completion events, keeping event streams open until those events can be delivered.
    return json(200, { ...external, last_seq: meta.lastSeq });
  }
  let status: string = meta.status;
  let message = meta.message;
  let cost: string | null = null;
  if (meta.engineRunId && !FINISHED.has(meta.status)) {
    const response = await deps
      .engine(`/runs/${meta.engineRunId}`, { headers: { 'X-Service-Key': deps.engineKey } })
      .catch(() => null);
    if (response?.ok) {
      const state = (await response.json()) as { status: string; message: string | null; cost_usd: string | null };
      ({ status, message } = state);
      cost = state.cost_usd;
    }
  }
  // The run list reads D1: keep it in step with what the run says now.
  await deps.store
    .updateRun(meta.runId, {
      status,
      message,
      lastSeq: meta.lastSeq,
      ...(cost !== null && Number.isFinite(Number(cost)) ? { costUsd: Number(cost) } : {}),
    })
    .catch(() => undefined);
  // With the record from the run list, so the app needs one call to show a run.
  const record = await deps.store.getRun(meta.runId).catch(() => null);
  return json(200, {
    ...(record ?? {}),
    run_id: meta.runId,
    status,
    message,
    cost_usd: cost,
    last_seq: meta.lastSeq,
  });
}

async function control(deps: Deps, meta: RunMeta, action: string, request: Request, gateId?: string) {
  if (!meta.engineRunId) throw new HttpError(409, 'run_starting', 'the run has not started yet');
  const body = request.headers.get('content-type')?.includes('json') ? await readJson(request) : {};
  const path = gateId
    ? `/runs/${meta.engineRunId}/gates/${encodeURIComponent(gateId)}`
    : `/runs/${meta.engineRunId}/${action}`;
  const allowed = gateId ? ['option_id', 'dropped', 'note', 'llm'] : action === 'resume' ? ['llm'] : [];
  const forward = Object.fromEntries(Object.entries(body).filter(([key]) => allowed.includes(key)));
  if (allowed.includes('llm')) {
    const llm = await resolveLlm(deps.store, forward.llm);
    if (llm !== undefined) forward.llm = llm;
  }
  return relay(
    await deps.engine(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Service-Key': deps.engineKey },
      body: JSON.stringify(forward),
    }),
  );
}

function figureType(path: string): string | undefined {
  if (!path.startsWith('stage-12/figures/')) return undefined;
  if (path.endsWith('.png')) return 'image/png';
  if (path.endsWith('.svg')) return 'image/svg+xml';
  return undefined;
}

async function artifact(deps: Deps, meta: RunMeta, path: string) {
  if (!meta.engineRunId || !ARTIFACT_PATH.test(path)) throw new HttpError(404, 'not_found');
  const object = await deps.bucket.get(`i2h/runs/${meta.engineRunId}/${path}`);
  if (!object) throw new HttpError(404, 'not_found');
  const type = path.endsWith('.json') ? 'application/json' : path.endsWith('.md') ? 'text/markdown' : 'text/plain';
  const image = figureType(path);
  return new Response(await object.arrayBuffer(), {
    headers: {
      'Content-Type': image ?? `${type}; charset=utf-8`, 'Cache-Control': 'no-store',
      ...(image ? { 'X-Content-Type-Options': 'nosniff' } : {}),
      ...(image === 'image/svg+xml' ? { 'Content-Security-Policy': "sandbox; default-src 'none'" } : {}),
    },
  });
}

function text(value: unknown, field: string, max: number, required = false): string | undefined {
  if (value === undefined && !required) return undefined;
  if (typeof value !== 'string') throw new HttpError(400, 'bad_request', `${field} must be text`);
  const trimmed = value.trim();
  if (required && !trimmed) throw new HttpError(400, 'bad_request', `${field} is required`);
  if (trimmed.length > max) throw new HttpError(400, 'bad_request', `${field} is longer than ${max} characters`);
  return trimmed;
}

function projectName(value: unknown, required: boolean): string | undefined {
  const name = text(value, 'name', 200, required);
  if (name !== undefined && name.length < 3)
    throw new HttpError(400, 'bad_request', 'name must have at least 3 characters');
  return name;
}

async function projects(deps: Deps, request: Request, who: Identity): Promise<Response> {
  if (request.method === 'GET') return json(200, { projects: await deps.store.listProjects(who.email) });
  if (request.method !== 'POST') throw new HttpError(405, 'method_not_allowed');
  const body = await readJson(request);
  const created = await deps.store.createProject({
    id: deps.newProjectId(),
    name: projectName(body.name, true) as string,
    description: text(body.description, 'description', 2000) ?? '',
    owner: who.email,
  });
  return json(201, created);
}

async function members(deps: Deps, request: Request, projectId: string, owner: string, member?: string) {
  if (request.method === 'POST' && !member) {
    const email = text((await readJson(request)).email, 'email', 320, true) as string;
    if (!emailAllowed(email, deps.allowedDomain))
      throw new HttpError(400, 'bad_request', `only @${deps.allowedDomain} accounts can be members`);
    await deps.store.addMember(projectId, email);
  } else if (request.method === 'DELETE' && member) {
    const email = normalEmail(decodeURIComponent(member));
    if (email === owner) throw new HttpError(409, 'owner', 'the owner stays a member');
    await deps.store.removeMember(projectId, email);
  } else throw new HttpError(405, 'method_not_allowed');
  return json(200, await deps.store.getProject(projectId));
}

async function project(deps: Deps, request: Request, who: Identity, projectId: string, rest: string[]) {
  const found = await deps.store.getProject(projectId);
  if (!found) throw new HttpError(404, 'not_found', 'project not found');
  const me = normalEmail(who.email);
  if (!found.member_emails.includes(me)) throw new HttpError(403, 'forbidden', 'no access to this project');
  const owner = found.owner_email === me;
  const [kind, member, ...extra] = rest;
  if (kind === 'members' && !extra.length) {
    if (!owner) throw new HttpError(403, 'forbidden', 'only the owner manages members');
    return members(deps, request, projectId, found.owner_email, member);
  }
  if (kind) throw new HttpError(404, 'not_found');
  if (request.method === 'GET') return json(200, found);
  if (request.method === 'DELETE') {
    if (!owner) throw new HttpError(403, 'forbidden', 'only the owner deletes a project');
    await deps.store.deleteProject(projectId);
    return new Response(null, { status: 204 });
  }
  if (request.method !== 'PATCH') throw new HttpError(405, 'method_not_allowed');
  const body = await readJson(request);
  const fields: { name?: string; description?: string; status?: ProjectStatus; owner_email?: string } = {};
  const name = projectName(body.name, false);
  if (name !== undefined) fields.name = name;
  const description = text(body.description, 'description', 2000);
  if (description !== undefined) fields.description = description;
  if (body.status !== undefined) {
    if (!PROJECT_STATUSES.includes(body.status as ProjectStatus))
      throw new HttpError(400, 'bad_request', `status is one of ${PROJECT_STATUSES.join(', ')}`);
    fields.status = body.status as ProjectStatus;
  }
  if (body.owner_email !== undefined) {
    if (!owner) throw new HttpError(403, 'forbidden', 'only the owner hands the project over');
    const next = text(body.owner_email, 'owner_email', 320, true) as string;
    if (!found.member_emails.includes(normalEmail(next)))
      throw new HttpError(400, 'bad_request', 'the new owner must be a member');
    fields.owner_email = next;
  }
  await deps.store.updateProject(projectId, fields);
  return json(200, await deps.store.getProject(projectId));
}

// ---------------------------------------------------------------------------------------------------
// Literature source accounts (lab-wide settings)
// ---------------------------------------------------------------------------------------------------

const ACCOUNT_ID = /^[A-Za-z0-9][A-Za-z0-9_-]{2,80}$/;
const EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
// Keys go into headers and query strings: printable ASCII, no spaces.
const API_KEY = /^[\x21-\x7e]*$/;

function invalid(message: string): never {
  throw new HttpError(422, 'invalid', message);
}

/** The account fields of a POST or PATCH body, checked and trimmed; a field left out stays undefined. */
function accountFields(body: Record<string, unknown>) {
  const textField = (field: string, max: number): string | undefined => {
    const value = body[field];
    if (value === undefined) return undefined;
    if (typeof value !== 'string') invalid(`${field} must be text`);
    const trimmed = value.trim();
    if (trimmed.length > max) invalid(`${field} is longer than ${max} characters`);
    return trimmed;
  };
  const label = textField('label', MAX_LABEL);
  const email = textField('email', MAX_EMAIL)?.toLowerCase();
  if (email && !EMAIL.test(email)) invalid('email is not an email address');
  const apiKey = textField('api_key', MAX_API_KEY);
  if (apiKey && !API_KEY.test(apiKey)) invalid('api_key must be printable characters without spaces');
  if (body.enabled !== undefined && typeof body.enabled !== 'boolean') invalid('enabled must be true or false');
  const enabled = body.enabled as boolean | undefined;
  let position: number | undefined;
  if (body.position !== undefined) {
    if (typeof body.position !== 'number' || !Number.isInteger(body.position) || body.position < 0 || body.position > 1000)
      invalid('position is an integer from 0 to 1000');
    position = body.position;
  }
  return { label, email, apiKey, enabled, position };
}

/** An account must hold what its source needs: the required fields, or else at least one field. */
function checkUsable(source: SourceInfo, account: { email: string; apiKey: string }) {
  const filled = { email: account.email, api_key: account.apiKey };
  const missing = source.required.filter((field) => !filled[field]);
  if (missing.length) invalid(`a ${source.name} account needs ${missing.join(' and ')}`);
  if (!source.fields.some((field) => filled[field])) invalid(`a ${source.name} account needs ${source.fields.join(' or ')}`);
}

async function sourceSettings(deps: Deps, request: Request, rest: string[]): Promise<Response> {
  // rest: [] | [source, 'accounts', id?]
  const [sourceId, accounts, accountId, ...extra] = rest;
  const who = await caller(deps, request);
  if (sourceId === undefined) {
    if (request.method !== 'GET') throw new HttpError(405, 'method_not_allowed');
    const all = await deps.store.listSourceAccounts();
    return json(200, {
      sources: SOURCES.map((source) => ({
        ...source,
        accounts: all.filter((account) => account.source === source.id).map(publicAccount),
      })),
    });
  }
  const source = sourceInfo(sourceId);
  if (!source || accounts !== 'accounts' || extra.length) throw new HttpError(404, 'not_found');
  if (!source.accounts_allowed) throw new HttpError(422, 'no_accounts', `${source.name} needs no account`);
  if (accountId === undefined) {
    if (request.method !== 'POST') throw new HttpError(405, 'method_not_allowed');
    const fields = accountFields(await readJson(request));
    const account = { email: fields.email ?? '', apiKey: fields.apiKey ?? '' };
    checkUsable(source, account);
    if ((await deps.store.countSourceAccounts(source.id)) >= MAX_ACCOUNTS_PER_SOURCE)
      throw new HttpError(422, 'too_many_accounts', `at most ${MAX_ACCOUNTS_PER_SOURCE} accounts per source`);
    const created = await deps.store.createSourceAccount({
      id: deps.newAccountId?.() ?? `acct-${crypto.randomUUID()}`,
      source: source.id,
      label: fields.label ?? '',
      ...account,
      enabled: fields.enabled ?? true,
      createdBy: who.email,
    });
    if (fields.position !== undefined) {
      await deps.store.updateSourceAccount(created.id, { position: fields.position }, who.email);
      return json(201, publicAccount((await deps.store.getSourceAccount(created.id)) ?? created));
    }
    return json(201, publicAccount(created));
  }
  if (!ACCOUNT_ID.test(accountId)) throw new HttpError(404, 'not_found');
  const found = await deps.store.getSourceAccount(accountId);
  if (!found || found.source !== source.id) throw new HttpError(404, 'not_found', 'account not found');
  if (request.method === 'DELETE') {
    await deps.store.deleteSourceAccount(accountId);
    return new Response(null, { status: 204 });
  }
  if (request.method !== 'PATCH') throw new HttpError(405, 'method_not_allowed');
  const fields = accountFields(await readJson(request));
  // api_key left out keeps the key; "" clears it.
  checkUsable(source, { email: fields.email ?? found.email, apiKey: fields.apiKey ?? found.api_key });
  await deps.store.updateSourceAccount(accountId, fields, who.email);
  return json(200, publicAccount((await deps.store.getSourceAccount(accountId)) ?? found));
}

/** The engine's view: enabled accounts with their keys, per source, in the order to try them. */
async function sourceAccountsForEngine(deps: Deps): Promise<Response> {
  const sources: Record<string, { id: string; email: string; api_key: string }[]> = {};
  for (const source of SOURCES) if (source.accounts_allowed) sources[source.id] = [];
  for (const account of await deps.store.enabledSourceAccounts())
    sources[account.source]?.push({ id: account.id, email: account.email, api_key: account.api_key });
  return json(200, { sources });
}

// ---------------------------------------------------------------------------------------------------
// The shared model (lab-wide setting)
// ---------------------------------------------------------------------------------------------------

function llmText(body: Record<string, unknown>, field: string, max: number): string | undefined {
  const value = body[field];
  if (value === undefined || value === null) return undefined;
  if (typeof value !== 'string') invalid(`${field} must be text`);
  const trimmed = value.trim();
  if (trimmed.length > max) invalid(`${field} is longer than ${max} characters`);
  return trimmed;
}

function checkedBaseUrl(value: string): string {
  if (!validBaseUrl(value)) invalid('base_url must be an https URL (or http://localhost) without credentials or query');
  return value.replace(/\/+$/, '');
}

function checkedKey(value: string): string {
  if (!API_KEY.test(value)) invalid('api_key must be printable characters without spaces');
  return value;
}

/** {theorist?, methodologist?, skeptic?, judge?}: a model name per agent; "" leaves the agent on `model`. */
function checkedRoleModels(value: unknown): Record<string, string> {
  if (!isObject(value)) return invalid('role_models must be an object');
  const roles: Record<string, string> = {};
  for (const [role, model] of Object.entries(value)) {
    if (!(MODEL_ROLES as readonly string[]).includes(role)) invalid(`role_models keys are ${MODEL_ROLES.join(', ')}`);
    if (model === null) continue;
    if (typeof model !== 'string') invalid(`role_models.${role} must be text`);
    const trimmed = model.trim();
    if (trimmed.length > MAX_MODEL) invalid(`role_models.${role} is longer than ${MAX_MODEL} characters`);
    if (trimmed) roles[role] = trimmed;
  }
  return roles;
}

/**
 * The settings a PUT or a test asks for, over the stored ones: a field left out (or an empty api_key) keeps the
 * stored value. The stored key never goes to another endpoint: a new base_url needs its key in the same body.
 */
async function llmSettingsFrom(deps: Deps, body: Record<string, unknown>) {
  const stored = await deps.store.getSharedLlm();
  const given = llmText(body, 'base_url', MAX_BASE_URL);
  const baseUrl = given ? checkedBaseUrl(given) : stored?.base_url;
  if (!baseUrl) invalid('base_url is required');
  const model = llmText(body, 'model', MAX_MODEL) || stored?.model;
  if (!model) invalid('model is required');
  const givenKey = llmText(body, 'api_key', MAX_LLM_KEY);
  let apiKey: string;
  if (givenKey) apiKey = checkedKey(givenKey);
  else if (!stored?.api_key) return invalid('api_key is required: no key is stored');
  else if (stored.base_url !== baseUrl) return invalid('api_key is required when base_url changes');
  else apiKey = stored.api_key;
  const roleModels =
    body.role_models === undefined || body.role_models === null
      ? (stored?.role_models ?? {})
      : checkedRoleModels(body.role_models);
  if (body.enabled !== undefined && typeof body.enabled !== 'boolean') invalid('enabled must be true or false');
  const enabled = (body.enabled as boolean | undefined) ?? stored?.enabled ?? true;
  return { base_url: baseUrl, api_key: apiKey, model, role_models: roleModels, enabled };
}

/** One tiny chat completion; the answer names only the upstream status, never its body (it can echo the key). */
async function testLlm(deps: Deps, settings: { base_url: string; api_key: string; model: string }) {
  if (!deps.fetch) throw new HttpError(503, 'not_available', 'model tests are not available here');
  const timeoutMs = deps.llmTestTimeoutMs ?? 20_000;
  let response: Response;
  try {
    response = await deps.fetch(`${settings.base_url}/chat/completions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${settings.api_key}` },
      body: JSON.stringify({
        model: settings.model,
        messages: [{ role: 'user', content: 'Reply with OK.' }],
        // Streamed and without max_tokens, as the engine and narration ask 9router: reasoning models refuse
        // max_tokens, and some routes answer only streamed.
        stream: true,
      }),
      signal: AbortSignal.timeout(timeoutMs),
    });
  } catch (error) {
    const timedOut = error instanceof Error && (error.name === 'TimeoutError' || error.name === 'AbortError');
    return {
      ok: false,
      model: settings.model,
      error: timedOut ? `timed out after ${Math.round(timeoutMs / 1000)} s` : 'the endpoint could not be reached',
    };
  }
  if (!response.ok) {
    await response.body?.cancel().catch(() => undefined);
    return { ok: false, model: settings.model, error: `the endpoint answered ${response.status}` };
  }
  // A chat answer has `choices`: streamed as `data:` lines, or as one JSON body by an endpoint that does not stream.
  const raw = await response.text().catch(() => '');
  let answered = /^data:\s*\{/m.test(raw);
  try {
    answered ||= Array.isArray((JSON.parse(raw) as { choices?: unknown }).choices);
  } catch {
    // not JSON: answered only if it was a stream
  }
  return answered
    ? { ok: true, model: settings.model }
    : { ok: false, model: settings.model, error: 'the endpoint did not answer like an OpenAI-compatible chat API' };
}

async function sharedLlmRoute(deps: Deps, request: Request, rest: string[]): Promise<Response> {
  const who = await caller(deps, request);
  if (rest.length === 1 && rest[0] === 'test') {
    if (request.method !== 'POST') throw new HttpError(405, 'method_not_allowed');
    const body = request.headers.get('content-type')?.includes('json') ? await readJson(request) : {};
    return json(200, await testLlm(deps, await llmSettingsFrom(deps, body)));
  }
  if (rest.length) throw new HttpError(404, 'not_found');
  if (request.method === 'GET') return json(200, publicSharedLlm(await deps.store.getSharedLlm()));
  if (request.method === 'DELETE') {
    await deps.store.deleteSharedLlm();
    return new Response(null, { status: 204 });
  }
  if (request.method !== 'PUT') throw new HttpError(405, 'method_not_allowed');
  const body = await readJson(request);
  // PUT names the endpoint and model itself; only the key (and role_models, enabled) may be left out.
  if (!llmText(body, 'base_url', MAX_BASE_URL)) invalid('base_url is required');
  if (!llmText(body, 'model', MAX_MODEL)) invalid('model is required');
  await deps.store.putSharedLlm(await llmSettingsFrom(deps, body), who.email);
  return json(200, publicSharedLlm(await deps.store.getSharedLlm()));
}

async function publicRoute(deps: Deps, request: Request, parts: string[]): Promise<Response> {
  // parts: ['v1', 'projects', p?, 'runs' | 'members'?, r?, action?, gateId?]
  const [, , projectId, runs, runId, action, ...rest] = parts;
  if (projectId !== undefined && !ID.test(projectId)) throw new HttpError(404, 'not_found');
  const who = await caller(deps, request);
  if (!projectId) return projects(deps, request, who);
  if (runs !== 'runs') return project(deps, request, who, projectId, parts.slice(3));
  if (!(await deps.store.isMember(projectId, who.email)))
    throw new HttpError(403, 'forbidden', 'no access to this project');
  if (!runId) {
    if (request.method === 'GET') {
      const params = new URL(request.url).searchParams;
      const limit = Number(params.get('limit') ?? 100) || 100;
      const kind = params.get('kind') ?? undefined;
      if (kind !== undefined && !RUN_KINDS.includes(kind as RunKind)) bad(`kind is one of ${RUN_KINDS.join(', ')}`);
      const parent = params.get('parent') ?? undefined;
      if (parent !== undefined && !ID.test(parent)) bad('parent is not a run id');
      return json(200, { runs: await deps.store.listRuns(projectId, limit, { kind: kind as RunKind | undefined, parent }) });
    }
    if (request.method !== 'POST') throw new HttpError(405, 'method_not_allowed');
    return startRun(deps, projectId, who, request);
  }
  if (!ID.test(runId)) throw new HttpError(404, 'not_found');
  const meta = await runMeta(deps, runId);
  if (meta.projectId !== projectId) throw new HttpError(404, 'not_found', 'run not found');
  // The newest token of someone following the run, for the lab routes the engine calls.
  await deps.run(runId)('/token', { method: 'POST', body: JSON.stringify({ token: who.token, exp: who.exp }) });

  if (!action && request.method === 'GET') return runState(deps, meta);
  if (action === 'events' && request.method === 'GET') {
    const url = new URL(request.url);
    const after = Number(request.headers.get('last-event-id') ?? url.searchParams.get('after') ?? 0) || 0;
    const wantsJson =
      url.searchParams.get('format') === 'json' || !request.headers.get('accept')?.includes('text/event-stream');
    if (wantsJson) {
      const limit = url.searchParams.get('limit') ?? '500';
      return deps.run(runId)(`/events?after=${after}&limit=${encodeURIComponent(limit)}`);
    }
    return deps.run(runId)(`/stream?after=${after}`);
  }
  if (action === 'artifacts' && request.method === 'GET') return artifact(deps, meta, rest.join('/'));
  if (action === 'experiments' && request.method === 'POST' && !rest.length)
    return startExperiment(deps, projectId, who, meta, request);
  if (action === 'external-results' && !rest.length) {
    if (request.method === 'POST') return startExternalResults(deps, projectId, who, meta, request);
    if (request.method === 'GET') {
      const limit = Number(new URL(request.url).searchParams.get('limit') ?? 100) || 100;
      return json(200, { runs: await deps.store.listRuns(projectId, limit, { kind: 'external', parent: runId }) });
    }
  }
  if (action === 'narration' && deps.narration)
    return narrationRoute(
      { ...deps.narration, bucket: deps.bucket, sharedLlm: () => sharedLlmSettings(deps.store) },
      runId,
      rest,
      request,
    );
  if (request.method === 'POST' && (action === 'pause' || action === 'resume' || action === 'cancel'))
    return control(deps, meta, action, request);
  if (request.method === 'POST' && action === 'gates' && rest.length === 1 && rest[0])
    return control(deps, meta, 'gates', request, rest[0]);
  throw new HttpError(404, 'not_found');
}

// ---------------------------------------------------------------------------------------------------
// Internal routes
// ---------------------------------------------------------------------------------------------------

async function mirror(deps: Deps, request: Request, engineRunId: string, path: string): Promise<Response> {
  const prefix = `i2h/runs/${engineRunId}/`;
  if (!path) {
    if (request.method !== 'GET') throw new HttpError(405, 'method_not_allowed');
    const files: Record<string, string> = {};
    let cursor: string | undefined;
    do {
      const page = await deps.bucket.list({ prefix, cursor, include: ['customMetadata'] });
      for (const object of page.objects) files[object.key.slice(prefix.length)] = object.customMetadata?.sha256 ?? '';
      cursor = page.truncated ? page.cursor : undefined;
    } while (cursor);
    if (!Object.keys(files).length) throw new HttpError(404, 'not_found');
    return json(200, { files });
  }
  if (!MIRROR_PATH.test(path)) throw new HttpError(400, 'bad_path');
  if (request.method === 'GET') {
    const object = await deps.bucket.get(prefix + path);
    if (!object) throw new HttpError(404, 'not_found');
    return new Response(await object.arrayBuffer());
  }
  if (request.method === 'PUT') {
    const sha256 = request.headers.get('x-content-sha256') ?? '';
    if (!/^[0-9a-f]{64}$/.test(sha256)) throw new HttpError(400, 'bad_digest');
    const data = await request.arrayBuffer();
    const digest = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', data)), (b) =>
      b.toString(16).padStart(2, '0'),
    ).join('');
    if (digest !== sha256) throw new HttpError(422, 'digest_mismatch');
    const type = figureType(path);
    await deps.bucket.put(prefix + path, data, {
      customMetadata: { sha256 }, ...(type ? { httpMetadata: { contentType: type } } : {}),
    });
    return json(201, { ok: true });
  }
  throw new HttpError(405, 'method_not_allowed');
}

/** Lab routes the engine may call, with the run's newest token: method and path pattern. */
const LAB_ROUTES: [string, RegExp][] = [
  ['POST', /^\/v1\/kg\/search$/],
  ['POST', /^\/v1\/sciatlas\/search$/],
  // A PaperLab corpus: the document store first (204 when it has none), then the legacy R2 store.
  ['GET', /^\/v1\/data\/corpora\/[0-9a-f-]{36}$/i],
  ['GET', /^\/corpora\/[0-9a-f-]{36}$/i],
  // A published paper model (full text), keyed `sha256-<hex>` of its PDF or by its local id.
  ['GET', /^\/v1\/papers\/[A-Za-z0-9-]{1,80}\/model$/],
];

async function fulltext(deps: Deps, request: Request, token: string): Promise<Response> {
  const body = await readJson(request);
  const key = await doiKey(String(body.doi ?? ''));
  if (!key) throw new HttpError(400, 'bad_doi');
  const object = await deps.bucket.get(`papers/${key}.pdf`);
  if (!object) throw new HttpError(404, 'no_pdf', 'the lab has no PDF for this DOI');
  const pdf = await object.arrayBuffer();
  // GROBID's container may be starting (503 with Retry-After); wait for it up to about two minutes.
  for (let attempt = 0; ; attempt += 1) {
    const response = await deps.paperlab('/grobid/fulltext', {
      method: 'POST',
      headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/pdf' },
      body: pdf,
    });
    if (response.status === 503 && attempt < 4 && deps.wait) {
      await deps.wait(Math.min(Number(response.headers.get('retry-after')) || 30, 30) * 1000);
      continue;
    }
    if (!response.ok) throw new HttpError(502, 'grobid_error', `GROBID answered ${response.status}`);
    return new Response(await response.text(), { headers: { 'Content-Type': 'application/xml' } });
  }
}

async function lab(deps: Deps, request: Request, runId: string, route: string): Promise<Response> {
  const tokenResponse = await deps.run(runId)('/token');
  if (!tokenResponse.ok)
    throw new HttpError(409, 'no_token', 'nobody is signed in on this run; lab sources wait for the app');
  const { token } = (await tokenResponse.json()) as { token: string };
  if (route === '/fulltext' && request.method === 'POST') return fulltext(deps, request, token);
  if (!LAB_ROUTES.some(([method, pattern]) => method === request.method && pattern.test(route)))
    throw new HttpError(404, 'not_found');
  const response = await deps.paperlab(route, {
    method: request.method,
    headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json' },
    ...(request.method === 'POST' ? { body: await request.text() } : {}),
  });
  return new Response(response.body, {
    status: response.status,
    headers: { 'Content-Type': response.headers.get('content-type') ?? 'application/json' },
  });
}

const SANDBOX_FILE = /^[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}$/;
const SANDBOX_MAX_FILES = 8;
const SANDBOX_MAX_FILE_BYTES = 200 * 1024;
const SANDBOX_MAX_TIMEOUT_S = 300;

/** A sandbox job (docs/stage2-experiments.md, "Sandbox exchange"), checked; the sandbox checks it again. */
function sandboxJob(body: Record<string, unknown>) {
  const { files, entry, timeout_s: timeout } = body;
  if (!isObject(files) || !Object.keys(files).length) return bad('files must be a non-empty object');
  if (Object.keys(files).length > SANDBOX_MAX_FILES) return bad(`at most ${SANDBOX_MAX_FILES} files`);
  const encoder = new TextEncoder();
  for (const [name, content] of Object.entries(files)) {
    // Plain file names only; output.json is what the job writes, never an input.
    if (!SANDBOX_FILE.test(name) || name === 'output.json') return bad(`bad file name ${JSON.stringify(name)}`);
    if (typeof content !== 'string' || encoder.encode(content).length > SANDBOX_MAX_FILE_BYTES)
      return bad(`${name} must be text of at most ${SANDBOX_MAX_FILE_BYTES} bytes`);
  }
  if (typeof entry !== 'string' || !Object.hasOwn(files, entry) || !entry.endsWith('.py'))
    return bad('entry must name one of the .py files');
  if (typeof timeout !== 'number' || !Number.isInteger(timeout) || timeout < 1 || timeout > SANDBOX_MAX_TIMEOUT_S)
    return bad(`timeout_s is an integer from 1 to ${SANDBOX_MAX_TIMEOUT_S}`);
  return { files: files as Record<string, string>, entry, timeout_s: timeout };
}

/** Runs a job in the run's SandboxContainer and answers its result; the engine never runs model code. */
async function sandboxExec(deps: Deps, request: Request, runId: string): Promise<Response> {
  const job = sandboxJob(await readJson(request));
  // Only a run this Worker started gets a sandbox.
  if ((await deps.run(runId)('/meta')).status === 404) throw new HttpError(404, 'not_found', 'run not found');
  deps.keepEngineAwake?.();
  let response: Response;
  try {
    response = await deps.sandbox(runId)('/exec', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(job),
    });
  } catch {
    throw new HttpError(503, 'sandbox_unavailable', 'the sandbox did not answer');
  }
  const body = (await response.json().catch(() => null)) as Record<string, unknown> | null;
  if (response.status === 409) throw new HttpError(409, 'sandbox_busy', 'a job of this run is already running');
  if (response.status === 400)
    throw new HttpError(400, 'bad_request', typeof body?.message === 'string' ? body.message : 'sandbox refused the job');
  if (!response.ok || !isObject(body))
    throw new HttpError(503, 'sandbox_unavailable', `the sandbox answered ${response.status}`);
  const textOrEmpty = (value: unknown) => (typeof value === 'string' ? value : '');
  return json(200, {
    exit_code: typeof body.exit_code === 'number' ? body.exit_code : null,
    timed_out: body.timed_out === true,
    stdout_tail: textOrEmpty(body.stdout_tail),
    stderr_tail: textOrEmpty(body.stderr_tail),
    output: typeof body.output === 'string' ? body.output : null,
  });
}

async function internalRoute(deps: Deps, request: Request, parts: string[]): Promise<Response> {
  if (!sameSecret(request.headers.get('x-service-key') ?? '', deps.engineKey))
    throw new HttpError(401, 'unauthenticated');
  if (parts[1] === 'settings' && parts[2] === 'sources' && parts.length === 3) {
    if (request.method !== 'GET') throw new HttpError(405, 'method_not_allowed');
    return sourceAccountsForEngine(deps);
  }
  // parts: ['internal', 'runs', id, kind, ...rest]
  const [, runs, id, kind, ...rest] = parts;
  if (runs !== 'runs' || !id || !ID.test(id)) throw new HttpError(404, 'not_found');
  if (kind === 'events' && request.method === 'POST' && !rest.length) {
    // A request into the container keeps it awake: a run that is delivering events is working, even
    // when nobody is watching it.
    deps.keepEngineAwake?.();
    return deps.run(id)('/events', { method: 'POST', body: await request.text() });
  }
  if (kind === 'files') return mirror(deps, request, id, rest.map(decodeURIComponent).join('/'));
  if (kind === 'lab') return lab(deps, request, id, `/${rest.join('/')}`);
  if (kind === 'sandbox' && rest.length === 1 && rest[0] === 'exec' && request.method === 'POST')
    return sandboxExec(deps, request, id);
  throw new HttpError(404, 'not_found');
}

export async function handle(deps: Deps, request: Request): Promise<Response> {
  const url = new URL(request.url);
  const parts = url.pathname.split('/').filter(Boolean);
  const corsHeaders = parts[0] === 'internal' ? {} : cors(request.headers.get('origin'), deps.allowedOrigins);
  if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: corsHeaders });
  let response: Response;
  try {
    if (parts[0] === 'internal') response = await internalRoute(deps, request, parts);
    else if (parts[0] === 'v1' && parts[1] === 'projects') response = await publicRoute(deps, request, parts);
    else if (parts[0] === 'v1' && parts[1] === 'settings' && parts[2] === 'sources')
      response = await sourceSettings(deps, request, parts.slice(3));
    else if (parts[0] === 'v1' && parts[1] === 'settings' && parts[2] === 'llm')
      response = await sharedLlmRoute(deps, request, parts.slice(3));
    else if (url.pathname === '/health') response = json(200, { status: 'ok' });
    else throw new HttpError(404, 'not_found');
  } catch (error) {
    if (error instanceof HttpError)
      response = json(error.status, { error: error.code, message: error.message }, error.headers);
    else {
      console.error('unhandled', error instanceof Error ? error.message : String(error));
      response = json(500, { error: 'internal', message: 'internal error' });
    }
  }
  if (!Object.keys(corsHeaders).length) return response;
  const headers = new Headers(response.headers);
  for (const [key, value] of Object.entries(corsHeaders)) headers.set(key, value);
  return new Response(response.body, { status: response.status, headers });
}

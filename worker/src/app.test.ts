import { beforeEach, describe, expect, it } from 'vitest';
import dropout from '../../examples/external-results/erp-dropout.json';
import { handle, type Bucket, type Deps, type Fetch } from './app';
import { NotAllowedError } from './auth';
import { doiKey } from './doiKey';
import { MemoryLogStore, RunLog } from './runLog';
import { Store } from './store';
import { sqliteDatabase } from './testDb';
import vectors from './doi-vectors.json';

const ORIGIN = 'https://hyperdatalab-idea2hypo.web.app';
const KEY = 'engine-key';
const GOOD = 'good-token';
const OTHER_DOMAIN = 'other-domain-token';

/** Stand-in for the run's Durable Object: the same routes over the same RunLog. */
function fakeRuns() {
  const logs = new Map<string, RunLog>();
  const tokens = new Map<string, { token: string; exp: number }>();
  const run = (runId: string): Fetch => async (path, init) => {
    const url = new URL(`http://run${path}`);
    const method = init?.method ?? 'GET';
    const body = init?.body ? JSON.parse(String(init.body)) : {};
    const log = logs.get(runId);
    const json = (status: number, value: unknown) => Response.json(value, { status });
    if (method === 'POST' && url.pathname === '/init') {
      const created = log ?? new RunLog(new MemoryLogStore());
      logs.set(runId, created);
      return json(200, created.init(body.runId, body.projectId, body.createdBy));
    }
    if (!log) return json(404, { error: 'not_found' });
    if (url.pathname === '/meta' && method === 'GET') return json(200, { ...log.meta(), lastSeq: log.lastSeq() });
    if (url.pathname === '/meta') return json(200, log.update(body));
    if (url.pathname === '/token' && method === 'POST') {
      tokens.set(runId, body);
      return json(200, { ok: true });
    }
    if (url.pathname === '/token') {
      const t = tokens.get(runId);
      return t ? json(200, { token: t.token }) : json(404, {});
    }
    if (url.pathname === '/events' && method === 'POST') {
      log.ingest(body.events);
      return json(200, { data: { last_source_seq: log.lastSeq() } });
    }
    if (url.pathname === '/events')
      return json(200, { events: log.read(Number(url.searchParams.get('after')), 500), last_seq: log.lastSeq() });
    if (url.pathname === '/stream') return new Response('retry: 3000\n\n', { headers: { 'Content-Type': 'text/event-stream' } });
    return json(404, {});
  };
  return { run, logs, tokens };
}

function fakeBucket(): Bucket & { objects: Map<string, { data: ArrayBuffer; meta?: Record<string, string> }> } {
  const objects = new Map<string, { data: ArrayBuffer; meta?: Record<string, string> }>();
  return {
    objects,
    async get(key) {
      const o = objects.get(key);
      if (!o) return null;
      return {
        arrayBuffer: async () => o.data,
        text: async () => new TextDecoder().decode(o.data),
        customMetadata: o.meta,
      };
    },
    async put(key, value, options) {
      const data = typeof value === 'string' ? new TextEncoder().encode(value).buffer : value;
      objects.set(key, { data: data as ArrayBuffer, meta: options?.customMetadata });
    },
    async list({ prefix }) {
      return {
        objects: [...objects].filter(([k]) => k.startsWith(prefix)).map(([key, o]) => ({ key, customMetadata: o.meta })),
        truncated: false,
      };
    },
  };
}

let runs: ReturnType<typeof fakeRuns>;
let bucket: ReturnType<typeof fakeBucket>;
let engineCalls: { path: string; init?: RequestInit }[];
let paperlabCalls: { path: string; init?: RequestInit }[];
let sandboxCalls: { runId: string; path: string; body: unknown }[];
let sandboxAnswer: () => Promise<Response>;
let deps: Deps;
let db: ReturnType<typeof sqliteDatabase>;

/** A project with its members, written straight into the database. */
function seedProject(id: string, owner: string, members: string[] = []) {
  const now = '2026-11-20T00:00:00.000Z';
  db.raw
    .prepare('INSERT INTO projects (id, name, description, owner_email, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)')
    .run(id, `Project ${id}`, '', owner, now, now);
  for (const email of [owner, ...members])
    db.raw.prepare('INSERT INTO project_members (project_id, email, added_at) VALUES (?, ?, ?)').run(id, email, now);
}

beforeEach(() => {
  runs = fakeRuns();
  bucket = fakeBucket();
  engineCalls = [];
  paperlabCalls = [];
  sandboxCalls = [];
  sandboxAnswer = async () =>
    Response.json({ exit_code: 0, timed_out: false, stdout_tail: 'ok', stderr_tail: '', output: '{"values":{}}', extra: 1 });
  let n = 0;
  let p = 0;
  db = sqliteDatabase();
  seedProject('proj-1', 'a@hyperdatalab.org');
  seedProject('proj-9', 'b@hyperdatalab.org', ['a@hyperdatalab.org']);
  deps = {
    allowedOrigins: [ORIGIN],
    verifyToken: async (token) => {
      if (token === GOOD) return { uid: 'u1', email: 'a@hyperdatalab.org', exp: Date.now() / 1000 + 3600 };
      if (token === OTHER_DOMAIN) throw new NotAllowedError('domain');
      throw new Error('bad');
    },
    store: new Store(db),
    allowedDomain: 'hyperdatalab.org',
    run: runs.run,
    engine: async (path, init) => {
      engineCalls.push({ path, init });
      if (path === '/runs') return Response.json({ popper_run_id: 'i2h-engine-1', status: 'running' }, { status: 201 });
      if (path === '/experiments')
        return Response.json({ popper_run_id: 'i2h-engine-x', status: 'running' }, { status: 202 });
      if (path.endsWith('/gates/gate-s05-a1'))
        return Response.json({ detail: { code: 'LLM_KEY_REQUIRED', message: 'send it again' } }, { status: 503 });
      if (path.endsWith('/resume'))
        return Response.json(
          { detail: [
            { loc: ['body', 'llm', 'role_models', 'reviewer', '[key]'], msg: "Input should be 'theorist', 'judge'", type: 'enum', input: 'sk-secret' },
            { loc: ['body', 'topic'], msg: 'Field required', type: 'missing', input: 'sk-secret' },
            { loc: ['body', 'a'], msg: 'm3', type: 't' },
            { loc: ['body', 'b'], msg: 'm4', type: 't' },
          ] },
          { status: 422 },
        );
      return Response.json({ status: 'running', message: null, cost_usd: null, last_source_seq: 0 });
    },
    sandbox: (runId) => async (path, init) => {
      sandboxCalls.push({ runId, path, body: JSON.parse(String(init?.body)) });
      return sandboxAnswer();
    },
    paperlab: async (path, init) => {
      paperlabCalls.push({ path, init });
      if (path === '/grobid/fulltext') return new Response('<TEI/>', { headers: { 'Content-Type': 'application/xml' } });
      return Response.json({ papers: [] });
    },
    bucket,
    engineKey: KEY,
    internalBase: 'https://i2h.test/internal',
    newId: () => `run-${(n += 1)}`,
    newProjectId: () => `prj-${(p += 1)}xx`,
  };
});

const call = (path: string, init: RequestInit & { token?: string } = {}) => {
  const headers = new Headers(init.headers);
  if (init.token) headers.set('Authorization', `Bearer ${init.token}`);
  headers.set('Origin', ORIGIN);
  return handle(deps, new Request(`https://i2h.test${path}`, { ...init, headers }));
};
const internal = (path: string, init: RequestInit = {}) =>
  handle(deps, new Request(`https://i2h.test${path}`, { ...init, headers: { 'X-Service-Key': KEY, ...init.headers } }));

const LLM = { base_url: 'https://router.example/v1', api_key: 'sk-user', model: 'm' };

async function start() {
  const response = await call('/v1/projects/proj-1/runs', {
    method: 'POST',
    token: GOOD,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ topic: 'A topic long enough', review_mode: 'copilot', llm: LLM, sources: { lab_kg: true }, extra: 1 }),
  });
  return response;
}

describe('public routes', () => {
  it('needs a lab sign-in and project access', async () => {
    expect((await call('/v1/projects/proj-1/runs', { method: 'POST' })).status).toBe(401);
    expect((await call('/v1/projects/proj-1/runs', { method: 'POST', token: 'nope' })).status).toBe(401);
    expect((await call('/v1/projects/proj-1/runs', { method: 'POST', token: OTHER_DOMAIN })).status).toBe(403);
    expect((await call('/v1/projects/proj-2/runs', { method: 'POST', token: GOOD })).status).toBe(403);
  });

  it('starts a run on the engine with its callback and only the known fields', async () => {
    const response = await start();
    expect(response.status).toBe(201);
    expect(await response.json()).toEqual({ run_id: 'run-1', status: 'running' });
    expect(response.headers.get('Access-Control-Allow-Origin')).toBe(ORIGIN);
    const sent = JSON.parse(String(engineCalls[0]?.init?.body));
    expect(sent).toEqual({
      platform_run_id: 'run-1',
      callback_url: 'https://i2h.test/internal/runs/run-1',
      topic: 'A topic long enough',
      review_mode: 'copilot',
      llm: LLM,
      sources: { lab_kg: true },
    });
    expect(new Headers(engineCalls[0]?.init?.headers).get('X-Service-Key')).toBe(KEY);
    expect(runs.logs.get('run-1')?.meta()).toMatchObject({ engineRunId: 'i2h-engine-1', projectId: 'proj-1' });
  });

  describe('the run case', () => {
    const CASE = {
      intent: { kind: 'compare', text: 'Compare spaced and massed practice' },
      context: '  Second-year students  ',
      constraints: ['Only public datasets', '  ', 'No GPU'],
      references: [{ citation: ' Cepeda et al. 2006 ' }],
    };
    const startWith = (extra: Record<string, unknown>) =>
      call('/v1/projects/proj-1/runs', {
        method: 'POST',
        token: GOOD,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ topic: 'A topic long enough', review_mode: 'copilot', llm: LLM, ...extra }),
      });

    it('forwards a checked, trimmed case to the engine', async () => {
      expect((await startWith({ case: CASE })).status).toBe(201);
      const sent = JSON.parse(String(engineCalls[0]?.init?.body));
      expect(sent.case).toEqual({
        intent: { kind: 'compare', text: 'Compare spaced and massed practice' },
        context: 'Second-year students',
        constraints: ['Only public datasets', 'No GPU'],
        references: [{ citation: 'Cepeda et al. 2006' }],
      });
    });

    it('keeps old clients working and omits empty parts', async () => {
      expect((await startWith({})).status).toBe(201);
      expect('case' in JSON.parse(String(engineCalls[0]?.init?.body))).toBe(false);
      expect((await startWith({ case: { intent: CASE.intent, context: '', constraints: [], references: [] } })).status).toBe(201);
      expect(JSON.parse(String(engineCalls[1]?.init?.body)).case).toEqual({ intent: CASE.intent });
    });

    it.each([
      ['not an object', 'text'],
      ['no intent', { context: 'x' }],
      ['unknown kind', { intent: { kind: 'guess', text: 'x'.repeat(20) } }],
      ['short intent text', { intent: { kind: 'test', text: 'too short' } }],
      ['long intent text', { intent: { kind: 'test', text: 'x'.repeat(501) } }],
      ['long context', { ...CASE, context: 'c'.repeat(4001) }],
      ['too many constraints', { ...CASE, constraints: Array(21).fill('c') }],
      ['long constraint', { ...CASE, constraints: ['c'.repeat(501)] }],
      ['constraints not a list', { ...CASE, constraints: 'c' }],
      ['short citation', { ...CASE, references: [{ citation: 'ab' }] }],
      ['too many references', { ...CASE, references: Array(31).fill({ citation: 'abc' }) }],
      ['reference not an object', { ...CASE, references: ['abc'] }],
    ])('refuses a bad case: %s', async (_name, bad) => {
      const response = await startWith({ case: bad });
      expect(response.status).toBe(400);
      expect(await response.json()).toMatchObject({ error: 'bad_request' });
      expect(engineCalls).toHaveLength(0);
    });
  });

  it('serves state, events and controls through the engine id', async () => {
    await start();
    await internal('/internal/runs/run-1/events', {
      method: 'POST',
      body: JSON.stringify({ events: [{ source_seq: 1, type: 'run.started', payload: {} }] }),
    });
    const state = await (await call('/v1/projects/proj-1/runs/run-1', { token: GOOD })).json();
    expect(state).toMatchObject({ run_id: 'run-1', status: 'running', message: null, cost_usd: null, last_seq: 1 });
    const page = (await (
      await call('/v1/projects/proj-1/runs/run-1/events?after=0&format=json', { token: GOOD })
    ).json()) as { events: { seq: number }[] };
    expect(page.events.map((e: { seq: number }) => e.seq)).toEqual([1]);
    const stream = await call('/v1/projects/proj-1/runs/run-1/events', {
      token: GOOD,
      headers: { Accept: 'text/event-stream', 'Last-Event-ID': '1' },
    });
    expect(stream.headers.get('Content-Type')).toBe('text/event-stream');

    await call('/v1/projects/proj-1/runs/run-1/resume', {
      method: 'POST', token: GOOD, headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ llm: LLM, junk: true }),
    });
    const resume = engineCalls.at(-1);
    expect(resume?.path).toBe('/runs/i2h-engine-1/resume');
    expect(JSON.parse(String(resume?.init?.body))).toEqual({ llm: LLM });
    expect(runs.tokens.get('run-1')?.token).toBe(GOOD);
  });

  it('passes engine errors on in the app shape', async () => {
    await start();
    const response = await call('/v1/projects/proj-1/runs/run-1/gates/gate-s05-a1', {
      method: 'POST', token: GOOD, headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ option_id: 'approve' }),
    });
    expect(response.status).toBe(503);
    expect(await response.json()).toEqual({ error: 'LLM_KEY_REQUIRED', message: 'send it again' });
  });

  it('names the fields of an engine validation error, without the input values', async () => {
    await start();
    const response = await call('/v1/projects/proj-1/runs/run-1/resume', {
      method: 'POST', token: GOOD, headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ llm: LLM }),
    });
    expect(response.status).toBe(422);
    const body = await response.json();
    expect(body).toEqual({
      error: 'invalid_request',
      message: "llm.role_models.reviewer.[key]: Input should be 'theorist', 'judge'; topic: Field required; a: m3",
    });
    expect(JSON.stringify(body)).not.toContain('sk-secret');
  });

  it('hides a run from another project', async () => {
    await start();
    expect((await call('/v1/projects/proj-9/runs/run-1', { token: GOOD })).status).toBe(404);
  });

  it('serves stage artifacts from the mirror only', async () => {
    await start();
    await bucket.put('i2h/runs/i2h-engine-1/stage-08/hypotheses.md', '# H');
    const ok = await call('/v1/projects/proj-1/runs/run-1/artifacts/stage-08/hypotheses.md', { token: GOOD });
    expect(await ok.text()).toBe('# H');
    expect((await call('/v1/projects/proj-1/runs/run-1/artifacts/run.json', { token: GOOD })).status).toBe(404);
    expect((await call('/v1/projects/proj-1/runs/run-1/artifacts/stage-08/../run.json', { token: GOOD })).status).toBe(404);
  });
});

describe('internal routes', () => {
  it('need the engine key', async () => {
    const response = await handle(deps, new Request('https://i2h.test/internal/runs/run-1/events', { method: 'POST' }));
    expect(response.status).toBe(401);
  });

  it('mirror run files with their digest', async () => {
    const data = new TextEncoder().encode('{"a":1}');
    const digest = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', data)), (b) => b.toString(16).padStart(2, '0')).join('');
    const put = await internal('/internal/runs/i2h-engine-1/files/stage-06/cards/c%201.json', {
      method: 'PUT', body: data, headers: { 'X-Content-SHA256': digest },
    });
    expect(put.status).toBe(201);
    const bad = await internal('/internal/runs/i2h-engine-1/files/run.json', {
      method: 'PUT', body: data, headers: { 'X-Content-SHA256': '0'.repeat(64) },
    });
    expect(bad.status).toBe(422);
    const listing = await (await internal('/internal/runs/i2h-engine-1/files')).json();
    expect(listing).toEqual({ files: { 'stage-06/cards/c 1.json': digest } });
    const read = await internal('/internal/runs/i2h-engine-1/files/stage-06/cards/c%201.json');
    expect(await read.text()).toBe('{"a":1}');
    expect((await internal('/internal/runs/unknown-run/files')).status).toBe(404);
  });

  it('forward allow-listed lab routes with the run token', async () => {
    await start();
    expect((await internal('/internal/runs/run-1/lab/v1/kg/search', { method: 'POST', body: '{}' })).status).toBe(409);
    await call('/v1/projects/proj-1/runs/run-1', { token: GOOD });
    const kg = await internal('/internal/runs/run-1/lab/v1/kg/search', { method: 'POST', body: '{"query":"q"}' });
    expect(kg.status).toBe(200);
    expect(paperlabCalls[0]?.path).toBe('/v1/kg/search');
    expect(new Headers(paperlabCalls[0]?.init?.headers).get('Authorization')).toBe(`Bearer ${GOOD}`);
    expect((await internal('/internal/runs/run-1/lab/v1/kg/ingest', { method: 'POST', body: '{}' })).status).toBe(404);
    const corpusId = '0f8e2a4c-1b3d-4e5f-8a9b-0c1d2e3f4a5b';
    expect((await internal(`/internal/runs/run-1/lab/v1/data/corpora/${corpusId}`)).status).toBe(200);
    expect(paperlabCalls.at(-1)?.path).toBe(`/v1/data/corpora/${corpusId}`);
    expect((await internal('/internal/runs/run-1/lab/v1/data/projects/x')).status).toBe(404);
  });

  it('reads full text of a PDF Paper Fetch Hub stored', async () => {
    await start();
    await call('/v1/projects/proj-1/runs/run-1', { token: GOOD });
    const key = await doiKey('https://doi.org/10.1000/ABC');
    await bucket.put(`papers/${key}.pdf`, '%PDF-1.7');
    const found = await internal('/internal/runs/run-1/lab/fulltext', { method: 'POST', body: '{"doi":"10.1000/abc"}' });
    expect(found.status).toBe(200);
    expect(await found.text()).toBe('<TEI/>');
    const missing = await internal('/internal/runs/run-1/lab/fulltext', { method: 'POST', body: '{"doi":"10.1000/none"}' });
    expect(missing.status).toBe(404);
  });
});

describe('experiments (stage 2)', () => {
  const HYPOTHESES = {
    hypotheses: [
      { id: 'H1', statement: '  Staleness-aware aggregation reaches the target sooner.  ', prediction: '< 0' },
      { id: 'H2', statement: 'Other', prediction: '> 0' },
    ],
  };
  const experiment = (runId: string, body: Record<string, unknown>, project = 'proj-1') =>
    call(`/v1/projects/${project}/runs/${runId}/experiments`, {
      method: 'POST',
      token: GOOD,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
  async function completedParent() {
    await start();
    await internal('/internal/runs/run-1/events', {
      method: 'POST',
      body: JSON.stringify({
        events: [
          { source_seq: 1, type: 'run.started', payload: {} },
          { source_seq: 2, type: 'run.completed', payload: {} },
        ],
      }),
    });
    await bucket.put('i2h/runs/i2h-engine-1/stage-08/hypotheses.json', JSON.stringify(HYPOTHESES));
  }

  it('starts an experiment run on one hypothesis of a completed run', async () => {
    await completedParent();
    const response = await experiment('run-1', { hypothesis_id: 'H1', llm: LLM, junk: true });
    expect(response.status).toBe(201);
    expect(await response.json()).toEqual({ run_id: 'run-2', status: 'running' });
    const sent = engineCalls.at(-1);
    expect(sent?.path).toBe('/experiments');
    expect(new Headers(sent?.init?.headers).get('X-Service-Key')).toBe(KEY);
    expect(JSON.parse(String(sent?.init?.body))).toEqual({
      platform_run_id: 'run-2',
      callback_url: 'https://i2h.test/internal/runs/run-2',
      parent_run_id: 'run-1',
      parent_engine_run_id: 'i2h-engine-1',
      hypothesis: HYPOTHESES.hypotheses[0],
      topic: 'A topic long enough',
      llm: LLM,
    });
    expect(runs.logs.get('run-2')?.meta()).toMatchObject({ engineRunId: 'i2h-engine-x', projectId: 'proj-1' });
    const listed = (await (
      await call('/v1/projects/proj-1/runs?kind=experiment&parent=run-1', { token: GOOD })
    ).json()) as { runs: Record<string, unknown>[] };
    expect(listed.runs).toHaveLength(1);
    expect(listed.runs[0]).toMatchObject({
      run_id: 'run-2',
      kind: 'experiment',
      parent_run_id: 'run-1',
      hypothesis_id: 'H1',
      topic: 'Staleness-aware aggregation reaches the target sooner.',
      status: 'running',
    });
    const research = (await (await call('/v1/projects/proj-1/runs?kind=research', { token: GOOD })).json()) as {
      runs: Record<string, unknown>[];
    };
    expect(research.runs.map((run) => [run.run_id, run.kind, run.parent_run_id])).toEqual([['run-1', 'research', null]]);
    expect((await call('/v1/projects/proj-1/runs?kind=other', { token: GOOD })).status).toBe(400);
    expect((await call('/v1/projects/proj-1/runs?parent=../x', { token: GOOD })).status).toBe(400);
  });

  it('refuses a run that has not completed', async () => {
    await start();
    await bucket.put('i2h/runs/i2h-engine-1/stage-08/hypotheses.json', JSON.stringify(HYPOTHESES));
    const response = await experiment('run-1', { hypothesis_id: 'H1', llm: LLM });
    expect(response.status).toBe(409);
    expect(await response.json()).toMatchObject({ error: 'run_not_completed' });
    expect(engineCalls.filter((c) => c.path === '/experiments')).toHaveLength(0);
    expect(runs.logs.has('run-2')).toBe(false);
  });

  it('refuses an unknown hypothesis, a missing id, another project and an experiment as parent', async () => {
    await completedParent();
    const unknown = await experiment('run-1', { hypothesis_id: 'H9', llm: LLM });
    expect(unknown.status).toBe(404);
    expect(await unknown.json()).toMatchObject({ error: 'hypothesis_not_found' });
    expect((await experiment('run-1', { llm: LLM })).status).toBe(400);
    expect((await experiment('run-1', { hypothesis_id: 'H1' }, 'proj-9')).status).toBe(404);
    expect(runs.logs.has('run-2')).toBe(false);

    expect((await experiment('run-1', { hypothesis_id: 'H1', llm: LLM })).status).toBe(201);
    await internal('/internal/runs/run-2/events', {
      method: 'POST',
      body: JSON.stringify({ events: [{ source_seq: 1, type: 'run.completed', payload: {} }] }),
    });
    const nested = await experiment('run-2', { hypothesis_id: 'H1', llm: LLM });
    expect(nested.status).toBe(409);
    expect(await nested.json()).toMatchObject({ error: 'not_a_research_run' });
  });

  it('serves stage-2 artifacts', async () => {
    await start();
    for (const [name, content] of <[string, string][]>[
      ['result.json', '{"verdict":"inconclusive"}'],
      ['evidence_pack.json', '{"schema_version":1,"kind":"evidence_pack"}'],
    ]) {
      await bucket.put(`i2h/runs/i2h-engine-1/stage-12/${name}`, content);
      const response = await call(`/v1/projects/proj-1/runs/run-1/artifacts/stage-12/${name}`, { token: GOOD });
      expect(response.status).toBe(200);
      expect(await response.text()).toBe(content);
    }
    await bucket.put('i2h/runs/i2h-engine-1/stage-11/attempt-1/outcome.json', '{}');
    expect((await call('/v1/projects/proj-1/runs/run-1/artifacts/stage-11/attempt-1/outcome.json', { token: GOOD })).status).toBe(200);
    expect((await call('/v1/projects/proj-1/runs/run-1/artifacts/stage-13/x.json', { token: GOOD })).status).toBe(404);
  });

  const externalPath = '/v1/projects/proj-1/runs/run-1/external-results';
  const upload = {
    kind: 'external_results', schema_version: 1, hypothesis_id: 'H1',
    metric: 'seconds to reach the target', unit: 's', arms: { baseline: 'Base', treatment: 'New' },
    design: 'paired', method_description: 'Measure time using the same seed in both arms.',
    data_origin: 'real', dataset_description: 'Observed workload over multiple sessions.',
    values: { baseline: [4, 5, 6, 7, 8], treatment: [2, 3, 4, 5, 6] },
  };
  const postExternal = (body: unknown = upload, path = externalPath) =>
    call(path, {
      method: 'POST', token: GOOD, headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });

  function engineExternal(verdict: string) {
    const engine = deps.engine;
    const uploads = new Map<string, unknown>();
    deps.engine = async (path, init) => {
      if (path !== '/external-results') return engine(path, init);
      engineCalls.push({ path, init });
      const { platform_run_id, hypothesis, erp_json } = JSON.parse(String(init?.body));
      const offset = Number(new Headers(init?.headers).get('X-External-Hypothesis-Offset'));
      const events = [
        { source_seq: 1, type: 'run.started', payload: {} },
        { source_seq: 2, type: 'result.recorded', payload: {} },
        { source_seq: 3, type: 'verdict.written', payload: {} },
        { source_seq: 4, type: 'run.status', payload: { status: 'completed' } },
        { source_seq: 5, type: 'run.completed', payload: {} },
      ];
      const erp = erp_json === undefined ? null : JSON.parse(erp_json.replace(/^\uFEFF/, ''));
      const key = erp ? `${erp.erp_id}:${erp.version}` : platform_run_id;
      if (uploads.has(key)) return Response.json(uploads.get(key), { status: 200 });
      const entry = (run_id: string, analysis_id: string, hypothesis_id: string, label: string) => ({
        run_id, popper_run_id: `external-${run_id}`, analysis_id, hypothesis_id, verdict: label,
        topic: hypothesis?.statement ?? 'Uploaded experiment', events,
      });
      const rows = erp ? [
        entry('erp-run-1', 'A1', 'E1', 'supported'),
        entry('erp-run-2', 'A2', 'E2', 'inconclusive'),
        entry('erp-run-3', 'A3', 'E3', 'inconclusive'),
      ] : [entry(platform_run_id, 'A1', hypothesis?.id ?? `E${offset + 1}`, verdict)];
      const batch = { erp_id: erp?.erp_id ?? `erp-${platform_run_id}`, runs: rows };
      uploads.set(key, batch);
      return Response.json(batch, { status: 201 });
    };
  }

  it('records and lists external JSON runs, forwarding the parent hypothesis', async () => {
    await completedParent();
    engineExternal('supported');
    const response = await postExternal();
    expect(response.status).toBe(201);
    expect(await response.json()).toEqual({ erp_id: 'erp-run-2', runs: [
      { run_id: 'run-2', analysis_id: 'A1', hypothesis_id: 'H1', verdict: 'supported' },
    ] });
    const sent = engineCalls.at(-1);
    expect(sent?.path).toBe('/external-results');
    expect(new Headers(sent?.init?.headers).get('X-Service-Key')).toBe(KEY);
    expect(JSON.parse(String(sent?.init?.body))).toEqual({
      platform_run_id: 'run-2', callback_url: 'https://i2h.test/internal/runs/run-2',
      parent_run_id: 'run-1', parent_engine_run_id: 'i2h-engine-1',
      hypothesis: HYPOTHESES.hypotheses[0], upload, files: {}, inline_events: true,
    });
    const row = await deps.store.getRun('run-2');
    expect(row).toMatchObject({ kind: 'external', parent_run_id: 'run-1', hypothesis_id: 'H1',
      status: 'completed', project_id: 'proj-1' });
    expect(await (await call(externalPath, { token: GOOD })).json()).toEqual({ runs: [row] });
    expect(await (await call('/v1/projects/proj-1/runs?kind=external&parent=run-1', { token: GOOD })).json())
      .toEqual({ runs: [row] });
    expect(runs.logs.get('run-2')?.meta()).toMatchObject({ engineRunId: 'external-run-2' });
    const state = await call('/v1/projects/proj-1/runs/run-2', { token: GOOD });
    expect(await state.json()).toMatchObject({ kind: 'external', status: 'completed' });
    const events = await internal('/internal/runs/run-2/events', {
      method: 'POST', body: JSON.stringify({ events: [
        { source_seq: 1, type: 'run.started', payload: {} },
        { source_seq: 2, type: 'result.recorded', payload: {} },
        { source_seq: 3, type: 'verdict.written', payload: {} },
        { source_seq: 4, type: 'run.status', payload: { status: 'completed' } },
        { source_seq: 5, type: 'run.completed', payload: {} },
      ] }),
    });
    expect(events.ok).toBe(true);
    expect(runs.logs.get('run-2')?.meta()?.status).toBe('completed');
  });

  it('forwards multipart CSV, figures and a free-text hypothesis, then serves binary artifacts', async () => {
    await completedParent();
    engineExternal('consistent_in_simulation');
    const { values: _, hypothesis_id: _id, ...header } = upload;
    const hypothesis = { statement: 'An uploaded experiment predicts less time.',
      prediction: '< 0', falsification_text: 'An interval entirely above zero.' };
    const form = new FormData();
    form.set('upload', JSON.stringify({ ...header, hypothesis, data_origin: 'synthetic' }));
    const csv = '\ufeffbaseline,treatment\r\n5,4\r\n6,4\r\n';
    form.set('values', new Blob([csv], { type: 'text/csv' }), 'values.csv');
    const svg = '<svg xmlns="http://www.w3.org/2000/svg"/>';
    form.append('figures', new Blob([svg], { type: 'image/svg+xml' }), 'figure.svg');
    form.set('captions', JSON.stringify(['Measured outcomes']));
    const response = await call(externalPath, { method: 'POST', token: GOOD, body: form });
    expect(response.status).toBe(201);
    expect(await response.json()).toMatchObject({ runs: [{ verdict: 'consistent_in_simulation' }] });
    expect(JSON.parse(String(engineCalls.at(-1)?.init?.body))).toMatchObject({
      hypothesis: null, upload: { hypothesis }, files: {
        csv, figures: [{ name: 'figure.svg', content_type: 'image/svg+xml',
          base64: btoa(svg), caption: 'Measured outcomes' }],
      },
    });
    expect(await deps.store.getRun('run-2')).toMatchObject({ kind: 'external', hypothesis_id: 'E1' });
    const again = await call(externalPath, { method: 'POST', token: GOOD, body: form });
    expect(again.status).toBe(201);
    expect(new Headers(engineCalls.at(-1)?.init?.headers).get('X-External-Hypothesis-Offset')).toBe('1');
    expect(await deps.store.getRun('run-3')).toMatchObject({ hypothesis_id: 'E2' });
    const png = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, 0, 255]);
    await bucket.put('i2h/runs/external-run-2/stage-12/figures/U1.png', png.buffer);
    await bucket.put('i2h/runs/external-run-2/stage-12/figures/U2.svg', svg);
    const imagePath = '/v1/projects/proj-1/runs/run-2/artifacts/stage-12/figures';
    const pngResponse = await call(`${imagePath}/U1.png`, { token: GOOD });
    expect(pngResponse.headers.get('Content-Type')).toBe('image/png');
    expect(new Uint8Array(await pngResponse.arrayBuffer())).toEqual(png);
    const svgResponse = await call(`${imagePath}/U2.svg`, { token: GOOD });
    expect(svgResponse.headers.get('Content-Type')).toBe('image/svg+xml');
    expect(await svgResponse.text()).toBe(svg);
  });

  it('records ERP runs from JSON and reuses them when the same version is sent as multipart', async () => {
    await completedParent();
    engineExternal('supported');
    const response = await postExternal(dropout);
    expect(response.status).toBe(201);
    const batch = await response.json();
    expect(batch).toEqual({ erp_id: dropout.erp_id, runs: [
      { run_id: 'erp-run-1', analysis_id: 'A1', hypothesis_id: 'E1', verdict: 'supported' },
      { run_id: 'erp-run-2', analysis_id: 'A2', hypothesis_id: 'E2', verdict: 'inconclusive' },
      { run_id: 'erp-run-3', analysis_id: 'A3', hypothesis_id: 'E3', verdict: 'inconclusive' },
    ] });
    expect(JSON.parse(String(engineCalls.at(-1)?.init?.body))).toMatchObject({
      erp_json: JSON.stringify(dropout), hypothesis: null, inline_events: true,
    });
    const raw = `\ufeff${JSON.stringify(dropout, null, 2)}\r\n`;
    const form = new FormData();
    form.set('erp', new Blob([raw], { type: 'application/json' }), 'erp.json');
    const retry = await call(externalPath, { method: 'POST', token: GOOD, body: form });
    expect(retry.status).toBe(200);
    expect(await retry.json()).toEqual(batch);
    expect(JSON.parse(String(engineCalls.at(-1)?.init?.body)).erp_json).toBe(raw);
    const rows = await deps.store.listRuns('proj-1', 10, { kind: 'external', parent: 'run-1' });
    expect(rows).toHaveLength(3);
    for (const row of rows) {
      expect(row.status).toBe('completed');
      expect(runs.logs.get(row.run_id)?.lastSeq()).toBe(5);
    }
  });

  it('forwards a stable request id when a simple upload sets Idempotency-Key', async () => {
    await completedParent();
    engineExternal('supported');
    const send = () => call(externalPath, {
      method: 'POST', token: GOOD, headers: { 'Content-Type': 'application/json', 'Idempotency-Key': 'upload-1' },
      body: JSON.stringify(upload),
    });
    const created = await send();
    const retry = await send();
    expect(created.status).toBe(201);
    expect(retry.status).toBe(200);
    expect(await retry.json()).toEqual(await created.json());
    expect(await deps.store.listRuns('proj-1', 10, { kind: 'external' })).toHaveLength(1);
  });

  it('passes through all 422 field errors and keeps invalid uploads out of D1', async () => {
    await completedParent();
    const body = { error: 'invalid_upload', errors: [
      { field: 'unit', message: 'required' }, { field: 'values.treatment[3]', message: 'finite number' },
    ] };
    deps.engine = async () => Response.json(body, { status: 422 });
    const response = await postExternal({ ...upload, unit: '' });
    expect(response.status).toBe(422);
    expect(await response.json()).toEqual(body);
    expect(await deps.store.getRun('run-2')).toBeNull();
  });

  it('passes through an ERP version conflict without registering new runs', async () => {
    await completedParent();
    const body = { error: 'erp_version_conflict' };
    deps.engine = async () => Response.json(body, { status: 409 });
    const response = await postExternal(dropout);
    expect(response.status).toBe(409);
    expect(await response.json()).toEqual(body);
    expect(await deps.store.listRuns('proj-1', 10, { kind: 'external', parent: 'run-1' })).toHaveLength(0);
  });

  it('rejects unsuitable parents and unknown hypotheses before contacting the engine', async () => {
    await start();
    const unfinished = await postExternal();
    expect(unfinished.status).toBe(409);
    expect(await unfinished.json()).toMatchObject({ error: 'run_not_completed' });
    await internal('/internal/runs/run-1/events', {
      method: 'POST',
      body: JSON.stringify({ events: [{ source_seq: 1, type: 'run.completed', payload: {} }] }),
    });
    const unknown = await postExternal({ ...upload, hypothesis_id: 'H9' });
    expect(unknown.status).toBe(404);
    expect(await unknown.json()).toMatchObject({ error: 'hypothesis_not_found' });
    db.raw.prepare("UPDATE runs SET kind = 'experiment' WHERE id = 'run-1'").run();
    const nonResearch = await postExternal();
    expect(nonResearch.status).toBe(409);
    expect(await nonResearch.json()).toMatchObject({ error: 'not_a_research_run' });
    expect(engineCalls.filter(c => c.path === '/external-results')).toHaveLength(0);
  });

  it('enforces the 8 MiB request limit without relying on Content-Length', async () => {
    await completedParent();
    const response = await postExternal({ ...upload, oversized: 'x'.repeat(8 * 1024 * 1024) });
    expect(response.status).toBe(413);
    expect(engineCalls.filter(c => c.path === '/external-results')).toHaveLength(0);
  });
});

describe('sandbox exec (internal)', () => {
  const JOB = {
    files: { 'harness.py': 'print(1)', 'experiment.py': 'def run(arm, seed):\n    return 1.0\n', 'job.json': '{}' },
    entry: 'harness.py',
    timeout_s: 150,
  };
  const exec = (body: unknown, runId = 'run-1', headers: Record<string, string> = { 'X-Service-Key': KEY }) =>
    handle(deps, new Request(`https://i2h.test/internal/runs/${runId}/sandbox/exec`, { method: 'POST', headers, body: JSON.stringify(body) }));

  it('forwards a checked job to the run’s sandbox and answers its result', async () => {
    await start();
    const response = await exec(JOB);
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({
      exit_code: 0, timed_out: false, stdout_tail: 'ok', stderr_tail: '', output: '{"values":{}}',
    });
    expect(sandboxCalls).toEqual([{ runId: 'run-1', path: '/exec', body: JOB }]);
  });

  it('needs the engine key and a known run', async () => {
    await start();
    expect((await exec(JOB, 'run-1', {})).status).toBe(401);
    expect((await exec(JOB, 'run-404')).status).toBe(404);
    expect(sandboxCalls).toHaveLength(0);
  });

  it.each([
    ['a path as a name', { ...JOB, files: { '../x.py': 'x' }, entry: '../x.py' }],
    ['a folder in a name', { ...JOB, files: { 'a/x.py': 'x' }, entry: 'a/x.py' }],
    ['too many files', { ...JOB, files: Object.fromEntries(Array.from({ length: 9 }, (_, i) => [`f${i}.py`, ''])), entry: 'f0.py' }],
    ['a large file', { ...JOB, files: { 'h.py': 'x'.repeat(200 * 1024 + 1) }, entry: 'h.py' }],
    ['an entry not among the files', { ...JOB, entry: 'other.py' }],
    ['output.json as input', { ...JOB, files: { ...JOB.files, 'output.json': '{}' } }],
    ['a zero timeout', { ...JOB, timeout_s: 0 }],
    ['a long timeout', { ...JOB, timeout_s: 301 }],
  ])('refuses %s', async (_name, body) => {
    await start();
    const response = await exec(body);
    expect(response.status).toBe(400);
    expect(sandboxCalls).toHaveLength(0);
  });

  it('answers 503 when the sandbox cannot run the job, 409 when it is busy', async () => {
    await start();
    sandboxAnswer = async () => new Response('There is no Container instance available at this time.', { status: 503 });
    expect(await (await exec(JOB)).json()).toMatchObject({ error: 'sandbox_unavailable' });
    sandboxAnswer = async () => {
      throw new Error('network');
    };
    expect((await exec(JOB)).status).toBe(503);
    sandboxAnswer = async () => Response.json({ error: 'busy' }, { status: 409 });
    expect(await (await exec(JOB)).json()).toMatchObject({ error: 'sandbox_busy' });
  });
});

describe('doiKey', () => {
  it('matches Paper Fetch Hub vectors', async () => {
    for (const vector of vectors.valid) expect(await doiKey(vector.input)).toBe(vector.doiKey);
    for (const input of vectors.invalid) expect(await doiKey(input)).toBeNull();
  });
});

describe('the shared model fills in a missing key (sharedLlm.ts)', () => {
  const SHARED = {
    base_url: 'https://9router.lab/v1',
    api_key: 'sk-lab-shared-9999',
    model: 'lab-model',
    role_models: { judge: 'lab-judge' },
  };
  const FILLED = { base_url: SHARED.base_url, api_key: SHARED.api_key, model: SHARED.model, role_models: SHARED.role_models };
  const share = (enabled = true) => deps.store.putSharedLlm({ ...SHARED, enabled }, 'lam@hyperdatalab.org');
  const post = (path: string, body: Record<string, unknown>) =>
    call(path, { method: 'POST', token: GOOD, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const startWith = (extra: Record<string, unknown>) =>
    post('/v1/projects/proj-1/runs', { topic: 'A topic long enough', review_mode: 'copilot', ...extra });
  const sentLlm = (at = -1) => JSON.parse(String(engineCalls.at(at)?.init?.body)).llm;

  it('starts a run without llm (or with one that has no key) on the shared model', async () => {
    await share();
    expect((await startWith({})).status).toBe(201);
    expect(sentLlm()).toEqual(FILLED);
    expect((await startWith({ llm: { base_url: 'https://mine.example/v1', model: 'mine', api_key: '  ' } })).status).toBe(201);
    expect(sentLlm()).toEqual(FILLED);
  });

  it('forwards a personal llm unchanged and never reads the shared one over it', async () => {
    await share();
    expect((await startWith({ llm: LLM })).status).toBe(201);
    expect(sentLlm()).toEqual(LLM);
  });

  it('does not use a disabled shared model, and keeps today\'s body when there is none', async () => {
    await share(false);
    await startWith({});
    expect(JSON.parse(String(engineCalls.at(-1)?.init?.body))).not.toHaveProperty('llm');
    await deps.store.deleteSharedLlm();
    await startWith({});
    expect(JSON.parse(String(engineCalls.at(-1)?.init?.body))).not.toHaveProperty('llm');
  });

  it('fills resume and gate answers, but not pause or cancel', async () => {
    await startWith({ llm: LLM });
    await share();
    await post('/v1/projects/proj-1/runs/run-1/resume', {});
    expect(engineCalls.at(-1)?.path).toBe('/runs/i2h-engine-1/resume');
    expect(sentLlm()).toEqual(FILLED);
    await post('/v1/projects/proj-1/runs/run-1/gates/gate-s05-a1', { option_id: 'approve' });
    expect(JSON.parse(String(engineCalls.at(-1)?.init?.body))).toEqual({ option_id: 'approve', llm: FILLED });
    await post('/v1/projects/proj-1/runs/run-1/gates/gate-s05-a1', { option_id: 'approve', llm: LLM });
    expect(sentLlm()).toEqual(LLM);
    await post('/v1/projects/proj-1/runs/run-1/pause', {});
    expect(JSON.parse(String(engineCalls.at(-1)?.init?.body))).toEqual({});
  });

  it('fills an experiment start', async () => {
    await startWith({ llm: LLM });
    await internal('/internal/runs/run-1/events', {
      method: 'POST',
      body: JSON.stringify({
        events: [
          { source_seq: 1, type: 'run.started', payload: {} },
          { source_seq: 2, type: 'run.completed', payload: {} },
        ],
      }),
    });
    await bucket.put('i2h/runs/i2h-engine-1/stage-08/hypotheses.json', JSON.stringify({ hypotheses: [{ id: 'H1', statement: 's' }] }));
    await share();
    expect((await post('/v1/projects/proj-1/runs/run-1/experiments', { hypothesis_id: 'H1' })).status).toBe(201);
    expect(engineCalls.at(-1)?.path).toBe('/experiments');
    expect(sentLlm()).toEqual(FILLED);
  });

  it('writes a narration with the shared model when the body has no key', async () => {
    await startWith({ llm: LLM });
    await share();
    const asked: { url: string; auth: string | null }[] = [];
    deps.narration = {
      fetch: (async (input: RequestInfo | URL, init?: RequestInit) => {
        asked.push({ url: String(input), auth: new Headers(init?.headers).get('authorization') });
        return Response.json({ choices: [{ message: { content: '{"segments":[{"speaker":"narrator","text":"Xin chào."}]}' } }] });
      }) as typeof fetch,
      ttsModel: 'eleven_v3',
      narratorVoice: 'AAAAAAAAAAAAAAAAAAAA',
      agentVoices: {},
    };
    const response = await post('/v1/projects/proj-1/runs/run-1/narration', {
      stage_key: 'screen',
      mode: 'explain',
      digest: { stage: 'screen' },
    });
    expect(response.status).toBe(201);
    expect(asked).toEqual([{ url: 'https://9router.lab/v1/chat/completions', auth: 'Bearer sk-lab-shared-9999' }]);
    expect(await response.text()).not.toContain('sk-lab');
  });
});

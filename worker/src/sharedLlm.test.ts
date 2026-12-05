import { beforeEach, describe, expect, it } from 'vitest';
import { handle, type Deps } from './app';
import { NotAllowedError } from './auth';
import { Store } from './store';
import { sqliteDatabase } from './testDb';

// The lab's shared model (sharedLlm.ts, D1 shared_llm) through GET|PUT|DELETE /v1/settings/llm and its test route.
const ORIGIN = 'https://hyperdatalab-idea2hypo.web.app';
const TOKENS: Record<string, string> = { alice: 'alice@hyperdatalab.org', bob: 'bob@hyperdatalab.org' };
const SECRET = 'sk-9router-secret-abcd';
const SETTINGS = { base_url: 'https://9router.lab/v1/', model: 'cx/gpt-5', api_key: ` ${SECRET} ` };

let db: ReturnType<typeof sqliteDatabase>;
let deps: Deps;
let upstream: { url: string; auth: string | null; body: Record<string, unknown> }[];
let answer: () => Promise<Response>;

beforeEach(() => {
  db = sqliteDatabase();
  upstream = [];
  answer = async () => Response.json({ choices: [{ message: { content: 'OK' } }] });
  let clock = 0;
  const unused = async () => Response.json({}, { status: 500 });
  deps = {
    allowedOrigins: [ORIGIN],
    verifyToken: async (token) => {
      if (token === 'outsider') throw new NotAllowedError('domain');
      const email = TOKENS[token];
      if (!email) throw new Error('bad');
      return { uid: token, email, exp: Date.now() / 1000 + 3600 };
    },
    store: new Store(db, () => new Date(Date.UTC(2026, 11, 5, 0, 0, (clock += 1))).toISOString()),
    allowedDomain: 'hyperdatalab.org',
    run: () => unused,
    engine: unused,
    sandbox: () => unused,
    paperlab: unused,
    bucket: { get: async () => null, put: async () => undefined, list: async () => ({ objects: [], truncated: false }) },
    engineKey: 'engine-key',
    internalBase: 'https://i2h.test/internal',
    newId: () => 'run-1xx',
    newProjectId: () => 'prj-1xx',
    fetch: (async (input: RequestInfo | URL, init?: RequestInit) => {
      upstream.push({
        url: String(input),
        auth: new Headers(init?.headers).get('authorization'),
        body: JSON.parse(String(init?.body)),
      });
      return answer();
    }) as typeof fetch,
  };
});

const call = (path: string, token?: string, method = 'GET', body?: unknown) => {
  const headers = new Headers({ Origin: ORIGIN });
  if (token) headers.set('Authorization', `Bearer ${token}`);
  if (body !== undefined) headers.set('Content-Type', 'application/json');
  return handle(
    deps,
    new Request(`https://i2h.test${path}`, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) }),
  );
};
const read = async (response: Response) => (await response.json()) as Record<string, unknown>;

describe('shared model settings (app)', () => {
  it('answers not configured before anything is stored', async () => {
    const response = await call('/v1/settings/llm', 'alice');
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({
      configured: false,
      enabled: false,
      base_url: null,
      model: null,
      role_models: {},
      key_hint: null,
      updated_by: null,
      updated_at: null,
    });
  });

  it('stores a PUT and answers it with only a hint of the key', async () => {
    const put = await call('/v1/settings/llm', 'alice', 'PUT', { ...SETTINGS, role_models: { judge: ' cx/o3 ', skeptic: '' } });
    expect(put.status).toBe(200);
    const expected = {
      configured: true,
      enabled: true,
      base_url: 'https://9router.lab/v1',
      model: 'cx/gpt-5',
      role_models: { judge: 'cx/o3' },
      key_hint: '••••abcd',
      updated_by: 'alice@hyperdatalab.org',
      updated_at: '2026-12-05T00:00:01.000Z',
    };
    expect(await put.json()).toEqual(expected);
    const got = await call('/v1/settings/llm', 'bob');
    const text = await got.text();
    expect(JSON.parse(text)).toEqual(expected);
    expect(text).not.toContain(SECRET);
    expect(db.raw.prepare(`SELECT api_key FROM shared_llm`).get()).toEqual({ api_key: SECRET });
  });

  it('keeps the stored key (and role models, enabled) when a PUT leaves them out', async () => {
    await call('/v1/settings/llm', 'alice', 'PUT', { ...SETTINGS, role_models: { theorist: 'cx/t' }, enabled: false });
    const put = await read(await call('/v1/settings/llm', 'bob', 'PUT', { base_url: SETTINGS.base_url, model: 'cx/other', api_key: '' }));
    expect(put).toMatchObject({
      model: 'cx/other',
      role_models: { theorist: 'cx/t' },
      enabled: false,
      key_hint: '••••abcd',
      updated_by: 'bob@hyperdatalab.org',
    });
    expect(db.raw.prepare(`SELECT api_key FROM shared_llm`).get()).toEqual({ api_key: SECRET });
    // role_models {} clears them; a new key replaces the old one.
    const next = await read(
      await call('/v1/settings/llm', 'bob', 'PUT', { ...SETTINGS, api_key: 'sk-new-key-wxyz', role_models: {}, enabled: true }),
    );
    expect(next).toMatchObject({ role_models: {}, enabled: true, key_hint: '••••wxyz' });
  });

  it('refuses invalid settings, a missing key, and a new endpoint without its key', async () => {
    const status = async (body: unknown) => {
      const response = await call('/v1/settings/llm', 'alice', 'PUT', body);
      return [response.status, ((await response.json()) as { error: string }).error];
    };
    expect(await status({ base_url: SETTINGS.base_url, model: 'm' })).toEqual([422, 'invalid']);
    expect(await status({ ...SETTINGS, base_url: 'http://9router.lab/v1' })).toEqual([422, 'invalid']);
    expect(await status({ ...SETTINGS, base_url: 'https://u:p@9router.lab/v1' })).toEqual([422, 'invalid']);
    expect(await status({ ...SETTINGS, base_url: `https://x.example/${'a'.repeat(500)}` })).toEqual([422, 'invalid']);
    expect(await status({ ...SETTINGS, model: '' })).toEqual([422, 'invalid']);
    expect(await status({ ...SETTINGS, model: 'm'.repeat(201) })).toEqual([422, 'invalid']);
    expect(await status({ ...SETTINGS, api_key: 'k'.repeat(501) })).toEqual([422, 'invalid']);
    expect(await status({ ...SETTINGS, api_key: 'has space' })).toEqual([422, 'invalid']);
    expect(await status({ ...SETTINGS, role_models: { reviewer: 'm' } })).toEqual([422, 'invalid']);
    expect(await status({ ...SETTINGS, enabled: 'yes' })).toEqual([422, 'invalid']);
    expect(await status({ ...SETTINGS, base_url: 'http://localhost:20128/v1' })).toEqual([200, undefined]);
    // The stored key never goes to another host unasked.
    expect(await status({ base_url: 'https://elsewhere.example/v1', model: 'm' })).toEqual([422, 'invalid']);
    expect(db.raw.prepare(`SELECT base_url FROM shared_llm`).get()).toEqual({ base_url: 'http://localhost:20128/v1' });
  });

  it('needs a lab sign-in', async () => {
    expect((await call('/v1/settings/llm')).status).toBe(401);
    expect((await call('/v1/settings/llm', 'nope')).status).toBe(401);
    expect((await call('/v1/settings/llm', 'outsider')).status).toBe(403);
    expect((await call('/v1/settings/llm', 'outsider', 'PUT', SETTINGS)).status).toBe(403);
    expect((await call('/v1/settings/llm', undefined, 'DELETE')).status).toBe(401);
    expect((await call('/v1/settings/llm/test', 'outsider', 'POST', {})).status).toBe(403);
    expect(db.raw.prepare(`SELECT COUNT(*) AS n FROM shared_llm`).get()).toEqual({ n: 0 });
  });

  it('deletes the setting', async () => {
    await call('/v1/settings/llm', 'alice', 'PUT', SETTINGS);
    const deleted = await call('/v1/settings/llm', 'bob', 'DELETE');
    expect(deleted.status).toBe(204);
    expect(await read(await call('/v1/settings/llm', 'alice'))).toMatchObject({ configured: false });
    expect((await call('/v1/settings/llm', 'bob', 'DELETE')).status).toBe(204);
  });

  it('allows PUT across origins', async () => {
    const preflight = await handle(
      deps,
      new Request('https://i2h.test/v1/settings/llm', { method: 'OPTIONS', headers: { Origin: ORIGIN } }),
    );
    expect(preflight.headers.get('Access-Control-Allow-Methods')).toContain('PUT');
  });
});

describe('shared model test', () => {
  it('makes one tiny completion with the stored settings and never echoes the key', async () => {
    await call('/v1/settings/llm', 'alice', 'PUT', SETTINGS);
    const response = await call('/v1/settings/llm/test', 'bob', 'POST');
    const text = await response.text();
    expect(response.status).toBe(200);
    expect(JSON.parse(text)).toEqual({ ok: true, model: 'cx/gpt-5' });
    expect(text).not.toContain(SECRET);
    expect(upstream).toHaveLength(1);
    expect(upstream[0]).toMatchObject({ url: 'https://9router.lab/v1/chat/completions', auth: `Bearer ${SECRET}` });
    expect(upstream[0]?.body).toMatchObject({ model: 'cx/gpt-5', stream: true });
    expect(upstream[0]?.body).not.toHaveProperty('max_tokens');
    answer = async () => new Response('data: {"choices":[{"delta":{"content":"OK"}}]}\n\ndata: [DONE]\n\n');
    expect(await read(await call('/v1/settings/llm/test', 'bob', 'POST'))).toEqual({ ok: true, model: 'cx/gpt-5' });
  });

  it('tests given settings over the stored ones, and needs a key for a new endpoint', async () => {
    await call('/v1/settings/llm', 'alice', 'PUT', SETTINGS);
    expect(await read(await call('/v1/settings/llm/test', 'bob', 'POST', { model: 'cx/other' }))).toEqual({ ok: true, model: 'cx/other' });
    expect((await call('/v1/settings/llm/test', 'bob', 'POST', { base_url: 'https://elsewhere.example/v1' })).status).toBe(422);
    await call('/v1/settings/llm/test', 'bob', 'POST', { base_url: 'https://elsewhere.example/v1', api_key: 'sk-other-1234' });
    expect(upstream.at(-1)).toMatchObject({ url: 'https://elsewhere.example/v1/chat/completions', auth: 'Bearer sk-other-1234' });
    // Nothing stored and no key given: nothing to test.
    await call('/v1/settings/llm', 'alice', 'DELETE');
    expect((await call('/v1/settings/llm/test', 'bob', 'POST', { base_url: SETTINGS.base_url, model: 'm' })).status).toBe(422);
  });

  it('reports the upstream status, a timeout or a non-chat answer, never the upstream body', async () => {
    await call('/v1/settings/llm', 'alice', 'PUT', SETTINGS);
    answer = async () => Response.json({ error: `invalid key ${SECRET}` }, { status: 401 });
    const refused = await call('/v1/settings/llm/test', 'alice', 'POST');
    const text = await refused.text();
    expect(JSON.parse(text)).toEqual({ ok: false, model: 'cx/gpt-5', error: 'the endpoint answered 401' });
    expect(text).not.toContain(SECRET);
    answer = async () => {
      throw new DOMException('timed out', 'TimeoutError');
    };
    expect(await read(await call('/v1/settings/llm/test', 'alice', 'POST'))).toEqual({
      ok: false,
      model: 'cx/gpt-5',
      error: 'timed out after 20 s',
    });
    answer = async () => new Response('<html>login</html>');
    expect(await read(await call('/v1/settings/llm/test', 'alice', 'POST'))).toMatchObject({ ok: false });
  });
});

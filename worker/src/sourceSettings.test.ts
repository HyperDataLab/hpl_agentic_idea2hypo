import { beforeEach, describe, expect, it } from 'vitest';
import { handle, type Deps } from './app';
import { NotAllowedError } from './auth';
import { Store } from './store';
import { sqliteDatabase } from './testDb';

// Literature source accounts (sourceSettings.ts, D1 source_accounts), through the public and internal routes.
const ORIGIN = 'https://hyperdatalab-idea2hypo.web.app';
const TOKENS: Record<string, string> = { alice: 'alice@hyperdatalab.org', bob: 'bob@hyperdatalab.org' };
const KEY = 'engine-key';
const SECRET = 'oa-secret-key-1234';

let db: ReturnType<typeof sqliteDatabase>;
let deps: Deps;

beforeEach(() => {
  db = sqliteDatabase();
  let clock = 0;
  let a = 0;
  const unused = async () => Response.json({}, { status: 500 });
  deps = {
    allowedOrigins: [ORIGIN],
    verifyToken: async (token) => {
      if (token === 'outsider') throw new NotAllowedError('domain');
      const email = TOKENS[token];
      if (!email) throw new Error('bad');
      return { uid: token, email, exp: Date.now() / 1000 + 3600 };
    },
    store: new Store(db, () => new Date(Date.UTC(2026, 11, 2, 0, 0, (clock += 1))).toISOString()),
    allowedDomain: 'hyperdatalab.org',
    run: () => unused,
    engine: unused,
    sandbox: () => unused,
    paperlab: unused,
    bucket: { get: async () => null, put: async () => undefined, list: async () => ({ objects: [], truncated: false }) },
    engineKey: KEY,
    internalBase: 'https://i2h.test/internal',
    newId: () => 'run-1xx',
    newProjectId: () => 'prj-1xx',
    newAccountId: () => `acct-${(a += 1)}xx`,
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

type Account = { id: string; label: string; email: string; key_hint: string; has_key: boolean; enabled: boolean; position: number };
type Listing = { sources: { id: string; fields: string[]; key_url: string | null; accounts: Account[] }[] };

const accounts = async (token = 'alice') =>
  Object.fromEntries(
    ((await (await call('/v1/settings/sources', token)).json()) as Listing).sources.map((s) => [s.id, s.accounts]),
  );

describe('source accounts (app)', () => {
  it('lists the sources, adds, edits and deletes accounts, and never returns a key', async () => {
    const listing = (await (await call('/v1/settings/sources', 'alice')).json()) as Listing;
    expect(listing.sources.map((s) => s.id)).toEqual(['openalex', 'semantic_scholar', 'crossref', 'arxiv']);
    expect(listing.sources[0]).toMatchObject({
      name: 'OpenAlex',
      fields: ['api_key', 'email'],
      key_url: 'https://openalex.org/settings/api',
      accounts: [],
    });

    const created = await call('/v1/settings/sources/openalex/accounts', 'alice', 'POST', {
      label: ' Lab 1 ',
      email: 'Lab1@HyperDataLab.org',
      api_key: ` ${SECRET} `,
    });
    expect(created.status).toBe(201);
    const first = (await created.json()) as Account & Record<string, unknown>;
    expect(first).toMatchObject({
      id: 'acct-1xx',
      label: 'Lab 1',
      email: 'lab1@hyperdatalab.org',
      key_hint: '••••1234',
      has_key: true,
      enabled: true,
      position: 0,
      updated_by: 'alice@hyperdatalab.org',
    });
    expect(first).not.toHaveProperty('api_key');
    const second = await call('/v1/settings/sources/openalex/accounts', 'bob', 'POST', { email: 'lab2@hyperdatalab.org' });
    expect(await second.json()).toMatchObject({ id: 'acct-2xx', key_hint: '', has_key: false, position: 1 });

    // Another lab member edits it: label changes, the key stays when left out.
    const edited = await call('/v1/settings/sources/openalex/accounts/acct-1xx', 'bob', 'PATCH', { label: 'Main', enabled: false });
    expect(await edited.json()).toMatchObject({ label: 'Main', key_hint: '••••1234', enabled: false, updated_by: 'bob@hyperdatalab.org' });
    // "" clears the key (the email keeps the account usable).
    const cleared = await call('/v1/settings/sources/openalex/accounts/acct-1xx', 'alice', 'PATCH', { api_key: '' });
    expect(await cleared.json()).toMatchObject({ key_hint: '', has_key: false });
    await call('/v1/settings/sources/openalex/accounts/acct-1xx', 'alice', 'PATCH', { api_key: SECRET });

    const all = await call('/v1/settings/sources', 'bob');
    expect(await all.clone().text()).not.toContain(SECRET);
    expect((await accounts('bob')).openalex?.map((acc: Account) => acc.id)).toEqual(['acct-1xx', 'acct-2xx']);

    expect((await call('/v1/settings/sources/openalex/accounts/acct-2xx', 'alice', 'DELETE')).status).toBe(204);
    expect((await call('/v1/settings/sources/openalex/accounts/acct-2xx', 'alice', 'DELETE')).status).toBe(404);
    expect((await accounts()).openalex?.map((acc: Account) => acc.id)).toEqual(['acct-1xx']);
    // An account is reached only under its own source.
    expect((await call('/v1/settings/sources/crossref/accounts/acct-1xx', 'alice', 'PATCH', { label: 'x' })).status).toBe(404);
  });

  it('needs a lab sign-in, and CORS preflight allows PATCH and DELETE', async () => {
    expect((await call('/v1/settings/sources')).status).toBe(401);
    expect((await call('/v1/settings/sources', 'outsider')).status).toBe(403);
    expect((await call('/v1/settings/sources/openalex/accounts', undefined, 'POST', { email: 'a@b.org' })).status).toBe(401);
    const preflight = await handle(
      deps,
      new Request('https://i2h.test/v1/settings/sources/openalex/accounts/acct-1xx', {
        method: 'OPTIONS',
        headers: { Origin: ORIGIN },
      }),
    );
    expect(preflight.status).toBe(204);
    expect(preflight.headers.get('Access-Control-Allow-Origin')).toBe(ORIGIN);
    expect(preflight.headers.get('Access-Control-Allow-Methods')).toContain('PATCH');
    expect(preflight.headers.get('Access-Control-Allow-Methods')).toContain('DELETE');
  });

  it('refuses accounts for arXiv and unknown sources, and bad fields', async () => {
    const post = (source: string, body: unknown) => call(`/v1/settings/sources/${source}/accounts`, 'alice', 'POST', body);
    const arxiv = await post('arxiv', { email: 'a@hyperdatalab.org' });
    expect(arxiv.status).toBe(422);
    expect(await arxiv.json()).toMatchObject({ error: 'no_accounts' });
    expect((await post('scopus', { api_key: 'abc' })).status).toBe(404);
    for (const body of [
      { email: 'not-an-email' },
      { api_key: 'has space inside' },
      { api_key: 'x'.repeat(201) },
      { label: 'x'.repeat(81), email: 'a@hyperdatalab.org' },
      { email: 'a@hyperdatalab.org', enabled: 'yes' },
      { email: 42 },
      {},
    ])
      expect((await post('openalex', body)).status, JSON.stringify(body).slice(0, 60)).toBe(422);
    // Each source's own requirement: Semantic Scholar needs a key, Crossref an email.
    expect((await post('semantic_scholar', { email: 'a@hyperdatalab.org' })).status).toBe(422);
    expect((await post('crossref', { api_key: 'token' })).status).toBe(422);
    expect((await post('semantic_scholar', { api_key: 's2-key-abcdef' })).status).toBe(201);
    expect((await post('crossref', { email: 'a@hyperdatalab.org' })).status).toBe(201);
    // Clearing the only thing that makes an account usable is refused.
    expect((await call('/v1/settings/sources/semantic_scholar/accounts/acct-1xx', 'alice', 'PATCH', { api_key: '' })).status).toBe(422);
    expect((await call('/v1/settings/sources/crossref/accounts/acct-2xx', 'alice', 'PUT', {})).status).toBe(405);

    for (let i = 0; i < 9; i += 1) expect((await post('crossref', { email: `u${i}@hyperdatalab.org` })).status).toBe(201);
    const eleventh = await post('crossref', { email: 'more@hyperdatalab.org' });
    expect(eleventh.status).toBe(422);
    expect(await eleventh.json()).toMatchObject({ error: 'too_many_accounts' });
  });
});

describe('source accounts (engine)', () => {
  const internal = (key?: string) =>
    handle(
      deps,
      new Request('https://i2h.test/internal/settings/sources', { headers: key ? { 'X-Service-Key': key } : {} }),
    );

  it('needs the service key and answers the enabled accounts with their keys, in order', async () => {
    expect((await internal()).status).toBe(401);
    expect((await internal('wrong')).status).toBe(401);
    expect(await (await internal(KEY)).json()).toEqual({ sources: { openalex: [], semantic_scholar: [], crossref: [] } });

    await call('/v1/settings/sources/openalex/accounts', 'alice', 'POST', { email: 'one@hyperdatalab.org', api_key: SECRET });
    await call('/v1/settings/sources/openalex/accounts', 'alice', 'POST', { email: 'two@hyperdatalab.org', enabled: false });
    await call('/v1/settings/sources/openalex/accounts', 'alice', 'POST', { email: 'three@hyperdatalab.org', api_key: 'k3-abcdefgh' });
    await call('/v1/settings/sources/crossref/accounts', 'bob', 'POST', { email: 'cr@hyperdatalab.org' });
    // Moved to the front.
    await call('/v1/settings/sources/openalex/accounts/acct-3xx', 'alice', 'PATCH', { position: 0 });
    await call('/v1/settings/sources/openalex/accounts/acct-1xx', 'alice', 'PATCH', { position: 1 });

    const response = await internal(KEY);
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({
      sources: {
        openalex: [
          { id: 'acct-3xx', email: 'three@hyperdatalab.org', api_key: 'k3-abcdefgh' },
          { id: 'acct-1xx', email: 'one@hyperdatalab.org', api_key: SECRET },
        ],
        semantic_scholar: [],
        crossref: [{ id: 'acct-4xx', email: 'cr@hyperdatalab.org', api_key: '' }],
      },
    });
    expect(
      (await handle(deps, new Request('https://i2h.test/internal/settings/sources', { method: 'POST', headers: { 'X-Service-Key': KEY } })))
        .status,
    ).toBe(405);
  });
});

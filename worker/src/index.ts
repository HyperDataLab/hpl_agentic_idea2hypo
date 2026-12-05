import { Container, getContainer } from '@cloudflare/containers';
import { WorkerEntrypoint } from 'cloudflare:workers';
import { createRemoteJWKSet } from 'jose';
import { handle, type Bucket, type Fetch } from './app';
import { SECURETOKEN_JWKS, verifyFirebaseToken } from './auth';
import { sharedLlmSettings, type LlmSettings } from './sharedLlm';
import { Store, type Database } from './store';

export { RunObject } from './runDo';

interface Env {
  RUN: DurableObjectNamespace;
  ENGINE: DurableObjectNamespace;
  /** One SandboxContainer per run, for model-written experiment code (sandbox/). */
  SANDBOX: DurableObjectNamespace;
  BUCKET: Bucket;
  /** Projects, members and run records (migrations/). */
  DB: Database;
  FIREBASE_PROJECT_ID: string;
  ALLOWED_DOMAIN: string;
  ALLOWED_ORIGINS: string;
  PAPERLAB_WORKER_URL: string;
  INTERNAL_BASE_URL: string;
  /** Secret: Worker <-> engine key (`wrangler secret put ENGINE_KEY`). */
  ENGINE_KEY: string;
  /** Optional secret for the engine's Semantic Scholar searches. */
  S2_API_KEY?: string;
  /** Optional secret: OpenAlex key (free; without it all runs share $0.10/day of OpenAlex per IP). */
  OPENALEX_API_KEY?: string;
  /** Optional var: a contact email sent to OpenAlex as mailto with the env key. Keys and emails are normally set
   * in the app (Settings › Sources, D1 source_accounts); the engine adds these env ones after the app's. */
  OPENALEX_MAILTO?: string;
  /** Local development: the engine's address (a venv or Docker on this machine) instead of the container. */
  ENGINE_URL?: string;
  /** Optional secret: ElevenLabs key for spoken step explanations (`wrangler secret put ELEVENLABS_API_KEY`). */
  ELEVENLABS_API_KEY?: string;
  ELEVENLABS_MODEL?: string;
  /** The narrator's voice (ElevenLabs id or voice name). */
  NARRATOR_VOICE?: string;
  /** JSON {role: voice id or name} for the agents' voices in a dialogue. */
  AGENT_VOICES?: string;
}

function agentVoices(value: string | undefined): Record<string, string> {
  try {
    const parsed = JSON.parse(value ?? '{}') as unknown;
    if (!parsed || typeof parsed !== 'object') return {};
    return Object.fromEntries(Object.entries(parsed).filter(([, v]) => typeof v === 'string' && v)) as Record<string, string>;
  } catch {
    return {};
  }
}

/** The idea2hypothesis engine (repository root Dockerfile). One instance serves every run. */
export class EngineContainer extends Container<Env> {
  defaultPort = 8080;
  sleepAfter = '20m';
  enableInternet = true;
  constructor(...args: ConstructorParameters<typeof Container<Env>>) {
    super(...args);
    const env = args[1];
    this.envVars = {
      I2H_SERVICE_KEY: env.ENGINE_KEY,
      I2H_CALLBACK_KEY: env.ENGINE_KEY,
      I2H_WORKER_KEY: env.ENGINE_KEY,
      ...(env.S2_API_KEY ? { S2_API_KEY: env.S2_API_KEY } : {}),
      ...(env.OPENALEX_API_KEY ? { OPENALEX_API_KEY: env.OPENALEX_API_KEY } : {}),
      ...(env.OPENALEX_MAILTO ? { OPENALEX_MAILTO: env.OPENALEX_MAILTO } : {}),
    };
  }
}

/**
 * The sandbox for model-written experiment code (sandbox/Dockerfile), one instance per run. It gets no
 * secrets (no envVars) and no internet; the Worker reaches it, it reaches nothing (docs/stage2-experiments.md).
 */
export class SandboxContainer extends Container<Env> {
  defaultPort = 8080;
  sleepAfter = '2m';
  enableInternet = false;
}

/**
 * RPC for writer-worker (its service binding SHARED_LLM, entrypoint "SharedLlm"): the lab's shared model with its
 * key, when stored and enabled, else null. Only Workers of this account bound to it can call it; no HTTP route
 * returns the key.
 */
export class SharedLlm extends WorkerEntrypoint<Env> {
  async resolve(): Promise<LlmSettings | null> {
    return sharedLlmSettings(new Store(this.env.DB));
  }
}

const jwks = createRemoteJWKSet(new URL(SECURETOKEN_JWKS));
function engineFetch(env: Env): Fetch {
  if (env.ENGINE_URL) {
    const base = env.ENGINE_URL.replace(/\/+$/, '');
    return (path, init) => fetch(`${base}${path}`, init);
  }
  return (path, init) => getContainer(env.ENGINE as never).fetch(new Request(`http://engine${path}`, init));
}

export default {
  fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    const engine = engineFetch(env);
    const paperlabBase = env.PAPERLAB_WORKER_URL.replace(/\/+$/, '');
    return handle(
      {
        allowedOrigins: env.ALLOWED_ORIGINS.split(',').map((origin) => origin.trim()),
        verifyToken: (token) => verifyFirebaseToken(token, jwks, env.FIREBASE_PROJECT_ID, env.ALLOWED_DOMAIN),
        store: new Store(env.DB),
        allowedDomain: env.ALLOWED_DOMAIN,
        run: (runId) => {
          const stub = env.RUN.get(env.RUN.idFromName(runId));
          return (path, init) => stub.fetch(new Request(`http://run${path}`, init));
        },
        engine,
        sandbox: (runId) => {
          const stub = getContainer(env.SANDBOX as never, runId);
          return (path, init) => stub.fetch(new Request(`http://sandbox${path}`, init));
        },
        paperlab: (path, init) => fetch(`${paperlabBase}${path}`, init),
        bucket: env.BUCKET,
        engineKey: env.ENGINE_KEY,
        internalBase: env.INTERNAL_BASE_URL.replace(/\/+$/, ''),
        newId: () => `run-${crypto.randomUUID()}`,
        newProjectId: () => `prj-${crypto.randomUUID()}`,
        wait: (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
        fetch: (input, init) => fetch(input, init),
        narration: {
          fetch: (input, init) => fetch(input, init),
          elevenLabsKey: env.ELEVENLABS_API_KEY,
          ttsModel: env.ELEVENLABS_MODEL || 'eleven_v3',
          narratorVoice: env.NARRATOR_VOICE || 'Jm5cgWlt6F9yZdt6v8PC',
          agentVoices: agentVoices(env.AGENT_VOICES),
        },
        keepEngineAwake: () => ctx.waitUntil(engine('/api/health').catch(() => undefined)),
      },
      request,
    );
  },
};

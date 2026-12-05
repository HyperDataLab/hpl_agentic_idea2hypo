// The lab's shared OpenAI-compatible model (9router), set in the app (Settings › Language model) and kept in D1
// (`shared_llm`, store.ts). A run, an experiment, a resume, a gate answer or a narration whose body carries no
// key of its own gets these settings filled in by the Worker; a personal key in the body always wins. The key
// never goes back to the app, only a hint of its last characters (keyHint, as for source accounts).
import { keyHint } from './sourceSettings';
import type { SharedLlmRecord, Store } from './store';

export const MODEL_ROLES = ['theorist', 'methodologist', 'skeptic', 'judge'] as const;
export const MAX_BASE_URL = 500;
export const MAX_MODEL = 200;
export const MAX_LLM_KEY = 500;

/** What the engine, narration and writer-worker take as `llm`. */
export interface LlmSettings {
  base_url: string;
  api_key: string;
  model: string;
  role_models: Record<string, string>;
}

/** The setting as the app sees it: never the key. */
export function publicSharedLlm(record: SharedLlmRecord | null) {
  if (!record)
    return {
      configured: false,
      enabled: false,
      base_url: null,
      model: null,
      role_models: {},
      key_hint: null,
      updated_by: null,
      updated_at: null,
    };
  return {
    configured: true,
    enabled: record.enabled,
    base_url: record.base_url,
    model: record.model,
    role_models: record.role_models,
    key_hint: keyHint(record.api_key) || null,
    updated_by: record.updated_by,
    updated_at: record.updated_at,
  };
}

/** The shared settings when they are stored and enabled, else null. */
export async function sharedLlmSettings(store: Store): Promise<LlmSettings | null> {
  const record = await store.getSharedLlm();
  if (!record?.enabled || !record.api_key) return null;
  return { base_url: record.base_url, api_key: record.api_key, model: record.model, role_models: record.role_models };
}

/** A body's `llm` is the person's own when it carries a key; otherwise the shared one may stand in. */
export function hasOwnKey(llm: unknown): boolean {
  if (typeof llm !== 'object' || llm === null || Array.isArray(llm)) return false;
  const key = (llm as Record<string, unknown>).api_key;
  return typeof key === 'string' && key.trim().length > 0;
}

/**
 * The `llm` to forward: the body's own when it has a key (unchanged), else the shared settings when they are
 * stored and enabled, else the body's value as it was (undefined when absent), so the engine answers as before.
 * D1 is read only when the body has no key of its own.
 */
export async function resolveLlm(store: Store, llm: unknown): Promise<unknown> {
  if (hasOwnKey(llm)) return llm;
  return (await sharedLlmSettings(store)) ?? llm;
}

/** An https URL, or http on this machine, without credentials, query or fragment (as the engine requires). */
export function validBaseUrl(value: string): boolean {
  let url: URL;
  try {
    url = new URL(value);
  } catch {
    return false;
  }
  const local = url.hostname === 'localhost' || url.hostname === '127.0.0.1';
  return (
    (url.protocol === 'https:' || (url.protocol === 'http:' && local)) &&
    Boolean(url.hostname) &&
    !url.username &&
    !url.password &&
    !url.search &&
    !url.hash
  );
}

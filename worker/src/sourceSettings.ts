// The literature sources whose accounts (API keys, contact emails) the lab sets in the app (Settings › Sources),
// kept in D1 (`source_accounts`, store.ts). Several accounts per source: the engine tries them in order and moves
// on when one is rate limited. Keys never go back to the app, only a hint of their last characters.
import type { SourceAccountRecord } from './store';

export type SourceField = 'api_key' | 'email';

export interface SourceInfo {
  id: string;
  name: string;
  /** The fields an account of this source takes; empty when the source needs no account. */
  fields: SourceField[];
  /** Fields an account must have filled to be any use; with none listed, at least one of `fields`. */
  required: SourceField[];
  /** Where a person gets a key (or registers the email); null when there is nothing to get. */
  key_url: string | null;
  /** The source's API documentation. */
  info_url: string;
  help: string;
  /** False for a source that takes no account (shown so the app can say so). */
  accounts_allowed: boolean;
}

export const SOURCES: readonly SourceInfo[] = [
  {
    id: 'openalex',
    name: 'OpenAlex',
    fields: ['api_key', 'email'],
    required: [],
    key_url: 'https://openalex.org/settings/api',
    info_url: 'https://docs.openalex.org/how-to-use-the-api/rate-limits-and-authentication',
    help:
      'Sign up or log in to OpenAlex with the email, then copy the API key shown on the settings page. The same ' +
      'email is sent as mailto. Without a key all runs share one small daily quota; with several accounts the ' +
      'engine moves to the next one when a key is rate limited.',
    accounts_allowed: true,
  },
  {
    id: 'semantic_scholar',
    name: 'Semantic Scholar',
    fields: ['api_key', 'email'],
    required: ['api_key'],
    key_url: 'https://www.semanticscholar.org/product/api#api-key-form',
    info_url: 'https://api.semanticscholar.org/api-docs/',
    help:
      'Request a key with the form on the Semantic Scholar API page; it arrives by email. The email here is only ' +
      'a note of which address the key was requested with.',
    accounts_allowed: true,
  },
  {
    id: 'crossref',
    name: 'Crossref',
    fields: ['email', 'api_key'],
    required: ['email'],
    key_url: 'https://www.crossref.org/documentation/retrieve-metadata/rest-api/tips-for-using-the-crossref-rest-api/',
    info_url: 'https://www.crossref.org/documentation/retrieve-metadata/rest-api/',
    help:
      'No sign-up: a contact email is sent as mailto and puts requests in the polite pool. The API key is ' +
      'optional, only for a Crossref Metadata Plus token.',
    accounts_allowed: true,
  },
  {
    id: 'arxiv',
    name: 'arXiv',
    fields: [],
    required: [],
    key_url: null,
    info_url: 'https://info.arxiv.org/help/api/index.html',
    help: 'arXiv needs no key or account.',
    accounts_allowed: false,
  },
];

export const MAX_ACCOUNTS_PER_SOURCE = 10;
export const MAX_LABEL = 80;
export const MAX_API_KEY = 200;
export const MAX_EMAIL = 320;

export const sourceInfo = (id: string): SourceInfo | undefined => SOURCES.find((source) => source.id === id);

/** "••••" and the key's last 4 characters; only the dots for a short key, "" for none. */
export function keyHint(apiKey: string): string {
  if (!apiKey) return '';
  return apiKey.length > 8 ? `••••${apiKey.slice(-4)}` : '••••';
}

/** An account as the app sees it: never the key. */
export function publicAccount(account: SourceAccountRecord) {
  return {
    id: account.id,
    label: account.label,
    email: account.email,
    key_hint: keyHint(account.api_key),
    has_key: account.api_key.length > 0,
    enabled: account.enabled,
    position: account.position,
    created_at: account.created_at,
    created_by: account.created_by,
    updated_at: account.updated_at,
    updated_by: account.updated_by,
  };
}

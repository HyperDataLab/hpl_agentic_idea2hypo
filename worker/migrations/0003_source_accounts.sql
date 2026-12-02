-- Accounts (API keys / contact emails) for the literature sources, set by the lab in the app
-- (Settings › Sources) instead of Worker secrets. Several per source: the engine tries them in `position`
-- order and moves on to the next when one is rate limited. Lab-wide: any signed-in lab member edits them.
-- api_key never leaves the Worker except to the engine (GET /internal/settings/sources).
CREATE TABLE source_accounts (
  id TEXT PRIMARY KEY,
  -- openalex | semantic_scholar | crossref (src/sourceSettings.ts)
  source TEXT NOT NULL,
  label TEXT NOT NULL DEFAULT '',
  email TEXT NOT NULL DEFAULT '',
  api_key TEXT NOT NULL DEFAULT '',
  enabled INTEGER NOT NULL DEFAULT 1,
  position INTEGER NOT NULL DEFAULT 0,
  created_by TEXT NOT NULL,
  updated_by TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX source_accounts_source_position ON source_accounts(source, position);

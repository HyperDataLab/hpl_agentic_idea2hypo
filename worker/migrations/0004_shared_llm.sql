-- The lab's shared OpenAI-compatible model (9router), set in the app (Settings › Language model). One row.
-- Runs, narration and writings use it when the person sent no key of their own; a personal key always wins.
-- Lab-wide: any signed-in lab member edits it. api_key never goes back to the app (only a hint of its end);
-- it leaves the Worker only in the `llm` the Worker forwards to the engine and through the SharedLlm RPC
-- entrypoint (src/index.ts) that writer-worker calls over its service binding.
CREATE TABLE shared_llm (
  id TEXT PRIMARY KEY CHECK (id = 'lab'),
  base_url TEXT NOT NULL,
  api_key TEXT NOT NULL,
  model TEXT NOT NULL,
  -- JSON {theorist?, methodologist?, skeptic?, judge?}: a model per agent; unset agents use `model`.
  role_models TEXT NOT NULL DEFAULT '{}',
  enabled INTEGER NOT NULL DEFAULT 1,
  updated_by TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

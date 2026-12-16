-- CAS Model Lab schema, version 1.
-- Times are ISO 8601 in UTC. JSON columns hold data that is displayed or exported, never joined on.

CREATE TABLE settings (
  key        TEXT PRIMARY KEY,
  value      TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE endpoints (
  id          TEXT PRIMARY KEY,
  name        TEXT NOT NULL,
  kind        TEXT NOT NULL CHECK (kind IN ('openai', 'ollama', 'lmstudio', 'llama_server')),
  base_url    TEXT NOT NULL,
  -- external = the address is outside this computer and the local network
  external    INTEGER NOT NULL DEFAULT 0,
  -- set only after the user agreed that prompts may be sent there
  external_ok INTEGER NOT NULL DEFAULT 0,
  has_key     INTEGER NOT NULL DEFAULT 0,
  created_at  TEXT NOT NULL
);

CREATE TABLE models (
  id                TEXT PRIMARY KEY,
  name              TEXT NOT NULL,
  format            TEXT NOT NULL CHECK (format IN ('gguf', 'safetensors', 'remote')),
  source            TEXT NOT NULL,
  location          TEXT NOT NULL,
  endpoint_id       TEXT REFERENCES endpoints (id) ON DELETE CASCADE,
  repo_id           TEXT,
  revision          TEXT,
  architecture      TEXT,
  param_count       INTEGER,
  quantization      TEXT,
  context_length    INTEGER,
  license           TEXT,
  tokenizer         TEXT,
  size_bytes        INTEGER,
  variant           TEXT NOT NULL DEFAULT 'unknown' CHECK (variant IN ('base', 'instruct', 'unknown')),
  variant_reason    TEXT NOT NULL DEFAULT '',
  variant_override  TEXT CHECK (variant_override IN ('base', 'instruct')),
  has_chat_template INTEGER NOT NULL DEFAULT 0,
  -- 1 only when Model Lab downloaded the files itself, which is the only case where it may delete them
  managed           INTEGER NOT NULL DEFAULT 0,
  fingerprint       TEXT,
  details           TEXT NOT NULL DEFAULT '{}',
  issues            TEXT NOT NULL DEFAULT '[]',
  created_at        TEXT NOT NULL,
  updated_at        TEXT NOT NULL
);
CREATE UNIQUE INDEX models_location ON models (location, COALESCE(endpoint_id, ''));

CREATE TABLE downloads (
  id          TEXT PRIMARY KEY,
  repo_id     TEXT NOT NULL,
  revision    TEXT NOT NULL,
  license     TEXT,
  target_dir  TEXT NOT NULL,
  files       TEXT NOT NULL,
  total_bytes INTEGER NOT NULL,
  done_bytes  INTEGER NOT NULL DEFAULT 0,
  state       TEXT NOT NULL CHECK (state IN ('queued', 'running', 'stopped', 'failed', 'done')),
  error       TEXT,
  created_at  TEXT NOT NULL,
  updated_at  TEXT NOT NULL
);

CREATE TABLE hardware (
  id         TEXT PRIMARY KEY,
  data       TEXT NOT NULL,
  first_seen TEXT NOT NULL,
  last_seen  TEXT NOT NULL
);

-- A pack is identified by its content hash, so a run always points at the exact questions it used.
CREATE TABLE packs (
  sha256     TEXT PRIMARY KEY,
  pack_id    TEXT NOT NULL,
  version    TEXT NOT NULL,
  name       TEXT NOT NULL,
  data       TEXT NOT NULL,
  origin     TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE runs (
  id          TEXT PRIMARY KEY,
  name        TEXT NOT NULL,
  pack_sha256 TEXT NOT NULL REFERENCES packs (sha256),
  state       TEXT NOT NULL CHECK (state IN
              ('queued', 'running', 'paused', 'interrupted', 'cancelled', 'failed', 'done')),
  settings    TEXT NOT NULL,
  hardware_id TEXT REFERENCES hardware (id),
  app_version TEXT NOT NULL,
  error       TEXT,
  created_at  TEXT NOT NULL,
  started_at  TEXT,
  finished_at TEXT
);

CREATE TABLE run_models (
  id          TEXT PRIMARY KEY,
  run_id      TEXT NOT NULL REFERENCES runs (id) ON DELETE CASCADE,
  -- kept even if the model is later removed from the library, so history stays readable
  model_id    TEXT,
  position    INTEGER NOT NULL,
  state       TEXT NOT NULL CHECK (state IN ('waiting', 'running', 'done', 'failed')),
  model       TEXT NOT NULL,
  engine      TEXT,
  load_ms     REAL,
  memory      TEXT,
  error       TEXT,
  started_at  TEXT,
  finished_at TEXT,
  UNIQUE (run_id, position)
);

CREATE TABLE results (
  id                INTEGER PRIMARY KEY,
  run_model_id      TEXT NOT NULL REFERENCES run_models (id) ON DELETE CASCADE,
  item_id           TEXT NOT NULL,
  category          TEXT NOT NULL,
  state             TEXT NOT NULL CHECK (state IN ('ok', 'error')),
  prompt            TEXT NOT NULL,
  output            TEXT NOT NULL,
  answer            TEXT,
  expected          TEXT NOT NULL,
  passed            INTEGER,
  finish_reason     TEXT,
  prompt_tokens     INTEGER,
  completion_tokens INTEGER,
  ttft_ms           REAL,
  prompt_tps        REAL,
  gen_tps           REAL,
  total_ms          REAL,
  error             TEXT,
  created_at        TEXT NOT NULL,
  UNIQUE (run_model_id, item_id)
);

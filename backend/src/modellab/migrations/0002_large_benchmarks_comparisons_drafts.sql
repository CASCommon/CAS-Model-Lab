-- CAS Model Lab schema, version 2: side-by-side comparisons, benchmarks that are still being written, and
-- results of benchmarks with thousands of questions.

-- A prompt follows from the pack, which never changes. Kept with every answer, it took 42 MB per MMLU run.
ALTER TABLE results DROP COLUMN prompt;

-- Holds everything that scores and speeds are computed from, so that the long answers aren't read for them.
CREATE INDEX results_numbers ON results
  (run_model_id, item_id, state, passed, completion_tokens, ttft_ms, prompt_tps, gen_tps, total_ms);

CREATE TABLE comparisons (
  id          TEXT PRIMARY KEY,
  mode        TEXT NOT NULL CHECK (mode IN ('raw', 'chat')),
  system      TEXT NOT NULL DEFAULT '',
  prompt      TEXT NOT NULL,
  settings    TEXT NOT NULL,
  -- blind = names, speeds and memory stay hidden until there is a vote
  blind       INTEGER NOT NULL,
  state       TEXT NOT NULL CHECK (state IN ('running', 'stopped', 'done')),
  -- the id of the better answer, or 'tie'
  vote        TEXT,
  voted_at    TEXT,
  hardware_id TEXT REFERENCES hardware (id),
  app_version TEXT NOT NULL,
  created_at  TEXT NOT NULL,
  finished_at TEXT
);

CREATE TABLE comparison_answers (
  id            TEXT PRIMARY KEY,
  comparison_id TEXT NOT NULL REFERENCES comparisons (id) ON DELETE CASCADE,
  model_id      TEXT,
  -- where the answer stands on the screen, and when its model ran. Blind comparisons draw both at random, and
  -- separately, so that the time a model takes to load doesn't give away which answer is its own.
  position      INTEGER NOT NULL,
  turn          INTEGER NOT NULL,
  state         TEXT NOT NULL CHECK (state IN ('waiting', 'done', 'failed')),
  model         TEXT NOT NULL,
  engine        TEXT,
  memory        TEXT,
  output        TEXT NOT NULL DEFAULT '',
  numbers       TEXT,
  error         TEXT,
  UNIQUE (comparison_id, position),
  UNIQUE (comparison_id, turn)
);

CREATE TABLE drafts (
  id         TEXT PRIMARY KEY,
  data       TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

// Shapes of the backend's answers. Kept next to backend/src/modellab/api.py.

export type Variant = "base" | "instruct" | "unknown";

export interface Fit {
  verdict: "gpu" | "split" | "cpu" | "too_big";
  headline: string;
  detail: string;
  context: number;
  largest_context: number;
  estimate: { weights: number; cache: number; overhead: number; total: number };
}

export interface Model {
  id: string;
  name: string;
  format: "gguf" | "safetensors" | "remote";
  source: string;
  location: string;
  endpoint_id: string | null;
  repo_id: string | null;
  revision: string | null;
  architecture: string | null;
  param_count: number | null;
  quantization: string | null;
  context_length: number | null;
  license: string | null;
  tokenizer: string | null;
  size_bytes: number | null;
  variant: Variant;
  detected_variant: Variant;
  variant_override: Variant | null;
  variant_reason: string;
  has_chat_template: boolean;
  managed: boolean;
  fingerprint: string | null;
  issues: { level: string; text: string }[];
  created_at: string;
  fit: Fit | null;
}

export interface FoundModel {
  path: string;
  name: string;
  format: string;
  size_bytes: number;
  imported: boolean;
}

export interface Place {
  key: "hugging_face" | "lm_studio" | "ollama";
  label: string;
  root: string;
  items: FoundModel[];
}

export interface HubRepo {
  repo_id: string;
  revision: string;
  license: string | null;
  gated: boolean;
  custom_code: boolean;
  base_model: string | null;
  param_count: number | null;
  total_bytes: number;
  choices: { key: string; label: string; format: string; size: number; files: { path: string; size: number }[] }[];
}

export interface Download {
  id: string;
  repo_id: string;
  revision: string;
  license: string | null;
  target_dir: string;
  total_bytes: number;
  done_bytes: number;
  file_count: number;
  state: "queued" | "running" | "stopped" | "failed" | "done";
  error: string | null;
}

export interface Endpoint {
  id: string;
  name: string;
  kind: "openai" | "ollama" | "lmstudio" | "llama_server";
  base_url: string;
  external: boolean;
  has_key: boolean;
}

export interface Gpu {
  index: number;
  name: string;
  vendor: string;
  vram_total: number;
  driver: string | null;
  cuda_driver: string | null;
  generation: string | null;
  usable: boolean;
}

export interface Hardware {
  id: string;
  os: string;
  cpu: { name: string; cores: number; threads: number };
  ram_total: number;
  gpus: Gpu[];
  packages: { torch: string | null; transformers: string | null };
  /** Microsoft's C++ runtime. Null on other systems than Windows. */
  cpp_runtime: { version: string | null; ok: boolean } | null;
  advice: { device: string; dtype: string; headline: string; notes: string[]; threads: number };
}

export interface Sample {
  time: number;
  cpu: number;
  ram_used: number;
  ram_total: number;
  gpus: {
    utilization: number | null;
    vram_used: number | null;
    vram_total: number | null;
    temperature: number | null;
    power_w: number | null;
    power_limit_w: number | null;
  }[];
}

export interface LoadReport {
  engine: string;
  version: string | null;
  load_ms: number;
  settings: Record<string, string | number | null>;
  memory: Record<string, number | null>;
  notes: string[];
}

export interface EngineStatus {
  state: "empty" | "loading" | "ready" | "answering";
  /** Who has reserved the engine. The playground can use it when nobody has. */
  busy_with: "benchmark" | "comparison" | null;
  /** A blind comparison is running, so nothing may show which model is loaded. */
  hidden: boolean;
  loading: string | null;
  model: Pick<Model, "id" | "name" | "quantization" | "variant" | "has_chat_template"> | null;
  report: LoadReport | null;
}

export interface Live {
  run_id: string;
  run_model_id: string;
  model: { name: string; quantization: string | null };
  position: number;
  phase: "loading" | "warming up" | "answering";
  done: number;
  done_before: number;
  total: number;
  item: { index: number; id: string; category: string; text: string } | null;
  output: string;
  started_at: number;
  /** Tokens per second of the latest answer. Only known after the first one. */
  speed?: number | null;
}

export type Engine = "llama.cpp" | "pytorch";

export interface InstallProgress {
  state: "downloading" | "unpacking" | "stopped" | "failed" | "done";
  done: number;
  total: number;
  error?: string;
}

export interface Status {
  version: string;
  data_dir: string;
  hardware: Hardware;
  engine: EngineStatus;
  live: Live | null;
  comparison: LiveComparison | null;
  runtime: {
    installed: boolean;
    path: string | null;
    origin: "settings" | "installed" | "path" | null;
    version: string | null;
    pinned: { release: string; build: string; source: string; license: string };
    /** The version and package that Model Lab would install on this computer today. */
    is_recommended: boolean;
    recommended: { key: string; label: string; download: number } | null;
    progress: InstallProgress | null;
  };
  pytorch: {
    /** Part of the Python environment, or installed by the app. Null when it isn't there. */
    origin: "environment" | "installed" | null;
    versions: { torch: string | null; transformers: string | null };
    pinned: { torch: string; transformers: string };
    recommended: { download: number; disk: number; disk_while_installing: number } | null;
    progress: InstallProgress | null;
  };
  key_store: { persistent: boolean; name: string };
}

export interface GenerateBody extends SamplingOptions {
  mode: "raw" | "chat";
  prompt?: string;
  messages?: { role: "system" | "user" | "assistant"; content: string }[];
  stop?: string[];
}

export interface Completion {
  text: string;
  finish: "stop" | "length" | "cancelled";
  prompt_tokens: number | null;
  completion_tokens: number | null;
  ttft_ms: number | null;
  prompt_tps: number | null;
  gen_tps: number | null;
  total_ms: number | null;
}

export interface Pack {
  id: string;
  version: string;
  name: string;
  description: string;
  license: string;
  authors: string[];
  source: { name: string; url: string; revision: string } | null;
  sha256: string;
  items: number;
  /** Tokens that the longest question and its answer take, as an estimate. */
  context_needed: number;
  categories: { id: string; name: string; group: string; items: number }[];
}

export interface OfferedPack extends Pack {
  origin: "built-in" | "own";
}

export type RunState = "queued" | "running" | "paused" | "interrupted" | "cancelled" | "failed" | "done";

export interface RunListItem {
  id: string;
  name: string;
  state: RunState;
  pack_name: string;
  pack_version: string;
  created_at: string;
  settings: { question_count: number; context: number; per_category: number | null };
  models: {
    id: string;
    name: string;
    quantization: string | null;
    variant: Variant;
    state: string;
    answered: number;
    passed: number;
    errors: number;
  }[];
}

export interface Score {
  passed: number;
  total: number;
  rate: number | null;
  low: number;
  high: number;
}

export interface RunModel {
  id: string;
  /** The name, with the precision if two models of the run have the same name. */
  title: string;
  state: "waiting" | "running" | "done" | "failed";
  error: string | null;
  model: Pick<
    Model,
    | "name" | "quantization" | "variant" | "param_count" | "architecture" | "license" | "repo_id" | "revision"
    | "fingerprint" | "format" | "size_bytes"
  >;
  engine: LoadReport | null;
  load_ms: number | null;
  memory: Record<string, number | null>;
  complete: boolean;
  errors: number;
  /** One character per question: 1 right, 0 wrong, e no answer because of an error, - not asked yet. */
  marks: string;
  score: Score;
  categories: ({ id: string; name: string; group: string } & Score)[];
  areas: ({ name: string } & Score)[];
  speed: { gen_tps: number | null; prompt_tps: number | null; ttft_ms: number | null; total_ms: number; tokens: number };
}

export interface Run {
  id: string;
  name: string;
  headline: string;
  detail: string;
  state: RunState;
  error: string | null;
  app_version: string;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  settings: { question_count: number; context: number; per_category: number | null; temperature: number; seed: number };
  pack: Pack;
  questions: {
    count: number;
    categories: { id: string; name: string; group: string; count: number }[];
    /** The labelled stretches of the answer strips, in the order of the questions. */
    groups: { name: string; count: number }[];
    /** How many questions share one column of the strips. */
    per_column: number;
    /** The beginning of every question. Left out for long runs. */
    texts: string[] | null;
  };
  hardware: Hardware | null;
  models: RunModel[];
  pairs: {
    a: string;
    b: string;
    shared: number;
    only_a: number;
    only_b: number;
    both: number;
    neither: number;
    p_value: number;
  }[];
  differences: string[];
}

export interface QuestionDetail {
  index: number;
  item_id: string;
  category: string;
  text: string;
  prompt: string;
  expected: string;
  answers: {
    run_model_id: string;
    state: "ok" | "error" | null;
    output: string | null;
    answer: string | null;
    passed: 0 | 1 | null;
    finish_reason: string | null;
    completion_tokens: number | null;
    gen_tps: number | null;
    total_ms: number | null;
    error: string | null;
  }[];
}

export type Facet = "kind" | "size" | "memory" | "precision" | "architecture" | "license" | "engine";

export interface LeaderboardEntry {
  id: string;
  run_id: string;
  finished_at: string;
  model: RunModel["model"];
  engine: LoadReport;
  hardware: string;
  memory: number | null;
  score: Score;
  areas: ({ name: string } & Score)[];
  speed: { gen_tps: number | null; prompt_tps: number | null; ttft_ms: number | null };
  rank: number;
  /** How likely a gap to the first model is if both are equally good. Null for the first one. */
  p_value: number | null;
}

export interface Leaderboard {
  benchmarks: {
    sha256: string;
    name: string;
    version: string;
    sizes: { per_category: number | null; questions: number; models: number }[];
  }[];
  chosen: { sha256: string; per_category: number | null; name: string; version: string; questions: number } | null;
  filters: Record<Facet, { value: string; models: number }[]>;
  entries: LeaderboardEntry[];
  notes: string[];
  /** Results that are not listed, because some of their questions have no answer. */
  unfinished: number;
}

export interface ComparisonAnswer {
  id: string;
  position: number;
  state: "waiting" | "done" | "failed";
  output: string;
  error: string | null;
  // Missing as long as a blind comparison has no vote.
  model?: RunModel["model"] & { id: string };
  engine?: LoadReport | null;
  memory?: number | null;
  numbers?: Completion | null;
}

export interface Comparison {
  id: string;
  mode: "raw" | "chat";
  system: string;
  prompt: string;
  settings: SamplingOptions & { context: number };
  blind: boolean;
  hidden: boolean;
  state: "running" | "stopped" | "done";
  vote: string | null;
  created_at: string;
  answers: ComparisonAnswer[];
}

/** What a running comparison is doing. A blind one only says how many answers are ready. */
export interface LiveComparison {
  id: string;
  blind: boolean;
  done: number;
  phase: "loading" | "answering" | null;
  answer: string | null;
}

export interface ComparisonOverview {
  comparisons: (Pick<Comparison, "id" | "mode" | "prompt" | "blind" | "hidden" | "state" | "vote" | "created_at"> & {
    answers: { id: string; state: ComparisonAnswer["state"]; model: string | null }[];
  })[];
  tally: { a: string; b: string; wins_a: number; wins_b: number; ties: number; p_value: number }[];
  longest_won: { won: number; total: number };
}

export interface SamplingOptions {
  max_tokens: number;
  temperature: number;
  top_p: number;
  top_k: number;
  repeat_penalty: number;
  seed: number;
}

export type Grader = "text" | "number" | "output" | "choice";

/** A benchmark as it is stored in a file. docs/BENCHMARK_FORMAT.md describes every part. */
export interface PackData {
  id: string;
  version: string;
  name: string;
  description: string;
  license: string;
  authors?: string[];
  categories: PackDataCategory[];
  items: PackDataItem[];
}

export interface PackDataCategory {
  id: string;
  name: string;
  group: string;
  prefix: string;
  suffix: string;
  stop: string[];
  max_tokens: number;
}

export interface PackDataItem {
  id: string;
  category: string;
  text: string;
  grader: Grader;
  expected: string | number | string[];
}

export interface Draft {
  id: string;
  data: PackData;
  /** What is still missing before it can be published. */
  problem: string | null;
}

export interface DraftOverview {
  id: string;
  name: string;
  version: string | null;
  questions: number;
  updated_at: string;
}

export interface AppSettings {
  theme: "dark" | "light" | "system";
  models_dir: string | null;
  effective_models_dir: string;
  llama_server_path: string | null;
  default_context: number;
  has_hf_token: boolean;
}

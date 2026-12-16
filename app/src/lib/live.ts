// State that the backend pushes: sensors, engine, the running benchmark and downloads.
// Everything else is fetched through React Query, which these events refresh.

import type { QueryClient } from "@tanstack/react-query";
import { useSyncExternalStore } from "react";
import { get, listen, type BackendEvent } from "./api";
import { withMarks, type Mark } from "./marks";
import { go } from "./router";
import type {
  Comparison,
  Download,
  Engine,
  EngineStatus,
  InstallProgress,
  Live,
  LiveComparison,
  Run,
  Sample,
  Status,
} from "./types";

const HISTORY = 600; // ten minutes at one sample per second
const MARKS_EVERY = 150; // milliseconds. Fast models answer many questions per second
const LISTS_EVERY = 3000;

export interface LiveState {
  connected: boolean;
  samples: Sample[];
  engine: EngineStatus | null;
  live: Live | null;
  downloads: Record<string, { done_bytes: number; speed: number; seconds_left: number | null }>;
  installs: Partial<Record<Engine, InstallProgress>>;
  comparison: LiveComparison | null;
  /** Position of the graphics card that models run on. With several cards it isn't always the first. */
  card: number;
}

let state: LiveState = {
  connected: false,
  samples: [],
  engine: null,
  live: null,
  downloads: {},
  installs: {},
  comparison: null,
  card: 0,
};
const listeners = new Set<() => void>();

function set(changes: Partial<LiveState>): void {
  state = { ...state, ...changes };
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** Read one part of the live state. The component only re-renders when that part changes. */
export function useLive<T>(select: (state: LiveState) => T): T {
  return useSyncExternalStore(subscribe, () => select(state));
}

/** The latest reading of that card. Undefined on computers without an NVIDIA card. */
export const currentCard = (s: LiveState): Sample["gpus"][number] | undefined => s.samples.at(-1)?.gpus[s.card];

/** Open the live page for a run that was just started. That page reads the list of runs, so refresh it first. */
export async function goLive(queries: QueryClient): Promise<void> {
  await queries.fetchQuery({ queryKey: ["runs"], queryFn: () => get("/api/runs"), staleTime: 0 });
  go("live");
}

export function startLive(queries: QueryClient): () => void {
  const reload = async () => {
    const [status, samples] = await Promise.all([
      get<Status>("/api/status"),
      get<Sample[]>("/api/hardware/history"),
    ]);
    set({
      engine: status.engine,
      live: status.live,
      comparison: status.comparison,
      samples,
      installs: {
        "llama.cpp": status.runtime.progress ?? undefined,
        pytorch: status.pytorch.progress ?? undefined,
      },
      card: Number(status.hardware.advice.device.split(":")[1] ?? 0),
    });
    await queries.invalidateQueries();
  };
  return listen(
    (event) => receive(event, queries),
    (connected) => {
      set({ connected });
      // Events may have been missed while disconnected, so start again from the full state.
      if (connected) void reload().catch(() => undefined);
    },
  );
}

function receive(event: BackendEvent, queries: QueryClient): void {
  switch (event.type) {
    case "hardware.sample":
      set({ samples: [...state.samples.slice(-HISTORY + 1), event.sample as Sample] });
      break;
    case "engine.changed":
      set({ engine: event.status as EngineStatus });
      break;
    case "run.live":
      set({ live: event.live as Live });
      break;
    case "run.token":
      if (state.live) set({ live: { ...state.live, output: state.live.output + (event.text as string) } });
      break;
    case "run.result": {
      const mark = event as unknown as Mark & { run_id: string };
      if (state.live) {
        set({ live: { ...state.live, done: event.done as number, speed: event.gen_tps as number | null } });
      }
      fresh.set(mark.run_id, [...(fresh.get(mark.run_id) ?? []), mark]);
      later("marks", MARKS_EVERY, () => showMarks(queries));
      later("runs", LISTS_EVERY, () => void queries.invalidateQueries({ queryKey: ["runs"] }));
      break;
    }
    case "comparison.live":
      set({ comparison: event.live as LiveComparison | null });
      break;
    case "comparison.text":
      queries.setQueryData<Comparison>(["comparison", event.id], (old) =>
        old && {
          ...old,
          answers: old.answers.map((a) => (a.id === event.answer ? { ...a, output: a.output + (event.text as string) } : a)),
        },
      );
      break;
    case "comparison.changed":
      void queries.invalidateQueries({ queryKey: ["comparison", event.id] });
      void queries.invalidateQueries({ queryKey: ["comparisons"] });
      break;
    case "run.changed":
    case "run.deleted":
      void queries.invalidateQueries({ queryKey: ["run", event.run_id] });
      void queries.invalidateQueries({ queryKey: ["runs"] });
      void get<Status>("/api/status").then((status) => set({ live: status.live, engine: status.engine }));
      break;
    case "library.changed":
      void queries.invalidateQueries({ queryKey: ["models"] });
      void queries.invalidateQueries({ queryKey: ["endpoints"] });
      break;
    case "download.progress": {
      const { id, done_bytes, speed, seconds_left } = event as unknown as {
        id: string;
        done_bytes: number;
        speed: number;
        seconds_left: number | null;
      };
      set({ downloads: { ...state.downloads, [id]: { done_bytes, speed, seconds_left } } });
      break;
    }
    case "download.changed": {
      const download = event.download as Download | null;
      if (download) {
        const { [download.id]: _finished, ...others } = state.downloads;
        set({ downloads: others });
      }
      void queries.invalidateQueries({ queryKey: ["downloads"] });
      break;
    }
    case "install.progress": {
      const progress = event as unknown as InstallProgress & { engine: Engine };
      set({ installs: { ...state.installs, [progress.engine]: progress.state === "done" ? undefined : progress } });
      if (progress.state === "done") void queries.invalidateQueries({ queryKey: ["status"] });
      break;
    }
  }
}

// -- answers that have just been graded -----------------------------------------------------------------

const fresh = new Map<string, Mark[]>();
const waiting = new Set<string>();

/** Do something after a while, and only once however often it is asked for until then. */
function later(name: string, delay: number, job: () => void): void {
  if (waiting.has(name)) return;
  waiting.add(name);
  setTimeout(() => {
    waiting.delete(name);
    job();
  }, delay);
}

/** Put new marks into the runs on the screen. Fetching a run again for every answer would be far too slow. */
function showMarks(queries: QueryClient): void {
  for (const [runId, marks] of fresh) {
    const queryKey = ["run", runId];
    if (queries.isFetching({ queryKey, exact: true })) {
      later("marks", MARKS_EVERY, () => showMarks(queries)); // or else the older answer would overwrite them
      continue;
    }
    fresh.delete(runId);
    queries.setQueryData<Run>(queryKey, (run) => run && { ...run, models: run.models.map((m) => withMarks(m, marks)) });
  }
}

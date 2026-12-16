// The app's sections, in the order of the navigation, and a small hash router.

import { useSyncExternalStore } from "react";

export const SECTIONS = [
  { path: "overview", label: "Overview" },
  { path: "models", label: "Model Library" },
  { path: "benchmark", label: "Benchmark Lab" },
  { path: "live", label: "Live Testing" },
  { path: "playground", label: "Model Playground" },
  { path: "comparison", label: "Model Comparison" },
  { path: "leaderboard", label: "Leaderboard" },
  { path: "creator", label: "Benchmark Creator" },
  { path: "history", label: "Evaluation History" },
  { path: "hardware", label: "Hardware Monitor" },
  { path: "reports", label: "Reports" },
  { path: "settings", label: "Settings" },
] as const;

export function go(path: string): void {
  location.hash = `#/${path}`;
}

function current(): string {
  return location.hash.replace(/^#\/?/, "") || "overview";
}

function subscribe(listener: () => void): () => void {
  addEventListener("hashchange", listener);
  return () => removeEventListener("hashchange", listener);
}

/** The current address split at slashes, for example ["history", "run_ab12"]. */
export function useRoute(): string[] {
  return useSyncExternalStore(subscribe, current).split("/");
}

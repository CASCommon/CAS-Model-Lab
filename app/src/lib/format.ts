// Numbers and dates as people read them.

import type { RunState, Variant } from "./types";

const GIB = 1024 ** 3;

/** File sizes, in the decimal units that download pages and drives use. */
export function fileSize(bytes: number | null | undefined): string {
  if (bytes == null) return "unknown";
  if (bytes >= 1e12) return `${(bytes / 1e12).toFixed(1)} TB`;
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  if (bytes >= 1e6) return `${Math.round(bytes / 1e6)} MB`;
  return `${Math.max(1, Math.round(bytes / 1e3))} KB`;
}

/** Memory, in the binary units that graphics cards are sold by: 32 GB means 32 × 1024³. */
export function memory(bytes: number | null | undefined, digits = 1): string {
  if (bytes == null) return "unknown";
  const value = bytes / GIB;
  return `${value >= 100 || Number.isInteger(value) ? Math.round(value) : value.toFixed(digits)} GB`;
}

export function parameters(count: number | null | undefined): string {
  if (count == null) return "unknown";
  if (count >= 1e9) return `${(count / 1e9).toFixed(count >= 1e11 ? 0 : 1)}B`;
  return `${Math.round(count / 1e6)}M`;
}

export function tokens(count: number | null | undefined): string {
  return count == null ? "unknown" : count.toLocaleString("en-US");
}

export function speed(value: number | null | undefined): string {
  if (value == null) return "not measured";
  return `${value >= 100 ? Math.round(value) : value.toFixed(1)} tokens/s`;
}

export function percent(rate: number | null | undefined): string {
  return rate == null ? "none" : `${Math.round(rate * 100)}%`;
}

export function duration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${s % 60} s`;
  return `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`;
}

export function milliseconds(value: number | null | undefined): string {
  if (value == null) return "not measured";
  if (value >= 60_000) return duration(value / 1000);
  return value >= 1000 ? `${(value / 1000).toFixed(1)} s` : `${Math.round(value)} ms`;
}

export function when(iso: string): string {
  const date = new Date(iso);
  const sameDay = date.toDateString() === new Date().toDateString();
  const time = date.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  return sameDay ? `Today, ${time}` : `${date.toLocaleDateString([], { month: "short", day: "numeric", year: "numeric" })}, ${time}`;
}

export const variantLabel: Record<Variant, string> = { base: "Base", instruct: "Instruct", unknown: "Unknown" };

export const stateLabel: Record<RunState, string> = {
  queued: "Waiting in line",
  running: "Running",
  paused: "Paused",
  interrupted: "Interrupted",
  cancelled: "Cancelled",
  failed: "Failed",
  done: "Finished",
};

export function pValue(p: number): string {
  return p < 0.001 ? "less than 0.001" : p.toFixed(p < 0.1 ? 3 : 2);
}

export function joinNames(names: string[]): string {
  return names.length < 2 ? (names[0] ?? "") : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`;
}

/** Where a model ran, from the device its engine reports. Servers don't say. */
export function deviceName(device: string | number | null | undefined): string {
  if (device == null) return "on a server";
  return device === "cpu" ? "on the processor" : "on the graphics card";
}

/** Two files of the same model differ only in precision, so show it when names repeat. */
export function modelTitle(model: { name: string; quantization: string | null }, all: { name: string }[]): string {
  return all.filter((m) => m.name === model.name).length > 1 && model.quantization
    ? `${model.name} ${model.quantization}`
    : model.name;
}

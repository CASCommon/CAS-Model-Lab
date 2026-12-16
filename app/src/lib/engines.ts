// Which engine a model needs, and whether this computer has it.

import type { Engine, Model, Status } from "./types";

const ENGINE_OF: Record<Model["format"], Engine | null> = { gguf: "llama.cpp", safetensors: "pytorch", remote: null };

export const needs = (model: Pick<Model, "format">, engine: Engine): boolean => ENGINE_OF[model.format] === engine;

/** The engines that these models need and that aren't installed yet. */
export function missingEngines(
  models: Pick<Model, "format">[],
  status: { runtime: Pick<Status["runtime"], "installed">; pytorch: Pick<Status["pytorch"], "origin"> } | undefined,
): Engine[] {
  if (!status) return [];
  const missing: Engine[] = [];
  if (!status.runtime.installed) missing.push("llama.cpp");
  if (!status.pytorch.origin) missing.push("pytorch");
  return missing.filter((engine) => models.some((model) => needs(model, engine)));
}

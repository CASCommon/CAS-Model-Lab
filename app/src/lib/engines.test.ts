import { expect, test } from "vitest";
import { missingEngines } from "./engines";

const gguf = { format: "gguf" } as const;
const weights = { format: "safetensors" } as const;
const remote = { format: "remote" } as const;
const computer = (llama: boolean, pytorch: "environment" | "installed" | null) => ({
  runtime: { installed: llama },
  pytorch: { origin: pytorch },
});

test("only what the chosen models need counts as missing", () => {
  expect(missingEngines([gguf, weights], computer(false, null))).toEqual(["llama.cpp", "pytorch"]);
  expect(missingEngines([weights, weights], computer(true, null))).toEqual(["pytorch"]);
  expect(missingEngines([gguf], computer(true, null))).toEqual([]);
  expect(missingEngines([weights], computer(false, "installed"))).toEqual([]);
  expect(missingEngines([weights], computer(false, "environment"))).toEqual([]);
  expect(missingEngines([remote], computer(false, null))).toEqual([]);
  expect(missingEngines([], computer(false, null))).toEqual([]);
  expect(missingEngines([gguf], undefined)).toEqual([]); // not known yet
});

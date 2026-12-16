// How a model writes: the settings that the playground and the comparison share, and what came out in numbers.

import type { ReactNode } from "react";
import { memory, milliseconds, speed, tokens } from "../lib/format";
import type { Completion, SamplingOptions } from "../lib/types";
import { Field, TextInput } from "./ui";

export const START: SamplingOptions = {
  max_tokens: 256,
  temperature: 0.7,
  top_p: 0.95,
  top_k: 40,
  repeat_penalty: 1,
  seed: 0,
};

export function SamplingFields({ value, onChange }: { value: SamplingOptions; onChange: (value: SamplingOptions) => void }) {
  const input = (label: string, key: keyof SamplingOptions, min: number, max: number, step: number, hint?: ReactNode) => (
    <Field label={label} hint={hint}>
      {(id) => (
        <TextInput
          id={id}
          type="number"
          min={min}
          max={max}
          step={step}
          value={value[key]}
          onChange={(e) => onChange({ ...value, [key]: Number(e.target.value) })}
        />
      )}
    </Field>
  );
  return (
    <>
      {input("Temperature", "temperature", 0, 5, 0.1, "0 always takes the most likely token.")}
      {input("Longest answer, in tokens", "max_tokens", 1, 32768, 1)}
      <div className="field-pair">
        {input("Top-p", "top_p", 0.01, 1, 0.01)}
        {input("Top-k", "top_k", 0, 1000, 1)}
      </div>
      <div className="field-pair">
        {input("Repeat penalty", "repeat_penalty", 0.5, 3, 0.05)}
        {input("Seed", "seed", 0, 2147483647, 1)}
      </div>
    </>
  );
}

export function Numbers({ value, used }: { value: Completion | null; used?: number | null }) {
  if (!value) return null;
  return (
    <p className="numbers">
      {[
        value.completion_tokens !== null && `${tokens(value.completion_tokens)} tokens`,
        value.gen_tps !== null && speed(value.gen_tps),
        value.ttft_ms !== null && `first token after ${milliseconds(value.ttft_ms)}`,
        used && `${memory(used)} of memory`,
        value.finish === "length" && "reached the length limit",
        value.finish === "cancelled" && "stopped by you",
      ]
        .filter(Boolean)
        .join(", ")}
    </p>
  );
}

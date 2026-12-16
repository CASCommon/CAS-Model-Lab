// What the benchmark editor does with the data of a pack. The backend checks all of it again when it is published.

import type { Grader, PackData, PackDataCategory, PackDataItem } from "./types";

export const GRADER_LABELS: Record<Grader, string> = {
  text: "Short answer",
  number: "Number",
  choice: "Multiple choice",
  output: "Exact output",
};

export const GRADER_HINTS: Record<Grader, string> = {
  text: "Right if the first line is the answer or starts with it. Separate several accepted answers with |.",
  number: "The number after “the answer is” counts, or the last one in the answer.",
  choice: "Write the options below the question, one per line, for example “A. Mars”.",
  output: "Has to match exactly, apart from the amount of space. Meant for what a program prints.",
};

/** Where an answer ends. Other texts can be set in the file. */
export const STOPS: { label: string; stop: string[] }[] = [
  { label: "At the end of the line", stop: ["\n"] },
  { label: "At an empty line", stop: ["\n\n"] },
  { label: "Only at the length limit", stop: [] },
];

export const NEW_CATEGORY = { prefix: "Question: ", suffix: "\nAnswer:", stop: ["\n"], max_tokens: 32 };

/** The exact text that a model gets. The same as `Item.prompt` in pack.py. */
export function promptOf(category: PackDataCategory | undefined, text: string): [string, string, string] {
  return [category?.prefix ?? "", text, category?.suffix ?? ""];
}

/** The expected answer as one line that can be edited. */
export function expectedText(item: PackDataItem): string {
  return Array.isArray(item.expected) ? item.expected.join(" | ") : String(item.expected ?? "");
}

/** The line that was edited, in the form that the way of checking needs. */
export function expectedFrom(grader: Grader, line: string): PackDataItem["expected"] {
  if (grader === "text") return line.split("|").map((part) => part.trim()).filter(Boolean);
  if (grader === "number") {
    const value = Number(line.replaceAll(",", "").trim());
    return line.trim() === "" || Number.isNaN(value) ? line : value;
  }
  return grader === "choice" ? line.trim().toUpperCase() : line;
}

/** An id that nothing in the list has yet, such as “math-0007”. */
export function freeId(stem: string, taken: { id: string }[], digits: number): string {
  const ids = new Set(taken.map((t) => t.id));
  for (let n = taken.length + 1; ; n++) {
    const id = `${stem}-${String(n).padStart(digits, "0")}`;
    if (!ids.has(id)) return id;
  }
}

export function newItem(data: PackData, like?: PackDataItem): PackDataItem {
  const category = like?.category ?? data.categories[0]?.id ?? "";
  return {
    id: freeId(category || "question", data.items, 4),
    category,
    text: "",
    grader: like?.grader ?? "text",
    expected: like?.grader && like.grader !== "text" ? "" : [],
  };
}

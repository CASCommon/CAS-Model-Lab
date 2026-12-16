// Reading the marks of a run. Each model has one character per question: 1 right, 0 wrong, e no answer because of an
// error, - not asked yet. The backend explains them in report.py.

import type { Run } from "./types";

/** A column of the answer strips holds the questions from `start` up to, but not including, `end`. */
export interface Column {
  start: number;
  end: number;
}

export function columnsOf(questions: Pick<Run["questions"], "groups" | "per_column">): { name: string; columns: Column[] }[] {
  let start = 0;
  return questions.groups.map(({ name, count }) => {
    const last = start + count;
    const columns: Column[] = [];
    for (; start < last; start += questions.per_column) {
      columns.push({ start, end: Math.min(start + questions.per_column, last) });
    }
    start = last;
    return { name, columns };
  });
}

export function tally(marks: string, start = 0, end = marks.length): { right: number; asked: number; errors: number } {
  let right = 0;
  let wrong = 0;
  let errors = 0;
  for (let i = start; i < end; i++) {
    const mark = marks[i];
    if (mark === "1") right++;
    else if (mark === "0") wrong++;
    else if (mark === "e") errors++;
  }
  return { right, asked: right + wrong, errors };
}

/**
 * The next question worth reading after `from`: one on which the models disagree or, with a single model, one that it
 * got wrong. Starts again at the beginning. Null if there is none.
 */
export function nextTelling(all: string[], from: number): number | null {
  const count = all[0]?.length ?? 0;
  for (let step = 1; step <= count; step++) {
    const index = (from + step) % count;
    const marks = all.map((m) => m[index]!);
    if (marks.some((m) => m === "0" || m === "e") && (marks.length === 1 || new Set(marks).size > 1)) return index;
  }
  return null;
}

/** An answer that has just been graded. `passed` is null if there was an error. */
export interface Mark {
  run_model_id: string;
  index: number;
  passed: boolean | null;
}

export function withMarks<T extends { id: string; marks: string }>(model: T, marks: Mark[]): T {
  const own = marks.filter((m) => m.run_model_id === model.id);
  if (own.length === 0) return model;
  const all = model.marks.split("");
  for (const { index, passed } of own) all[index] = passed === null ? "e" : passed ? "1" : "0";
  return { ...model, marks: all.join("") };
}

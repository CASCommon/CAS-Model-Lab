// How many questions of a benchmark a run can use.

import type { Pack } from "./types";

export interface Size {
  /** Questions per category. Null for all of them. */
  perCategory: number | null;
  questions: number;
}

// Round numbers, so that people end up with the same samples and can compare their results.
const STEPS = [1, 2, 3, 5, 10, 20, 50, 100, 250, 500, 1000];

export function questionsFor(pack: Pick<Pack, "categories">, perCategory: number | null): number {
  return pack.categories.reduce((sum, c) => sum + Math.min(c.items, perCategory ?? Infinity), 0);
}

/** A few samples that are clearly smaller than the whole benchmark, and then all of it. */
export function sizesOf(pack: Pick<Pack, "categories" | "items">): Size[] {
  const sizes: Size[] = [];
  for (const target of pack.items < 100 ? [20] : [50, 250, 1000]) {
    const distance = (n: number) => Math.abs(questionsFor(pack, n) - target);
    const perCategory = STEPS.reduce((best, n) => (distance(n) < distance(best) ? n : best));
    const questions = questionsFor(pack, perCategory);
    if (questions <= pack.items / 2 && !sizes.some((s) => s.questions === questions)) sizes.push({ perCategory, questions });
  }
  return [...sizes, { perCategory: null, questions: pack.items }];
}

/** Half the width of the 95% range around a score near 50%, in percentage points. It is smaller near 0 and 100%. */
export function marginOf(questions: number): number {
  return Math.max(1, Math.round(98 / Math.sqrt(questions)));
}

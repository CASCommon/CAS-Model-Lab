import { expect, test } from "vitest";
import { marginOf, questionsFor, sizesOf } from "./sizes";

const pack = (...counts: number[]) => ({
  items: counts.reduce((a, b) => a + b, 0),
  categories: counts.map((items, i) => ({ id: `c${i}`, name: "", group: "", items })),
});

test("samples are round numbers per category and clearly smaller than the whole", () => {
  expect(sizesOf(pack(10, 10, 10, 10, 10, 10))).toEqual([
    { perCategory: 3, questions: 18 },
    { perCategory: null, questions: 60 },
  ]);
  expect(sizesOf(pack(1319)).map((s) => s.questions)).toEqual([50, 250, 1319]);
  const mmlu = pack(...Array.from({ length: 57 }, () => 246));
  expect(sizesOf(mmlu)).toEqual([
    { perCategory: 1, questions: 57 },
    { perCategory: 5, questions: 285 },
    { perCategory: 20, questions: 1140 },
    { perCategory: null, questions: 14022 },
  ]);
});

test("tiny benchmarks are always used as a whole", () => {
  expect(sizesOf(pack(3))).toEqual([{ perCategory: null, questions: 3 }]);
});

test("small categories give what they have", () => {
  expect(questionsFor(pack(2, 100), 5)).toBe(7);
});

test("margins", () => {
  expect([60, 285, 1140, 14042].map(marginOf)).toEqual([13, 6, 3, 1]);
});

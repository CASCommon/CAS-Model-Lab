import { describe, expect, test } from "vitest";
import { columnsOf, nextTelling, tally, withMarks } from "./marks";

test("a short run has one column per question", () => {
  const groups = columnsOf({ groups: [{ name: "A", count: 2 }, { name: "B", count: 1 }], per_column: 1 });
  expect(groups.map((g) => g.columns)).toEqual([
    [{ start: 0, end: 1 }, { start: 1, end: 2 }],
    [{ start: 2, end: 3 }],
  ]);
});

test("columns of a long run never mix two groups", () => {
  const groups = columnsOf({ groups: [{ name: "A", count: 7 }, { name: "B", count: 4 }], per_column: 3 });
  expect(groups[0]!.columns).toEqual([{ start: 0, end: 3 }, { start: 3, end: 6 }, { start: 6, end: 7 }]);
  expect(groups[1]!.columns).toEqual([{ start: 7, end: 10 }, { start: 10, end: 11 }]);
});

test("errors and open questions don't count as wrong", () => {
  expect(tally("1101e-")).toEqual({ right: 3, asked: 4, errors: 1 });
  expect(tally("1101e-", 3, 6)).toEqual({ right: 1, asked: 1, errors: 1 });
});

describe("the next question worth reading", () => {
  test("is one on which the models disagree", () => {
    expect(nextTelling(["1101", "1100"], 0)).toBe(3);
    expect(nextTelling(["0111", "1111"], 2)).toBe(0); // starts again at the beginning
    expect(nextTelling(["1001", "1001"], 0)).toBeNull();
  });

  test("is a wrong answer when there is only one model", () => {
    expect(nextTelling(["1101"], 0)).toBe(2);
    expect(nextTelling(["1111"], 0)).toBeNull();
  });

  test("is never one that is still open for everybody", () => {
    expect(nextTelling(["1---", "1---"], 0)).toBeNull();
  });
});

test("new marks only change their own model", () => {
  const marks = [{ run_model_id: "a", index: 1, passed: true }, { run_model_id: "a", index: 2, passed: null }];
  expect(withMarks({ id: "a", marks: "0---" }, marks).marks).toBe("01e-");
  const other = { id: "b", marks: "0---" };
  expect(withMarks(other, marks)).toBe(other);
});

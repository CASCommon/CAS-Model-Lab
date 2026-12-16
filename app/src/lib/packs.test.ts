import { expect, test } from "vitest";
import { expectedFrom, expectedText, freeId, newItem, NEW_CATEGORY } from "./packs";
import type { PackData, PackDataItem } from "./types";

const item = (grader: PackDataItem["grader"], expected: PackDataItem["expected"]): PackDataItem => ({
  id: "q", category: "c", text: "?", grader, expected,
});

test("expected answers survive the way through the text field", () => {
  for (const one of [item("text", ["Red Sea", "The Red Sea"]), item("number", -2.5), item("choice", "B"), item("output", "[1, 2]")]) {
    expect(expectedFrom(one.grader, expectedText(one))).toEqual(one.expected);
  }
});

test("a half-typed number stays as it is, so that the backend can say what is wrong", () => {
  expect(expectedFrom("number", "-")).toBe("-");
  expect(expectedFrom("number", "")).toBe("");
  expect(expectedFrom("number", "1,250")).toBe(1250);
});

test("new ids are never taken", () => {
  expect(freeId("math", [{ id: "math-0002" }], 4)).toBe("math-0003");
  expect(freeId("math", [], 4)).toBe("math-0001");
});

test("a new question is like the one before", () => {
  const data = { categories: [{ id: "c", name: "C", group: "G", ...NEW_CATEGORY }], items: [item("choice", "B")] } as unknown as PackData;
  expect(newItem(data, data.items[0])).toMatchObject({ category: "c", grader: "choice", expected: "", text: "" });
  expect(newItem(data)).toMatchObject({ category: "c", grader: "text", expected: [] });
});

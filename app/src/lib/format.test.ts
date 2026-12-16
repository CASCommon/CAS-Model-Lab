import { describe, expect, test } from "vitest";
import { deviceName, duration, fileSize, joinNames, memory, milliseconds, modelTitle, parameters, pValue, speed } from "./format";

describe("units", () => {
  test("file sizes are decimal and memory is binary, as on the box", () => {
    expect(fileSize(6_168_000_000)).toBe("6.2 GB");
    expect(fileSize(269_060_552)).toBe("269 MB");
    expect(fileSize(null)).toBe("unknown");
    expect(memory(32 * 1024 ** 3)).toBe("32 GB");
    expect(memory(5.73 * 1024 ** 3)).toBe("5.7 GB");
  });

  test("other numbers", () => {
    expect(parameters(3_075_098_624)).toBe("3.1B");
    expect(parameters(134_515_008)).toBe("135M");
    expect(speed(5.34)).toBe("5.3 tokens/s");
    expect(speed(412.7)).toBe("413 tokens/s");
    expect(speed(null)).toBe("not measured");
    expect(duration(59.6)).toBe("1 min 0 s");
    expect(duration(3720)).toBe("1 h 2 min");
    expect(milliseconds(90_500)).toBe("1 min 31 s");
    expect(pValue(0.0004)).toBe("less than 0.001");
    expect(pValue(0.0213)).toBe("0.021");
    expect(joinNames(["A", "B", "C"])).toBe("A, B and C");
  });
});

test("where a model ran", () => {
  expect(["cuda:0", "vulkan", "cpu", undefined].map(deviceName)).toEqual([
    "on the graphics card",
    "on the graphics card",
    "on the processor",
    "on a server",
  ]);
});

test("precision is added to a name only when the same model appears twice", () => {
  const q4 = { name: "Qwen3", quantization: "Q4_K_M" };
  expect(modelTitle(q4, [q4, { name: "SmolLM3" }])).toBe("Qwen3");
  expect(modelTitle(q4, [q4, { name: "Qwen3" }])).toBe("Qwen3 Q4_K_M");
});

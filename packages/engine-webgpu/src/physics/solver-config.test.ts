import { describe, expect, it } from "vitest";
import { velocityRetentionForDampingRate } from "./webgpu-solver.js";

describe("solver damping semantics", () => {
  it("preserves momentum when damping is disabled", () => {
    expect(velocityRetentionForDampingRate(0)).toBe(1);
    expect(velocityRetentionForDampingRate(0.25)).toBeCloseTo(0.75);
    expect(velocityRetentionForDampingRate(2)).toBe(0);
  });
});

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterAll, describe, expect, it } from "vitest";
import { evaluateNedoEnergy, makeBodyPlaneCollider } from "./energy.js";
import { buildPhysicsModel } from "./model.js";
import { runNedoOptimizerIteration } from "./optimizer.js";
import { parseNedoWeightsBinary } from "./weights.js";

interface Fixture {
  tolerance: { max_abs_diff: number };
  mesh: {
    rest: number[][];
    faces: number[][];
    pinned: boolean[];
    candidate: number[][];
    inertial: number[][];
    current: number[][];
  };
  stitches?: {
    indices: number[][];
    ratios: number[];
    stiffness: number;
  };
  body_plane?: {
    y: number;
    normal: [number, number, number];
  };
  graph: { neighbors: number[]; row_ptr: number[] };
  energy: {
    total: number;
    terms: Record<string, number>;
    gradient: number[][];
  };
  optimizer_iteration: {
    features: number[][][];
    direction: number[][];
    scale_controller: number[][][];
    update_delta: number[][][];
    next_last_gradient: number[][][];
    next_last_update: number[][][];
    next_log_scale: number[][][];
  };
}

function workspacePath(rel: string): string {
  return resolve(import.meta.dirname, "../../../..", rel);
}

function loadFixture(rel: string): Fixture {
  return JSON.parse(readFileSync(workspacePath(rel), "utf8")) as Fixture;
}

function flat(rows: number[][]): Float32Array {
  return new Float32Array(rows.flat());
}

function flatU32(rows: number[][]): Uint32Array {
  return new Uint32Array(rows.flat());
}

function maxAbsDiff(actual: ArrayLike<number>, expected: ArrayLike<number>): number {
  let max = 0;
  for (let i = 0; i < expected.length; i++) {
    max = Math.max(max, Math.abs((actual[i] ?? 0) - expected[i]!));
  }
  return max;
}

function flattenNested(value: unknown): number[] {
  if (Array.isArray(value)) return value.flatMap((entry) => flattenNested(entry));
  return [value as number];
}

function runFixture(rel: string, weightFormat: "fp32" | "fp16") {
  const fixture = loadFixture(rel);
  const vertexCount = fixture.mesh.rest.length;
  const model = buildPhysicsModel(flat(fixture.mesh.rest), flatU32(fixture.mesh.faces), {
    pinned: fixture.mesh.pinned.map((v) => (v ? 1 : 0)),
    stitches: fixture.stitches
      ? {
          indices: new Int32Array(fixture.stitches.indices.flat()),
          ratios: new Float32Array(fixture.stitches.ratios),
          stiffness: fixture.stitches.stiffness,
        }
      : undefined,
  });

  const energy = evaluateNedoEnergy(
    model,
    flat(fixture.mesh.candidate),
    flat(fixture.mesh.inertial),
    flat(fixture.mesh.current),
    fixture.body_plane
      ? makeBodyPlaneCollider(fixture.body_plane.y, fixture.body_plane.normal)
      : undefined,
  );

  const weightsPath =
    weightFormat === "fp32"
      ? "assets/weights/nedo-2026-12-05.fp32.bin"
      : "assets/weights/nedo-2026-12-05.fp16.bin";
  const weights = parseNedoWeightsBinary(readFileSync(workspacePath(weightsPath)), weightFormat);
  const optimizer = runNedoOptimizerIteration(model, weights, energy.gradient);

  const expectedGradient = flat(fixture.energy.gradient);
  const diffs = {
    energy_total: Math.abs(energy.total - fixture.energy.total),
    energy_gradient: maxAbsDiff(energy.gradient, expectedGradient),
    features: maxAbsDiff(optimizer.features, flattenNested(fixture.optimizer_iteration.features)),
    direction: maxAbsDiff(optimizer.direction, flattenNested(fixture.optimizer_iteration.direction)),
    scale_controller: maxAbsDiff(
      optimizer.scaleController,
      flattenNested(fixture.optimizer_iteration.scale_controller),
    ),
    update_delta: maxAbsDiff(
      optimizer.updateDelta,
      flattenNested(fixture.optimizer_iteration.update_delta),
    ),
    next_last_gradient: maxAbsDiff(
      optimizer.nextLastGradient,
      flattenNested(fixture.optimizer_iteration.next_last_gradient),
    ),
    next_last_update: maxAbsDiff(
      optimizer.nextLastUpdate,
      flattenNested(fixture.optimizer_iteration.next_last_update),
    ),
    next_log_scale: maxAbsDiff(
      optimizer.nextLogScale,
      flattenNested(fixture.optimizer_iteration.next_log_scale),
    ),
  };

  return { fixture, model, energy, optimizer, diffs, vertexCount };
}

const parityReport: Record<string, unknown> = {};

afterAll(() => {
  const artifactDir = resolve(import.meta.dirname, "../../artifacts");
  mkdirSync(artifactDir, { recursive: true });
  writeFileSync(
    resolve(artifactDir, "nedo-parity-results.json"),
    JSON.stringify(parityReport, null, 2) + "\n",
  );
});

describe("NeDO CPU FP32 mirror parity fixtures", () => {
  it.each([
    "tests/physics-bench/nedo-parity-fixture.json",
    "tests/physics-bench/nedo-stitch-contact-fixture.json",
  ])("matches energy and one optimizer iteration for %s", (rel) => {
    const result = runFixture(rel, "fp32");
    const tolerance = result.fixture.tolerance.max_abs_diff;

    expect(Array.from(result.model.graph.rowPtr)).toEqual(result.fixture.graph.row_ptr);
    expect(Array.from(result.model.graph.neighbors)).toEqual(result.fixture.graph.neighbors);
    expect(result.diffs.energy_total).toBeLessThan(tolerance);
    for (const [term, expected] of Object.entries(result.fixture.energy.terms)) {
      expect(Math.abs((result.energy.terms[term] ?? 0) - expected)).toBeLessThan(tolerance);
    }
    for (const [name, diff] of Object.entries(result.diffs)) {
      expect(diff, `${rel} ${name} max_abs_diff`).toBeLessThan(tolerance);
    }
    parityReport[`${rel}:fp32`] = result.diffs;
    console.log(`${rel} fp32 exact max_abs_diff ${JSON.stringify(result.diffs)}`);
  });

  it.each([
    "tests/physics-bench/nedo-parity-fixture.json",
    "tests/physics-bench/nedo-stitch-contact-fixture.json",
  ])("keeps FP16-on-wire decoded applied updates within fixture tolerance for %s", (rel) => {
    const result = runFixture(rel, "fp16");
    const tolerance = result.fixture.tolerance.max_abs_diff;
    const fp16OutputComparisons = [
      "energy_total",
      "energy_gradient",
      "features",
      "update_delta",
      "next_last_gradient",
      "next_last_update",
    ];
    for (const name of fp16OutputComparisons) {
      expect(
        result.diffs[name as keyof typeof result.diffs],
        `${rel} fp16 ${name} max_abs_diff`,
      ).toBeLessThan(tolerance);
    }
    // Direction/controller/log-scale are pre-scale diagnostics inside the
    // 96-wide MLP. FP16 wire quantization shifts those diagnostics by a few
    // milli-units, while the physically applied update/history outputs remain
    // below the FP32 fixture tolerance. FP32 strict parity is asserted above.
    expect(result.diffs.direction).toBeLessThan(0.006);
    parityReport[`${rel}:fp16`] = {
      ...result.diffs,
      direction_note:
        "fp16 wire quantization diagnostic; strict fixture parity uses fp32 reference weights",
    };
    console.log(`${rel} fp16 exact max_abs_diff ${JSON.stringify(result.diffs)}`);
  });
});

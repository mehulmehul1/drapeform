import { readFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  AnnyPhenotypeSchema,
  BodyPackManifestSchema,
  DfgManifestSchema,
} from "./index.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const fixturesDir = resolve(__dirname, "../fixtures");

function loadFixture(filename: string): unknown {
  const raw = readFileSync(resolve(fixturesDir, filename), "utf8");
  return JSON.parse(raw);
}

describe("@drapeform/schema golden fixtures", () => {
  it("validates valid-bikini-dfg.json", () => {
    const data = loadFixture("valid-bikini-dfg.json");
    const parsed = DfgManifestSchema.parse(data);
    expect(parsed.schema_version).toBe("1.0.1");
    expect(parsed.nedo.param_count).toBe(113574);
    expect(parsed.garment_id).toBe("printful-high-waisted-bikini-eu");
    expect(parsed.panels).toHaveLength(4);
    expect(parsed.seams).toHaveLength(7);
    expect(parsed.buffers.stitch_count).toBe(200);
  });

  it("validates valid-body-pack.json", () => {
    const data = loadFixture("valid-body-pack.json");
    const parsed = BodyPackManifestSchema.parse(data);
    expect(parsed.schema_version).toBe("1.0.1");
    expect(parsed.pack_id).toBe("anny-female-who-v1");
    expect(parsed.curated_bodies).toHaveLength(7);
    expect(parsed.topology.unified_topology).toBe(true);
    expect(parsed.curated_bodies[0]?.local_changes?.["measure-bust-circ-incr"]).toBe(-0.25);
  });

  it("enforces strictly 6 ANNY macro phenotype axes", () => {
    const bad = AnnyPhenotypeSchema.safeParse({
      gender: 1.0,
      age: 0.5,
      muscle: 0.5,
      weight: 0.5,
      height: 0.5,
      proportions: 0.5,
      cupsize: 0.5,
    });
    expect(bad.success).toBe(false);
  });

  it("rejects invalid-missing-seam.json", () => {
    const data = loadFixture("invalid-missing-seam.json");
    const res = DfgManifestSchema.safeParse(data);
    expect(res.success).toBe(false);
    if (!res.success) {
      expect(res.error.issues.some((i) => i.path.includes("seams"))).toBe(true);
    }
  });
});

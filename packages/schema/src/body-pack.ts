import { z } from "zod";
import {
  CoordinateSystemSchema,
  SchemaVersionSchema,
  SizeCodeSchema,
} from "./dfg.js";

export const MeasurementLoopIdSchema = z.enum([
  "bust",
  "underbust",
  "waist",
  "high_hip",
  "low_hip",
  "torso_length",
  "shoulder_width",
  "height",
]);
export type MeasurementLoopId = z.infer<typeof MeasurementLoopIdSchema>;

export const CuratedSlotIdSchema = z.enum([
  "xs_petite",
  "s_athletic",
  "m_balanced",
  "l_hourglass",
  "xl_curvy",
  "2xl_plus",
  "3xl_curvy",
]);
export type CuratedSlotId = z.infer<typeof CuratedSlotIdSchema>;

export const AnnyPhenotypeSchema = z
  .object({
  gender: z.number().min(0).max(1),
  age: z.number().min(0).max(1),
  muscle: z.number().min(0).max(1),
  weight: z.number().min(0).max(1),
  height: z.number().min(0).max(1),
  proportions: z.number().min(0).max(1),
  })
  .strict();
export type AnnyPhenotype = z.infer<typeof AnnyPhenotypeSchema>;

export const AnnyLocalChangesSchema = z.record(
  z.string().min(1),
  z.number().min(-1).max(1),
);
export type AnnyLocalChanges = z.infer<typeof AnnyLocalChangesSchema>;

export const MeasurementLoopSchema = z
  .object({
    loop_id: MeasurementLoopIdSchema,
    vertex_ring: z.array(z.number().int().nonnegative()).min(3),
    who_min_cm: z.number().positive(),
    who_max_cm: z.number().positive(),
  })
  .superRefine((loop, ctx) => {
    if (loop.who_max_cm <= loop.who_min_cm) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ["who_max_cm"],
        message: "who_max_cm must be strictly greater than who_min_cm",
      });
    }
  });

export const Tier1MeasurementMlpSchema = z.object({
  weights_uri: z.string().min(1),
  quantization: z.enum(["fp16", "fp32"]),
  input_features: z.array(z.string().min(1)).min(1),
  hidden_dims: z.array(z.number().int().positive()).min(1),
  output_phenotype_dim: z.number().int().positive(),
});

export const CuratedBodySlotSchema = z.object({
  slot_id: CuratedSlotIdSchema,
  label: z.string().min(1),
  size_code: SizeCodeSchema,
  anny_phenotype: AnnyPhenotypeSchema,
  local_changes: AnnyLocalChangesSchema.optional(),
  measurements_cm: z.object({
    height: z.number().positive(),
    bust: z.number().positive(),
    underbust: z.number().positive(),
    waist: z.number().positive(),
    low_hip: z.number().positive(),
  }),
  mesh_bin_uri: z.string().min(1),
  bvh_bin_uri: z.string().min(1),
});

export const BodyPackManifestSchema = z
  .object({
    schema_version: SchemaVersionSchema,
    pack_id: z.string().regex(/^[a-z0-9][a-z0-9_-]*$/),
    engine: z.literal("naver_anny"),
    engine_version: z.string().min(1),
    license: z.literal("Apache-2.0"),
    coordinate_system: CoordinateSystemSchema,
    topology: z.object({
      unified_topology: z.literal(true),
      vertex_count: z.number().int().positive(),
      face_count: z.number().int().positive(),
      topology_sha256: z.string().regex(/^[a-f0-9]{64}$/),
    }),
    measurement_loops: z.array(MeasurementLoopSchema).min(1),
    tier1_mlp: Tier1MeasurementMlpSchema,
    curated_bodies: z.array(CuratedBodySlotSchema).min(6).max(8),
  })
  .superRefine((pack, ctx) => {
    for (const [idx, loop] of pack.measurement_loops.entries()) {
      for (const vIdx of loop.vertex_ring) {
        if (vIdx >= pack.topology.vertex_count) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            path: ["measurement_loops", idx, "vertex_ring"],
            message: `Measurement loop '${loop.loop_id}' references vertex ${vIdx} >= topology.vertex_count (${pack.topology.vertex_count})`,
          });
          break;
        }
      }
    }

    const slotIds = new Set<string>();
    for (const [idx, body] of pack.curated_bodies.entries()) {
      if (slotIds.has(body.slot_id)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ["curated_bodies", idx, "slot_id"],
          message: `Duplicate curated body slot_id '${body.slot_id}'`,
        });
      }
      slotIds.add(body.slot_id);
    }
  });

export type BodyPackManifest = z.infer<typeof BodyPackManifestSchema>;

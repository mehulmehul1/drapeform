import { z } from "zod";

export const SchemaVersionSchema = z.literal("1.0.1");

export const SizeCodeSchema = z.enum([
  "XS",
  "S",
  "M",
  "L",
  "XL",
  "2XL",
  "3XL",
]);
export type SizeCode = z.infer<typeof SizeCodeSchema>;

export const PodProviderSchema = z.enum(["printful", "printify", "custom"]);
export type PodProvider = z.infer<typeof PodProviderSchema>;

export const PodTrackSchema = z.enum([
  "0A_aop_cut_and_sew",
  "0B_dtg_parametric",
]);
export type PodTrack = z.infer<typeof PodTrackSchema>;

export const CoordinateSystemSchema = z.object({
  units: z.literal("meters"),
  up_axis: z.literal("+Y"),
  forward_axis: z.literal("+Z"),
  handedness: z.literal("right"),
});
export type CoordinateSystem = z.infer<typeof CoordinateSystemSchema>;

export const FabricPresetIdSchema = z.enum([
  "eu_rpet_230",
  "us_poly_290",
  "dtg_cotton_180",
]);
export type FabricPresetId = z.infer<typeof FabricPresetIdSchema>;

export const StitchTypeSchema = z.enum([
  "zigzag_elastic",
  "coverstitch",
  "flatlock",
  "lockstitch",
]);
export type StitchType = z.infer<typeof StitchTypeSchema>;

export const FabricPhysicsSchema = z.object({
  density_kg_m2: z.number().positive(),
  tri_ke: z.number().positive(),
  tri_ka: z.number().positive(),
  edge_ke: z.number().nonnegative(),
  body_friction: z.number().min(0).max(2),
  cloth_friction: z.number().min(0).max(2),
  stretch_warp_pct: z.number().nonnegative(),
  stretch_weft_pct: z.number().nonnegative(),
});

export const FabricShaderSchema = z.object({
  weave_family: z.enum([
    "microfiber_tricot",
    "compression_tricot",
    "combed_cotton_jersey",
  ]),
  ink_curve: z.enum(["sublimation_vivid", "dtg_matte"]),
  roughness: z.number().min(0).max(1),
  sheen: z.number().min(0).max(1),
  anisotropy: z.number().min(0).max(1),
  normal_scale: z.number().nonnegative(),
  default_stitch_relief: StitchTypeSchema,
});

export const FabricSpecSchema = z.object({
  preset_id: FabricPresetIdSchema,
  composition: z.string().min(1),
  gsm: z.number().positive(),
  physics: FabricPhysicsSchema,
  shader: FabricShaderSchema,
});
export type FabricSpec = z.infer<typeof FabricSpecSchema>;

export const PatternPanelSchema = z
  .object({
    panel_id: z.string().min(1),
    garment_piece: z.enum(["top", "bottom", "full", "sleeve", "liner"]),
    template_side: z.enum([
      "front",
      "back",
      "all_over",
      "sleeve_left",
      "sleeve_right",
      "inside_label",
    ]),
    template_px_dimensions: z.object({
      width: z.number().int().positive(),
      height: z.number().int().positive(),
    }),
    dpi: z.number().positive(),
    bleed_px: z.number().nonnegative(),
    uv_bounds: z.object({
      u_min: z.number().min(0).max(1),
      v_min: z.number().min(0).max(1),
      u_max: z.number().min(0).max(1),
      v_max: z.number().min(0).max(1),
    }),
    metric_bounds_m: z.object({
      width: z.number().positive(),
      height: z.number().positive(),
    }),
    grain_axis: z.enum(["U", "V"]),
    vertex_range: z.object({
      start: z.number().int().nonnegative(),
      count: z.number().int().positive(),
    }),
  })
  .superRefine((panel, ctx) => {
    if (panel.uv_bounds.u_max <= panel.uv_bounds.u_min) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ["uv_bounds", "u_max"],
        message: "uv_bounds.u_max must be strictly greater than u_min",
      });
    }
    if (panel.uv_bounds.v_max <= panel.uv_bounds.v_min) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ["uv_bounds", "v_max"],
        message: "uv_bounds.v_max must be strictly greater than v_min",
      });
    }
  });
export type PatternPanel = z.infer<typeof PatternPanelSchema>;

export const SeamDefinitionSchema = z.object({
  seam_id: z.string().min(1),
  panel_a: z.string().min(1),
  panel_b: z.string().min(1),
  stitch_type: StitchTypeSchema,
  stiffness: z.number().positive(),
  relief_mm: z.number().nonnegative(),
  stitch_count: z.number().int().positive(),
});
export type SeamDefinition = z.infer<typeof SeamDefinitionSchema>;

export const BufferSliceSchema = z.object({
  offset_bytes: z.number().int().nonnegative(),
  byte_length: z.number().int().nonnegative(),
  dtype: z.enum(["float32", "float16", "uint32", "int32"]),
  components: z.number().int().positive(),
});

export const GarmentBuffersSchema = z.object({
  mesh_bin_uri: z.string().min(1),
  sha256: z
    .string()
    .regex(/^[a-f0-9]{64}$/)
    .nullable()
    .optional(),
  vertex_count: z.number().int().positive(),
  triangle_count: z.number().int().positive(),
  edge_count: z.number().int().positive(),
  hinge_count: z.number().int().nonnegative(),
  stitch_count: z.number().int().nonnegative(),
  lra_tether_count: z.number().int().nonnegative(),
  boundary_loop_count: z.number().int().nonnegative(),
  sections: z.object({
    positions_rest: BufferSliceSchema.extend({
      dtype: z.literal("float32"),
      components: z.literal(3),
      byte_length: z.number().int().positive(),
    }),
    uv0: BufferSliceSchema.extend({
      dtype: z.literal("float32"),
      components: z.literal(2),
      byte_length: z.number().int().positive(),
    }),
    triangles: BufferSliceSchema.extend({
      dtype: z.literal("uint32"),
      components: z.literal(3),
      byte_length: z.number().int().positive(),
    }),
    stitches: z.object({
      offset_bytes: z.number().int().nonnegative(),
      byte_length: z.number().int().nonnegative(),
      tuple_format: z.literal("i_j_k_ratio"),
    }),
    lra_tethers: z.object({
      offset_bytes: z.number().int().nonnegative(),
      byte_length: z.number().int().nonnegative(),
    }),
    boundary_loops: z.object({
      offset_bytes: z.number().int().nonnegative(),
      byte_length: z.number().int().nonnegative(),
    }),
  }),
});

export const FixtureModeSchema = z.enum([
  "ghost_mannequin",
  "anny_body",
  "clothesline",
  "brass_hanger",
]);
export type FixtureMode = z.infer<typeof FixtureModeSchema>;

export const HangingAttachmentSchema = z.object({
  attachment_id: z.string().min(1),
  fixture_mode: FixtureModeSchema,
  anchor_kind: z.enum([
    "clothesline_pin",
    "hanger_hook",
    "elastic_anchor",
    "collar_anchor",
  ]),
  vertex_indices: z.array(z.number().int().nonnegative()).min(1),
  local_offset_m: z.tuple([z.number(), z.number(), z.number()]),
  stiffness: z.number().positive(),
});

export const NedoConfigSchema = z.object({
  checkpoint_id: z.string().min(1),
  weights_ref: z.string().min(1),
  quantization: z.enum(["fp16", "fp32"]),
  param_count: z.number().int().positive(),
  network: z.object({
    width: z.number().int().positive(),
    depth: z.number().int().min(1),
    initial_scale: z.number().positive(),
  }),
  solver: z.object({
    dt: z.number().positive(),
    target_iterations: z.number().int().min(1).max(60),
    body_contact_radius_m: z.number().positive(),
    cloth_contact_radius_m: z.number().positive(),
    dat_enabled: z.boolean(),
  }),
});

export const FallbackCacheSchema = z.object({
  frames_uri: z.string().min(1),
  format: z.literal("float16_delta_v1"),
  frame_count: z.number().int().min(1),
  poster_webp_uri: z.string().min(1),
  glb_uri: z.string().min(1).nullable().optional(),
  supported_modes: z.array(FixtureModeSchema).min(1),
});

export const SizeScaleSchema = z.object({
  x: z.number().positive(),
  y: z.number().positive(),
  z: z.number().positive(),
});

export const DfgManifestSchema = z
  .object({
    schema_version: SchemaVersionSchema,
    garment_id: z.string().regex(/^[a-z0-9][a-z0-9_-]*$/),
    title: z.string().min(1),
    pod: z.object({
      provider: PodProviderSchema,
      sku: z.string().min(1),
      product_id: z.string().min(1),
      archetype: z.string().min(1),
      track: PodTrackSchema,
      sizes: z.array(SizeCodeSchema).min(1),
    }),
    coordinate_system: CoordinateSystemSchema,
    fabric: FabricSpecSchema,
    panels: z.array(PatternPanelSchema).min(1),
    seams: z.array(SeamDefinitionSchema),
    buffers: GarmentBuffersSchema,
    attachments: z.array(HangingAttachmentSchema).min(1),
    nedo: NedoConfigSchema,
    fallback_cache: FallbackCacheSchema,
    grading: z.object({
      base_size: SizeCodeSchema,
      scale_factors: z.record(SizeCodeSchema, SizeScaleSchema),
    }),
  })
  .superRefine((manifest, ctx) => {
    const panelIds = new Set<string>();
    for (const [idx, panel] of manifest.panels.entries()) {
      if (panelIds.has(panel.panel_id)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ["panels", idx, "panel_id"],
          message: `Duplicate panel_id '${panel.panel_id}'`,
        });
      }
      panelIds.add(panel.panel_id);
      if (
        panel.vertex_range.start + panel.vertex_range.count >
        manifest.buffers.vertex_count
      ) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ["panels", idx, "vertex_range"],
          message: `Panel '${panel.panel_id}' vertex_range exceeds buffers.vertex_count`,
        });
      }
    }

    // Multi-panel garments (and cut-and-sew garments) must declare explicit seams and stitch buffers.
    if (manifest.panels.length > 1 && manifest.seams.length === 0) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ["seams"],
        message:
          "Multi-panel garments must define at least one seam connecting panels",
      });
    }
    if (manifest.seams.length > 0 && manifest.buffers.stitch_count === 0) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ["buffers", "stitch_count"],
        message: "Garments with seams must have buffers.stitch_count > 0",
      });
    }

    let seamStitchSum = 0;
    const seamIds = new Set<string>();
    for (const [idx, seam] of manifest.seams.entries()) {
      if (seamIds.has(seam.seam_id)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ["seams", idx, "seam_id"],
          message: `Duplicate seam_id '${seam.seam_id}'`,
        });
      }
      seamIds.add(seam.seam_id);
      if (!panelIds.has(seam.panel_a)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ["seams", idx, "panel_a"],
          message: `Unknown panel_a '${seam.panel_a}'`,
        });
      }
      if (!panelIds.has(seam.panel_b)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ["seams", idx, "panel_b"],
          message: `Unknown panel_b '${seam.panel_b}'`,
        });
      }
      seamStitchSum += seam.stitch_count;
    }

    if (
      manifest.seams.length > 0 &&
      seamStitchSum !== manifest.buffers.stitch_count
    ) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ["buffers", "stitch_count"],
        message: `buffers.stitch_count (${manifest.buffers.stitch_count}) must equal sum of seam.stitch_count (${seamStitchSum})`,
      });
    }

    for (const [idx, att] of manifest.attachments.entries()) {
      for (const vIdx of att.vertex_indices) {
        if (vIdx >= manifest.buffers.vertex_count) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            path: ["attachments", idx, "vertex_indices"],
            message: `Attachment '${att.attachment_id}' references vertex ${vIdx} >= vertex_count (${manifest.buffers.vertex_count})`,
          });
          break;
        }
      }
    }

    if (!manifest.pod.sizes.includes(manifest.grading.base_size)) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ["grading", "base_size"],
        message: `grading.base_size '${manifest.grading.base_size}' must be listed in pod.sizes`,
      });
    }
    if (!(manifest.grading.base_size in manifest.grading.scale_factors)) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ["grading", "scale_factors"],
        message: `grading.scale_factors must include base_size '${manifest.grading.base_size}'`,
      });
    }
  });

export type DfgManifest = z.infer<typeof DfgManifestSchema>;

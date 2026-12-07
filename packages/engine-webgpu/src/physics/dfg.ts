import type { DfgManifest, FabricPresetId } from "@drapeform/schema";
import { float32ToFloat16 } from "./weights.js";

export interface ParsedDfgGeometry {
  manifest: DfgManifest;
  positionsRest: Float32Array;
  uv0: Float32Array;
  triangles: Uint32Array;
  stitchIndices: Int32Array;
  stitchRatios: Float32Array;
  stitchStiffness: number;
  pinned: Uint32Array;
}

export interface FallbackFramesData {
  frameCount: number;
  vertexCount: number;
  /** Flattened float32 frames (frameCount * vertexCount * 3) decoded from float16_delta_v1. */
  positionsByFrame: Float32Array;
}

export function parseDfgMeshBin(
  manifest: DfgManifest,
  meshBuffer: ArrayBuffer,
): ParsedDfgGeometry {
  const { sections, vertex_count, triangle_count, stitch_count } = manifest.buffers;
  const view = new DataView(meshBuffer);

  const positionsRest = new Float32Array(vertex_count * 3);
  for (let i = 0; i < vertex_count * 3; i++) {
    positionsRest[i] = view.getFloat32(sections.positions_rest.offset_bytes + i * 4, true);
  }

  const uv0 = new Float32Array(vertex_count * 2);
  for (let i = 0; i < vertex_count * 2; i++) {
    uv0[i] = view.getFloat32(sections.uv0.offset_bytes + i * 4, true);
  }

  const triangles = new Uint32Array(triangle_count * 3);
  for (let i = 0; i < triangle_count * 3; i++) {
    triangles[i] = view.getUint32(sections.triangles.offset_bytes + i * 4, true);
  }

  const stitchIndices = new Int32Array(stitch_count * 3);
  const stitchRatios = new Float32Array(stitch_count);
  const sOff = sections.stitches.offset_bytes;
  for (let s = 0; s < stitch_count; s++) {
    const base = sOff + s * 16;
    stitchIndices[s * 3 + 0] = view.getInt32(base + 0, true);
    stitchIndices[s * 3 + 1] = view.getInt32(base + 4, true);
    stitchIndices[s * 3 + 2] = view.getInt32(base + 8, true);
    stitchRatios[s] = view.getFloat32(base + 12, true);
  }

  const stitchStiffness =
    manifest.seams.length > 0
      ? manifest.seams.reduce((acc, s) => acc + s.stiffness, 0) / manifest.seams.length
      : 140.0;

  const pinned = new Uint32Array(vertex_count);
  for (const att of manifest.attachments) {
    if (att.fixture_mode === "ghost_mannequin") {
      for (const v of att.vertex_indices) {
        if (v < vertex_count) pinned[v] = 1;
      }
    }
  }

  return {
    manifest,
    positionsRest,
    uv0,
    triangles,
    stitchIndices,
    stitchRatios,
    stitchStiffness,
    pinned,
  };
}

/**
 * Encode/decode compact `float16_delta_v1` fallback cache frames:
 * Header (16 bytes): magic 'DFG1' (4B) + frameCount (u32) + vertexCount (u32) + reserved (u32)
 * Payload: frameCount * vertexCount * 3 uint16 deltas relative to rest positions.
 */
export function encodeFallbackFramesBin(
  rest: Float32Array,
  framesPositions: Float32Array[],
): Uint8Array {
  const vertexCount = rest.length / 3;
  const frameCount = framesPositions.length;
  const byteLen = 16 + frameCount * vertexCount * 3 * 2;
  const buf = new ArrayBuffer(byteLen);
  const view = new DataView(buf);
  view.setUint8(0, 0x44); // D
  view.setUint8(1, 0x46); // F
  view.setUint8(2, 0x47); // G
  view.setUint8(3, 0x31); // 1
  view.setUint32(4, frameCount, true);
  view.setUint32(8, vertexCount, true);
  view.setUint32(12, 0, true);

  let cursor = 16;
  for (let f = 0; f < frameCount; f++) {
    const pos = framesPositions[f]!;
    for (let i = 0; i < vertexCount * 3; i++) {
      view.setUint16(cursor, float32ToFloat16(pos[i]! - rest[i]!), true);
      cursor += 2;
    }
  }
  return new Uint8Array(buf);
}

export function decodeFallbackFramesBin(
  rest: Float32Array,
  bytes: ArrayBuffer | Uint8Array,
): FallbackFramesData {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const view = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const vertexCount = rest.length / 3;

  // Support both explicit DFG1 header and raw headerless float16 delta frames
  let frameCount = 1;
  let dataOffset = 0;
  if (
    u8.byteLength >= 16 &&
    view.getUint8(0) === 0x44 &&
    view.getUint8(1) === 0x46 &&
    view.getUint8(2) === 0x47 &&
    view.getUint8(3) === 0x31
  ) {
    frameCount = view.getUint32(4, true);
    const vCount = view.getUint32(8, true);
    if (vCount !== vertexCount) {
      throw new Error(`fallback_frames vertex count mismatch: ${vCount} != ${vertexCount}`);
    }
    dataOffset = 16;
  } else {
    frameCount = Math.max(1, Math.floor(u8.byteLength / (vertexCount * 3 * 2)));
  }

  const out = new Float32Array(frameCount * vertexCount * 3);
  const convBuf = new ArrayBuffer(4);
  const u32v = new Uint32Array(convBuf);
  const f32v = new Float32Array(convBuf);

  const halfToFloat = (h: number): number => {
    const sign = (h & 0x8000) << 16;
    const exp = (h & 0x7c00) >> 10;
    let frac = h & 0x03ff;
    if (exp === 0) {
      if (frac === 0) return sign ? -0.0 : 0.0;
      let shift = 0;
      while ((frac & 0x0400) === 0) {
        frac <<= 1;
        shift++;
      }
      frac &= 0x03ff;
      u32v[0] = sign | ((113 - shift) << 23) | (frac << 13);
      return f32v[0]!;
    }
    if (exp === 0x1f) {
      u32v[0] = sign | 0x7f800000 | (frac << 13);
      return f32v[0]!;
    }
    u32v[0] = sign | ((exp + 112) << 23) | (frac << 13);
    return f32v[0]!;
  };

  for (let f = 0; f < frameCount; f++) {
    const frameOffset = f * vertexCount * 3;
    for (let i = 0; i < vertexCount * 3; i++) {
      const bytePos = dataOffset + (frameOffset + i) * 2;
      const delta = bytePos + 2 <= u8.byteLength ? halfToFloat(view.getUint16(bytePos, true)) : 0;
      out[frameOffset + i] = rest[i]! + delta;
    }
  }

  return { frameCount, vertexCount, positionsByFrame: out };
}

/**
 * Generates a schema-valid v1.0.1 4-panel, 7-seam, 3,072-vertex Printful High-Waisted Bikini
 * matching `packages/factory-python/scripts/pattern_to_nedo.py` and `ARCHITECTURE.md`.
 */
export function generateProceduralBikiniDfg(
  presetId: FabricPresetId = "eu_rpet_230",
): {
  manifest: DfgManifest;
  meshBuffer: ArrayBuffer;
  fallbackFramesBin: Uint8Array;
} {
  const GRID_U = 32;
  const GRID_V = 24;
  const UV_W_PX = 3375;
  const UV_H_PX = 2850;
  const DPI = 150;

  const panelSpecs = [
    { id: "top_front", piece: "top" as const, side: "front" as const, uv: [0.02, 0.52, 0.48, 0.98] as const, metric: [0.28, 0.18] as const },
    { id: "top_back", piece: "top" as const, side: "back" as const, uv: [0.52, 0.52, 0.98, 0.98] as const, metric: [0.28, 0.18] as const },
    { id: "bottom_front", piece: "bottom" as const, side: "front" as const, uv: [0.02, 0.02, 0.48, 0.48] as const, metric: [0.34, 0.28] as const },
    { id: "bottom_back", piece: "bottom" as const, side: "back" as const, uv: [0.52, 0.02, 0.98, 0.48] as const, metric: [0.34, 0.28] as const },
  ];

  const vertsPerPanel = GRID_U * GRID_V;
  const vertexCount = vertsPerPanel * panelSpecs.length; // 3072
  const trisPerPanel = (GRID_U - 1) * (GRID_V - 1) * 2;
  const triangleCount = trisPerPanel * panelSpecs.length;

  const positionsRest = new Float32Array(vertexCount * 3);
  const uv0 = new Float32Array(vertexCount * 2);
  const triangles = new Uint32Array(triangleCount * 3);

  const boundaries: Record<string, { left: number[]; right: number[]; bottom: number[]; top: number[] }> = {};
  const panelMeta: Record<string, { start: number; count: number }> = {};

  let vOffset = 0;
  let tOffset = 0;

  for (const spec of panelSpecs) {
    const [u0, v0, u1, v1] = spec.uv;
    const [mw, mh] = spec.metric;
    const isTop = spec.piece === "top";
    const isFront = spec.side === "front";
    const yCenter = isTop ? 1.19 : 0.85;
    const zBase = (isTop ? 0.092 : 0.105) * (isFront ? 1.0 : -1.0);
    const curvature = isTop ? 0.042 : 0.056;

    for (let row = 0; row < GRID_V; row++) {
      const vv = row / (GRID_V - 1);
      for (let col = 0; col < GRID_U; col++) {
        const uu = col / (GRID_U - 1);
        const idx = vOffset + row * GRID_U + col;

        let lx = (uu - 0.5) * mw;
        const ly = (vv - 0.5) * mh;
        if (!isTop) {
          // Taper waist and contour lower hip curve
          const legCut = Math.pow(Math.abs(2 * uu - 1), 1.8) * 0.055 * (1 - vv);
          const taper = 1.0 - 0.14 * vv - 0.12 * (1 - vv) * Math.pow(Math.abs(2 * uu - 1), 2);
          lx *= taper;
          const zCurve = zBase + (isFront ? 1 : -1) * curvature * (1.0 - Math.pow(2 * uu - 1, 2));
          positionsRest[idx * 3 + 0] = lx;
          positionsRest[idx * 3 + 1] = yCenter + ly + legCut;
          positionsRest[idx * 3 + 2] = zCurve;
        } else {
          // Subtle bikini top scoop + side wrap
          const cupScoop = -0.025 * Math.sin(uu * Math.PI) * vv;
          const wrapZ = zBase * (1.0 - 0.45 * Math.pow(2 * uu - 1, 2)) + (isFront ? 1 : -1) * curvature * (1.0 - Math.pow(2 * uu - 1, 2));
          positionsRest[idx * 3 + 0] = lx;
          positionsRest[idx * 3 + 1] = yCenter + ly + (isFront ? cupScoop : 0.5 * cupScoop);
          positionsRest[idx * 3 + 2] = wrapZ;
        }

        uv0[idx * 2 + 0] = u0 + uu * (u1 - u0);
        uv0[idx * 2 + 1] = v0 + vv * (v1 - v0);
      }
    }

    for (let row = 0; row < GRID_V - 1; row++) {
      for (let col = 0; col < GRID_U - 1; col++) {
        const a = vOffset + row * GRID_U + col;
        const b = a + 1;
        const c = a + GRID_U;
        const d = c + 1;
        if (isFront) {
          triangles[tOffset++] = a;
          triangles[tOffset++] = b;
          triangles[tOffset++] = c;
          triangles[tOffset++] = b;
          triangles[tOffset++] = d;
          triangles[tOffset++] = c;
        } else {
          triangles[tOffset++] = a;
          triangles[tOffset++] = c;
          triangles[tOffset++] = b;
          triangles[tOffset++] = b;
          triangles[tOffset++] = c;
          triangles[tOffset++] = d;
        }
      }
    }

    const left: number[] = [];
    const right: number[] = [];
    for (let row = 0; row < GRID_V; row++) {
      left.push(vOffset + row * GRID_U);
      right.push(vOffset + row * GRID_U + (GRID_U - 1));
    }
    const bottom: number[] = [];
    const top: number[] = [];
    for (let col = 0; col < GRID_U; col++) {
      bottom.push(vOffset + col);
      top.push(vOffset + (GRID_V - 1) * GRID_U + col);
    }
    boundaries[spec.id] = { left, right, bottom, top };
    panelMeta[spec.id] = { start: vOffset, count: vertsPerPanel };
    vOffset += vertsPerPanel;
  }

  const pairEdgesParam = (edgeA: number[], edgeB: number[]): Array<[number, number, number, number]> => {
    const n = edgeA.length;
    const m = edgeB.length;
    const rows: Array<[number, number, number, number]> = [];
    for (let i = 0; i < n; i++) {
      const s = (i * (m - 1)) / Math.max(n - 1, 1);
      const jIdx = Math.min(Math.floor(s), m - 2);
      const kIdx = jIdx + 1;
      const r = s - jIdx;
      rows.push([edgeA[i]!, edgeB[jIdx]!, edgeB[kIdx]!, r]);
    }
    return rows;
  };

  const seamsDef = [
    {
      seam_id: "top_side_left",
      panel_a: "top_front",
      panel_b: "top_back",
      stitch_type: "zigzag_elastic" as const,
      stiffness: 150.0,
      relief_mm: 1.5,
      rows: pairEdgesParam(boundaries["top_front"]!.left, boundaries["top_back"]!.left),
    },
    {
      seam_id: "top_side_right",
      panel_a: "top_front",
      panel_b: "top_back",
      stitch_type: "zigzag_elastic" as const,
      stiffness: 150.0,
      relief_mm: 1.5,
      rows: pairEdgesParam(boundaries["top_front"]!.right, boundaries["top_back"]!.right),
    },
    {
      seam_id: "top_strap_left",
      panel_a: "top_front",
      panel_b: "top_back",
      stitch_type: "coverstitch" as const,
      stiffness: 120.0,
      relief_mm: 1.0,
      rows: pairEdgesParam(
        boundaries["top_front"]!.top.slice(2, 8),
        boundaries["top_back"]!.top.slice(2, 8),
      ),
    },
    {
      seam_id: "top_strap_right",
      panel_a: "top_front",
      panel_b: "top_back",
      stitch_type: "coverstitch" as const,
      stiffness: 120.0,
      relief_mm: 1.0,
      rows: pairEdgesParam(
        boundaries["top_front"]!.top.slice(GRID_U - 8, GRID_U - 2),
        boundaries["top_back"]!.top.slice(GRID_U - 8, GRID_U - 2),
      ),
    },
    {
      seam_id: "bottom_side_left",
      panel_a: "bottom_front",
      panel_b: "bottom_back",
      stitch_type: "zigzag_elastic" as const,
      stiffness: 180.0,
      relief_mm: 1.5,
      rows: pairEdgesParam(boundaries["bottom_front"]!.left, boundaries["bottom_back"]!.left),
    },
    {
      seam_id: "bottom_side_right",
      panel_a: "bottom_front",
      panel_b: "bottom_back",
      stitch_type: "zigzag_elastic" as const,
      stiffness: 180.0,
      relief_mm: 1.5,
      rows: pairEdgesParam(boundaries["bottom_front"]!.right, boundaries["bottom_back"]!.right),
    },
    {
      seam_id: "bottom_gusset",
      panel_a: "bottom_front",
      panel_b: "bottom_back",
      stitch_type: "flatlock" as const,
      stiffness: 140.0,
      relief_mm: 1.0,
      rows: pairEdgesParam(
        boundaries["bottom_front"]!.bottom.slice(10, 22),
        boundaries["bottom_back"]!.bottom.slice(10, 22),
      ),
    },
  ];

  const allStitches = seamsDef.flatMap((s) => s.rows);
  const stitchCount = allStitches.length;

  const posBytes = positionsRest.byteLength;
  const uvBytes = uv0.byteLength;
  const triBytes = triangles.byteLength;
  const stitchBytes = stitchCount * 16;
  const totalBytes = posBytes + uvBytes + triBytes + stitchBytes;
  const meshBuffer = new ArrayBuffer(totalBytes);
  new Uint8Array(meshBuffer, 0, posBytes).set(new Uint8Array(positionsRest.buffer));
  new Uint8Array(meshBuffer, posBytes, uvBytes).set(new Uint8Array(uv0.buffer));
  new Uint8Array(meshBuffer, posBytes + uvBytes, triBytes).set(new Uint8Array(triangles.buffer));

  const sView = new DataView(meshBuffer, posBytes + uvBytes + triBytes, stitchBytes);
  for (let s = 0; s < stitchCount; s++) {
    const [i, j, k, r] = allStitches[s]!;
    sView.setInt32(s * 16 + 0, i, true);
    sView.setInt32(s * 16 + 4, j, true);
    sView.setInt32(s * 16 + 8, k, true);
    sView.setFloat32(s * 16 + 12, r, true);
  }

  // Generate 24 gentle sway fallback frames (`float16_delta_v1`)
  const frames: Float32Array[] = [];
  for (let f = 0; f < 24; f++) {
    const phase = (f / 24) * Math.PI * 2;
    const pos = new Float32Array(positionsRest);
    for (let v = 0; v < vertexCount; v++) {
      const y = positionsRest[v * 3 + 1]!;
      const x = positionsRest[v * 3 + 0]!;
      const topPinWeight = y > 1.24 ? 0.12 : y > 1.08 ? (1.28 - y) / 0.2 : (1.0 - y) * 0.65;
      const amp = Math.max(0, Math.min(1, topPinWeight));
      pos[v * 3 + 0] = x + amp * 0.006 * Math.sin(phase + y * 5.0);
      pos[v * 3 + 2] = positionsRest[v * 3 + 2]! + amp * 0.011 * Math.sin(phase + x * 7.0);
    }
    frames.push(pos);
  }
  const fallbackFramesBin = encodeFallbackFramesBin(positionsRest, frames);

  const fabricLookup = {
    eu_rpet_230: {
      preset_id: "eu_rpet_230" as const,
      composition: "88% recycled polyester, 12% elastane",
      gsm: 230,
      physics: {
        density_kg_m2: 0.23,
        tri_ke: 18.0,
        tri_ka: 36.0,
        edge_ke: 0.0015,
        body_friction: 0.55,
        cloth_friction: 0.35,
        stretch_warp_pct: 45,
        stretch_weft_pct: 55,
      },
      shader: {
        weave_family: "microfiber_tricot" as const,
        ink_curve: "sublimation_vivid" as const,
        roughness: 0.62,
        sheen: 0.28,
        anisotropy: 0.15,
        normal_scale: 0.35,
        default_stitch_relief: "zigzag_elastic" as const,
      },
    },
    us_poly_290: {
      preset_id: "us_poly_290" as const,
      composition: "78% polyester, 22% elastane",
      gsm: 290,
      physics: {
        density_kg_m2: 0.29,
        tri_ke: 28.0,
        tri_ka: 56.0,
        edge_ke: 0.0025,
        body_friction: 0.6,
        cloth_friction: 0.38,
        stretch_warp_pct: 50,
        stretch_weft_pct: 60,
      },
      shader: {
        weave_family: "compression_tricot" as const,
        ink_curve: "sublimation_vivid" as const,
        roughness: 0.54,
        sheen: 0.36,
        anisotropy: 0.22,
        normal_scale: 0.42,
        default_stitch_relief: "coverstitch" as const,
      },
    },
    dtg_cotton_180: {
      preset_id: "dtg_cotton_180" as const,
      composition: "100% ring-spun combed cotton jersey",
      gsm: 180,
      physics: {
        density_kg_m2: 0.18,
        tri_ke: 45.0,
        tri_ka: 90.0,
        edge_ke: 0.004,
        body_friction: 0.72,
        cloth_friction: 0.5,
        stretch_warp_pct: 12,
        stretch_weft_pct: 18,
      },
      shader: {
        weave_family: "combed_cotton_jersey" as const,
        ink_curve: "dtg_matte" as const,
        roughness: 0.84,
        sheen: 0.18,
        anisotropy: 0.06,
        normal_scale: 0.5,
        default_stitch_relief: "flatlock" as const,
      },
    },
  };

  // Edge/hinge metadata counts
  const edgeSet = new Map<string, number>();
  for (let t = 0; t < triangleCount; t++) {
    const a = triangles[t * 3]!;
    const b = triangles[t * 3 + 1]!;
    const c = triangles[t * 3 + 2]!;
    for (const [u, v] of [
      [a, b],
      [b, c],
      [c, a],
    ] as const) {
      const k = u < v ? `${u}:${v}` : `${v}:${u}`;
      edgeSet.set(k, (edgeSet.get(k) ?? 0) + 1);
    }
  }
  let hingeCount = 0;
  for (const c of edgeSet.values()) if (c === 2) hingeCount++;

  const manifest: DfgManifest = {
    schema_version: "1.0.1",
    garment_id: "printful-high-waisted-bikini",
    title: "Printful AOP High-Waisted Bikini (Set)",
    pod: {
      provider: "printful",
      sku: "printful-aop-high-waisted-bikini",
      product_id: "high-waisted-bikini",
      archetype: "bikini_high_waist",
      track: "0A_aop_cut_and_sew",
      sizes: ["XS", "S", "M", "L", "XL", "2XL", "3XL"],
    },
    coordinate_system: {
      units: "meters",
      up_axis: "+Y",
      forward_axis: "+Z",
      handedness: "right",
    },
    fabric: fabricLookup[presetId],
    panels: panelSpecs.map((spec) => ({
      panel_id: spec.id,
      garment_piece: spec.piece,
      template_side: spec.side,
      template_px_dimensions: { width: UV_W_PX, height: UV_H_PX },
      dpi: DPI,
      bleed_px: 0,
      uv_bounds: {
        u_min: spec.uv[0],
        v_min: spec.uv[1],
        u_max: spec.uv[2],
        v_max: spec.uv[3],
      },
      metric_bounds_m: { width: spec.metric[0], height: spec.metric[1] },
      grain_axis: "V",
      vertex_range: panelMeta[spec.id]!,
    })),
    seams: seamsDef.map((s) => ({
      seam_id: s.seam_id,
      panel_a: s.panel_a,
      panel_b: s.panel_b,
      stitch_type: s.stitch_type,
      stiffness: s.stiffness,
      relief_mm: s.relief_mm,
      stitch_count: s.rows.length,
    })),
    buffers: {
      mesh_bin_uri: "mesh.bin",
      vertex_count: vertexCount,
      triangle_count: triangleCount,
      edge_count: edgeSet.size,
      hinge_count: hingeCount,
      stitch_count: stitchCount,
      lra_tether_count: 0,
      boundary_loop_count: 0,
      sections: {
        positions_rest: { offset_bytes: 0, byte_length: posBytes, dtype: "float32", components: 3 },
        uv0: { offset_bytes: posBytes, byte_length: uvBytes, dtype: "float32", components: 2 },
        triangles: { offset_bytes: posBytes + uvBytes, byte_length: triBytes, dtype: "uint32", components: 3 },
        stitches: { offset_bytes: posBytes + uvBytes + triBytes, byte_length: stitchBytes, tuple_format: "i_j_k_ratio" },
        lra_tethers: { offset_bytes: totalBytes, byte_length: 0 },
        boundary_loops: { offset_bytes: totalBytes, byte_length: 0 },
      },
    },
    attachments: [
      {
        attachment_id: "ghost_strap_left",
        fixture_mode: "ghost_mannequin",
        anchor_kind: "elastic_anchor",
        vertex_indices: [
          ...boundaries["top_front"]!.top.slice(3, 7),
          ...boundaries["bottom_front"]!.top.slice(2, 6),
          ...boundaries["bottom_front"]!.top.slice(GRID_U - 6, GRID_U - 2),
        ],
        local_offset_m: [0, 0, 0],
        stiffness: 420.0,
      },
      {
        attachment_id: "ghost_strap_right",
        fixture_mode: "ghost_mannequin",
        anchor_kind: "elastic_anchor",
        vertex_indices: boundaries["top_front"]!.top.slice(GRID_U - 7, GRID_U - 3),
        local_offset_m: [0, 0, 0],
        stiffness: 420.0,
      },
      {
        attachment_id: "hanger_hook_top",
        fixture_mode: "brass_hanger",
        anchor_kind: "hanger_hook",
        vertex_indices: [
          ...boundaries["top_front"]!.top.slice(4, 7),
          ...boundaries["top_front"]!.top.slice(GRID_U - 7, GRID_U - 4),
          ...boundaries["bottom_front"]!.top.slice(2, 5),
          ...boundaries["bottom_front"]!.top.slice(GRID_U - 5, GRID_U - 2),
        ],
        local_offset_m: [0, 0.02, 0],
        stiffness: 500.0,
      },
      {
        attachment_id: "clothesline_pin_left",
        fixture_mode: "clothesline",
        anchor_kind: "clothesline_pin",
        vertex_indices: [
          ...boundaries["top_front"]!.top.slice(3, 5),
          ...boundaries["top_front"]!.top.slice(GRID_U - 5, GRID_U - 3),
          ...boundaries["bottom_front"]!.top.slice(2, 4),
          ...boundaries["bottom_front"]!.top.slice(GRID_U - 4, GRID_U - 2),
        ],
        local_offset_m: [0, 0.01, 0],
        stiffness: 400.0,
      },
    ],
    nedo: {
      checkpoint_id: "nedo-2026-12-05",
      weights_ref: "assets/weights/nedo-2026-12-05.fp16.bin",
      quantization: "fp16",
      param_count: 113574,
      network: { width: 96, depth: 1, initial_scale: 0.0001 },
      solver: {
        dt: 1 / 300,
        target_iterations: 15,
        body_contact_radius_m: 0.002,
        cloth_contact_radius_m: 0.002,
        dat_enabled: true,
      },
    },
    fallback_cache: {
      frames_uri: "fallback_frames.bin",
      format: "float16_delta_v1",
      frame_count: 24,
      poster_webp_uri: "preview.webp",
      glb_uri: null,
      supported_modes: ["ghost_mannequin", "anny_body", "clothesline", "brass_hanger"],
    },
    grading: {
      base_size: "M",
      scale_factors: {
        XS: { x: 0.9, y: 0.9, z: 0.9 },
        S: { x: 0.95, y: 0.95, z: 0.95 },
        M: { x: 1.0, y: 1.0, z: 1.0 },
        L: { x: 1.05, y: 1.05, z: 1.05 },
        XL: { x: 1.1, y: 1.1, z: 1.1 },
        "2XL": { x: 1.16, y: 1.16, z: 1.16 },
        "3XL": { x: 1.22, y: 1.22, z: 1.22 },
      },
    },
  };

  return { manifest, meshBuffer, fallbackFramesBin };
}

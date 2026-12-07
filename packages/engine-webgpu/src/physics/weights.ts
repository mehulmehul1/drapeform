import type { NedoTensorSpec, NedoWeights } from "./types.js";

export const NEDO_NETWORK_WIDTH = 96;
export const NEDO_NETWORK_DEPTH = 1;
export const NEDO_INITIAL_SCALE = 0.0001;
export const NEDO_PARAM_COUNT = 113574;
export const NEDO_MIN_LOG_SCALE = -20.0;

/**
 * Exact state_dict insertion order matching assets/weights/nedo-2026-12-05.manifest.json
 * (113,574 params, 454,296 bytes FP32, 227,148 bytes FP16).
 */
export const NEDO_WEIGHT_SPECS: readonly NedoTensorSpec[] = [
  { name: "input_encoder.0.weight", shape: [96, 9], numel: 864, offsetBytesFp32: 0, offsetBytesFp16: 0 },
  { name: "input_encoder.0.bias", shape: [96], numel: 96, offsetBytesFp32: 3456, offsetBytesFp16: 1728 },
  { name: "input_encoder.2.weight", shape: [96, 96], numel: 9216, offsetBytesFp32: 3840, offsetBytesFp16: 1920 },
  { name: "input_encoder.2.bias", shape: [96], numel: 96, offsetBytesFp32: 40704, offsetBytesFp16: 20352 },
  { name: "blocks.0.norm1.weight", shape: [96], numel: 96, offsetBytesFp32: 41088, offsetBytesFp16: 20544 },
  { name: "blocks.0.norm1.bias", shape: [96], numel: 96, offsetBytesFp32: 41472, offsetBytesFp16: 20736 },
  { name: "blocks.0.projection.weight", shape: [96, 96], numel: 9216, offsetBytesFp32: 41856, offsetBytesFp16: 20928 },
  { name: "blocks.0.projection.bias", shape: [96], numel: 96, offsetBytesFp32: 78720, offsetBytesFp16: 39360 },
  { name: "blocks.0.norm2.weight", shape: [96], numel: 96, offsetBytesFp32: 79104, offsetBytesFp16: 39552 },
  { name: "blocks.0.norm2.bias", shape: [96], numel: 96, offsetBytesFp32: 79488, offsetBytesFp16: 39744 },
  { name: "blocks.0.mlp.0.weight", shape: [384, 96], numel: 36864, offsetBytesFp32: 79872, offsetBytesFp16: 39936 },
  { name: "blocks.0.mlp.0.bias", shape: [384], numel: 384, offsetBytesFp32: 227328, offsetBytesFp16: 113664 },
  { name: "blocks.0.mlp.2.weight", shape: [96, 384], numel: 36864, offsetBytesFp32: 228864, offsetBytesFp16: 114432 },
  { name: "blocks.0.mlp.2.bias", shape: [96], numel: 96, offsetBytesFp32: 376320, offsetBytesFp16: 188160 },
  { name: "output_norm.weight", shape: [96], numel: 96, offsetBytesFp32: 376704, offsetBytesFp16: 188352 },
  { name: "output_norm.bias", shape: [96], numel: 96, offsetBytesFp32: 377088, offsetBytesFp16: 188544 },
  { name: "direction_head.0.weight", shape: [96, 96], numel: 9216, offsetBytesFp32: 377472, offsetBytesFp16: 188736 },
  { name: "direction_head.0.bias", shape: [96], numel: 96, offsetBytesFp32: 414336, offsetBytesFp16: 207168 },
  { name: "direction_head.2.weight", shape: [3, 96], numel: 288, offsetBytesFp32: 414720, offsetBytesFp16: 207360 },
  { name: "direction_head.2.bias", shape: [3], numel: 3, offsetBytesFp32: 415872, offsetBytesFp16: 207936 },
  { name: "scale_head.0.weight", shape: [96, 96], numel: 9216, offsetBytesFp32: 415884, offsetBytesFp16: 207942 },
  { name: "scale_head.0.bias", shape: [96], numel: 96, offsetBytesFp32: 452748, offsetBytesFp16: 226374 },
  { name: "scale_head.2.weight", shape: [3, 96], numel: 288, offsetBytesFp32: 453132, offsetBytesFp16: 226566 },
  { name: "scale_head.2.bias", shape: [3], numel: 3, offsetBytesFp32: 454284, offsetBytesFp16: 227142 },
] as const;

export function float16ToFloat32(h: number): number {
  const sign = (h & 0x8000) << 16;
  const exp = (h & 0x7c00) >> 10;
  let frac = h & 0x03ff;

  if (exp === 0) {
    if (frac === 0) {
      return sign ? -0.0 : 0.0;
    }
    // Subnormal fp16 -> normal fp32
    let shift = 0;
    while ((frac & 0x0400) === 0) {
      frac <<= 1;
      shift++;
    }
    frac &= 0x03ff;
    const fExp = 127 - 14 - shift;
    const bits = sign | (fExp << 23) | (frac << 13);
    _u32View[0] = bits;
    return _f32View[0]!;
  }
  if (exp === 0x1f) {
    const bits = sign | 0x7f800000 | (frac << 13);
    _u32View[0] = bits;
    return _f32View[0]!;
  }
  const fExp = exp + (127 - 15);
  const bits = sign | (fExp << 23) | (frac << 13);
  _u32View[0] = bits;
  return _f32View[0]!;
}

export function float32ToFloat16(val: number): number {
  _f32View[0] = val;
  const bits = _u32View[0]!;
  const sign = (bits >>> 16) & 0x8000;
  let exp = ((bits >>> 23) & 0xff) - 127 + 15;
  let frac = bits & 0x7fffff;

  if (exp <= 0) {
    if (exp < -10) return sign;
    frac = (frac | 0x800000) >> (1 - exp);
    return sign | ((frac + 0x1000) >> 13);
  }
  if (exp >= 31) {
    if (((bits >>> 23) & 0xff) === 0xff && frac !== 0) {
      return sign | 0x7e00;
    }
    return sign | 0x7c00;
  }
  const rounded = frac + 0x1000;
  if (rounded & 0x800000) {
    exp += 1;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10);
  }
  return sign | (exp << 10) | (rounded >> 13);
}

const _convBuf = new ArrayBuffer(4);
const _u32View = new Uint32Array(_convBuf);
const _f32View = new Float32Array(_convBuf);

export function parseNedoWeightsBinary(
  data: ArrayBuffer | Uint8Array,
  format: "fp16" | "fp32" = "fp32",
  specs: readonly NedoTensorSpec[] = NEDO_WEIGHT_SPECS,
): NedoWeights {
  const bytes =
    data instanceof Uint8Array
      ? data
      : new Uint8Array(data);
  const elemBytes = format === "fp32" ? 4 : 2;
  const expectedBytes = NEDO_PARAM_COUNT * elemBytes;
  if (bytes.byteLength < expectedBytes) {
    throw new Error(
      `Invalid NeDO ${format} weight buffer: got ${bytes.byteLength} bytes, expected >= ${expectedBytes}`,
    );
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tensors: Record<string, Float32Array> = {};

  for (const spec of specs) {
    const offset =
      format === "fp32" ? spec.offsetBytesFp32 : spec.offsetBytesFp16;
    const out = new Float32Array(spec.numel);
    if (format === "fp32") {
      for (let i = 0; i < spec.numel; i++) {
        out[i] = view.getFloat32(offset + i * 4, true);
      }
    } else {
      for (let i = 0; i < spec.numel; i++) {
        out[i] = float16ToFloat32(view.getUint16(offset + i * 2, true));
      }
    }
    tensors[spec.name] = out;
  }

  return {
    width: NEDO_NETWORK_WIDTH,
    depth: NEDO_NETWORK_DEPTH,
    initialScale: NEDO_INITIAL_SCALE,
    paramCount: NEDO_PARAM_COUNT,
    tensors,
  };
}

/**
 * Deterministic fallback weights initialized identically to LearnedOptimizer's
 * un-trained base state (LayerNorm gammas = 1, small structured descent bias,
 * scale_head bias = ln(3)) when no remote weight pack URL is provided.
 */
export function createFallbackWeights(): NedoWeights {
  const tensors: Record<string, Float32Array> = {};
  for (const spec of NEDO_WEIGHT_SPECS) {
    const arr = new Float32Array(spec.numel);
    if (spec.name.endsWith("norm1.weight") || spec.name.endsWith("norm2.weight") || spec.name === "output_norm.weight") {
      arr.fill(1.0);
    } else if (spec.name === "scale_head.2.bias") {
      arr.fill(Math.log(3.0));
    } else if (spec.name === "input_encoder.0.weight") {
      for (let out = 0; out < 96; out++) {
        for (let inp = 0; inp < 9; inp++) {
          arr[out * 9 + inp] = out % 9 === inp ? -0.35 : 0.0;
        }
      }
    } else if (spec.name === "input_encoder.2.weight" || spec.name === "direction_head.0.weight") {
      for (let i = 0; i < 96; i++) {
        arr[i * 96 + i] = 0.65;
      }
    } else if (spec.name === "direction_head.2.weight") {
      for (let c = 0; c < 3; c++) {
        for (let k = 0; k < 96; k++) {
          if (k % 9 === c) arr[c * 96 + k] = 0.55;
        }
      }
    }
    tensors[spec.name] = arr;
  }

  return {
    width: NEDO_NETWORK_WIDTH,
    depth: NEDO_NETWORK_DEPTH,
    initialScale: NEDO_INITIAL_SCALE,
    paramCount: NEDO_PARAM_COUNT,
    tensors,
  };
}

/**
 * Pack all 24 tensors into a single contiguous Float32Array for GPU upload.
 * Layout order matches NEDO_WEIGHT_SPECS (113,574 floats = 454,296 bytes).
 */
export function packWeightsFlat(weights: NedoWeights): {
  buffer: Float32Array;
  offsets: Record<string, number>;
} {
  const buffer = new Float32Array(NEDO_PARAM_COUNT);
  const offsets: Record<string, number> = {};
  let cursor = 0;
  for (const spec of NEDO_WEIGHT_SPECS) {
    const t = weights.tensors[spec.name];
    if (!t || t.length !== spec.numel) {
      throw new Error(`Missing or invalid weight tensor: ${spec.name}`);
    }
    offsets[spec.name] = cursor;
    buffer.set(t, cursor);
    cursor += spec.numel;
  }
  return { buffer, offsets };
}

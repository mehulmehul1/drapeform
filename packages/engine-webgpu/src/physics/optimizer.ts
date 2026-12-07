import type { MeshGraph, NedoWeights, ParityIterationResult, PhysicsModel } from "./types.js";

export interface OptimizerHistory {
  lastGradient: Float32Array;
  lastUpdate: Float32Array;
  logScale: [number, number, number];
}

export interface OptimizerForwardResult extends ParityIterationResult {
  hidden: Float32Array;
  pooledHidden: Float32Array;
  rmsGradient: number;
  history: OptimizerHistory;
}

const WIDTH = 96;
const LN_EPS = 1e-5;
const MIN_LOG_SCALE = -20;
const TINY = 1.1754943508222875e-38;
const INV_SQRT2 = 0.7071067811865476;

function softClip(x: number): number {
  return 10 * Math.tanh(x * 0.1);
}

function silu(x: number): number {
  return x / (1 + Math.exp(-x));
}

function erfApprox(x: number): number {
  const ax = Math.abs(x);
  if (ax > 6) return x >= 0 ? 1 : -1;
  const t = 1 / (1 + 0.3275911 * ax);
  const poly =
    t *
    (0.254829592 +
      t *
        (-0.284496736 +
          t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const y = 1 - poly * Math.exp(-ax * ax);
  return x >= 0 ? y : -y;
}

function gelu(x: number): number {
  return 0.5 * x * (1 + erfApprox(x * INV_SQRT2));
}

function tensor(weights: NedoWeights, name: string): Float32Array {
  const value = weights.tensors[name];
  if (!value) throw new Error(`Missing NeDO tensor ${name}`);
  return value;
}

function linear(
  input: ArrayLike<number>,
  weight: Float32Array,
  bias: Float32Array,
  outDim: number,
  inDim: number,
): Float32Array {
  const out = new Float32Array(outDim);
  for (let o = 0; o < outDim; o++) {
    let acc = bias[o]!;
    const row = o * inDim;
    for (let k = 0; k < inDim; k++) {
      acc += input[k]! * weight[row + k]!;
    }
    out[o] = acc;
  }
  return out;
}

function layerNorm(input: Float32Array, gamma: Float32Array, beta: Float32Array): Float32Array {
  let sum = 0;
  for (const x of input) sum += x;
  const mean = sum / input.length;
  let sq = 0;
  for (const x of input) {
    const d = x - mean;
    sq += d * d;
  }
  const invStd = 1 / Math.sqrt(sq / input.length + LN_EPS);
  const out = new Float32Array(input.length);
  for (let i = 0; i < input.length; i++) {
    out[i] = (input[i]! - mean) * invStd * gamma[i]! + beta[i]!;
  }
  return out;
}

export function createInitialHistory(
  vertexCount: number,
  initialScale: number,
): OptimizerHistory {
  const initialLogScale = Math.log(initialScale);
  return {
    lastGradient: new Float32Array(vertexCount * 3),
    lastUpdate: new Float32Array(vertexCount * 3),
    logScale: [initialLogScale, initialLogScale, initialLogScale],
  };
}

export function buildNodeFeatures(
  gradient: Float32Array,
  history: OptimizerHistory,
  pinned: Uint32Array,
): { features: Float32Array; rawGradient: Float32Array; rmsGradient: number } {
  const vertexCount = pinned.length;
  const rawGradient = new Float32Array(vertexCount * 3);
  let peak = 0;
  let sumSq = 0;
  let freeCount = 0;
  for (let v = 0; v < vertexCount; v++) {
    if (pinned[v]) continue;
    freeCount++;
    for (let c = 0; c < 3; c++) {
      const g = gradient[v * 3 + c]!;
      rawGradient[v * 3 + c] = g;
      peak = Math.max(peak, Math.abs(g));
      sumSq += g * g;
    }
  }
  const denominator = Math.max(freeCount * 3, 1);
  const rmsGradient = Math.max(Math.sqrt(Math.max(sumSq / denominator, TINY)), TINY);

  const features = new Float32Array(vertexCount * 9);
  const scaleX = Math.max(Math.exp(history.logScale[0]), TINY);
  const scaleY = Math.max(Math.exp(history.logScale[1]), TINY);
  const scaleZ = Math.max(Math.exp(history.logScale[2]), TINY);
  for (let v = 0; v < vertexCount; v++) {
    const pinnedVertex = pinned[v] !== 0;
    for (let c = 0; c < 3; c++) {
      features[v * 9 + c] = softClip(rawGradient[v * 3 + c]! / rmsGradient);
      features[v * 9 + 3 + c] = pinnedVertex
        ? 0
        : softClip(history.lastGradient[v * 3 + c]! / rmsGradient);
      const axisScale = c === 0 ? scaleX : c === 1 ? scaleY : scaleZ;
      features[v * 9 + 6 + c] = pinnedVertex
        ? 0
        : softClip(history.lastUpdate[v * 3 + c]! / axisScale);
    }
  }
  return { features, rawGradient, rmsGradient };
}

export function encodeOptimizerHidden(
  features: Float32Array,
  graph: MeshGraph,
  weights: NedoWeights,
  vertexCount: number,
): { hidden: Float32Array; direction: Float32Array } {
  const wEnc0 = tensor(weights, "input_encoder.0.weight");
  const bEnc0 = tensor(weights, "input_encoder.0.bias");
  const wEnc2 = tensor(weights, "input_encoder.2.weight");
  const bEnc2 = tensor(weights, "input_encoder.2.bias");
  const wNorm1 = tensor(weights, "blocks.0.norm1.weight");
  const bNorm1 = tensor(weights, "blocks.0.norm1.bias");
  const wProj = tensor(weights, "blocks.0.projection.weight");
  const bProj = tensor(weights, "blocks.0.projection.bias");
  const wNorm2 = tensor(weights, "blocks.0.norm2.weight");
  const bNorm2 = tensor(weights, "blocks.0.norm2.bias");
  const wMlp0 = tensor(weights, "blocks.0.mlp.0.weight");
  const bMlp0 = tensor(weights, "blocks.0.mlp.0.bias");
  const wMlp2 = tensor(weights, "blocks.0.mlp.2.weight");
  const bMlp2 = tensor(weights, "blocks.0.mlp.2.bias");
  const wOutNorm = tensor(weights, "output_norm.weight");
  const bOutNorm = tensor(weights, "output_norm.bias");
  const wDir0 = tensor(weights, "direction_head.0.weight");
  const bDir0 = tensor(weights, "direction_head.0.bias");
  const wDir2 = tensor(weights, "direction_head.2.weight");
  const bDir2 = tensor(weights, "direction_head.2.bias");

  const h0All = new Float32Array(vertexCount * WIDTH);
  const norm1All = new Float32Array(vertexCount * WIDTH);
  for (let v = 0; v < vertexCount; v++) {
    const feat = features.subarray(v * 9, v * 9 + 9);
    const pre0 = linear(feat, wEnc0, bEnc0, WIDTH, 9);
    for (let i = 0; i < WIDTH; i++) pre0[i] = silu(pre0[i]!);
    const h0 = linear(pre0, wEnc2, bEnc2, WIDTH, WIDTH);
    h0All.set(h0, v * WIDTH);
    norm1All.set(layerNorm(h0, wNorm1, bNorm1), v * WIDTH);
  }

  const hidden = new Float32Array(vertexCount * WIDTH);
  const direction = new Float32Array(vertexCount * 3);
  for (let v = 0; v < vertexCount; v++) {
    const start = graph.rowPtr[v]!;
    const end = graph.rowPtr[v + 1]!;
    const degree = Math.max(end - start, 1);
    const meanNeighbor = new Float32Array(WIDTH);
    for (let edge = start; edge < end; edge++) {
      const nb = graph.neighbors[edge]!;
      for (let c = 0; c < WIDTH; c++) {
        meanNeighbor[c] = meanNeighbor[c]! + norm1All[nb * WIDTH + c]!;
      }
    }
    for (let c = 0; c < WIDTH; c++) meanNeighbor[c] = meanNeighbor[c]! / degree;

    const projected = linear(meanNeighbor, wProj, bProj, WIDTH, WIDTH);
    const residual = new Float32Array(WIDTH);
    for (let c = 0; c < WIDTH; c++) {
      residual[c] = h0All[v * WIDTH + c]! + projected[c]!;
    }
    const norm2 = layerNorm(residual, wNorm2, bNorm2);

    const mlpHiddenPre = linear(norm2, wMlp0, bMlp0, 384, WIDTH);
    const mlpHidden = new Float32Array(384);
    for (let i = 0; i < 384; i++) mlpHidden[i] = gelu(mlpHiddenPre[i]!);
    const mlpOut = linear(mlpHidden, wMlp2, bMlp2, WIDTH, 384);
    const h1 = new Float32Array(WIDTH);
    for (let c = 0; c < WIDTH; c++) h1[c] = residual[c]! + mlpOut[c]!;
    const outputNormed = layerNorm(h1, wOutNorm, bOutNorm);
    hidden.set(outputNormed, v * WIDTH);

    const dirPre = linear(outputNormed, wDir0, bDir0, WIDTH, WIDTH);
    for (let i = 0; i < WIDTH; i++) dirPre[i] = silu(dirPre[i]!);
    const dirOut = linear(dirPre, wDir2, bDir2, 3, WIDTH);
    for (let c = 0; c < 3; c++) direction[v * 3 + c] = Math.tanh(dirOut[c]!);
  }
  return { hidden, direction };
}

export function runNedoOptimizerIteration(
  model: PhysicsModel,
  weights: NedoWeights,
  gradient: Float32Array,
  history: OptimizerHistory = createInitialHistory(model.vertexCount, weights.initialScale),
): OptimizerForwardResult {
  const { features, rawGradient, rmsGradient } = buildNodeFeatures(
    gradient,
    history,
    model.pinned,
  );
  const { hidden, direction } = encodeOptimizerHidden(
    features,
    model.graph,
    weights,
    model.vertexCount,
  );

  const pooledHidden = new Float32Array(WIDTH);
  for (let v = 0; v < model.vertexCount; v++) {
    for (let c = 0; c < WIDTH; c++) {
      pooledHidden[c] = pooledHidden[c]! + hidden[v * WIDTH + c]!;
    }
  }
  for (let c = 0; c < WIDTH; c++) pooledHidden[c] = pooledHidden[c]! / Math.max(model.vertexCount, 1);

  const wScale0 = tensor(weights, "scale_head.0.weight");
  const bScale0 = tensor(weights, "scale_head.0.bias");
  const wScale2 = tensor(weights, "scale_head.2.weight");
  const bScale2 = tensor(weights, "scale_head.2.bias");
  const scaleHiddenPre = linear(pooledHidden, wScale0, bScale0, WIDTH, WIDTH);
  for (let i = 0; i < WIDTH; i++) scaleHiddenPre[i] = silu(scaleHiddenPre[i]!);
  const scaleOut = linear(scaleHiddenPre, wScale2, bScale2, 3, WIDTH);
  const controller: [number, number, number] = [0, 0, 0];
  const nextLogScale: [number, number, number] = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    controller[c] = 2 * Math.tanh(scaleOut[c]! * 0.5) - 1;
    nextLogScale[c] = Math.max(history.logScale[c]! + controller[c]!, MIN_LOG_SCALE);
  }

  const updateDelta = new Float32Array(model.vertexCount * 3);
  const nextLastGradient = new Float32Array(rawGradient);
  const nextLastUpdate = new Float32Array(model.vertexCount * 3);
  for (let v = 0; v < model.vertexCount; v++) {
    for (let c = 0; c < 3; c++) {
      const update = Math.exp(nextLogScale[c]!) * direction[v * 3 + c]!;
      updateDelta[v * 3 + c] = update;
      nextLastUpdate[v * 3 + c] = update;
    }
  }

  return {
    features,
    direction,
    scaleController: controller,
    updateDelta,
    nextLastGradient,
    nextLastUpdate,
    nextLogScale,
    hidden,
    pooledHidden,
    rmsGradient,
    history: {
      lastGradient: nextLastGradient,
      lastUpdate: nextLastUpdate,
      logScale: nextLogScale,
    },
  };
}

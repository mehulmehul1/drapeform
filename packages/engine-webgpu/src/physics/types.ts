export interface PhysicsMaterial {
  density: number;
  triKe: number;
  triKa: number;
  edgeKe: number;
  friction: number;
  clothFriction: number;
}

export interface PhysicsConfig {
  dt: number;
  gravity: number;
  /** Fraction of velocity removed per step; zero preserves momentum. */
  dampingRate: number;
  bodyContactRadius: number;
  bodyContactStiffness: number;
  clothContactRadius: number;
  clothContactStiffness: number;
  frictionEps: number;
}

export interface SolverConfig {
  iterations: number;
  dat: boolean;
  queryRadius: number;
  datGamma: number;
  predictorGravity: boolean;
  filterRings: number;
  edgeEps: number;
  reuseContacts: boolean;
}

export interface MeshGraph {
  rowPtr: Uint32Array;
  neighbors: Uint32Array;
  maxDegree: number;
}

export interface StitchConstraints {
  /** Flattened Int32Array of length S * 3: (i, j, k) per row. */
  indices: Int32Array;
  /** Length S: interpolation ratio r in [0, 1]. */
  ratios: Float32Array;
  stiffness: number;
  /** Length A: attachment vertex indices. */
  attachmentIds: Uint32Array;
  /** Length A * 3: target positions in meters. */
  attachmentTargets: Float32Array;
  attachmentStiffness: number;
}

export interface BodyPlaneCollider {
  type: "plane";
  y: number;
  normal: [number, number, number];
  displacement?: [number, number, number];
}

export interface BodyMeshCollider {
  type: "mesh";
  positions: Float32Array;
  faces: Uint32Array;
  prevPositions?: Float32Array;
}

export type BodyCollider = BodyPlaneCollider | BodyMeshCollider;

export interface PhysicsModel {
  vertexCount: number;
  faceCount: number;
  edgeCount: number;
  hingeCount: number;
  rest: Float32Array;
  uv0: Float32Array;
  faces: Uint32Array;
  edges: Uint32Array;
  hinges: Int32Array;
  bendingWeight: Float32Array;
  dmInverse: Float32Array;
  faceArea: Float32Array;
  vertexMass: Float32Array;
  restEdgeLength: Float32Array;
  /** 1 = pinned, 0 = free. */
  pinned: Uint32Array;
  pinTargets: Float32Array;
  graph: MeshGraph;
  /** Sorted packed u32 pairs (v, f) excluded from cloth VT contact. */
  vtFilterPairs: Uint32Array;
  /** Sorted packed u32 pairs (eA, eB) excluded from cloth EE contact. */
  eeFilterPairs: Uint32Array;
  stitches: StitchConstraints;
  material: PhysicsMaterial;
  config: PhysicsConfig;
}

export interface NedoTensorSpec {
  name: string;
  shape: readonly number[];
  numel: number;
  offsetBytesFp32: number;
  offsetBytesFp16: number;
}

export interface NedoWeights {
  width: number;
  depth: number;
  initialScale: number;
  paramCount: number;
  tensors: Record<string, Float32Array>;
}

export interface EnergyTerms {
  total: number;
  inertia: number;
  stretching: number;
  bending: number;
  gravity: number;
  body_contact: number;
  body_friction: number;
  cloth_contact: number;
  cloth_friction: number;
  stitch: number;
  attachment: number;
}

export interface ParityIterationResult {
  features: Float32Array;
  direction: Float32Array;
  scaleController: [number, number, number];
  updateDelta: Float32Array;
  nextLastGradient: Float32Array;
  nextLastUpdate: Float32Array;
  nextLogScale: [number, number, number];
}

export interface SolverDiagnostics {
  frame: number;
  iterationsPerStep: number;
  lastStepMs: number;
  lastIterMs: number;
  nanCount: number;
  maxDisplacement: number;
  maxStrain: number;
  bboxMin: [number, number, number];
  bboxMax: [number, number, number];
  exploded: boolean;
  vtPairCount: number;
  eePairCount: number;
}

export interface GrabState {
  active: boolean;
  vertexIndex: number;
  target: [number, number, number];
  stiffness: number;
  radius: number;
}

export const DEFAULT_MATERIAL: PhysicsMaterial = {
  density: 0.2,
  triKe: 10.0,
  triKa: 20.0,
  edgeKe: 1e-3,
  friction: 0.6,
  clothFriction: 0.6,
};

export const DEFAULT_PHYSICS_CONFIG: PhysicsConfig = {
  dt: 1 / 300,
  gravity: 9.81,
  dampingRate: 0.0,
  bodyContactRadius: 0.002,
  bodyContactStiffness: 1000.0,
  clothContactRadius: 0.002,
  clothContactStiffness: 1000.0,
  frictionEps: (1 / 300) * 0.01,
};

export const DEFAULT_SOLVER_CONFIG: SolverConfig = {
  iterations: 15,
  dat: true,
  queryRadius: 0.012,
  datGamma: 0.85,
  predictorGravity: false,
  filterRings: 2,
  edgeEps: 1e-5,
  reuseContacts: false,
};

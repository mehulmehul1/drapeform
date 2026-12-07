/// <reference types="@webgpu/types" />
import type { ExtendedPhysicsModel } from "./model.js";
import {
  BODY_CONTACT_WGSL,
  DAT_WGSL,
  ENERGY_GRAD_WGSL,
  NORMALS_STRAIN_WGSL,
  OPTIMIZER_WGSL,
  SPATIAL_HASH_WGSL,
} from "./wgsl.js";
import { packWeightsFlat } from "./weights.js";
import type {
  BodyCollider,
  NedoWeights,
  PhysicsMaterial,
  SolverConfig,
  SolverDiagnostics,
} from "./types.js";
import { DEFAULT_SOLVER_CONFIG } from "./types.js";

export interface WebGpuNedoSolverOptions {
  device: GPUDevice;
  model: ExtendedPhysicsModel;
  weights: NedoWeights;
  solver?: Partial<SolverConfig>;
  body?: BodyCollider;
  wind?: [number, number, number, number];
}

interface ComputeBinding {
  pipeline: GPUComputePipeline;
  bindGroup: GPUBindGroup;
  workgroups: number;
}

const HASH_TABLE_SIZE = 16384;
const HASH_BUCKET_CAP = 16;
const OPT_WIDTH = 96;
const ENERGY_PARAM_BYTES = 144;
const OPT_PARAM_BYTES = 32;
const HASH_PARAM_BYTES = 48;
const DAT_PARAM_BYTES = 48;
const BODY_PARAM_BYTES = 64;
const NS_PARAM_BYTES = 16;

function ceilDiv(n: number, d: number): number {
  return Math.max(1, Math.ceil(n / d));
}

function paddedByteLength(length: number): number {
  return Math.max(4, Math.ceil(length / 4) * 4);
}

function makeBuffer(
  device: GPUDevice,
  label: string,
  dataOrSize: ArrayBufferView<ArrayBufferLike> | ArrayBuffer | number,
  usage: number,
): GPUBuffer {
  const size =
    typeof dataOrSize === "number"
      ? paddedByteLength(dataOrSize)
      : paddedByteLength(dataOrSize.byteLength);
  const buffer = device.createBuffer({ label, size, usage });
  if (typeof dataOrSize !== "number") {
    device.queue.writeBuffer(buffer, 0, dataOrSize as GPUAllowSharedBufferSource);
  }
  return buffer;
}

function computePipeline(
  device: GPUDevice,
  label: string,
  code: string,
  entryPoint: string,
): GPUComputePipeline {
  const module = device.createShaderModule({ label: `${label}.module`, code });
  return device.createComputePipeline({
    label,
    layout: "auto",
    compute: { module, entryPoint },
  });
}

function binding(
  device: GPUDevice,
  code: string,
  entryPoint: string,
  resources: Array<GPUBuffer | null>,
  workgroups: number,
  label = entryPoint,
): ComputeBinding {
  const pipeline = computePipeline(device, label, code, entryPoint);
  const bindGroup = device.createBindGroup({
    label: `${label}.bindGroup`,
    layout: pipeline.getBindGroupLayout(0),
    entries: resources.flatMap((buffer, index) =>
      buffer ? [{ binding: index, resource: { buffer } }] : [],
    ),
  });
  return { pipeline, bindGroup, workgroups };
}

function dispatch(pass: GPUComputePassEncoder, item: ComputeBinding): void {
  pass.setPipeline(item.pipeline);
  pass.setBindGroup(0, item.bindGroup);
  pass.dispatchWorkgroups(item.workgroups);
}

function energyUniform(
  model: ExtendedPhysicsModel,
  bodyEnabled: boolean,
  wind: [number, number, number, number],
): ArrayBuffer {
  const out = new ArrayBuffer(ENERGY_PARAM_BYTES);
  const u32 = new Uint32Array(out);
  const f32 = new Float32Array(out);
  u32[0] = model.vertexCount;
  u32[1] = model.faceCount;
  u32[2] = model.hingeCount;
  u32[3] = model.stitches.ratios.length;
  u32[4] = model.stitches.attachmentIds.length;
  u32[5] = 1;
  u32[6] = bodyEnabled ? 1 : 0;
  u32[7] = 0;
  f32[8] = model.config.dt;
  f32[9] = model.config.gravity;
  f32[10] = model.material.triKe;
  f32[11] = model.material.triKa + model.material.triKe;
  f32[12] = 100000.0;
  f32[13] = model.config.bodyContactRadius;
  f32[14] = model.config.bodyContactStiffness;
  f32[15] = model.material.friction;
  f32[16] = model.config.clothContactRadius;
  f32[17] = model.config.clothContactStiffness;
  f32[18] = model.material.clothFriction;
  f32[19] = model.config.frictionEps;
  f32[20] = DEFAULT_SOLVER_CONFIG.edgeEps;
  f32[21] = model.stitches.stiffness;
  f32[22] = model.stitches.attachmentStiffness;
  u32[23] = 0;
  f32[24] = wind[0];
  f32[25] = wind[1];
  f32[26] = wind[2];
  f32[27] = wind[3];
  f32[28] = 0;
  f32[29] = 0;
  f32[30] = 0;
  f32[31] = 0;
  f32[32] = 0;
  return out;
}

export function velocityRetentionForDampingRate(dampingRate: number): number {
  return Math.max(0, Math.min(1, 1 - dampingRate));
}

function optimizerUniform(vertexCount: number, dt: number, damping: number): ArrayBuffer {
  const out = new ArrayBuffer(OPT_PARAM_BYTES);
  const u32 = new Uint32Array(out);
  const f32 = new Float32Array(out);
  u32[0] = vertexCount;
  u32[1] = ceilDiv(vertexCount, 64);
  u32[2] = 0;
  u32[3] = 1;
  f32[4] = dt;
  f32[5] = damping;
  return out;
}

function hashUniform(model: ExtendedPhysicsModel, solver: SolverConfig): ArrayBuffer {
  const out = new ArrayBuffer(HASH_PARAM_BYTES);
  const u32 = new Uint32Array(out);
  const f32 = new Float32Array(out);
  u32[0] = model.vertexCount;
  u32[1] = model.faceCount;
  u32[2] = model.edgeCount;
  u32[3] = HASH_TABLE_SIZE;
  u32[4] = HASH_BUCKET_CAP;
  u32[5] = model.vertexCount * 8;
  u32[6] = model.edgeCount * 8;
  f32[8] = Math.max(solver.queryRadius, model.config.clothContactRadius * 2);
  f32[9] = solver.queryRadius;
  f32[10] = solver.edgeEps;
  return out;
}

function datUniform(model: ExtendedPhysicsModel, solver: SolverConfig): ArrayBuffer {
  const out = new ArrayBuffer(DAT_PARAM_BYTES);
  const u32 = new Uint32Array(out);
  const f32 = new Float32Array(out);
  u32[0] = model.vertexCount;
  u32[1] = model.faceCount;
  u32[2] = model.edgeCount;
  u32[3] = model.vertexCount * 8;
  u32[4] = model.edgeCount * 8;
  f32[5] = solver.datGamma;
  f32[6] = Math.max(model.config.clothContactRadius, 1e-4);
  f32[7] = solver.queryRadius;
  f32[8] = solver.edgeEps;
  return out;
}

function bodyUniform(
  model: ExtendedPhysicsModel,
  body: BodyCollider | undefined,
  queryRadius: number,
): ArrayBuffer {
  const out = new ArrayBuffer(BODY_PARAM_BYTES);
  const u32 = new Uint32Array(out);
  const f32 = new Float32Array(out);
  u32[0] = model.vertexCount;
  u32[1] = body?.type === "mesh" ? body.faces.length / 3 : 0;
  u32[2] = HASH_TABLE_SIZE;
  u32[3] = HASH_BUCKET_CAP;
  f32[4] = Math.max(queryRadius, 0.01);
  f32[5] = queryRadius;
  f32[6] = body?.type === "plane" ? body.y : -100000;
  f32[8] = body?.type === "plane" ? body.normal[0] : 0;
  f32[9] = body?.type === "plane" ? body.normal[1] : 1;
  f32[10] = body?.type === "plane" ? body.normal[2] : 0;
  f32[11] = 0;
  const disp = body?.type === "plane" ? body.displacement ?? [0, 0, 0] : [0, 0, 0];
  f32[12] = disp[0]!;
  f32[13] = disp[1]!;
  f32[14] = disp[2]!;
  f32[15] = 0;
  return out;
}

function nsUniform(model: ExtendedPhysicsModel): ArrayBuffer {
  const out = new ArrayBuffer(NS_PARAM_BYTES);
  const u32 = new Uint32Array(out);
  u32[0] = model.vertexCount;
  u32[1] = model.faceCount;
  return out;
}

function packStitchRows(model: ExtendedPhysicsModel): Uint32Array {
  const count = model.stitches.ratios.length;
  const rows = new Uint32Array(Math.max(1, count * 4));
  const f32 = new Float32Array(rows.buffer);
  for (let s = 0; s < count; s++) {
    rows[s * 4] = model.stitches.indices[s * 3]!;
    rows[s * 4 + 1] = model.stitches.indices[s * 3 + 1]!;
    rows[s * 4 + 2] = model.stitches.indices[s * 3 + 2]!;
    f32[s * 4 + 3] = model.stitches.ratios[s]!;
  }
  return rows;
}

export class WebGpuNedoSolver {
  readonly device: GPUDevice;
  readonly model: ExtendedPhysicsModel;
  readonly config: SolverConfig;
  readonly body?: BodyCollider;

  private readonly buffers: GPUBuffer[] = [];
  private readonly pos: GPUBuffer;
  private readonly candidate: GPUBuffer;
  private readonly proposed: GPUBuffer;
  private datOut!: GPUBuffer;
  private readonly readback: GPUBuffer;
  private pinnedBuffer!: GPUBuffer;
  private pinTargetsBuffer!: GPUBuffer;
  private energyParamsBuffer!: GPUBuffer;
  private massBuffer!: GPUBuffer;
  private bendingWeightsBuffer!: GPUBuffer;
  private readonly bindings: Record<string, ComputeBinding> = {};
  private readonly iterations: number;
  private readonly useDat: boolean;
  private readonly vertexCount: number;
  private readonly positionBytes: number;
  private frame = 0;
  private disposed = false;

  constructor(options: WebGpuNedoSolverOptions) {
    this.device = options.device;
    this.model = options.model;
    this.config = { ...DEFAULT_SOLVER_CONFIG, ...options.solver };
    this.body = options.body;
    this.iterations = Math.max(1, Math.round(this.config.iterations));
    this.useDat = this.config.dat;
    this.vertexCount = this.model.vertexCount;
    this.positionBytes = this.vertexCount * 3 * 4;

    const device = this.device;
    const model = this.model;
    const storage = 128 | 4 | 8; // STORAGE | COPY_SRC | COPY_DST
    const uniformUsage = 64 | 8; // UNIFORM | COPY_DST
    const track = <T extends GPUBuffer>(buffer: T): T => {
      this.buffers.push(buffer);
      return buffer;
    };
    const buf = (
      label: string,
      dataOrSize: ArrayBufferView<ArrayBufferLike> | ArrayBuffer | number,
      usage = storage,
    ): GPUBuffer => track(makeBuffer(device, label, dataOrSize, usage));

    const v3 = this.positionBytes;
    this.pos = buf("pos", model.rest);
    const vel = buf("vel", v3);
    const inertial = buf("inertial", v3);
    this.candidate = buf("candidate", model.rest);
    this.proposed = buf("proposed", v3);
    this.datOut = buf("datOut", v3);
    const datDisp = buf("datDisp", v3);
    const datFractions = buf("datFractions", this.vertexCount * 4);
    const datRefresh = buf("datRefresh", 8);
    const vertBounds = buf("vertBounds", this.vertexCount * 6 * 4);
    const faceBounds = buf("faceBounds", model.faceCount * 6 * 4);
    const edgeBounds = buf("edgeBounds", model.edgeCount * 6 * 4);
    this.readback = track(
      device.createBuffer({
        label: "positionReadback",
        size: this.positionBytes,
        usage: 8 | 1, // COPY_DST | MAP_READ
      }),
    );

    const pinned = buf("pinned", model.pinned);
    const pinTargets = buf("pinTargets", model.pinTargets);
    this.pinnedBuffer = pinned;
    this.pinTargetsBuffer = pinTargets;
    const mass = buf("mass", model.vertexMass);
    this.massBuffer = mass;
    const faces = buf("faces", model.faces);
    const edges = buf("edges", model.edges);
    const hinges = buf("hinges", new Uint32Array(model.hinges.buffer.slice(0)));
    const bendingWeights = buf("bendingWeights", model.bendingWeight);
    this.bendingWeightsBuffer = bendingWeights;
    const dmInverse = buf("dmInverse", model.dmInverse);
    const faceArea = buf("faceArea", model.faceArea);
    const stitchRows = buf("stitchRows", packStitchRows(model));
    const attachIds = buf("attachIds", model.stitches.attachmentIds.length ? model.stitches.attachmentIds : new Uint32Array(1));
    const attachTargets = buf("attachTargets", model.stitches.attachmentTargets.length ? model.stitches.attachmentTargets : new Float32Array(3));
    const graphRows = buf("graphRows", model.graph.rowPtr);
    const graphNeighbors = buf("graphNeighbors", model.graph.neighbors);
    const vtRowPtr = buf("vtRowPtr", model.vtFilterCsr.rowPtr);
    const vtCols = buf("vtCols", model.vtFilterCsr.cols.length ? model.vtFilterCsr.cols : new Uint32Array(1));
    const eeRowPtr = buf("eeRowPtr", model.eeFilterCsr.rowPtr);
    const eeCols = buf("eeCols", model.eeFilterCsr.cols.length ? model.eeFilterCsr.cols : new Uint32Array(1));

    const gradAtomic = buf("gradAtomic", v3);
    const energyAtomic = buf("energyAtomic", 16 * 4);
    const bodyPlanes = buf("bodyPlanes", this.vertexCount * 9 * 4);
    const normals = buf("normals", this.vertexCount * 5 * 4);
    const normalsAccum = buf("normalsAccum", this.vertexCount * 4 * 4);
    const strainAccum = buf("strainAccum", this.vertexCount * 2 * 4);

    const weightsFlat = packWeightsFlat(options.weights).buffer;
    const weights = buf("weights", weightsFlat);
    const rawGrad = buf("rawGrad", v3);
    const lastGrad = buf("lastGrad", v3);
    const lastUpdate = buf("lastUpdate", v3);
    const initialLogScale = new Float32Array(6);
    initialLogScale[0] = initialLogScale[1] = initialLogScale[2] = Math.log(options.weights.initialScale);
    const logScale = buf("logScale", initialLogScale);
    const statGroups = ceilDiv(this.vertexCount, 64);
    const statPartials = buf("statPartials", statGroups * 3 * 4);
    const rms = buf("rms", 4);
    const hidden = buf("hidden", (2 * this.vertexCount * OPT_WIDTH + this.vertexCount * 9) * 4);
    const normOut = buf("normOut", this.vertexCount * OPT_WIDTH * 4);
    const dirOut = buf("dirOut", v3);
    const pool = buf("pool", OPT_WIDTH * 4);

    const maxVtPairs = this.vertexCount * 8;
    const maxEePairs = model.edgeCount * 8;
    const pairCounts = buf("pairCounts", 8);
    const vtPairs = buf("vtPairs", maxVtPairs * 2 * 4);
    const eePairs = buf("eePairs", maxEePairs * 2 * 4);
    const faceBucketCounts = buf("faceBucketCounts", HASH_TABLE_SIZE * 4);
    const faceBucketItems = buf("faceBucketItems", HASH_TABLE_SIZE * HASH_BUCKET_CAP * 4);
    const edgeBucketCounts = buf("edgeBucketCounts", HASH_TABLE_SIZE * 4);
    const edgeBucketItems = buf("edgeBucketItems", HASH_TABLE_SIZE * HASH_BUCKET_CAP * 4);

    const energyParams = buf("energyParams", new Uint8Array(energyUniform(model, Boolean(this.body), options.wind ?? [0, 0, 0, 0])), uniformUsage);
    this.energyParamsBuffer = energyParams;
    const optParams = buf("optParams", new Uint8Array(optimizerUniform(this.vertexCount, model.config.dt, velocityRetentionForDampingRate(model.config.dampingRate))), uniformUsage);
    const hashParams = buf("hashParams", new Uint8Array(hashUniform(model, this.config)), uniformUsage);
    const datParams = buf("datParams", new Uint8Array(datUniform(model, this.config)), uniformUsage);
    const bodyParams = buf("bodyParams", new Uint8Array(bodyUniform(model, this.body, this.config.queryRadius)), uniformUsage);
    const nsParams = buf("nsParams", new Uint8Array(nsUniform(model)), uniformUsage);

    // Body collider resources. Plane mode only needs the uniform + output plane array;
    // mesh mode uses a second spatial hash over the body triangles.
    let bodyPosition = buf("bodyPosition", new Float32Array(3));
    let bodyPrevPosition = buf("bodyPrevPosition", new Float32Array(3));
    let bodyFaces = buf("bodyFaces", new Uint32Array(3));
    const bodyBucketCounts = buf("bodyBucketCounts", HASH_TABLE_SIZE * 4);
    const bodyBucketItems = buf("bodyBucketItems", HASH_TABLE_SIZE * HASH_BUCKET_CAP * 4);
    if (this.body?.type === "mesh") {
      bodyPosition = buf("bodyPositionMesh", this.body.positions);
      bodyPrevPosition = buf("bodyPrevPositionMesh", this.body.prevPositions ?? this.body.positions);
      bodyFaces = buf("bodyFacesMesh", this.body.faces);
    }

    const e = ENERGY_GRAD_WGSL;
    const h = SPATIAL_HASH_WGSL;
    const o = OPTIMIZER_WGSL;
    const n = NORMALS_STRAIN_WGSL;
    const b = BODY_CONTACT_WGSL;
    const d = DAT_WGSL;

    this.bindings.bodyPlaneFill = binding(device, b, "body_plane_fill", [bodyParams, this.candidate, bodyPlanes], ceilDiv(this.vertexCount, 64));
    this.bindings.bodyHashClear = binding(device, b, "body_hash_clear", [bodyParams, bodyBucketCounts], ceilDiv(HASH_TABLE_SIZE, 64));
    this.bindings.bodyHashInsert = binding(device, b, "body_hash_insert", [bodyParams, bodyPosition, bodyFaces, bodyBucketCounts, bodyBucketItems], ceilDiv(Math.max(1, bodyUniformMeshFaceCount(this.body)), 64));
    this.bindings.bodyMeshQuery = binding(device, b, "body_mesh_query", [bodyParams, this.candidate, bodyPosition, bodyPrevPosition, bodyFaces, bodyBucketCounts, bodyBucketItems, bodyPlanes], ceilDiv(this.vertexCount, 64));

    this.bindings.nsClear = binding(device, n, "ns_clear", [nsParams, null, null, null, null, normalsAccum, strainAccum], ceilDiv(this.vertexCount * 4, 64));
    this.bindings.nsAccumulate = binding(device, n, "ns_accumulate", [nsParams, this.candidate, faces, dmInverse, faceArea, normalsAccum, strainAccum], ceilDiv(model.faceCount, 64));
    this.bindings.nsFinalize = binding(device, n, "ns_finalize", [nsParams, null, null, null, null, normalsAccum, strainAccum, normals], ceilDiv(this.vertexCount, 64));

    this.bindings.hashClearFaces = binding(device, h, "hash_clear", [hashParams, faceBucketCounts, pairCounts], ceilDiv(HASH_TABLE_SIZE, 64));
    this.bindings.hashClearEdges = binding(device, h, "hash_clear", [hashParams, edgeBucketCounts, pairCounts], ceilDiv(HASH_TABLE_SIZE, 64));
    this.bindings.hashInsertFaces = binding(device, h, "hash_insert_faces", [hashParams, this.candidate, faces, faceBucketCounts, faceBucketItems], ceilDiv(model.faceCount, 64));
    this.bindings.hashQueryVt = binding(device, h, "hash_query_vt", [hashParams, this.candidate, faces, faceBucketCounts, faceBucketItems, vtRowPtr, vtCols, vtPairs, pairCounts], ceilDiv(this.vertexCount, 64));
    this.bindings.hashInsertEdges = binding(device, h, "hash_insert_edges", [hashParams, this.candidate, edges, edgeBucketCounts, edgeBucketItems], ceilDiv(model.edgeCount, 64));
    this.bindings.hashQueryEe = binding(device, h, "hash_query_ee", [hashParams, this.candidate, edges, edgeBucketCounts, edgeBucketItems, eeRowPtr, eeCols, eePairs, pairCounts], ceilDiv(model.edgeCount, 64));

    this.bindings.zeroEnergy = binding(device, e, "zero_energy_and_grad", [energyParams, gradAtomic, energyAtomic], ceilDiv(Math.max(this.vertexCount * 3, 64), 64));
    this.bindings.vertexGrad = binding(device, e, "vertex_grad", [energyParams, this.candidate, inertial, this.pos, mass, bodyPlanes, normals, gradAtomic, energyAtomic], ceilDiv(this.vertexCount, 64));
    this.bindings.stretchingGrad = binding(device, e, "stretching_grad", [energyParams, this.candidate, faces, dmInverse, faceArea, gradAtomic, energyAtomic], ceilDiv(model.faceCount, 64));
    this.bindings.bendingGrad = binding(device, e, "bending_grad", [energyParams, this.candidate, hinges, bendingWeights, gradAtomic, energyAtomic], ceilDiv(Math.max(1, model.hingeCount), 64));
    this.bindings.stitchGrad = binding(device, e, "stitch_grad", [energyParams, this.candidate, stitchRows, attachIds, attachTargets, gradAtomic, energyAtomic], ceilDiv(Math.max(1, model.stitches.ratios.length, model.stitches.attachmentIds.length), 64));
    this.bindings.clothVtGrad = binding(device, e, "cloth_vt_grad", [energyParams, this.candidate, this.pos, faces, vtPairs, pairCounts, gradAtomic, energyAtomic], ceilDiv(maxVtPairs, 64));
    this.bindings.clothEeGrad = binding(device, e, "cloth_ee_grad", [energyParams, this.candidate, this.pos, edges, eePairs, pairCounts, gradAtomic, energyAtomic], ceilDiv(maxEePairs, 64));

    this.bindings.optReduce = binding(device, o, "opt_reduce_stats", [optParams, gradAtomic, pinned, rawGrad, statPartials], statGroups);
    this.bindings.optFinalizeRms = binding(device, o, "opt_finalize_rms", [optParams, null, null, null, statPartials, rms], 1);
    this.bindings.optEncode = binding(device, o, "opt_encode", [optParams, rawGrad, lastGrad, lastUpdate, logScale, pinned, rms, weights, hidden], ceilDiv(this.vertexCount, 64));
    this.bindings.optGraph = binding(device, o, "opt_graph_mlp_dir", [optParams, weights, graphRows, graphNeighbors, hidden, normOut, dirOut], ceilDiv(this.vertexCount, 64));
    this.bindings.optPool = binding(device, o, "opt_pool_mean", [optParams, normOut, pool], 1);
    this.bindings.optScale = binding(device, o, "opt_scale_step", [null, weights, pool, logScale], 1);
    this.bindings.optApply = binding(device, o, "opt_apply_update", [optParams, dirOut, logScale, rawGrad, pinned, lastGrad, lastUpdate, this.candidate, this.proposed], ceilDiv(this.vertexCount, 64));

    this.bindings.stepPrepare = binding(device, o, "step_prepare", [optParams, this.pos, pinTargets, pinned, vel, inertial, this.candidate], ceilDiv(this.vertexCount, 64));
    this.bindings.stepFinish = binding(device, o, "step_finish", [optParams, this.pos, null, null, vel, null, this.candidate], ceilDiv(this.vertexCount, 64));

    this.bindings.datInit = binding(device, d, "dat_init", [datParams, this.proposed, this.candidate, datDisp, vertBounds, datFractions, datRefresh], ceilDiv(this.vertexCount, 64));
    this.bindings.datPrimBounds = binding(device, d, "dat_prim_bounds", [datParams, this.candidate, datDisp, faces, edges, faceBounds, edgeBounds], ceilDiv(Math.max(model.faceCount, model.edgeCount), 64));
    this.bindings.datVt = binding(device, d, "dat_vt_truncate", [datParams, this.candidate, datDisp, vertBounds, faceBounds, faces, vtPairs, pairCounts, datFractions], ceilDiv(maxVtPairs, 64));
    this.bindings.datEe = binding(device, d, "dat_ee_truncate", [datParams, this.candidate, datDisp, edgeBounds, edges, eePairs, pairCounts, datFractions], ceilDiv(maxEePairs, 64));
    this.bindings.datApply = binding(device, d, "dat_apply", [datParams, this.candidate, this.candidate, datDisp, datFractions, pinned, pinTargets, this.datOut, datRefresh], ceilDiv(this.vertexCount, 64));
  }

  get positionBuffer(): GPUBuffer {
    return this.pos;
  }

  async step(readback = true): Promise<Float32Array | null> {
    if (this.disposed) throw new Error("WebGpuNedoSolver is disposed");
    const device = this.device;
    const encoder = device.createCommandEncoder({ label: `nedo-step-${this.frame}` });
    let pass = encoder.beginComputePass();

    dispatch(pass, this.bindings.stepPrepare!);

    for (let iteration = 0; iteration < this.iterations; iteration++) {
      if (this.body?.type === "mesh") {
        dispatch(pass, this.bindings.bodyHashClear!);
        dispatch(pass, this.bindings.bodyHashInsert!);
        dispatch(pass, this.bindings.bodyMeshQuery!);
      } else {
        dispatch(pass, this.bindings.bodyPlaneFill!);
      }

      dispatch(pass, this.bindings.nsClear!);
      dispatch(pass, this.bindings.nsAccumulate!);
      dispatch(pass, this.bindings.nsFinalize!);

      dispatch(pass, this.bindings.hashClearFaces!);
      dispatch(pass, this.bindings.hashClearEdges!);
      dispatch(pass, this.bindings.hashInsertFaces!);
      dispatch(pass, this.bindings.hashQueryVt!);
      dispatch(pass, this.bindings.hashInsertEdges!);
      dispatch(pass, this.bindings.hashQueryEe!);

      dispatch(pass, this.bindings.zeroEnergy!);
      dispatch(pass, this.bindings.vertexGrad!);
      dispatch(pass, this.bindings.stretchingGrad!);
      dispatch(pass, this.bindings.bendingGrad!);
      dispatch(pass, this.bindings.stitchGrad!);
      dispatch(pass, this.bindings.clothVtGrad!);
      dispatch(pass, this.bindings.clothEeGrad!);

      dispatch(pass, this.bindings.optReduce!);
      dispatch(pass, this.bindings.optFinalizeRms!);
      dispatch(pass, this.bindings.optEncode!);
      dispatch(pass, this.bindings.optGraph!);
      dispatch(pass, this.bindings.optPool!);
      dispatch(pass, this.bindings.optScale!);
      dispatch(pass, this.bindings.optApply!);

      if (this.useDat) {
        dispatch(pass, this.bindings.datInit!);
        dispatch(pass, this.bindings.datPrimBounds!);
        dispatch(pass, this.bindings.datVt!);
        dispatch(pass, this.bindings.datEe!);
        dispatch(pass, this.bindings.datApply!);
      }

      pass.end();
      encoder.copyBufferToBuffer(
        this.useDat ? this.datOut : this.proposed,
        0,
        this.candidate,
        0,
        this.positionBytes,
      );
      if (iteration + 1 < this.iterations) {
        pass = encoder.beginComputePass();
      }
    }

    const finishPass = encoder.beginComputePass();
    dispatch(finishPass, this.bindings.stepFinish!);
    finishPass.end();
    encoder.copyBufferToBuffer(this.candidate, 0, this.pos, 0, this.positionBytes);
    if (readback) {
      encoder.copyBufferToBuffer(this.pos, 0, this.readback, 0, this.positionBytes);
    }
    device.queue.submit([encoder.finish()]);

    if (!readback) {
      await device.queue.onSubmittedWorkDone();
      this.frame++;
      return null;
    }
    await this.readback.mapAsync(1);
    const mapped = this.readback.getMappedRange().slice(0);
    this.readback.unmap();
    this.frame++;
    return new Float32Array(mapped);
  }

  async readPositions(): Promise<Float32Array> {
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.pos, 0, this.readback, 0, this.positionBytes);
    this.device.queue.submit([encoder.finish()]);
    await this.readback.mapAsync(1);
    const mapped = this.readback.getMappedRange().slice(0);
    this.readback.unmap();
    return new Float32Array(mapped);
  }

  updateConstraints(pinned: Uint32Array, pinTargets: Float32Array): void {
    if (pinned.length !== this.vertexCount) {
      throw new Error(`pinned length ${pinned.length} != vertex count ${this.vertexCount}`);
    }
    if (pinTargets.length !== this.vertexCount * 3) {
      throw new Error(`pinTargets length ${pinTargets.length} != ${this.vertexCount * 3}`);
    }
    this.device.queue.writeBuffer(this.pinnedBuffer, 0, pinned as Uint32Array<ArrayBuffer>);
    this.device.queue.writeBuffer(this.pinTargetsBuffer, 0, pinTargets as Float32Array<ArrayBuffer>);
  }


  setMaterial(material: PhysicsMaterial): void {
    const values = [
      material.density,
      material.triKe,
      material.triKa,
      material.edgeKe,
      material.friction,
      material.clothFriction,
    ];
    if (!values.every((value) => Number.isFinite(value) && value >= 0)) {
      throw new Error("material values must be finite non-negative numbers");
    }
    this.model.material = { ...material };
    this.device.queue.writeBuffer(
      this.energyParamsBuffer,
      40,
      new Float32Array([material.triKe, material.triKa + material.triKe]),
    );
    this.device.queue.writeBuffer(this.energyParamsBuffer, 60, new Float32Array([material.friction]));
    this.device.queue.writeBuffer(this.energyParamsBuffer, 72, new Float32Array([material.clothFriction]));

    const vertexArea = new Float32Array(this.vertexCount);
    for (let face = 0; face < this.model.faceCount; face++) {
      const areaThird = this.model.faceArea[face]! / 3;
      vertexArea[this.model.faces[face * 3]!]! += areaThird;
      vertexArea[this.model.faces[face * 3 + 1]!]! += areaThird;
      vertexArea[this.model.faces[face * 3 + 2]!]! += areaThird;
    }
    const mass = new Float32Array(this.vertexCount);
    for (let vertex = 0; vertex < this.vertexCount; vertex++) {
      mass[vertex] = Math.max(vertexArea[vertex]! * material.density, 1e-8);
    }
    this.device.queue.writeBuffer(this.massBuffer, 0, mass as Float32Array<ArrayBuffer>);

    const bendingWeights = new Float32Array(this.model.hingeCount);
    for (let hinge = 0; hinge < this.model.hingeCount; hinge++) {
      const a = this.model.hinges[hinge * 4 + 2]!;
      const b = this.model.hinges[hinge * 4 + 3]!;
      const dx = this.model.rest[a * 3]! - this.model.rest[b * 3]!;
      const dy = this.model.rest[a * 3 + 1]! - this.model.rest[b * 3 + 1]!;
      const dz = this.model.rest[a * 3 + 2]! - this.model.rest[b * 3 + 2]!;
      bendingWeights[hinge] = material.edgeKe * Math.hypot(dx, dy, dz);
    }
    this.device.queue.writeBuffer(this.bendingWeightsBuffer, 0, bendingWeights as Float32Array<ArrayBuffer>);
  }

  setWind(wind: [number, number, number, number]): void {
    this.device.queue.writeBuffer(this.energyParamsBuffer, 96, new Float32Array(wind));
  }

  diagnostics(): SolverDiagnostics {
    return {
      frame: this.frame,
      iterationsPerStep: this.iterations,
      lastStepMs: 0,
      lastIterMs: 0,
      nanCount: 0,
      maxDisplacement: 0,
      maxStrain: 0,
      bboxMin: [0, 0, 0],
      bboxMax: [0, 0, 0],
      exploded: false,
      vtPairCount: -1,
      eePairCount: -1,
    };
  }

  dispose(): void {
    this.disposed = true;
    for (const buffer of this.buffers) buffer.destroy();
    this.buffers.length = 0;
  }
}

function bodyUniformMeshFaceCount(body: BodyCollider | undefined): number {
  return body?.type === "mesh" ? body.faces.length / 3 : 1;
}

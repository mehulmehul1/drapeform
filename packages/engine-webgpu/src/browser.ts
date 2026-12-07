import {
  decodeFallbackFramesBin,
  FABRIC_PRESETS,
  generateProceduralBikiniDfg,
  parseDfgMeshBin,
  type ParsedDfgGeometry,
} from "./physics/dfg.js";
import { buildPhysicsModel } from "./physics/model.js";
import { WebGpuNedoSolver } from "./physics/webgpu-solver.js";
import { createFallbackWeights, parseNedoWeightsBinary } from "./physics/weights.js";
import type { NedoWeights } from "./physics/types.js";

export interface DrapeformViewerState {
  fabric: string;
  fixture: string;
  bodySlot: string;
}

export interface DrapeformViewerController {
  backend: "webgpu" | "webgl2-fallback" | "canvas2d-fallback";
  update(nextState: DrapeformViewerState): void;
  dispose(): void;
}

interface ViewerPayload {
  garment_id?: string;
  dfg_manifest_url?: string;
  mesh_bin_url?: string;
  weights_fp16_url?: string;
  engine_bundle_url?: string;
}

interface RenderBackend {
  kind: DrapeformViewerController["backend"];
  device?: any;
  resize(width: number, height: number): void;
  draw(positions: Float32Array, triangles: Uint32Array, timeSeconds: number, gpuPositions?: any): void;
  dispose(): void;
}

const FIXTURE_COLORS: Record<string, [number, number, number]> = {
  ghost_mannequin: [0.72, 0.82, 1.0],
  anny_body: [0.96, 0.66, 0.52],
  clothesline: [0.52, 0.78, 0.58],
  brass_hanger: [0.86, 0.64, 0.28],
};

function resolveAssetUrl(base: string, maybeRelative: string | undefined): string | null {
  if (!maybeRelative) return null;
  try {
    return new URL(maybeRelative, base).toString();
  } catch {
    return null;
  }
}

async function loadGeometry(root: HTMLElement, payload: ViewerPayload): Promise<ParsedDfgGeometry> {
  const manifestUrl = resolveAssetUrl(
    window.location.href,
    payload.dfg_manifest_url ?? root.getAttribute("data-manifest-url") ?? undefined,
  );
  if (manifestUrl) {
    const manifest = await (await fetch(manifestUrl)).json();
    const meshUrl =
      resolveAssetUrl(window.location.href, payload.mesh_bin_url ?? undefined) ??
      new URL(manifest.buffers.mesh_bin_uri, manifestUrl).toString();
    const meshBuffer = await (await fetch(meshUrl)).arrayBuffer();
    return parseDfgMeshBin(manifest, meshBuffer);
  }
  const generated = generateProceduralBikiniDfg();
  return parseDfgMeshBin(generated.manifest, generated.meshBuffer);
}

async function loadNedoWeights(payload: ViewerPayload): Promise<NedoWeights> {
  const url = resolveAssetUrl(window.location.href, payload.weights_fp16_url);
  if (url) {
    const bytes = await (await fetch(url)).arrayBuffer();
    return parseNedoWeightsBinary(bytes, "fp16");
  }
  return createFallbackWeights();
}

function solverIterationsFromLocation(manifestIterations: number): number {
  const raw = new URLSearchParams(window.location.search).get("nedoIterations");
  const parsed = raw ? Number.parseInt(raw, 10) : manifestIterations;
  if (!Number.isFinite(parsed)) return manifestIterations;
  return Math.max(1, Math.min(20, parsed));
}

function fixturePins(
  geometry: ParsedDfgGeometry,
  fixture: string,
): { pinned: Uint32Array; pinTargets: Float32Array } {
  const rest = geometry.positionsRest;
  const vertexCount = rest.length / 3;
  const pinned = new Uint32Array(vertexCount);
  const pinTargets = new Float32Array(rest);
  let maxY = -Infinity;
  for (let v = 0; v < vertexCount; v++) maxY = Math.max(maxY, rest[v * 3 + 1]!);

  let usedManifestAttachments = false;
  for (const attachment of geometry.manifest.attachments) {
    if (attachment.fixture_mode !== fixture) continue;
    for (const vertex of attachment.vertex_indices) {
      if (vertex >= vertexCount) continue;
      pinned[vertex] = 1;
      pinTargets[vertex * 3] = rest[vertex * 3]! + attachment.local_offset_m[0];
      pinTargets[vertex * 3 + 1] = rest[vertex * 3 + 1]! + attachment.local_offset_m[1];
      pinTargets[vertex * 3 + 2] = rest[vertex * 3 + 2]! + attachment.local_offset_m[2];
      usedManifestAttachments = true;
    }
  }

  if (!usedManifestAttachments) {
    // Track A's current bikini package does not carry ghost/ANNY attachment rows.
    // The studio fixture therefore pins the top band deterministically instead of
    // letting the garment free-fall; hanging modes still prefer explicit .dfg rows.
    for (let v = 0; v < vertexCount; v++) {
      if (rest[v * 3 + 1]! >= maxY - 0.018) pinned[v] = 1;
    }
  }
  return { pinned, pinTargets };
}


function physicsMaterialForFabric(geometry: ParsedDfgGeometry, fabric: string) {
  const preset = FABRIC_PRESETS[fabric as keyof typeof FABRIC_PRESETS];
  const physics =
    fabric === geometry.manifest.fabric.preset_id || !preset
      ? geometry.manifest.fabric.physics
      : preset.physics;
  return {
    density: physics.density_kg_m2,
    triKe: physics.tri_ke,
    triKa: physics.tri_ka,
    edgeKe: physics.edge_ke,
    friction: physics.body_friction,
    clothFriction: physics.cloth_friction,
  };
}

function buildFixturePhysicsModel(geometry: ParsedDfgGeometry, fixture: string, fabric: string) {
  const material = physicsMaterialForFabric(geometry, fabric);
  const { pinned, pinTargets } = fixturePins(geometry, fixture);
  return buildPhysicsModel(geometry.positionsRest, geometry.triangles, {
    uv0: geometry.uv0,
    pinned,
    pinTargets,
    stitches: {
      indices: geometry.stitchIndices,
      ratios: geometry.stitchRatios,
      stiffness: geometry.stitchStiffness,
    },
    material,
    config: {
      dt: geometry.manifest.nedo.solver.dt,
      bodyContactRadius: geometry.manifest.nedo.solver.body_contact_radius_m,
      clothContactRadius: geometry.manifest.nedo.solver.cloth_contact_radius_m,
    },
  });
}

function animatePositions(
  rest: Float32Array,
  out: Float32Array,
  fixture: string,
  timeSeconds: number,
): void {
  for (let v = 0; v < rest.length / 3; v++) {
    const x = rest[v * 3]!;
    const y = rest[v * 3 + 1]!;
    const z = rest[v * 3 + 2]!;
    const freefall = fixture === "clothesline" || fixture === "brass_hanger" ? 0.18 : 0.0;
    const hangWeight = Math.max(0, Math.min(1, (1.3 - y) / 0.65));
    const sway = Math.sin(timeSeconds * 1.7 + y * 5.2 + x * 2.1);
    const ripple = Math.sin(timeSeconds * 3.1 + x * 18.0 + z * 8.0);
    out[v * 3] = x + (0.004 + 0.006 * hangWeight) * sway;
    out[v * 3 + 1] = y - freefall * hangWeight + 0.0015 * ripple * hangWeight;
    out[v * 3 + 2] = z + (0.006 + 0.011 * hangWeight) * Math.sin(timeSeconds * 1.35 + x * 7.0);
  }
}

function normalizedScale(positions: Float32Array): { scale: number; center: [number, number, number] } {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < positions.length; i += 3) {
    for (let c = 0; c < 3; c++) {
      min[c] = Math.min(min[c]!, positions[i + c]!);
      max[c] = Math.max(max[c]!, positions[i + c]!);
    }
  }
  const center: [number, number, number] = [
    (min[0]! + max[0]!) / 2,
    (min[1]! + max[1]!) / 2,
    (min[2]! + max[2]!) / 2,
  ];
  const extent = Math.max(max[0]! - min[0]!, max[1]! - min[1]!, 1e-4);
  return { scale: 1.65 / extent, center };
}

function makeCanvas2dBackend(canvas: HTMLCanvasElement): RenderBackend | null {
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  return {
    kind: "canvas2d-fallback",
    resize(width, height) {
      canvas.width = width;
      canvas.height = height;
    },
    draw(positions, triangles, timeSeconds) {
      const width = canvas.width;
      const height = canvas.height;
      const { scale, center } = normalizedScale(positions);
      const px = Math.min(width, height) * 0.5 * scale;
      const project = (i: number): [number, number] => [
        width / 2 + (positions[i * 3]! - center[0]) * px,
        height / 2 - (positions[i * 3 + 1]! - center[1]) * px,
      ];
      ctx.fillStyle = "#101522";
      ctx.fillRect(0, 0, width, height);
      ctx.lineWidth = 0.5;
      for (let t = 0; t < triangles.length; t += 3) {
        const a = project(triangles[t]!);
        const b = project(triangles[t + 1]!);
        const c = project(triangles[t + 2]!);
        const shade = 0.45 + 0.35 * Math.sin(timeSeconds + t * 0.013);
        ctx.fillStyle = `rgba(${Math.round(80 + 120 * shade)}, ${Math.round(100 + 90 * shade)}, ${Math.round(170 + 70 * shade)}, 0.92)`;
        ctx.strokeStyle = "rgba(255,255,255,0.12)";
        ctx.beginPath();
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
        ctx.lineTo(c[0], c[1]);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }
    },
    dispose() {},
  };
}

function makeWebGl2Backend(canvas: HTMLCanvasElement): RenderBackend | null {
  const gl = canvas.getContext("webgl2", { antialias: true, alpha: false });
  if (!gl) return null;
  const vertexSource = `#version 300 es
precision highp float;
layout(location=0) in vec3 position;
uniform vec3 center;
uniform vec2 scale;
out float vShade;
void main() {
  vec2 p = (position.xy - center.xy) * scale;
  gl_Position = vec4(p.x, -p.y, position.z * 0.2, 1.0);
  vShade = 0.55 + position.y * 0.8 + position.z * 1.8;
}`;
  const fragmentSource = `#version 300 es
precision highp float;
in float vShade;
uniform vec3 tint;
out vec4 outColor;
void main() {
  float s = clamp(vShade, 0.25, 1.0);
  outColor = vec4(tint * s + vec3(0.08, 0.10, 0.16), 1.0);
}`;
  const compile = (type: number, source: string): WebGLShader | null => {
    const shader = gl.createShader(type);
    if (!shader) return null;
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    return gl.getShaderParameter(shader, gl.COMPILE_STATUS) ? shader : null;
  };
  const vs = compile(gl.VERTEX_SHADER, vertexSource);
  const fs = compile(gl.FRAGMENT_SHADER, fragmentSource);
  const program = gl.createProgram();
  if (!vs || !fs || !program) return null;
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null;
  const positionBuffer = gl.createBuffer();
  const indexBuffer = gl.createBuffer();
  const centerLoc = gl.getUniformLocation(program, "center");
  const scaleLoc = gl.getUniformLocation(program, "scale");
  const tintLoc = gl.getUniformLocation(program, "tint");
  let indexCount = 0;
  gl.enable(gl.DEPTH_TEST);
  return {
    kind: "webgl2-fallback",
    resize(width, height) {
      canvas.width = width;
      canvas.height = height;
      gl.viewport(0, 0, width, height);
    },
    draw(positions, triangles) {
      const { scale, center } = normalizedScale(positions);
      gl.clearColor(0.055, 0.07, 0.11, 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(program);
      gl.uniform3f(centerLoc, center[0], center[1], center[2]);
      gl.uniform2f(scaleLoc, scale * 0.52, scale * 0.52);
      gl.uniform3f(tintLoc, 0.32, 0.56, 1.0);
      gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, positions, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, triangles, gl.DYNAMIC_DRAW);
      indexCount = triangles.length;
      gl.drawElements(gl.TRIANGLES, indexCount, gl.UNSIGNED_INT, 0);
    },
    dispose() {
      gl.deleteBuffer(positionBuffer);
      gl.deleteBuffer(indexBuffer);
      gl.deleteProgram(program);
    },
  };
}

async function makeWebGpuBackend(canvas: HTMLCanvasElement): Promise<RenderBackend | null> {
  const nav = navigator as Navigator & { gpu?: any };
  if (!nav.gpu) return null;
  try {
    const adapter = await nav.gpu.requestAdapter();
    if (!adapter) return null;
    const device = await adapter.requestDevice();
    device.onuncapturederror = (event: any) => {
      console.error("WebGPU validation error", event?.error?.message ?? event);
    };
    const context = canvas.getContext("webgpu") as any;
    if (!context) return null;
    const format = nav.gpu.getPreferredCanvasFormat();
    context.configure({ device, format, alphaMode: "opaque" });
    const shader = device.createShaderModule({
      code: `
struct Uniforms {
  center: vec4<f32>,
  scale: vec4<f32>,
  tint: vec4<f32>,
};
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
struct VertexOut {
  @builtin(position) position: vec4<f32>,
  @location(0) shade: f32,
};
@vertex fn vs_main(@location(0) position: vec3<f32>) -> VertexOut {
  var out: VertexOut;
  let p = (position.xy - uniforms.center.xy) * uniforms.scale.xy;
  out.position = vec4<f32>(p.x, -p.y, position.z * 0.2 + 0.5, 1.0);
  out.shade = clamp(0.55 + position.y * 0.8 + position.z * 1.8, 0.25, 1.0);
  return out;
}
@fragment fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  return vec4<f32>(uniforms.tint.rgb * in.shade + vec3<f32>(0.08, 0.10, 0.16), 1.0);
}`,
    });
    device.pushErrorScope("validation");
    const pipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: {
        module: shader,
        entryPoint: "vs_main",
        buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }],
      },
      fragment: { module: shader, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: undefined,
    });
    device.popErrorScope().then((error: any) => {
      if (error) console.error("WebGPU render pipeline validation error", error.message ?? error);
    });
    const uniformBuffer = device.createBuffer({ size: 48, usage: 64 | 8 });
    const positionBuffer = device.createBuffer({ size: 1024, usage: 32 | 8 });
    const indexBuffer = device.createBuffer({ size: 1024, usage: 16 | 8 });
    let positionCapacity = 1024;
    let indexCapacity = 1024;
    let posBuf = positionBuffer;
    let idxBuf = indexBuffer;
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: uniformBuffer } }],
    });
    return {
      kind: "webgpu",
      device,
      resize(width, height) {
        canvas.width = width;
        canvas.height = height;
      },
      draw(positions, triangles, _timeSeconds, gpuPositions) {
        const { scale, center } = normalizedScale(positions);
        const uniforms = new Float32Array(12);
        uniforms.set([center[0], center[1], center[2], 0, scale * 0.52, scale * 0.52, 1, 0, 0.32, 0.56, 1.0, 1]);
        device.queue.writeBuffer(uniformBuffer, 0, uniforms);
        if (positions.byteLength > positionCapacity) {
          posBuf.destroy();
          positionCapacity = positions.byteLength * 2;
          posBuf = device.createBuffer({ size: positionCapacity, usage: 32 | 8 });
        }
        if (triangles.byteLength > indexCapacity) {
          idxBuf.destroy();
          indexCapacity = triangles.byteLength * 2;
          idxBuf = device.createBuffer({ size: indexCapacity, usage: 16 | 8 });
        }
        device.queue.writeBuffer(idxBuf, 0, triangles);
        const encoder = device.createCommandEncoder();
        if (gpuPositions) {
          encoder.copyBufferToBuffer(gpuPositions, 0, posBuf, 0, positions.byteLength);
        } else {
          device.queue.writeBuffer(posBuf, 0, positions);
        }
        const pass = encoder.beginRenderPass({
          colorAttachments: [{
            view: context.getCurrentTexture().createView(),
            clearValue: { r: 0.055, g: 0.07, b: 0.11, a: 1 },
            loadOp: "clear",
            storeOp: "store",
          }],
        });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.setVertexBuffer(0, posBuf);
        pass.setIndexBuffer(idxBuf, "uint32");
        pass.drawIndexed(triangles.length);
        pass.end();
        device.queue.submit([encoder.finish()]);
      },
      dispose() {
        posBuf.destroy();
        idxBuf.destroy();
        uniformBuffer.destroy();
        device.destroy();
      },
    };
  } catch {
    return null;
  }
}

async function createBackend(canvas: HTMLCanvasElement): Promise<RenderBackend> {
  const webgpu = await makeWebGpuBackend(canvas);
  if (webgpu) return webgpu;
  return makeWebGl2Backend(canvas) ?? makeCanvas2dBackend(canvas) ?? {
    kind: "canvas2d-fallback",
    resize() {},
    draw() {},
    dispose() {},
  };
}

export async function mountDrapeformViewer(
  rootEl: HTMLElement,
  payload: ViewerPayload | null,
  initialState: DrapeformViewerState,
): Promise<DrapeformViewerController> {
  const host = rootEl.querySelector<HTMLElement>("[data-drapeform-canvas-host]");
  if (!host) throw new Error("missing [data-drapeform-canvas-host]");
  host.hidden = false;
  host.setAttribute("data-engine-mounted", "true");
  const canvas = document.createElement("canvas");
  canvas.className = "drapeform-webgl-canvas";
  canvas.setAttribute("data-drapeform-canvas", "");
  canvas.width = 480;
  canvas.height = 600;
  canvas.setAttribute("aria-label", "Drapeform 3D Garment Canvas");
  const hud = document.createElement("div");
  hud.className = "drapeform-hud";
  hud.setAttribute("data-drapeform-hud", "");
  host.replaceChildren(canvas, hud);

  const state = { ...initialState };
  host.setAttribute("data-fabric", state.fabric);
  host.setAttribute("data-fixture", state.fixture);
  host.setAttribute("data-body-slot", state.bodySlot);
  const updateMaterialAttributes = (): void => {
    const material = physicsMaterialForFabric(geometry, state.fabric);
    host.setAttribute("data-material-density", material.density.toFixed(3));
    host.setAttribute("data-material-tri-ke", material.triKe.toFixed(3));
  };

  const [geometry, backend] = await Promise.all([
    loadGeometry(rootEl, payload ?? {}),
    createBackend(canvas),
  ]);
  backend.resize(canvas.width, canvas.height);
  host.setAttribute("data-backend", backend.kind);
  updateMaterialAttributes();

  const positions = new Float32Array(geometry.positionsRest);
  const weightsPromise = loadNedoWeights(payload ?? {});
  let solver: WebGpuNedoSolver | null = null;
  let solverDevice: any = null;
  let solverGeneration = 0;
  let solverFrameCount = 0;
  let solverStatus = backend.kind === "webgpu" && backend.device ? "initializing" : "not-webgpu";
  host.setAttribute("data-solver", solverStatus);
  host.setAttribute("data-solver-frame", "0");

  const resetSolver = async (): Promise<void> => {
    const generation = ++solverGeneration;
    if (backend.kind !== "webgpu" || !backend.device) {
      solverStatus = "not-webgpu";
      host.setAttribute("data-solver", solverStatus);
      return;
    }
    solver?.dispose();
    solverDevice?.destroy?.();
    solverDevice = null;
    solver = null;
    solverFrameCount = 0;
    solverStatus = "initializing";
    host.setAttribute("data-solver", solverStatus);
    host.setAttribute("data-solver-frame", "0");
    try {
      const weights = await weightsPromise;
      const model = buildFixturePhysicsModel(geometry, state.fixture, state.fabric);
      const nav = navigator as Navigator & { gpu?: any };
      let adapter: any = null;
      for (let attempt = 0; attempt < 5 && !adapter; attempt++) {
        if (attempt > 0) await new Promise((resolve) => window.setTimeout(resolve, 180));
        adapter = await nav.gpu?.requestAdapter();
      }
      if (!adapter) throw new Error("WebGPU solver adapter unavailable");
      solverDevice = await adapter.requestDevice();
      solverDevice.lost?.then((info: any) => {
        console.warn("Drapeform NeDO solver device lost", info?.reason, info?.message);
      });
      const nextSolver = new WebGpuNedoSolver({
        device: solverDevice,
        model,
        weights,
        solver: {
          iterations: solverIterationsFromLocation(geometry.manifest.nedo.solver.target_iterations),
          dat: geometry.manifest.nedo.solver.dat_enabled,
        },
        body: { type: "plane", y: 0, normal: [0, 1, 0] },
        wind:
          state.fixture === "clothesline"
            ? [0.42, 0.04, 0.16, 0.018]
            : [0, 0, 0, 0],
      });
      if (generation !== solverGeneration || disposed) {
        nextSolver.dispose();
        return;
      }
      solver = nextSolver;
      solverStatus = "ready";
      host.setAttribute("data-solver", solverStatus);
    } catch (error) {
      solverStatus = `error:${error instanceof Error ? error.message : String(error)}`;
      host.setAttribute("data-solver", "error");
      console.error("Drapeform NeDO solver initialization failed", error);
    }
  };
  void resetSolver();

  let raf = 0;
  let disposed = false;
  const started = performance.now();
  const frame = async (): Promise<void> => {
    if (disposed) return;
    const timeSeconds = (performance.now() - started) / 1000;
    if (solver) {
      try {
        const stepped = await solver.step(true);
        if (stepped) {
          positions.set(stepped);
          let maxDelta = 0;
          for (let i = 0; i < stepped.length; i++) {
            maxDelta = Math.max(maxDelta, Math.abs(stepped[i]! - geometry.positionsRest[i]!));
          }
          host.setAttribute("data-solver-max-delta", maxDelta.toExponential(8));
        }
        solverFrameCount++;
        solverStatus = "running";
        host.setAttribute("data-solver", solverStatus);
        host.setAttribute("data-solver-frame", String(solverFrameCount));
      } catch (error) {
        solverStatus = `error:${error instanceof Error ? error.message : String(error)}`;
        host.setAttribute("data-solver", "error");
        console.error("Drapeform NeDO solver step failed", error);
        solver.dispose();
        solverDevice?.destroy?.();
        solverDevice = null;
        solver = null;
      }
    }
    if (!solver) {
      animatePositions(geometry.positionsRest, positions, state.fixture, timeSeconds);
    }
    backend.draw(positions, geometry.triangles, timeSeconds);
    const tint = FIXTURE_COLORS[state.fixture] ?? FIXTURE_COLORS["ghost_mannequin"]!;
    hud.textContent =
      `Backend: ${backend.kind} | Solver: ${solverStatus} frame ${solverFrameCount}` +
      ` | Garment: ${payload?.garment_id ?? geometry.manifest.garment_id}` +
      ` | Fabric: ${state.fabric} | Fixture: ${state.fixture} | Body: ${state.bodySlot}` +
      ` | tint ${tint.map((x) => x.toFixed(2)).join("/")}`;
    raf = requestAnimationFrame(() => {
      void frame();
    });
  };
  void frame();

  return {
    backend: backend.kind,
    update(nextState) {
      Object.assign(state, nextState);
      host.setAttribute("data-fabric", state.fabric);
      host.setAttribute("data-fixture", state.fixture);
      host.setAttribute("data-body-slot", state.bodySlot);
      updateMaterialAttributes();
      if (solver) {
        const pins = fixturePins(geometry, state.fixture);
        solver.updateConstraints(pins.pinned, pins.pinTargets);
        solver.setMaterial(physicsMaterialForFabric(geometry, state.fabric));
        solver.setWind(
          state.fixture === "clothesline"
            ? [0.42, 0.04, 0.16, 0.018]
            : [0, 0, 0, 0],
        );
      }
    },
    dispose() {
      disposed = true;
      solverGeneration++;
      solver?.dispose();
      solverDevice?.destroy?.();
      cancelAnimationFrame(raf);
      backend.dispose();
    },
  };
}

export { decodeFallbackFramesBin };
export { WebGpuNedoSolver } from "./physics/webgpu-solver.js";
export { buildPhysicsModel } from "./physics/model.js";
export { parseDfgMeshBin } from "./physics/dfg.js";
export { parseNedoWeightsBinary } from "./physics/weights.js";

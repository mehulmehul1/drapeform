import {
  DEFAULT_MATERIAL,
  DEFAULT_PHYSICS_CONFIG,
  type MeshGraph,
  type PhysicsConfig,
  type PhysicsMaterial,
  type PhysicsModel,
  type StitchConstraints,
} from "./types.js";

export interface BuildPhysicsModelOptions {
  uv0?: Float32Array;
  pinned?: ArrayLike<boolean | number>;
  pinTargets?: Float32Array;
  stitches?: Partial<StitchConstraints>;
  material?: Partial<PhysicsMaterial>;
  config?: Partial<PhysicsConfig>;
  filterRings?: number;
}

export interface PackedExclusionCsr {
  rowPtr: Uint32Array;
  cols: Uint32Array;
}

export interface ExtendedPhysicsModel extends PhysicsModel {
  vtFilterCsr: PackedExclusionCsr;
  eeFilterCsr: PackedExclusionCsr;
}

function norm3(x: number, y: number, z: number): number {
  return Math.hypot(x, y, z);
}

function edgeKey(a: number, b: number): string {
  return a < b ? `${a}:${b}` : `${b}:${a}`;
}

export function buildMeshGraph(
  edges: Uint32Array,
  vertexCount: number,
): MeshGraph {
  const edgeCount = edges.length / 2;
  // Build directed edge pairs in exact solver.py order:
  // cat((edges.T, edges.T.flip(0), arange(V).expand(2,-1)))
  const totalDirected = edgeCount * 2 + vertexCount;
  const src = new Uint32Array(totalDirected);
  const dst = new Uint32Array(totalDirected);

  for (let i = 0; i < edgeCount; i++) {
    const a = edges[i * 2]!;
    const b = edges[i * 2 + 1]!;
    src[i] = a;
    dst[i] = b;
    src[edgeCount + i] = b;
    dst[edgeCount + i] = a;
  }
  for (let v = 0; v < vertexCount; v++) {
    src[edgeCount * 2 + v] = v;
    dst[edgeCount * 2 + v] = v;
  }

  const order = new Uint32Array(totalDirected);
  for (let i = 0; i < totalDirected; i++) order[i] = i;
  // JS Array.prototype.sort is guaranteed stable in ES2019+
  const idxArr = Array.from(order);
  idxArr.sort((i, j) => dst[i]! - dst[j]!);

  const counts = new Uint32Array(vertexCount);
  const neighbors = new Uint32Array(totalDirected);
  for (let k = 0; k < totalDirected; k++) {
    const idx = idxArr[k]!;
    neighbors[k] = src[idx]!;
    counts[dst[idx]!]!++;
  }

  const rowPtr = new Uint32Array(vertexCount + 1);
  let maxDegree = 1;
  for (let v = 0; v < vertexCount; v++) {
    const deg = counts[v]!;
    if (deg > maxDegree) maxDegree = deg;
    rowPtr[v + 1] = rowPtr[v]! + deg;
  }

  return { rowPtr, neighbors, maxDegree };
}

function buildContactFilters(
  faces: Uint32Array,
  edges: Uint32Array,
  vertexCount: number,
  rings: number,
  stitches: StitchConstraints,
): { vtFilterCsr: PackedExclusionCsr; eeFilterCsr: PackedExclusionCsr } {
  const faceCount = faces.length / 3;
  const edgeCount = edges.length / 2;

  // Union-find for stitch endpoint groups (r == 0 or r == 1)
  const parent = new Int32Array(vertexCount);
  for (let v = 0; v < vertexCount; v++) parent[v] = v;
  const find = (x: number): number => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]!]!;
      x = parent[x]!;
    }
    return x;
  };
  const unite = (a: number, b: number) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[rb] = ra;
  };

  const stitchCount = stitches.ratios.length;
  for (let s = 0; s < stitchCount; s++) {
    const r = stitches.ratios[s]!;
    const i = stitches.indices[s * 3]!;
    const j = stitches.indices[s * 3 + 1]!;
    const k = stitches.indices[s * 3 + 2]!;
    if (r === 0) unite(i, j);
    else if (r === 1) unite(i, k);
  }

  // Remap component representatives to 0..vertexCount-1
  const groups = new Int32Array(vertexCount);
  for (let v = 0; v < vertexCount; v++) groups[v] = find(v);

  const inserted = new Map<string, number[]>();
  for (let s = 0; s < stitchCount; s++) {
    const r = stitches.ratios[s]!;
    if (r > 0 && r < 1) {
      const gi = groups[stitches.indices[s * 3]!]!;
      const gj = groups[stitches.indices[s * 3 + 1]!]!;
      const gk = groups[stitches.indices[s * 3 + 2]!]!;
      const key = edgeKey(gj, gk);
      let list = inserted.get(key);
      if (!list) {
        list = [];
        inserted.set(key, list);
      }
      list.push(gi);
    }
  }

  const adj: Set<number>[] = Array.from({ length: vertexCount }, () => new Set<number>());
  const edgeVerts: number[][] = new Array(edgeCount);
  for (let e = 0; e < edgeCount; e++) {
    const gj = groups[edges[e * 2]!]!;
    const gk = groups[edges[e * 2 + 1]!]!;
    const set = new Set<number>([gj, gk]);
    const ins = inserted.get(edgeKey(gj, gk));
    if (ins) {
      for (const v of ins) set.add(v);
    }
    const arr = Array.from(set);
    edgeVerts[e] = arr;
    for (const u of arr) {
      for (const v of arr) {
        if (u !== v) adj[u]!.add(v);
      }
    }
  }

  const faceVerts: number[][] = new Array(faceCount);
  const vertToFaces: number[][] = Array.from({ length: vertexCount }, () => []);
  for (let f = 0; f < faceCount; f++) {
    const ga = groups[faces[f * 3]!]!;
    const gb = groups[faces[f * 3 + 1]!]!;
    const gc = groups[faces[f * 3 + 2]!]!;
    const set = new Set<number>([ga, gb, gc]);
    for (const [p, q] of [
      [ga, gb],
      [gb, gc],
      [gc, ga],
    ] as const) {
      const ins = inserted.get(edgeKey(p, q));
      if (ins) {
        for (const v of ins) set.add(v);
      }
    }
    const arr = Array.from(set);
    faceVerts[f] = arr;
    for (const gv of arr) {
      vertToFaces[gv]!.push(f);
    }
  }

  const vertToEdges: number[][] = Array.from({ length: vertexCount }, () => []);
  for (let e = 0; e < edgeCount; e++) {
    for (const gv of edgeVerts[e]!) {
      vertToEdges[gv]!.push(e);
    }
  }

  // BFS up to (rings - 1) hops on group adjacency
  const maxHops = Math.max(0, rings - 1);
  const groupNear = (gv: number): Set<number> => {
    const visited = new Set<number>([gv]);
    let frontier = [gv];
    for (let hop = 0; hop < maxHops; hop++) {
      const next: number[] = [];
      for (const u of frontier) {
        for (const w of adj[u]!) {
          if (!visited.has(w)) {
            visited.add(w);
            next.push(w);
          }
        }
      }
      frontier = next;
      if (frontier.length === 0) break;
    }
    return visited;
  };

  // Cache near sets per group root
  const nearCache = new Map<number, Set<number>>();
  const getNear = (gv: number): Set<number> => {
    let s = nearCache.get(gv);
    if (!s) {
      s = groupNear(gv);
      nearCache.set(gv, s);
    }
    return s;
  };

  // VT filter CSR: for each vertex v, sorted face ids excluded
  const vtRowPtr = new Uint32Array(vertexCount + 1);
  const vtColsList: number[] = [];
  for (let v = 0; v < vertexCount; v++) {
    const near = getNear(groups[v]!);
    const faceSet = new Set<number>();
    for (const u of near) {
      for (const f of vertToFaces[u]!) {
        faceSet.add(f);
      }
    }
    const sorted = Array.from(faceSet).sort((a, b) => a - b);
    for (const f of sorted) vtColsList.push(f);
    vtRowPtr[v + 1] = vtColsList.length;
  }

  // EE filter CSR: for each edge e0, sorted edge ids e1 != e0 excluded
  const eeRowPtr = new Uint32Array(edgeCount + 1);
  const eeColsList: number[] = [];
  for (let e = 0; e < edgeCount; e++) {
    const edgeSet = new Set<number>();
    for (const gv of edgeVerts[e]!) {
      const near = getNear(gv);
      for (const u of near) {
        for (const e2 of vertToEdges[u]!) {
          if (e2 !== e) edgeSet.add(e2);
        }
      }
    }
    const sorted = Array.from(edgeSet).sort((a, b) => a - b);
    for (const e2 of sorted) eeColsList.push(e2);
    eeRowPtr[e + 1] = eeColsList.length;
  }

  return {
    vtFilterCsr: { rowPtr: vtRowPtr, cols: new Uint32Array(vtColsList) },
    eeFilterCsr: { rowPtr: eeRowPtr, cols: new Uint32Array(eeColsList) },
  };
}

export function buildPhysicsModel(
  rest: Float32Array,
  faces: Uint32Array,
  options: BuildPhysicsModelOptions = {},
): ExtendedPhysicsModel {
  if (rest.length % 3 !== 0) {
    throw new Error("rest positions length must be divisible by 3");
  }
  if (faces.length % 3 !== 0) {
    throw new Error("faces length must be divisible by 3");
  }

  const vertexCount = rest.length / 3;
  const faceCount = faces.length / 3;

  const material: PhysicsMaterial = {
    ...DEFAULT_MATERIAL,
    ...options.material,
    clothFriction:
      options.material?.clothFriction ??
      options.material?.friction ??
      DEFAULT_MATERIAL.clothFriction,
  };
  const config: PhysicsConfig = {
    ...DEFAULT_PHYSICS_CONFIG,
    ...options.config,
  };

  const dmInverse = new Float32Array(faceCount * 4);
  const faceArea = new Float32Array(faceCount);
  const vertexArea = new Float32Array(vertexCount);

  // Edge adjacency for sorted unique edges & hinges
  const edgeFaceMap = new Map<string, { a: number; b: number; faces: number[] }>();

  for (let f = 0; f < faceCount; f++) {
    const i = faces[f * 3]!;
    const j = faces[f * 3 + 1]!;
    const k = faces[f * 3 + 2]!;

    const xi = rest[i * 3]!, yi = rest[i * 3 + 1]!, zi = rest[i * 3 + 2]!;
    const xj = rest[j * 3]!, yj = rest[j * 3 + 1]!, zj = rest[j * 3 + 2]!;
    const xk = rest[k * 3]!, yk = rest[k * 3 + 1]!, zk = rest[k * 3 + 2]!;

    const f0x = xj - xi, f0y = yj - yi, f0z = zj - zi;
    const f1x = xk - xi, f1y = yk - yi, f1z = zk - zi;

    const cx = f0y * f1z - f0z * f1y;
    const cy = f0z * f1x - f0x * f1z;
    const cz = f0x * f1y - f0y * f1x;
    const crossLen = norm3(cx, cy, cz);
    const area = 0.5 * crossLen;
    if (!(area > 1e-12)) {
      throw new Error(`Rest triangle ${f} has degenerate area ${area}`);
    }
    faceArea[f] = area;

    const third = area / 3;
    vertexArea[i]! += third;
    vertexArea[j]! += third;
    vertexArea[k]! += third;

    const f0Len = norm3(f0x, f0y, f0z);
    const b0x = f0x / f0Len, b0y = f0y / f0Len, b0z = f0z / f0Len;
    const nx = cx / crossLen, ny = cy / crossLen, nz = cz / crossLen;
    // b1 = normalize(cross(normal, b0))
    const rawB1x = ny * b0z - nz * b0y;
    const rawB1y = nz * b0x - nx * b0z;
    const rawB1z = nx * b0y - ny * b0x;
    const b1Len = norm3(rawB1x, rawB1y, rawB1z);
    const b1x = rawB1x / b1Len, b1y = rawB1y / b1Len, b1z = rawB1z / b1Len;

    const dm00 = b0x * f0x + b0y * f0y + b0z * f0z;
    const dm01 = b0x * f1x + b0y * f1y + b0z * f1z;
    const dm10 = b1x * f0x + b1y * f0y + b1z * f0z;
    const dm11 = b1x * f1x + b1y * f1y + b1z * f1z;
    const det = dm00 * dm11 - dm01 * dm10;
    const invDet = 1.0 / det;

    dmInverse[f * 4 + 0] = dm11 * invDet;
    dmInverse[f * 4 + 1] = -dm01 * invDet;
    dmInverse[f * 4 + 2] = -dm10 * invDet;
    dmInverse[f * 4 + 3] = dm00 * invDet;

    const triEdges: [number, number][] = [
      [i, j],
      [j, k],
      [k, i],
    ];
    for (const [u, v] of triEdges) {
      const a = Math.min(u, v);
      const b = Math.max(u, v);
      const key = `${a}:${b}`;
      let rec = edgeFaceMap.get(key);
      if (!rec) {
        rec = { a, b, faces: [] };
        edgeFaceMap.set(key, rec);
      }
      rec.faces.push(f);
    }
  }

  const edgeList = Array.from(edgeFaceMap.values()).sort((u, v) =>
    u.a !== v.a ? u.a - v.a : u.b - v.b,
  );
  const edgeCount = edgeList.length;
  const edges = new Uint32Array(edgeCount * 2);
  const restEdgeLength = new Float32Array(edgeCount);

  const hingeRows: number[] = [];
  const hingeLengths: number[] = [];

  for (let e = 0; e < edgeCount; e++) {
    const rec = edgeList[e]!;
    edges[e * 2] = rec.a;
    edges[e * 2 + 1] = rec.b;

    const dx = rest[rec.b * 3]! - rest[rec.a * 3]!;
    const dy = rest[rec.b * 3 + 1]! - rest[rec.a * 3 + 1]!;
    const dz = rest[rec.b * 3 + 2]! - rest[rec.a * 3 + 2]!;
    const len = norm3(dx, dy, dz);
    restEdgeLength[e] = len;

    if (rec.faces.length > 2) {
      throw new Error(`Cloth edge (${rec.a}, ${rec.b}) belongs to ${rec.faces.length} triangles`);
    }
    if (rec.faces.length === 2) {
      const f0 = rec.faces[0]!;
      const f1 = rec.faces[1]!;
      let opp0 = -1;
      let opp1 = -1;
      for (let c = 0; c < 3; c++) {
        const v0 = faces[f0 * 3 + c]!;
        if (v0 !== rec.a && v0 !== rec.b) opp0 = v0;
        const v1 = faces[f1 * 3 + c]!;
        if (v1 !== rec.a && v1 !== rec.b) opp1 = v1;
      }
      if (opp0 >= 0 && opp1 >= 0) {
        hingeRows.push(opp0, opp1, rec.a, rec.b);
        hingeLengths.push(len);
      }
    }
  }

  const hingeCount = hingeLengths.length;
  const hinges = new Int32Array(hingeRows);
  const bendingWeight = new Float32Array(hingeCount);
  for (let h = 0; h < hingeCount; h++) {
    bendingWeight[h] = material.edgeKe * hingeLengths[h]!;
  }

  const vertexMass = new Float32Array(vertexCount);
  for (let v = 0; v < vertexCount; v++) {
    // Fallback small floor mass only if an isolated vertex exists
    vertexMass[v] = Math.max(vertexArea[v]! * material.density, 1e-8);
  }

  const pinned = new Uint32Array(vertexCount);
  if (options.pinned) {
    for (let v = 0; v < vertexCount; v++) {
      pinned[v] = options.pinned[v] ? 1 : 0;
    }
  }
  const pinTargets = options.pinTargets
    ? new Float32Array(options.pinTargets)
    : new Float32Array(rest);

  const uv0 = options.uv0
    ? new Float32Array(options.uv0)
    : new Float32Array(vertexCount * 2);

  const stitches: StitchConstraints = {
    indices: options.stitches?.indices ?? new Int32Array(0),
    ratios: options.stitches?.ratios ?? new Float32Array(0),
    stiffness: options.stitches?.stiffness ?? 100.0,
    attachmentIds: options.stitches?.attachmentIds ?? new Uint32Array(0),
    attachmentTargets: options.stitches?.attachmentTargets ?? new Float32Array(0),
    attachmentStiffness: options.stitches?.attachmentStiffness ?? 0.0,
  };

  const graph = buildMeshGraph(edges, vertexCount);
  const filterRings = options.filterRings ?? 2;
  const { vtFilterCsr, eeFilterCsr } = buildContactFilters(
    faces,
    edges,
    vertexCount,
    filterRings,
    stitches,
  );

  return {
    vertexCount,
    faceCount,
    edgeCount,
    hingeCount,
    rest: new Float32Array(rest),
    uv0,
    faces: new Uint32Array(faces),
    edges,
    hinges,
    bendingWeight,
    dmInverse,
    faceArea,
    vertexMass,
    restEdgeLength,
    pinned,
    pinTargets,
    graph,
    vtFilterPairs: new Uint32Array(0),
    eeFilterPairs: new Uint32Array(0),
    vtFilterCsr,
    eeFilterCsr,
    stitches,
    material,
    config,
  };
}

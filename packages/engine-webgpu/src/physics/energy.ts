import type { BodyPlaneCollider, PhysicsModel } from "./types.js";

export interface EnergyEvaluation {
  total: number;
  terms: Record<string, number>;
  gradient: Float32Array;
}

type Vec3 = [number, number, number];

function vec(x: number, y: number, z: number): Vec3 {
  return [x, y, z];
}

function load3(a: ArrayLike<number>, i: number): Vec3 {
  return [a[i * 3]!, a[i * 3 + 1]!, a[i * 3 + 2]!];
}

function add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function mul(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function length(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

function addTo(grad: Float32Array, i: number, v: Vec3): void {
  grad[i * 3] = grad[i * 3]! + v[0];
  grad[i * 3 + 1] = grad[i * 3 + 1]! + v[1];
  grad[i * 3 + 2] = grad[i * 3 + 2]! + v[2];
}

function contactPotential(distance: number, radius: number, stiffness: number): [number, number] {
  const penetration = Math.max(radius - distance, 0);
  const load = stiffness * (penetration / radius) * penetration;
  return [(load * penetration) / 3, load];
}

function frictionWork(relative: Vec3, normal: Vec3, load: number, epsilon: number): { grad: Vec3; value: number } {
  const alongNormal = dot(relative, normal);
  const tangent = sub(relative, mul(normal, alongNormal));
  const distance = length(tangent);
  const ratio = Math.min(distance / epsilon, 1);
  let value = load * (distance - epsilon / 3);
  let derivative = load;
  if (distance < epsilon) {
    value = load * distance * ratio * (1 - ratio / 3);
    derivative = load * ratio * (2 - ratio);
  }
  if (distance === 0) return { grad: [0, 0, 0], value };
  let grad = mul(tangent, derivative / distance);
  grad = sub(grad, mul(normal, dot(grad, normal)));
  return { grad, value };
}

function normalDerivative(normal: Vec3, len: number, grad: Vec3): Vec3 {
  return mul(sub(grad, mul(normal, dot(normal, grad))), 1 / len);
}

function emptyTerms(): Record<string, number> {
  return {
    inertia: 0,
    stretching: 0,
    bending: 0,
    gravity: 0,
    body_contact: 0,
    body_friction: 0,
    cloth_contact: 0,
    cloth_friction: 0,
    stitch: 0,
    attachment: 0,
  };
}

export function evaluateNedoEnergy(
  model: PhysicsModel,
  candidate: Float32Array,
  inertial: Float32Array,
  current: Float32Array,
  bodyPlane?: BodyPlaneCollider,
): EnergyEvaluation {
  const gradient = new Float32Array(model.vertexCount * 3);
  const terms = emptyTerms();
  const dt2 = model.config.dt * model.config.dt;
  const normal: Vec3 = bodyPlane ? [...bodyPlane.normal] : [0, 1, 0];
  const bodyDisplacement: Vec3 = bodyPlane?.displacement ? [...bodyPlane.displacement] : [0, 0, 0];

  for (let i = 0; i < model.vertexCount; i++) {
    const xi = load3(candidate, i);
    const ini = load3(inertial, i);
    const cur = load3(current, i);
    const mass = model.vertexMass[i]!;
    const disp = sub(xi, ini);

    let total = mul(disp, mass / dt2);
    total[1] += model.config.gravity * mass;
    terms.inertia = terms.inertia! + (mass * dot(disp, disp)) / (2 * dt2);
    terms.gravity = terms.gravity! + model.config.gravity * mass * xi[1];

    if (bodyPlane) {
      const pointOnPlane: Vec3 = [xi[0], bodyPlane.y, xi[2]];
      const gap = dot(sub(xi, pointOnPlane), normal);
      const [potential, load] = contactPotential(
        gap,
        model.config.bodyContactRadius,
        model.config.bodyContactStiffness,
      );
      if (load > 0) {
        total = sub(total, mul(normal, load));
        const relative = sub(sub(xi, cur), bodyDisplacement);
        const friction = frictionWork(
          relative,
          normal,
          model.material.friction * load,
          model.config.frictionEps,
        );
        total = add(total, friction.grad);
        terms.body_contact = terms.body_contact! + potential;
        terms.body_friction = terms.body_friction! + friction.value;
      }
    }

    addTo(gradient, i, total);
  }

  const mu = model.material.triKe;
  const bulk = model.material.triKa + model.material.triKe;
  for (let f = 0; f < model.faceCount; f++) {
    const i = model.faces[f * 3]!;
    const j = model.faces[f * 3 + 1]!;
    const k = model.faces[f * 3 + 2]!;
    const xi = load3(candidate, i);
    const xj = load3(candidate, j);
    const xk = load3(candidate, k);
    const a = sub(xj, xi);
    const b = sub(xk, xi);
    const dm00 = model.dmInverse[f * 4]!;
    const dm01 = model.dmInverse[f * 4 + 1]!;
    const dm10 = model.dmInverse[f * 4 + 2]!;
    const dm11 = model.dmInverse[f * 4 + 3]!;
    const area = model.faceArea[f]!;

    const f0 = add(mul(a, dm00), mul(b, dm10));
    const f1 = add(mul(a, dm01), mul(b, dm11));
    const crossF = cross(f0, f1);
    const determinant = dot(crossF, crossF);
    const ratio = Math.sqrt(Math.max(determinant, 1e-20));
    const invariant = dot(f0, f0) + dot(f1, f1);
    let density =
      0.5 * mu * (invariant - 2 * ratio) +
      0.5 * bulk * (ratio - 1) * (ratio - 1);
    if (determinant < 1e-20) density += 1000 * (determinant - 1e-20);
    terms.stretching = terms.stretching! + area * density;

    let derivative = (bulk * (ratio - 1) - mu) / (2 * ratio);
    if (determinant < 1e-20) derivative = 1000;
    const p0 = mul(
      add(mul(f0, mu), mul(cross(f1, crossF), 2 * derivative)),
      area,
    );
    const p1 = mul(
      add(mul(f1, mu), mul(cross(crossF, f0), 2 * derivative)),
      area,
    );
    const g1 = add(mul(p0, dm00), mul(p1, dm01));
    const g2 = add(mul(p0, dm10), mul(p1, dm11));
    addTo(gradient, i, mul(add(g1, g2), -1));
    addTo(gradient, j, g1);
    addTo(gradient, k, g2);
  }

  for (let h = 0; h < model.hingeCount; h++) {
    const h0 = model.hinges[h * 4]!;
    const h1 = model.hinges[h * 4 + 1]!;
    const h2 = model.hinges[h * 4 + 2]!;
    const h3 = model.hinges[h * 4 + 3]!;
    const x0 = load3(candidate, h0);
    const x1 = load3(candidate, h1);
    const x2 = load3(candidate, h2);
    const x3 = load3(candidate, h3);
    const a = sub(x2, x0);
    const b = sub(x3, x0);
    const c = sub(x3, x1);
    const d = sub(x2, x1);
    const first = cross(a, b);
    const second = cross(c, d);
    const edge = sub(x3, x2);
    const al = length(first);
    const bl = length(second);
    const el = length(edge);
    if (al < 1e-6 || bl < 1e-6 || el < 1e-6) continue;

    const n1 = mul(first, 1 / al);
    const n2 = mul(second, 1 / bl);
    const tangent = mul(edge, 1 / el);
    const cr = cross(n1, n2);
    const cosine = dot(n1, n2);
    const sine = dot(tangent, cr);
    const angle = Math.atan2(sine, cosine);
    const weight = model.bendingWeight[h]!;
    terms.bending = terms.bending! + 0.5 * weight * angle * angle;

    const denom = Math.max(cosine * cosine + sine * sine, 1e-12);
    const scale = (weight * angle) / denom;
    const dc = -sine * scale;
    const ds = cosine * scale;
    const g1 = normalDerivative(
      n1,
      al,
      add(mul(n2, dc), mul(cross(n2, tangent), ds)),
    );
    const g2 = normalDerivative(
      n2,
      bl,
      add(mul(n1, dc), mul(cross(tangent, n1), ds)),
    );
    const ge = normalDerivative(tangent, el, mul(cr, ds));
    const ga = cross(b, g1);
    const gb = cross(g1, a);
    const gc = cross(d, g2);
    const gd = cross(g2, c);
    addTo(gradient, h0, mul(add(ga, gb), -1));
    addTo(gradient, h1, mul(add(gc, gd), -1));
    addTo(gradient, h2, sub(add(ga, gd), ge));
    addTo(gradient, h3, add(add(gb, gc), ge));
  }

  const stitchCount = model.stitches.ratios.length;
  for (let row = 0; row < stitchCount; row++) {
    const i = model.stitches.indices[row * 3]!;
    const j = model.stitches.indices[row * 3 + 1]!;
    const k = model.stitches.indices[row * 3 + 2]!;
    const r = model.stitches.ratios[row]!;
    const xi = load3(candidate, i);
    const xj = load3(candidate, j);
    const xk = load3(candidate, k);
    const gap = sub(sub(xi, xj), mul(sub(xk, xj), r));
    const stiffness = model.stitches.stiffness;
    terms.stitch = terms.stitch! + 0.5 * stiffness * dot(gap, gap);
    const force = mul(gap, stiffness);
    addTo(gradient, i, force);
    addTo(gradient, j, mul(force, -(1 - r)));
    addTo(gradient, k, mul(force, -r));
  }

  const attachCount = model.stitches.attachmentIds.length;
  for (let row = 0; row < attachCount; row++) {
    const id = model.stitches.attachmentIds[row]!;
    const xa = load3(candidate, id);
    const xt = load3(model.stitches.attachmentTargets, row);
    const gap = sub(xa, xt);
    const stiffness = model.stitches.attachmentStiffness;
    terms.attachment = terms.attachment! + 0.5 * stiffness * dot(gap, gap);
    addTo(gradient, id, mul(gap, stiffness));
  }

  const total = Object.values(terms).reduce((acc, value) => acc + value, 0);
  return { total, terms, gradient };
}

export function makeBodyPlaneCollider(
  y: number,
  normal: [number, number, number] = [0, 1, 0],
): BodyPlaneCollider {
  return { type: "plane", y, normal, displacement: [0, 0, 0] };
}

export function vec3(x: number, y: number, z: number): Vec3 {
  return vec(x, y, z);
}

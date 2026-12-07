const COMMON_HELPERS_WGSL = /* wgsl */ `
fn load_vec3(buf: ptr<storage, array<f32>, read>, idx: u32) -> vec3<f32> {
  let base = idx * 3u;
  return vec3<f32>((*buf)[base], (*buf)[base + 1u], (*buf)[base + 2u]);
}

fn load_vec3_rw(buf: ptr<storage, array<f32>, read_write>, idx: u32) -> vec3<f32> {
  let base = idx * 3u;
  return vec3<f32>((*buf)[base], (*buf)[base + 1u], (*buf)[base + 2u]);
}

fn store_vec3(buf: ptr<storage, array<f32>, read_write>, idx: u32, v: vec3<f32>) {
  let base = idx * 3u;
  (*buf)[base] = v.x;
  (*buf)[base + 1u] = v.y;
  (*buf)[base + 2u] = v.z;
}

fn atomic_add_f32(ptr_u: ptr<storage, atomic<u32>, read_write>, val: f32) {
  if (val == 0.0) {
    return;
  }
  var old_u = atomicLoad(ptr_u);
  loop {
    let old_f = bitcast<f32>(old_u);
    let new_u = bitcast<u32>(old_f + val);
    let res = atomicCompareExchangeWeak(ptr_u, old_u, new_u);
    if (res.exchanged) {
      break;
    }
    old_u = res.old_value;
  }
}

fn atomic_add_vec3(buf: ptr<storage, array<atomic<u32>>, read_write>, idx: u32, v: vec3<f32>) {
  let base = idx * 3u;
  atomic_add_f32(&(*buf)[base], v.x);
  atomic_add_f32(&(*buf)[base + 1u], v.y);
  atomic_add_f32(&(*buf)[base + 2u], v.z);
}

fn atomic_min_f32(ptr_u: ptr<storage, atomic<u32>, read_write>, val: f32) {
  var old_u = atomicLoad(ptr_u);
  loop {
    let old_f = bitcast<f32>(old_u);
    if (old_f <= val) {
      break;
    }
    let new_u = bitcast<u32>(val);
    let res = atomicCompareExchangeWeak(ptr_u, old_u, new_u);
    if (res.exchanged) {
      break;
    }
    old_u = res.old_value;
  }
}

fn safe_tanh(x: f32) -> f32 {
  if (x > 15.0) { return 1.0; }
  if (x < -15.0) { return -1.0; }
  return tanh(x);
}
`;

const CONTACT_GEOM_WGSL = /* wgsl */ `
struct ClosestTri {
  closest: vec3<f32>,
  bary: vec3<f32>,
};

fn closest_point_tri(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, p: vec3<f32>) -> ClosestTri {
  let ab = b - a;
  let ac = c - a;
  let normal = cross(ab, ac);
  let area_sq = dot(normal, normal);
  if (area_sq > 0.0) {
    let v = dot(cross(p - a, ac), normal) / area_sq;
    let w = dot(cross(ab, p - a), normal) / area_sq;
    let u = 1.0 - v - w;
    if (min(u, min(v, w)) >= 0.0) {
      return ClosestTri(a + v * ab + w * ac, vec3<f32>(u, v, w));
    }
  }
  var verts = array<vec3<f32>, 3>(a, b, c);
  var closest = a;
  var bary = vec3<f32>(1.0, 0.0, 0.0);
  var best = dot(p - a, p - a);
  for (var i = 0u; i < 3u; i++) {
    let j = (i + 1u) % 3u;
    let edge = verts[j] - verts[i];
    let len_sq = dot(edge, edge);
    if (len_sq > 0.0) {
      let t = clamp(dot(p - verts[i], edge) / len_sq, 0.0, 1.0);
      let pt = verts[i] + t * edge;
      let d = dot(p - pt, p - pt);
      if (d < best) {
        best = d;
        closest = pt;
        bary = vec3<f32>(0.0);
        if (i == 0u) { bary.x = 1.0 - t; bary.y = t; }
        else if (i == 1u) { bary.y = 1.0 - t; bary.z = t; }
        else { bary.z = 1.0 - t; bary.x = t; }
      }
    }
  }
  return ClosestTri(closest, bary);
}

fn closest_point_edge_edge(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>, eps: f32) -> vec2<f32> {
  let d1 = b - a;
  let d2 = d - c;
  let r = a - c;
  let a_len = dot(d1, d1);
  let e_len = dot(d2, d2);
  let f = dot(d2, r);
  var s = 0.0;
  var t = 0.0;
  if (a_len <= eps && e_len <= eps) {
    return vec2<f32>(0.0, 0.0);
  }
  if (a_len <= eps) {
    s = 0.0;
    t = clamp(f / e_len, 0.0, 1.0);
  } else {
    let c_dot = dot(d1, r);
    if (e_len <= eps) {
      t = 0.0;
      s = clamp(-c_dot / a_len, 0.0, 1.0);
    } else {
      let b_dot = dot(d1, d2);
      let denom = a_len * e_len - b_dot * b_dot;
      if (denom > eps * (a_len * e_len + 1.0)) {
        s = clamp((b_dot * f - c_dot * e_len) / denom, 0.0, 1.0);
      } else {
        s = 0.0;
      }
      t = (b_dot * s + f) / e_len;
      if (t < 0.0) {
        t = 0.0;
        s = clamp(-c_dot / a_len, 0.0, 1.0);
      } else if (t > 1.0) {
        t = 1.0;
        s = clamp((b_dot - c_dot) / a_len, 0.0, 1.0);
      }
    }
  }
  return vec2<f32>(s, t);
}

fn separation_eps(scale: f32) -> f32 {
  return max(1.0e-6, 4.0 * 1.1920929e-7 * scale);
}
`;

export const ENERGY_GRAD_WGSL = /* wgsl */ `
${COMMON_HELPERS_WGSL}
${CONTACT_GEOM_WGSL}

struct EnergyParams {
  vertex_count: u32,
  face_count: u32,
  hinge_count: u32,
  stitch_count: u32,
  attach_count: u32,
  compute_energy: u32,
  body_enabled: u32,
  grab_active: u32,

  dt: f32,
  gravity: f32,
  mu: f32,
  bulk: f32,

  slope: f32,
  body_radius: f32,
  body_k: f32,
  body_friction: f32,

  cloth_radius: f32,
  cloth_k: f32,
  cloth_friction: f32,
  epsilon: f32,

  edge_eps: f32,
  stitch_k: f32,
  attach_k: f32,
  grab_vertex: u32,

  wind: vec4<f32>,
  grab_target_stiff: vec4<f32>,
  grab_radius: f32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

// Term slots in energy_atomic (16 u32 atomics)
// 0: inertia, 1: stretching, 2: bending, 3: gravity,
// 4: body_contact, 5: body_friction, 6: cloth_contact, 7: cloth_friction,
// 8: stitch, 9: attachment

fn contact_potential(distance: f32, radius: f32, stiffness: f32) -> vec2<f32> {
  let penetration = max(radius - distance, 0.0);
  let load = stiffness * (penetration / radius) * penetration;
  return vec2<f32>(load * penetration / 3.0, load);
}

fn friction_work(relative: vec3<f32>, normal: vec3<f32>, load: f32, epsilon: f32) -> vec4<f32> {
  let tangent = relative - dot(relative, normal) * normal;
  let distance = length(tangent);
  let ratio = min(distance / epsilon, 1.0);
  var value = load * (distance - epsilon / 3.0);
  var derivative = load;
  if (distance < epsilon) {
    value = load * distance * ratio * (1.0 - ratio / 3.0);
    derivative = load * ratio * (2.0 - ratio);
  }
  var grad = vec3<f32>(0.0);
  if (distance > 0.0) {
    grad = derivative * (tangent / distance);
    grad = grad - dot(grad, normal) * normal;
  }
  return vec4<f32>(grad.x, grad.y, grad.z, value);
}

// ---------- Pass 0: zero grad & energy ----------
@group(0) @binding(0) var<uniform> params_z: EnergyParams;
@group(0) @binding(1) var<storage, read_write> grad_atomic_z: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> energy_atomic_z: array<atomic<u32>>;

@compute @workgroup_size(64)
fn zero_energy_and_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < params_z.vertex_count * 3u) {
    atomicStore(&grad_atomic_z[i], 0u);
  }
  if (i < 16u) {
    atomicStore(&energy_atomic_z[i], 0u);
  }
}

// ---------- Pass 1: vertex_grad (inertia, gravity, body contact/friction, wind, grab) ----------
@group(0) @binding(0) var<uniform> params_v: EnergyParams;
@group(0) @binding(1) var<storage, read> x_v: array<f32>;
@group(0) @binding(2) var<storage, read> inertial_v: array<f32>;
@group(0) @binding(3) var<storage, read> current_v: array<f32>;
@group(0) @binding(4) var<storage, read> mass_v: array<f32>;
@group(0) @binding(5) var<storage, read> body_planes_v: array<f32>; // 9 floats per vertex: point(3), disp(3), normal(3)
@group(0) @binding(6) var<storage, read> vert_normals_v: array<f32>; // 4 floats per vertex: nx, ny, nz, area_weight
@group(0) @binding(7) var<storage, read_write> grad_atomic_v: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> energy_atomic_v: array<atomic<u32>>;

@compute @workgroup_size(64)
fn vertex_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params_v.vertex_count) { return; }

  let xi = vec3<f32>(x_v[i * 3u], x_v[i * 3u + 1u], x_v[i * 3u + 2u]);
  let ini = vec3<f32>(inertial_v[i * 3u], inertial_v[i * 3u + 1u], inertial_v[i * 3u + 2u]);
  let cur = vec3<f32>(current_v[i * 3u], current_v[i * 3u + 1u], current_v[i * 3u + 2u]);
  let m = mass_v[i];
  let dt2 = params_v.dt * params_v.dt;

  let disp = xi - ini;
  var total = m * disp / dt2;
  total.y = total.y + params_v.gravity * m;

  if (params_v.compute_energy != 0u) {
    let e_in = m * dot(disp, disp) / (2.0 * dt2);
    let e_gr = params_v.gravity * m * xi.y;
    atomic_add_f32(&energy_atomic_v[0], e_in);
    atomic_add_f32(&energy_atomic_v[3], e_gr);
  }

  if (params_v.body_enabled != 0u) {
    let bp = i * 9u;
    let bpt = vec3<f32>(body_planes_v[bp], body_planes_v[bp + 1u], body_planes_v[bp + 2u]);
    let bdisp = vec3<f32>(body_planes_v[bp + 3u], body_planes_v[bp + 4u], body_planes_v[bp + 5u]);
    let bnorm = vec3<f32>(body_planes_v[bp + 6u], body_planes_v[bp + 7u], body_planes_v[bp + 8u]);
    let gap = dot(xi - bpt, bnorm);
    let pot = contact_potential(gap, params_v.body_radius, params_v.body_k);
    let load = pot.y;
    if (load > 0.0) {
      total = total - load * bnorm;
      let rel = xi - cur - bdisp;
      let fr = friction_work(rel, bnorm, params_v.body_friction * load, params_v.epsilon);
      total = total + fr.xyz;
      if (params_v.compute_energy != 0u) {
        atomic_add_f32(&energy_atomic_v[4], pot.x);
        atomic_add_f32(&energy_atomic_v[5], fr.w);
      }
    }
  }

  // Area-normal aerodynamic breeze (only active when wind strength > 0)
  let wind_vec = params_v.wind.xyz;
  let wind_len2 = dot(wind_vec, wind_vec);
  if (wind_len2 > 1e-8) {
    let vn_base = i * 4u;
    let vn = vec3<f32>(vert_normals_v[vn_base], vert_normals_v[vn_base + 1u], vert_normals_v[vn_base + 2u]);
    let v_area = vert_normals_v[vn_base + 3u];
    let vel = (xi - cur) / params_v.dt;
    let rel_w = wind_vec - vel;
    let drag_proj = dot(rel_w, vn);
    // Gradient = -Force = -drag_coeff * v_area * drag_proj * vn
    let f_aero = params_v.wind.w * v_area * drag_proj * vn;
    total = total - f_aero;
  }

  // Interactive grab-and-stretch spring
  if (params_v.grab_active != 0u) {
    let gv = params_v.grab_vertex;
    let gpos = vec3<f32>(x_v[gv * 3u], x_v[gv * 3u + 1u], x_v[gv * 3u + 2u]);
    let d_grab = length(xi - gpos);
    let r_grab = max(params_v.grab_radius, 0.02);
    if (d_grab < r_grab) {
      let falloff = 1.0 - (d_grab / r_grab);
      let k_g = params_v.grab_target_stiff.w * falloff * falloff;
      let target_offset = params_v.grab_target_stiff.xyz - gpos;
      total = total - k_g * target_offset;
    }
  }

  atomic_add_vec3(&grad_atomic_v, i, total);
}

// ---------- Pass 2: stretching_grad (C1-extended Neo-Hookean) ----------
@group(0) @binding(0) var<uniform> params_s: EnergyParams;
@group(0) @binding(1) var<storage, read> x_s: array<f32>;
@group(0) @binding(2) var<storage, read> faces_s: array<u32>;
@group(0) @binding(3) var<storage, read> dm_s: array<f32>; // 4 floats per face: dm00, dm01, dm10, dm11
@group(0) @binding(4) var<storage, read> area_s: array<f32>;
@group(0) @binding(5) var<storage, read_write> grad_atomic_s: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> energy_atomic_s: array<atomic<u32>>;

@compute @workgroup_size(64)
fn stretching_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
  let f = gid.x;
  if (f >= params_s.face_count) { return; }

  let i = faces_s[f * 3u];
  let j = faces_s[f * 3u + 1u];
  let k = faces_s[f * 3u + 2u];

  let xi = vec3<f32>(x_s[i * 3u], x_s[i * 3u + 1u], x_s[i * 3u + 2u]);
  let xj = vec3<f32>(x_s[j * 3u], x_s[j * 3u + 1u], x_s[j * 3u + 2u]);
  let xk = vec3<f32>(x_s[k * 3u], x_s[k * 3u + 1u], x_s[k * 3u + 2u]);

  let a = xj - xi;
  let b = xk - xi;
  let dm00 = dm_s[f * 4u];
  let dm01 = dm_s[f * 4u + 1u];
  let dm10 = dm_s[f * 4u + 2u];
  let dm11 = dm_s[f * 4u + 3u];
  let area = area_s[f];

  let f0 = a * dm00 + b * dm10;
  let f1 = a * dm01 + b * dm11;
  let cross_f = cross(f0, f1);
  let determinant = dot(cross_f, cross_f);
  let ratio = sqrt(max(determinant, 1.0e-20));

  if (params_s.compute_energy != 0u) {
    let invariant = dot(f0, f0) + dot(f1, f1);
    var density = 0.5 * params_s.mu * (invariant - 2.0 * ratio) + 0.5 * params_s.bulk * (ratio - 1.0) * (ratio - 1.0);
    if (determinant < 1.0e-20) {
      density = density + params_s.slope * (determinant - 1.0e-20);
    }
    atomic_add_f32(&energy_atomic_s[1], area * density);
  }

  var derivative = (params_s.bulk * (ratio - 1.0) - params_s.mu) / (2.0 * ratio);
  if (determinant < 1.0e-20) {
    derivative = params_s.slope;
  }
  let p0 = area * (params_s.mu * f0 + 2.0 * derivative * cross(f1, cross_f));
  let p1 = area * (params_s.mu * f1 + 2.0 * derivative * cross(cross_f, f0));
  let g1 = p0 * dm00 + p1 * dm01;
  let g2 = p0 * dm10 + p1 * dm11;

  atomic_add_vec3(&grad_atomic_s, i, -g1 - g2);
  atomic_add_vec3(&grad_atomic_s, j, g1);
  atomic_add_vec3(&grad_atomic_s, k, g2);
}

// ---------- Pass 3: bending_grad ----------
@group(0) @binding(0) var<uniform> params_b: EnergyParams;
@group(0) @binding(1) var<storage, read> x_b: array<f32>;
@group(0) @binding(2) var<storage, read> hinges_b: array<i32>;
@group(0) @binding(3) var<storage, read> weight_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> grad_atomic_b: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> energy_atomic_b: array<atomic<u32>>;

fn normal_derivative(normal: vec3<f32>, len: f32, grad: vec3<f32>) -> vec3<f32> {
  return (grad - normal * dot(normal, grad)) / len;
}

@compute @workgroup_size(64)
fn bending_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
  let h = gid.x;
  if (h >= params_b.hinge_count) { return; }

  let h0 = u32(hinges_b[h * 4u]);
  let h1 = u32(hinges_b[h * 4u + 1u]);
  let h2 = u32(hinges_b[h * 4u + 2u]);
  let h3 = u32(hinges_b[h * 4u + 3u]);

  let x0 = vec3<f32>(x_b[h0 * 3u], x_b[h0 * 3u + 1u], x_b[h0 * 3u + 2u]);
  let x1 = vec3<f32>(x_b[h1 * 3u], x_b[h1 * 3u + 1u], x_b[h1 * 3u + 2u]);
  let x2 = vec3<f32>(x_b[h2 * 3u], x_b[h2 * 3u + 1u], x_b[h2 * 3u + 2u]);
  let x3 = vec3<f32>(x_b[h3 * 3u], x_b[h3 * 3u + 1u], x_b[h3 * 3u + 2u]);

  let a = x2 - x0;
  let b = x3 - x0;
  let c = x3 - x1;
  let d = x2 - x1;
  let first = cross(a, b);
  let second = cross(c, d);
  let edge = x3 - x2;
  let al = length(first);
  let bl = length(second);
  let el = length(edge);

  if (al >= 1.0e-6 && bl >= 1.0e-6 && el >= 1.0e-6) {
    let n1 = first / al;
    let n2 = second / bl;
    let tangent = edge / el;
    let cr = cross(n1, n2);
    let cosine = dot(n1, n2);
    let sine = dot(tangent, cr);
    let angle = atan2(sine, cosine);
    let w = weight_b[h];

    if (params_b.compute_energy != 0u) {
      atomic_add_f32(&energy_atomic_b[2], 0.5 * w * angle * angle);
    }

    let denom = max(cosine * cosine + sine * sine, 1.0e-12);
    let scale = w * angle / denom;
    let dc = -sine * scale;
    let ds = cosine * scale;
    let g1 = normal_derivative(n1, al, dc * n2 + ds * cross(n2, tangent));
    let g2 = normal_derivative(n2, bl, dc * n1 + ds * cross(tangent, n1));
    let ge = normal_derivative(tangent, el, ds * cr);
    let ga = cross(b, g1);
    let gb = cross(g1, a);
    let gc = cross(d, g2);
    let gd = cross(g2, c);

    atomic_add_vec3(&grad_atomic_b, h0, -ga - gb);
    atomic_add_vec3(&grad_atomic_b, h1, -gc - gd);
    atomic_add_vec3(&grad_atomic_b, h2, ga + gd - ge);
    atomic_add_vec3(&grad_atomic_b, h3, gb + gc + ge);
  }
}

// ---------- Pass 4: stitch_grad (seams + attachments) ----------
@group(0) @binding(0) var<uniform> params_st: EnergyParams;
@group(0) @binding(1) var<storage, read> x_st: array<f32>;
@group(0) @binding(2) var<storage, read> stitch_rows_st: array<u32>; // (i, j, k, bitcast<u32>(ratio))
@group(0) @binding(3) var<storage, read> attach_ids_st: array<u32>;
@group(0) @binding(4) var<storage, read> attach_targets_st: array<f32>;
@group(0) @binding(5) var<storage, read_write> grad_atomic_st: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> energy_atomic_st: array<atomic<u32>>;

@compute @workgroup_size(64)
fn stitch_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  if (row < params_st.stitch_count) {
    let base = row * 4u;
    let i = stitch_rows_st[base];
    let j = stitch_rows_st[base + 1u];
    let k = stitch_rows_st[base + 2u];
    let r = bitcast<f32>(stitch_rows_st[base + 3u]);

    let xi = vec3<f32>(x_st[i * 3u], x_st[i * 3u + 1u], x_st[i * 3u + 2u]);
    let xj = vec3<f32>(x_st[j * 3u], x_st[j * 3u + 1u], x_st[j * 3u + 2u]);
    let xk = vec3<f32>(x_st[k * 3u], x_st[k * 3u + 1u], x_st[k * 3u + 2u]);

    let gap = (xi - xj) - r * (xk - xj);
    let sk = params_st.stitch_k;
    if (params_st.compute_energy != 0u) {
      atomic_add_f32(&energy_atomic_st[8], 0.5 * sk * dot(gap, gap));
    }
    let force = sk * gap;
    atomic_add_vec3(&grad_atomic_st, i, force);
    atomic_add_vec3(&grad_atomic_st, j, -(1.0 - r) * force);
    atomic_add_vec3(&grad_atomic_st, k, -r * force);
  }
  if (row < params_st.attach_count) {
    let aid = attach_ids_st[row];
    let xa = vec3<f32>(x_st[aid * 3u], x_st[aid * 3u + 1u], x_st[aid * 3u + 2u]);
    let xt = vec3<f32>(attach_targets_st[row * 3u], attach_targets_st[row * 3u + 1u], attach_targets_st[row * 3u + 2u]);
    let gap = xa - xt;
    let ak = params_st.attach_k;
    if (params_st.compute_energy != 0u) {
      atomic_add_f32(&energy_atomic_st[9], 0.5 * ak * dot(gap, gap));
    }
    atomic_add_vec3(&grad_atomic_st, aid, ak * gap);
  }
}

// ---------- Pass 5: cloth VT & EE contact grad ----------
@group(0) @binding(0) var<uniform> params_c: EnergyParams;
@group(0) @binding(1) var<storage, read> x_c: array<f32>;
@group(0) @binding(2) var<storage, read> current_c: array<f32>;
@group(0) @binding(3) var<storage, read> prims_c: array<u32>; // faces (u32x3) or edges (u32x2)
@group(0) @binding(4) var<storage, read> pairs_c: array<u32>; // interleaved (a, b)
@group(0) @binding(5) var<storage, read> pair_counts_c: array<u32>; // [0]=vt_count, [1]=ee_count
@group(0) @binding(6) var<storage, read_write> grad_atomic_c: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> energy_atomic_c: array<atomic<u32>>;

@compute @workgroup_size(64)
fn cloth_vt_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pair = gid.x;
  let count = pair_counts_c[0];
  if (pair >= count || params_c.cloth_k == 0.0) { return; }

  let vid = pairs_c[pair * 2u];
  let fid = pairs_c[pair * 2u + 1u];
  let i0 = vid;
  let i1 = prims_c[fid * 3u];
  let i2 = prims_c[fid * 3u + 1u];
  let i3 = prims_c[fid * 3u + 2u];

  let p = vec3<f32>(x_c[i0 * 3u], x_c[i0 * 3u + 1u], x_c[i0 * 3u + 2u]);
  let a = vec3<f32>(x_c[i1 * 3u], x_c[i1 * 3u + 1u], x_c[i1 * 3u + 2u]);
  let b = vec3<f32>(x_c[i2 * 3u], x_c[i2 * 3u + 1u], x_c[i2 * 3u + 2u]);
  let c = vec3<f32>(x_c[i3 * 3u], x_c[i3 * 3u + 1u], x_c[i3 * 3u + 2u]);

  let lo = min(a, min(b, c));
  let hi = max(a, max(b, c));
  let mag = max(1.0, max(max(abs(p.x), max(abs(p.y), abs(p.z))), max(max(abs(lo.x), max(abs(lo.y), abs(lo.z))), max(abs(hi.x), max(abs(hi.y), abs(hi.z))))));
  let cutoff = params_c.cloth_radius + 40.0 * separation_eps(mag);
  let gap_v = max(max(lo - p, p - hi), vec3<f32>(0.0));
  if (dot(gap_v, gap_v) > cutoff * cutoff) { return; }

  let ct = closest_point_tri(a, b, c, p);
  let separation = p - ct.closest;
  let dist = length(separation);
  if (dist >= params_c.cloth_radius) { return; }

  let pot = contact_potential(dist, params_c.cloth_radius, params_c.cloth_k);
  var load = pot.y;
  var normal = vec3<f32>(0.0);
  if (dist > 0.0) {
    normal = separation / dist;
  } else {
    load = 0.0;
  }

  let w = vec4<f32>(1.0, -ct.bary.x, -ct.bary.y, -ct.bary.z);
  let c0 = vec3<f32>(current_c[i0 * 3u], current_c[i0 * 3u + 1u], current_c[i0 * 3u + 2u]);
  let c1 = vec3<f32>(current_c[i1 * 3u], current_c[i1 * 3u + 1u], current_c[i1 * 3u + 2u]);
  let c2 = vec3<f32>(current_c[i2 * 3u], current_c[i2 * 3u + 1u], current_c[i2 * 3u + 2u]);
  let c3 = vec3<f32>(current_c[i3 * 3u], current_c[i3 * 3u + 1u], current_c[i3 * 3u + 2u]);
  let rel = w.x * (p - c0) + w.y * (a - c1) + w.z * (b - c2) + w.w * (c - c3);
  let fr = friction_work(rel, normal, params_c.cloth_friction * load, params_c.epsilon);
  let force = -load * normal + fr.xyz;

  if (params_c.compute_energy != 0u) {
    atomic_add_f32(&energy_atomic_c[6], pot.x);
    atomic_add_f32(&energy_atomic_c[7], fr.w);
  }
  atomic_add_vec3(&grad_atomic_c, i0, w.x * force);
  atomic_add_vec3(&grad_atomic_c, i1, w.y * force);
  atomic_add_vec3(&grad_atomic_c, i2, w.z * force);
  atomic_add_vec3(&grad_atomic_c, i3, w.w * force);
}

@compute @workgroup_size(64)
fn cloth_ee_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  let count = pair_counts_c[1];
  if (row >= count || params_c.cloth_k == 0.0) { return; }

  let e0 = pairs_c[row * 2u];
  let e1 = pairs_c[row * 2u + 1u];
  let i0 = prims_c[e0 * 2u];
  let i1 = prims_c[e0 * 2u + 1u];
  let i2 = prims_c[e1 * 2u];
  let i3 = prims_c[e1 * 2u + 1u];

  let a = vec3<f32>(x_c[i0 * 3u], x_c[i0 * 3u + 1u], x_c[i0 * 3u + 2u]);
  let b = vec3<f32>(x_c[i1 * 3u], x_c[i1 * 3u + 1u], x_c[i1 * 3u + 2u]);
  let c = vec3<f32>(x_c[i2 * 3u], x_c[i2 * 3u + 1u], x_c[i2 * 3u + 2u]);
  let d = vec3<f32>(x_c[i3 * 3u], x_c[i3 * 3u + 1u], x_c[i3 * 3u + 2u]);

  let lo1 = min(a, b);
  let hi1 = max(a, b);
  let lo2 = min(c, d);
  let hi2 = max(c, d);
  let gap_v = max(max(lo1 - hi2, lo2 - hi1), vec3<f32>(0.0));
  let mag = max(1.0, max(max(abs(lo1.x), max(abs(lo1.y), abs(lo1.z))), max(abs(hi2.x), max(abs(hi2.y), abs(hi2.z)))));
  let cutoff = params_c.cloth_radius + 40.0 * separation_eps(mag);
  if (dot(gap_v, gap_v) > cutoff * cutoff) { return; }

  let st = closest_point_edge_edge(a, b, c, d, params_c.edge_eps);
  let separation = (a + st.x * (b - a)) - (c + st.y * (d - c));
  let dist = length(separation);
  if (dist >= params_c.cloth_radius) { return; }

  let pot = contact_potential(dist, params_c.cloth_radius, params_c.cloth_k);
  var load = pot.y;
  var normal = vec3<f32>(0.0);
  if (dist > 0.0) {
    normal = separation / dist;
  } else {
    load = 0.0;
  }

  let w = vec4<f32>(1.0 - st.x, st.x, st.y - 1.0, -st.y);
  let c0 = vec3<f32>(current_c[i0 * 3u], current_c[i0 * 3u + 1u], current_c[i0 * 3u + 2u]);
  let c1 = vec3<f32>(current_c[i1 * 3u], current_c[i1 * 3u + 1u], current_c[i1 * 3u + 2u]);
  let c2 = vec3<f32>(current_c[i2 * 3u], current_c[i2 * 3u + 1u], current_c[i2 * 3u + 2u]);
  let c3 = vec3<f32>(current_c[i3 * 3u], current_c[i3 * 3u + 1u], current_c[i3 * 3u + 2u]);
  let rel = w.x * (a - c0) + w.y * (b - c1) + w.z * (c - c2) + w.w * (d - c3);
  let fr = friction_work(rel, normal, params_c.cloth_friction * load, params_c.epsilon);
  let force = -load * normal + fr.xyz;

  if (params_c.compute_energy != 0u) {
    atomic_add_f32(&energy_atomic_c[6], pot.x);
    atomic_add_f32(&energy_atomic_c[7], fr.w);
  }
  atomic_add_vec3(&grad_atomic_c, i0, w.x * force);
  atomic_add_vec3(&grad_atomic_c, i1, w.y * force);
  atomic_add_vec3(&grad_atomic_c, i2, w.z * force);
  atomic_add_vec3(&grad_atomic_c, i3, w.w * force);
}
`;

/**
 * GPU Spatial Hash Broadphase for VT & EE collision pair discovery.
 * Uses a fast fixed-bucket spatial hash table (16,384 buckets x up to 16 prims/bucket)
 * so broadphase builds & queries on GPU in 2 passes without sorting!
 */
export const SPATIAL_HASH_WGSL = /* wgsl */ `
${CONTACT_GEOM_WGSL}

struct HashParams {
  vertex_count: u32,
  face_count: u32,
  edge_count: u32,
  table_size: u32,
  bucket_cap: u32,
  max_vt_pairs: u32,
  max_ee_pairs: u32,
  _pad: u32,

  cell_size: f32,
  query_radius: f32,
  edge_eps: f32,
  _pad_f: f32,
};

fn hash_cell(cx: i32, cy: i32, cz: i32, table_size: u32) -> u32 {
  let ux = bitcast<u32>(cx) * 73856093u;
  let uy = bitcast<u32>(cy) * 19349663u;
  let uz = bitcast<u32>(cz) * 83492791u;
  return (ux ^ uy ^ uz) & (table_size - 1u);
}

fn is_filtered_csr(row: u32, col: u32, row_ptr: ptr<storage, array<u32>, read>, cols: ptr<storage, array<u32>, read>) -> bool {
  let start = (*row_ptr)[row];
  let end = (*row_ptr)[row + 1u];
  if (start >= end) { return false; }
  var lo = start;
  var hi = end - 1u;
  while (lo <= hi) {
    let mid = (lo + hi) >> 1u;
    let val = (*cols)[mid];
    if (val == col) { return true; }
    if (val < col) {
      lo = mid + 1u;
    } else {
      if (mid == 0u) { break; }
      hi = mid - 1u;
    }
  }
  return false;
}

// ---------- Clear hash counts & pair counts ----------
@group(0) @binding(0) var<uniform> hp_clr: HashParams;
@group(0) @binding(1) var<storage, read_write> bucket_counts_clr: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> pair_counts_clr: array<atomic<u32>>;

@compute @workgroup_size(64)
fn hash_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < hp_clr.table_size) {
    atomicStore(&bucket_counts_clr[i], 0u);
  }
  if (i < 2u) {
    atomicStore(&pair_counts_clr[i], 0u);
  }
}

// ---------- Insert primitives into spatial hash buckets ----------
@group(0) @binding(0) var<uniform> hp_ins: HashParams;
@group(0) @binding(1) var<storage, read> x_ins: array<f32>;
@group(0) @binding(2) var<storage, read> prims_ins: array<u32>;
@group(0) @binding(3) var<storage, read_write> bucket_counts_ins: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> bucket_items_ins: array<u32>;

@compute @workgroup_size(64)
fn hash_insert_faces(@builtin(global_invocation_id) gid: vec3<u32>) {
  let f = gid.x;
  if (f >= hp_ins.face_count) { return; }
  let a = prims_ins[f * 3u];
  let b = prims_ins[f * 3u + 1u];
  let c = prims_ins[f * 3u + 2u];
  let pa = vec3<f32>(x_ins[a * 3u], x_ins[a * 3u + 1u], x_ins[a * 3u + 2u]);
  let pb = vec3<f32>(x_ins[b * 3u], x_ins[b * 3u + 1u], x_ins[b * 3u + 2u]);
  let pc = vec3<f32>(x_ins[c * 3u], x_ins[c * 3u + 1u], x_ins[c * 3u + 2u]);
  let lo = min(pa, min(pb, pc));
  let hi = max(pa, max(pb, pc));
  let center = 0.5 * (lo + hi);
  let inv = 1.0 / hp_ins.cell_size;
  let h = hash_cell(i32(floor(center.x * inv)), i32(floor(center.y * inv)), i32(floor(center.z * inv)), hp_ins.table_size);
  let slot = atomicAdd(&bucket_counts_ins[h], 1u);
  if (slot < hp_ins.bucket_cap) {
    bucket_items_ins[h * hp_ins.bucket_cap + slot] = f;
  }
}

@compute @workgroup_size(64)
fn hash_insert_edges(@builtin(global_invocation_id) gid: vec3<u32>) {
  let e = gid.x;
  if (e >= hp_ins.edge_count) { return; }
  let a = prims_ins[e * 2u];
  let b = prims_ins[e * 2u + 1u];
  let pa = vec3<f32>(x_ins[a * 3u], x_ins[a * 3u + 1u], x_ins[a * 3u + 2u]);
  let pb = vec3<f32>(x_ins[b * 3u], x_ins[b * 3u + 1u], x_ins[b * 3u + 2u]);
  let center = 0.5 * (pa + pb);
  let inv = 1.0 / hp_ins.cell_size;
  let h = hash_cell(i32(floor(center.x * inv)), i32(floor(center.y * inv)), i32(floor(center.z * inv)), hp_ins.table_size);
  let slot = atomicAdd(&bucket_counts_ins[h], 1u);
  if (slot < hp_ins.bucket_cap) {
    bucket_items_ins[h * hp_ins.bucket_cap + slot] = e;
  }
}

// ---------- Query VT pairs ----------
@group(0) @binding(0) var<uniform> hp_qvt: HashParams;
@group(0) @binding(1) var<storage, read> x_qvt: array<f32>;
@group(0) @binding(2) var<storage, read> faces_qvt: array<u32>;
@group(0) @binding(3) var<storage, read> bucket_counts_qvt: array<u32>;
@group(0) @binding(4) var<storage, read> bucket_items_qvt: array<u32>;
@group(0) @binding(5) var<storage, read> vt_row_ptr: array<u32>;
@group(0) @binding(6) var<storage, read> vt_cols: array<u32>;
@group(0) @binding(7) var<storage, read_write> vt_pairs_out: array<u32>;
@group(0) @binding(8) var<storage, read_write> pair_counts_qvt: array<atomic<u32>>;

// NOTE: 8 storage bindings used! (bindings 1..8 = 8 storage buffers)
@compute @workgroup_size(64)
fn hash_query_vt(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  if (v >= hp_qvt.vertex_count) { return; }

  let p = vec3<f32>(x_qvt[v * 3u], x_qvt[v * 3u + 1u], x_qvt[v * 3u + 2u]);
  let inv = 1.0 / hp_qvt.cell_size;
  let cx = i32(floor(p.x * inv));
  let cy = i32(floor(p.y * inv));
  let cz = i32(floor(p.z * inv));
  let r2 = hp_qvt.query_radius * hp_qvt.query_radius;

  for (var dz = -1; dz <= 1; dz++) {
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        let h = hash_cell(cx + dx, cy + dy, cz + dz, hp_qvt.table_size);
        let cnt = min(bucket_counts_qvt[h], hp_qvt.bucket_cap);
        for (var s = 0u; s < cnt; s++) {
          let f = bucket_items_qvt[h * hp_qvt.bucket_cap + s];
          if (is_filtered_csr(v, f, &vt_row_ptr, &vt_cols)) { continue; }
          let i1 = faces_qvt[f * 3u];
          let i2 = faces_qvt[f * 3u + 1u];
          let i3 = faces_qvt[f * 3u + 2u];
          let a = vec3<f32>(x_qvt[i1 * 3u], x_qvt[i1 * 3u + 1u], x_qvt[i1 * 3u + 2u]);
          let b = vec3<f32>(x_qvt[i2 * 3u], x_qvt[i2 * 3u + 1u], x_qvt[i2 * 3u + 2u]);
          let c = vec3<f32>(x_qvt[i3 * 3u], x_qvt[i3 * 3u + 1u], x_qvt[i3 * 3u + 2u]);
          let lo = min(a, min(b, c));
          let hi = max(a, max(b, c));
          let gap = max(max(lo - p, p - hi), vec3<f32>(0.0));
          if (dot(gap, gap) > r2) { continue; }
          let ct = closest_point_tri(a, b, c, p);
          let sep = p - ct.closest;
          if (dot(sep, sep) <= r2) {
            let out_idx = atomicAdd(&pair_counts_qvt[0], 1u);
            if (out_idx < hp_qvt.max_vt_pairs) {
              vt_pairs_out[out_idx * 2u] = v;
              vt_pairs_out[out_idx * 2u + 1u] = f;
            }
          }
        }
      }
    }
  }
}

// ---------- Query EE pairs ----------
@group(0) @binding(0) var<uniform> hp_qee: HashParams;
@group(0) @binding(1) var<storage, read> x_qee: array<f32>;
@group(0) @binding(2) var<storage, read> edges_qee: array<u32>;
@group(0) @binding(3) var<storage, read> bucket_counts_qee: array<u32>;
@group(0) @binding(4) var<storage, read> bucket_items_qee: array<u32>;
@group(0) @binding(5) var<storage, read> ee_row_ptr: array<u32>;
@group(0) @binding(6) var<storage, read> ee_cols: array<u32>;
@group(0) @binding(7) var<storage, read_write> ee_pairs_out: array<u32>;
@group(0) @binding(8) var<storage, read_write> pair_counts_qee: array<atomic<u32>>;

@compute @workgroup_size(64)
fn hash_query_ee(@builtin(global_invocation_id) gid: vec3<u32>) {
  let e0 = gid.x;
  if (e0 >= hp_qee.edge_count) { return; }

  let ia = edges_qee[e0 * 2u];
  let ib = edges_qee[e0 * 2u + 1u];
  let a = vec3<f32>(x_qee[ia * 3u], x_qee[ia * 3u + 1u], x_qee[ia * 3u + 2u]);
  let b = vec3<f32>(x_qee[ib * 3u], x_qee[ib * 3u + 1u], x_qee[ib * 3u + 2u]);
  let center = 0.5 * (a + b);
  let lo0 = min(a, b);
  let hi0 = max(a, b);

  let inv = 1.0 / hp_qee.cell_size;
  let cx = i32(floor(center.x * inv));
  let cy = i32(floor(center.y * inv));
  let cz = i32(floor(center.z * inv));
  let r2 = hp_qee.query_radius * hp_qee.query_radius;

  for (var dz = -1; dz <= 1; dz++) {
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        let h = hash_cell(cx + dx, cy + dy, cz + dz, hp_qee.table_size);
        let cnt = min(bucket_counts_qee[h], hp_qee.bucket_cap);
        for (var s = 0u; s < cnt; s++) {
          let e1 = bucket_items_qee[h * hp_qee.bucket_cap + s];
          if (e1 <= e0) { continue; }
          if (is_filtered_csr(e0, e1, &ee_row_ptr, &ee_cols)) { continue; }
          let ic = edges_qee[e1 * 2u];
          let id = edges_qee[e1 * 2u + 1u];
          let c = vec3<f32>(x_qee[ic * 3u], x_qee[ic * 3u + 1u], x_qee[ic * 3u + 2u]);
          let d = vec3<f32>(x_qee[id * 3u], x_qee[id * 3u + 1u], x_qee[id * 3u + 2u]);
          let lo1 = min(c, d);
          let hi1 = max(c, d);
          let gap = max(max(lo0 - hi1, lo1 - hi0), vec3<f32>(0.0));
          if (dot(gap, gap) > r2) { continue; }
          let st = closest_point_edge_edge(a, b, c, d, hp_qee.edge_eps);
          let sep = (a + st.x * (b - a)) - (c + st.y * (d - c));
          if (dot(sep, sep) <= r2) {
            let out_idx = atomicAdd(&pair_counts_qee[1], 1u);
            if (out_idx < hp_qee.max_ee_pairs) {
              ee_pairs_out[out_idx * 2u] = e0;
              ee_pairs_out[out_idx * 2u + 1u] = e1;
            }
          }
        }
      }
    }
  }
}
`;

/**
 * Divide-and-Truncate (DAT) continuous collision safety projection.
 * Mirrors vendor/nedo/nedo/collision/dat.py + separators.py.
 */
export const DAT_WGSL = /* wgsl */ `
${COMMON_HELPERS_WGSL}
${CONTACT_GEOM_WGSL}

struct DatParams {
  vertex_count: u32,
  face_count: u32,
  edge_count: u32,
  max_vt_pairs: u32,
  max_ee_pairs: u32,
  gamma: f32,
  radius: f32,
  refresh_radius: f32,
  edge_eps: f32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

struct SepResult {
  valid: u32,
  n: vec3<f32>,
  support: vec3<f32>,
  gap: f32,
};

struct DivPlaneResult {
  valid: u32,
  n: vec3<f32>,
  plane: vec3<f32>,
  eps: f32,
};

fn expand_box(lo: vec3<f32>, hi: vec3<f32>, motion: f32) -> mat2x3<f32> {
  let lo_abs = max(abs(lo.x), max(abs(lo.y), abs(lo.z)));
  let hi_abs = max(abs(hi.x), max(abs(hi.y), abs(hi.z)));
  let scale = max(1.0, max(lo_abs, hi_abs));
  let diff = hi - lo;
  let extent = max(diff.x, max(diff.y, diff.z));
  let pad = (motion + 24.0 * separation_eps(scale) + 0.01 * extent) * (1.0 / 0.94) + 1.0e-5 * scale;
  let p = vec3<f32>(pad, pad, pad);
  return mat2x3<f32>(lo - p, hi + p);
}

fn aabbs_separated(lo0: vec3<f32>, hi0: vec3<f32>, lo1: vec3<f32>, hi1: vec3<f32>) -> bool {
  return (hi0.x < lo1.x || hi1.x < lo0.x ||
          hi0.y < lo1.y || hi1.y < lo0.y ||
          hi0.z < lo1.z || hi1.z < lo0.z);
}

fn certify_separator(
  raw_n: vec3<f32>,
  pos_v: array<vec3<f32>, 3>, pos_n: u32,
  neg_v: array<vec3<f32>, 3>, neg_n: u32,
) -> SepResult {
  let len = length(raw_n);
  if (len <= 1.0e-9) {
    return SepResult(0u, vec3<f32>(0.0), neg_v[0], 0.0);
  }
  let n = raw_n / len;
  let origin = neg_v[0];
  var pos_min = dot(n, pos_v[0] - origin);
  for (var i = 1u; i < pos_n; i++) {
    pos_min = min(pos_min, dot(n, pos_v[i] - origin));
  }
  var neg_support = neg_v[0];
  var neg_max = 0.0;
  for (var i = 1u; i < neg_n; i++) {
    let v = neg_v[i];
    let proj = dot(n, v - origin);
    if (proj > neg_max) {
      neg_max = proj;
      neg_support = v;
    }
  }
  let gap = pos_min - neg_max;
  return SepResult(select(0u, 1u, gap > 0.0), n, neg_support, gap);
}

fn certify_unoriented(
  axis: vec3<f32>,
  pos_v: array<vec3<f32>, 3>, pos_n: u32,
  neg_v: array<vec3<f32>, 3>, neg_n: u32,
) -> SepResult {
  let s1 = certify_separator(axis, pos_v, pos_n, neg_v, neg_n);
  if (s1.valid != 0u) { return s1; }
  return certify_separator(-axis, pos_v, pos_n, neg_v, neg_n);
}

fn feature_cross(u: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
  let u2 = dot(u, u);
  let v2 = dot(v, v);
  if (u2 <= 1.0e-18 || v2 <= 1.0e-18) { return vec3<f32>(0.0); }
  let c = cross(u, v);
  let c2 = dot(c, c);
  if (c2 <= 1.0e-8 * u2 * v2) { return vec3<f32>(0.0); }
  return c / sqrt(c2);
}

fn closest_on_segment(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
  let d = b - a;
  let d2 = dot(d, d);
  if (d2 <= 1.0e-18) { return a; }
  if (dot(p - a, p - a) <= dot(p - b, p - b)) {
    let t = clamp(dot(p - a, d) / d2, 0.0, 1.0);
    return a + t * d;
  }
  let t = clamp(dot(p - b, -d) / d2, 0.0, 1.0);
  return b - t * d;
}

fn plane_truncation_t(v: vec3<f32>, dv: vec3<f32>, n: vec3<f32>, d: vec3<f32>, gamma: f32, min_dist: f32) -> f32 {
  let s0 = dot(n, v - d) - min_dist;
  let s1 = s0 + dot(n, dv);
  if (s0 < 0.0) {
    if (s1 >= s0) { return 1.0; }
    return 0.0;
  }
  if (s1 >= 0.0) { return 1.0; }
  return clamp((s0 / (s0 - s1)) * gamma, 0.0, 1.0);
}

fn division_plane(n: vec3<f32>, neg_support: vec3<f32>, gap: f32, pos_app: f32, neg_app: f32, eps: f32) -> vec3<f32> {
  var ratio = 0.5;
  if (gap >= 2.0 * eps) {
    let total = pos_app + neg_app;
    if (total > 0.0) { ratio = neg_app / total; }
    let lo = max(0.05, eps / gap);
    ratio = clamp(ratio, lo, 1.0 - lo);
  }
  return neg_support + (ratio * gap) * n;
}

fn pair_eps(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>) -> f32 {
  let ma = max(abs(a.x), max(abs(a.y), abs(a.z)));
  let mb = max(abs(b.x), max(abs(b.y), abs(b.z)));
  let mc = max(abs(c.x), max(abs(c.y), abs(c.z)));
  let md = max(abs(d.x), max(abs(d.y), abs(d.z)));
  return separation_eps(max(1.0, max(max(ma, mb), max(mc, md))));
}

fn vt_division_plane(v: vec3<f32>, dv: vec3<f32>, t0: vec3<f32>, dt0: vec3<f32>, t1: vec3<f32>, dt1: vec3<f32>, t2: vec3<f32>, dt2: vec3<f32>) -> DivPlaneResult {
  let eps = pair_eps(v, t0, t1, t2);
  let pv = array<vec3<f32>, 3>(v, vec3<f32>(0.0), vec3<f32>(0.0));
  let tri = array<vec3<f32>, 3>(t0, t1, t2);
  let ct = closest_point_tri(t0, t1, t2, v);
  var best = certify_unoriented(v - ct.closest, pv, 1u, tri, 3u);
  if (best.valid == 0u || best.gap < 2.0 * eps) {
    if (best.valid == 0u) { best.gap = 0.0; }
    let face_n = feature_cross(t1 - t0, t2 - t0);
    for (var i = 0u; i < 4u; i++) {
      var axis = face_n;
      if (i == 1u) { axis = cross(face_n, t1 - t0); }
      else if (i == 2u) { axis = cross(face_n, t2 - t0); }
      else if (i == 3u) { axis = cross(face_n, t2 - t1); }
      let cand = certify_unoriented(axis, pv, 1u, tri, 3u);
      if (cand.valid != 0u && cand.gap > best.gap) {
        best = cand;
      }
    }
  }
  if (best.gap <= 0.0) { return DivPlaneResult(0u, vec3<f32>(0.0), v, eps); }
  let v_app = max(-dot(best.n, dv), 0.0);
  let t_app = max(0.0, max(dot(best.n, dt0), max(dot(best.n, dt1), dot(best.n, dt2))));
  let plane = division_plane(best.n, best.support, best.gap, v_app, t_app, eps);
  return DivPlaneResult(1u, best.n, plane, eps);
}

fn ee_division_plane(a0: vec3<f32>, da0: vec3<f32>, a1: vec3<f32>, da1: vec3<f32>, b0: vec3<f32>, db0: vec3<f32>, b1: vec3<f32>, db1: vec3<f32>) -> DivPlaneResult {
  let eps = pair_eps(a0, a1, b0, b1);
  let ea = array<vec3<f32>, 3>(a0, a1, vec3<f32>(0.0));
  let eb = array<vec3<f32>, 3>(b0, b1, vec3<f32>(0.0));
  let da = a1 - a0;
  let db = b1 - b0;
  let st = closest_point_edge_edge(a0, a1, b0, b1, 1.0e-18);
  let axis0 = a0 + st.x * da - b0 - st.y * db;
  var best = certify_unoriented(axis0, ea, 2u, eb, 2u);
  if (best.valid == 0u || best.gap < 2.0 * eps) {
    if (best.valid == 0u) { best.gap = 0.0; }
    let da2 = dot(da, da);
    let db2 = dot(db, db);
    let cross_axis = feature_cross(db, da);
    for (var i = 1u; i < 8u; i++) {
      var axis = cross_axis;
      if (i == 2u) { axis = a0 - closest_on_segment(a0, b0, b1); }
      else if (i == 3u) { axis = a1 - closest_on_segment(a1, b0, b1); }
      else if (i == 4u) { axis = closest_on_segment(b0, a0, a1) - b0; }
      else if (i == 5u) { axis = closest_on_segment(b1, a0, a1) - b1; }
      else if (i == 6u) {
        axis = vec3<f32>(0.0);
        if (da2 > 1.0e-18) { axis = axis0 - (dot(axis0, da) / da2) * da; }
      } else if (i == 7u) {
        axis = vec3<f32>(0.0);
        if (db2 > 1.0e-18) { axis = axis0 - (dot(axis0, db) / db2) * db; }
      }
      let cand = certify_unoriented(axis, ea, 2u, eb, 2u);
      if (cand.valid != 0u && cand.gap > best.gap) {
        best = cand;
      }
    }
  }
  if (best.gap <= 0.0) { return DivPlaneResult(0u, vec3<f32>(0.0), a0, eps); }
  let a_app = max(0.0, max(-dot(best.n, da0), -dot(best.n, da1)));
  let b_app = max(0.0, max(dot(best.n, db0), dot(best.n, db1)));
  let plane = division_plane(best.n, best.support, best.gap, a_app, b_app, eps);
  return DivPlaneResult(1u, best.n, plane, eps);
}

// ---------- DAT Init ----------
@group(0) @binding(0) var<uniform> dp_init: DatParams;
@group(0) @binding(1) var<storage, read> proposed_di: array<f32>;
@group(0) @binding(2) var<storage, read> origin_di: array<f32>;
@group(0) @binding(3) var<storage, read_write> disp_di: array<f32>;
@group(0) @binding(4) var<storage, read_write> vert_bounds_di: array<f32>; // 6 floats/vert: lo, hi
@group(0) @binding(5) var<storage, read_write> fractions_di: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> refresh_di: array<atomic<u32>>;

@compute @workgroup_size(64)
fn dat_init(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= dp_init.vertex_count) { return; }
  let p = load_vec3(&origin_di, i);
  let prop = load_vec3(&proposed_di, i);
  let d = prop - p;
  store_vec3(&disp_di, i, d);
  let box_lh = expand_box(p, p, length(d));
  store_vec3(&vert_bounds_di, i * 2u, box_lh[0]);
  store_vec3(&vert_bounds_di, i * 2u + 1u, box_lh[1]);
  atomicStore(&fractions_di[i], bitcast<u32>(1.0));
  if (i == 0u) {
    atomicStore(&refresh_di[0], 0u);
    atomicStore(&refresh_di[1], 0u);
  }
}

// ---------- DAT Prim Bounds ----------
@group(0) @binding(0) var<uniform> dp_pb: DatParams;
@group(0) @binding(1) var<storage, read> origin_pb: array<f32>;
@group(0) @binding(2) var<storage, read> disp_pb: array<f32>;
@group(0) @binding(3) var<storage, read> faces_pb: array<u32>;
@group(0) @binding(4) var<storage, read> edges_pb: array<u32>;
@group(0) @binding(5) var<storage, read_write> face_bounds_pb: array<f32>;
@group(0) @binding(6) var<storage, read_write> edge_bounds_pb: array<f32>;

@compute @workgroup_size(64)
fn dat_prim_bounds(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx < dp_pb.face_count) {
    let a = faces_pb[idx * 3u];
    let b = faces_pb[idx * 3u + 1u];
    let c = faces_pb[idx * 3u + 2u];
    let pa = load_vec3(&origin_pb, a);
    let pb = load_vec3(&origin_pb, b);
    let pc = load_vec3(&origin_pb, c);
    let da = load_vec3(&disp_pb, a);
    let db = load_vec3(&disp_pb, b);
    let dc = load_vec3(&disp_pb, c);
    let motion = sqrt(max(dot(da, da), max(dot(db, db), dot(dc, dc))));
    let lh = expand_box(min(pa, min(pb, pc)), max(pa, max(pb, pc)), motion);
    store_vec3(&face_bounds_pb, idx * 2u, lh[0]);
    store_vec3(&face_bounds_pb, idx * 2u + 1u, lh[1]);
  }
  if (idx < dp_pb.edge_count) {
    let ea = edges_pb[idx * 2u];
    let eb = edges_pb[idx * 2u + 1u];
    let epa = load_vec3(&origin_pb, ea);
    let epb = load_vec3(&origin_pb, eb);
    let eda = load_vec3(&disp_pb, ea);
    let edb = load_vec3(&disp_pb, eb);
    let motion = sqrt(max(dot(eda, eda), dot(edb, edb)));
    let lh = expand_box(min(epa, epb), max(epa, epb), motion);
    store_vec3(&edge_bounds_pb, idx * 2u, lh[0]);
    store_vec3(&edge_bounds_pb, idx * 2u + 1u, lh[1]);
  }
}

// ---------- DAT VT Truncate ----------
@group(0) @binding(0) var<uniform> dp_vt: DatParams;
@group(0) @binding(1) var<storage, read> origin_vt: array<f32>;
@group(0) @binding(2) var<storage, read> disp_vt: array<f32>;
@group(0) @binding(3) var<storage, read> vert_bounds_vt: array<f32>;
@group(0) @binding(4) var<storage, read> face_bounds_vt: array<f32>;
@group(0) @binding(5) var<storage, read> faces_vt: array<u32>;
@group(0) @binding(6) var<storage, read> vt_pairs_vt: array<u32>;
@group(0) @binding(7) var<storage, read> pair_counts_vt: array<u32>;
@group(0) @binding(8) var<storage, read_write> fractions_vt: array<atomic<u32>>;

@compute @workgroup_size(64)
fn dat_vt_truncate(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pair = gid.x;
  let cnt = min(pair_counts_vt[0], dp_vt.max_vt_pairs);
  if (pair >= cnt) { return; }
  let v = vt_pairs_vt[pair * 2u];
  let f = vt_pairs_vt[pair * 2u + 1u];
  let vlo = load_vec3(&vert_bounds_vt, v * 2u);
  let vhi = load_vec3(&vert_bounds_vt, v * 2u + 1u);
  let flo = load_vec3(&face_bounds_vt, f * 2u);
  let fhi = load_vec3(&face_bounds_vt, f * 2u + 1u);
  if (aabbs_separated(vlo, vhi, flo, fhi)) { return; }

  let t0 = faces_vt[f * 3u];
  let t1 = faces_vt[f * 3u + 1u];
  let t2 = faces_vt[f * 3u + 2u];
  let dv = load_vec3(&disp_vt, v);
  let dt0 = load_vec3(&disp_vt, t0);
  let dt1 = load_vec3(&disp_vt, t1);
  let dt2 = load_vec3(&disp_vt, t2);
  if (dot(dv, dv) == 0.0 && dot(dt0, dt0) == 0.0 && dot(dt1, dt1) == 0.0 && dot(dt2, dt2) == 0.0) { return; }

  let pv = load_vec3(&origin_vt, v);
  let p0 = load_vec3(&origin_vt, t0);
  let p1 = load_vec3(&origin_vt, t1);
  let p2 = load_vec3(&origin_vt, t2);
  let div = vt_division_plane(pv, dv, p0, dt0, p1, dt1, p2, dt2);
  if (div.valid != 0u) {
    let tv = plane_truncation_t(pv, dv, div.n, div.plane, dp_vt.gamma, div.eps);
    if (tv < 1.0) { atomic_min_f32(&fractions_vt[v], tv); }
    let tt0 = plane_truncation_t(p0, dt0, -div.n, div.plane, dp_vt.gamma, div.eps);
    if (tt0 < 1.0) { atomic_min_f32(&fractions_vt[t0], tt0); }
    let tt1 = plane_truncation_t(p1, dt1, -div.n, div.plane, dp_vt.gamma, div.eps);
    if (tt1 < 1.0) { atomic_min_f32(&fractions_vt[t1], tt1); }
    let tt2 = plane_truncation_t(p2, dt2, -div.n, div.plane, dp_vt.gamma, div.eps);
    if (tt2 < 1.0) { atomic_min_f32(&fractions_vt[t2], tt2); }
  }
}

// ---------- DAT EE Truncate ----------
@group(0) @binding(0) var<uniform> dp_ee: DatParams;
@group(0) @binding(1) var<storage, read> origin_ee: array<f32>;
@group(0) @binding(2) var<storage, read> disp_ee: array<f32>;
@group(0) @binding(3) var<storage, read> edge_bounds_ee: array<f32>;
@group(0) @binding(4) var<storage, read> edges_ee: array<u32>;
@group(0) @binding(5) var<storage, read> ee_pairs_ee: array<u32>;
@group(0) @binding(6) var<storage, read> pair_counts_ee: array<u32>;
@group(0) @binding(7) var<storage, read_write> fractions_ee: array<atomic<u32>>;

@compute @workgroup_size(64)
fn dat_ee_truncate(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pair = gid.x;
  let cnt = min(pair_counts_ee[1], dp_ee.max_ee_pairs);
  if (pair >= cnt) { return; }
  let ea = ee_pairs_ee[pair * 2u];
  let eb = ee_pairs_ee[pair * 2u + 1u];
  let alo = load_vec3(&edge_bounds_ee, ea * 2u);
  let ahi = load_vec3(&edge_bounds_ee, ea * 2u + 1u);
  let blo = load_vec3(&edge_bounds_ee, eb * 2u);
  let bhi = load_vec3(&edge_bounds_ee, eb * 2u + 1u);
  if (aabbs_separated(alo, ahi, blo, bhi)) { return; }

  let a0 = edges_ee[ea * 2u];
  let a1 = edges_ee[ea * 2u + 1u];
  let b0 = edges_ee[eb * 2u];
  let b1 = edges_ee[eb * 2u + 1u];
  let da0 = load_vec3(&disp_ee, a0);
  let da1 = load_vec3(&disp_ee, a1);
  let db0 = load_vec3(&disp_ee, b0);
  let db1 = load_vec3(&disp_ee, b1);
  if (dot(da0, da0) == 0.0 && dot(da1, da1) == 0.0 && dot(db0, db0) == 0.0 && dot(db1, db1) == 0.0) { return; }

  let pa0 = load_vec3(&origin_ee, a0);
  let pa1 = load_vec3(&origin_ee, a1);
  let pb0 = load_vec3(&origin_ee, b0);
  let pb1 = load_vec3(&origin_ee, b1);
  let div = ee_division_plane(pa0, da0, pa1, da1, pb0, db0, pb1, db1);
  if (div.valid != 0u) {
    let ta0 = plane_truncation_t(pa0, da0, div.n, div.plane, dp_ee.gamma, div.eps);
    if (ta0 < 1.0) { atomic_min_f32(&fractions_ee[a0], ta0); }
    let ta1 = plane_truncation_t(pa1, da1, div.n, div.plane, dp_ee.gamma, div.eps);
    if (ta1 < 1.0) { atomic_min_f32(&fractions_ee[a1], ta1); }
    let tb0 = plane_truncation_t(pb0, db0, -div.n, div.plane, dp_ee.gamma, div.eps);
    if (tb0 < 1.0) { atomic_min_f32(&fractions_ee[b0], tb0); }
    let tb1 = plane_truncation_t(pb1, db1, -div.n, div.plane, dp_ee.gamma, div.eps);
    if (tb1 < 1.0) { atomic_min_f32(&fractions_ee[b1], tb1); }
  }
}

// ---------- DAT Apply ----------
@group(0) @binding(0) var<uniform> dp_ap: DatParams;
@group(0) @binding(1) var<storage, read> reference_ap: array<f32>;
@group(0) @binding(2) var<storage, read> current_ap: array<f32>;
@group(0) @binding(3) var<storage, read> disp_ap: array<f32>;
@group(0) @binding(4) var<storage, read> fractions_ap: array<f32>;
@group(0) @binding(5) var<storage, read> pinned_ap: array<u32>;
@group(0) @binding(6) var<storage, read> pin_targets_ap: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_pos_ap: array<f32>;
@group(0) @binding(8) var<storage, read_write> refresh_ap: array<atomic<u32>>;

@compute @workgroup_size(64)
fn dat_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= dp_ap.vertex_count) { return; }
  if (pinned_ap[i] != 0u) {
    let pt = load_vec3(&pin_targets_ap, i);
    store_vec3(&out_pos_ap, i, pt);
    return;
  }
  let point = load_vec3(&current_ap, i);
  let refp = load_vec3(&reference_ap, i);
  let direction = load_vec3(&disp_ap, i) * fractions_ap[i];
  let offset = point - refp;
  let a = dot(direction, direction);
  let b = 2.0 * dot(offset, direction);
  let c = dot(offset, offset) - dp_ap.radius * dp_ap.radius;
  var budget = 1.0;
  if (length(offset + direction) > dp_ap.radius && a > 0.0) {
    let disc = sqrt(max(b * b - 4.0 * a * c, 0.0));
    var root = 0.0;
    if (b >= 0.0) {
      root = -2.0 * c / max(b + disc, 1.0e-30);
    } else {
      root = (-b + disc) / max(2.0 * a, 1.0e-30);
    }
    budget = clamp(root, 0.0, 1.0);
  }
  let pos = point + direction * budget;
  store_vec3(&out_pos_ap, i, pos);
  if (budget < 1.0 || length(pos - refp) >= dp_ap.refresh_radius) {
    atomicMax(&refresh_ap[0], 1u);
  }
}
`;

/**
 * LearnedOptimizer(width=96, depth=1, initial_scale=1e-4) WGSL Compute Pipeline.
 * Exact mathematical parity with vendor/nedo/nedo/nn/network.py.
 */
export const OPTIMIZER_WGSL = /* wgsl */ `
${COMMON_HELPERS_WGSL}

const WIDTH: u32 = 96u;
const TINY: f32 = 1.1754943508222875e-38;
const LN_EPS: f32 = 1.0e-5;
const MIN_LOG_SCALE: f32 = -20.0;
const INV_SQRT2: f32 = 0.7071067811865476;

// Contiguous weight tensor element offsets (113,574 total floats)
const W_ENC0: u32 = 0u;
const B_ENC0: u32 = 864u;
const W_ENC2: u32 = 960u;
const B_ENC2: u32 = 10176u;
const W_NORM1: u32 = 10272u;
const B_NORM1: u32 = 10368u;
const W_PROJ: u32 = 10464u;
const B_PROJ: u32 = 19680u;
const W_NORM2: u32 = 19776u;
const B_NORM2: u32 = 19872u;
const W_MLP0: u32 = 19968u;
const B_MLP0: u32 = 56832u;
const W_MLP2: u32 = 57216u;
const B_MLP2: u32 = 94080u;
const W_OUTNORM: u32 = 94176u;
const B_OUTNORM: u32 = 94272u;
const W_DIR0: u32 = 94368u;
const B_DIR0: u32 = 103584u;
const W_DIR2: u32 = 103680u;
const B_DIR2: u32 = 103968u;
const W_SCALE0: u32 = 103971u;
const B_SCALE0: u32 = 113187u;
const W_SCALE2: u32 = 113283u;
const B_SCALE2: u32 = 113571u;

struct OptParams {
  vertex_count: u32,
  num_stat_groups: u32,
  record_debug: u32,
  apply_positions: u32,
  dt: f32,
  damping: f32,
  _pad0: u32,
  _pad1: u32,
};

fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-x));
}

fn erf_approx(x: f32) -> f32 {
  let ax = abs(x);
  if (ax > 6.0) {
    return select(-1.0, 1.0, x >= 0.0);
  }
  let t = 1.0 / (1.0 + 0.3275911 * ax);
  let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  let y = 1.0 - poly * exp(-ax * ax);
  return select(-y, y, x >= 0.0);
}

fn gelu(x: f32) -> f32 {
  return 0.5 * x * (1.0 + erf_approx(x * INV_SQRT2));
}

fn soft_clip(x: f32) -> f32 {
  return 10.0 * safe_tanh(x * 0.1);
}

// ---------- Pass 1: opt_reduce_stats & opt_finalize_rms ----------
@group(0) @binding(0) var<uniform> op_r: OptParams;
@group(0) @binding(1) var<storage, read> grad_in_r: array<f32>; // f32 (from atomic<u32> bitcast buffer or f32)
@group(0) @binding(2) var<storage, read> pinned_r: array<u32>;
@group(0) @binding(3) var<storage, read_write> raw_grad_r: array<f32>;
@group(0) @binding(4) var<storage, read_write> stat_partials_r: array<f32>; // 3 * num_stat_groups: peak, scaled_sq, free_count
@group(0) @binding(5) var<storage, read_write> rms_out_r: array<f32>; // [0]=rms

var<workgroup> wg_peak: array<f32, 64>;
var<workgroup> wg_sq: array<f32, 64>;
var<workgroup> wg_free: array<f32, 64>;

@compute @workgroup_size(64)
fn opt_reduce_stats(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(global_invocation_id) gid: vec3<u32>,
) {
  let i = gid.x;
  let tid = lid.x;
  var p = 0.0;
  var g = vec3<f32>(0.0);
  var is_free = 0.0;
  if (i < op_r.vertex_count) {
    if (pinned_r[i] == 0u) {
      g = vec3<f32>(grad_in_r[i * 3u], grad_in_r[i * 3u + 1u], grad_in_r[i * 3u + 2u]);
      is_free = 1.0;
    }
    store_vec3(&raw_grad_r, i, g);
    p = max(abs(g.x), max(abs(g.y), abs(g.z)));
  }
  wg_peak[tid] = p;
  wg_free[tid] = is_free;
  workgroupBarrier();

  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (tid < s) {
      wg_peak[tid] = max(wg_peak[tid], wg_peak[tid + s]);
      wg_free[tid] = wg_free[tid] + wg_free[tid + s];
    }
    workgroupBarrier();
  }

  let grp_peak = wg_peak[0];
  var sq = 0.0;
  if (i < op_r.vertex_count && grp_peak > 0.0) {
    let sc = g / grp_peak;
    sq = dot(sc, sc);
  }
  wg_sq[tid] = sq;
  workgroupBarrier();

  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (tid < s) {
      wg_sq[tid] = wg_sq[tid] + wg_sq[tid + s];
    }
    workgroupBarrier();
  }

  if (tid == 0u) {
    let gidx = wid.x;
    let stride = op_r.num_stat_groups;
    stat_partials_r[gidx] = grp_peak;
    stat_partials_r[stride + gidx] = wg_sq[0];
    stat_partials_r[2u * stride + gidx] = wg_free[0];
  }
}

@compute @workgroup_size(64)
fn opt_finalize_rms(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let ng = op_r.num_stat_groups;
  var local_peak = 0.0;
  var local_free = 0.0;
  for (var idx = tid; idx < ng; idx = idx + 64u) {
    local_peak = max(local_peak, stat_partials_r[idx]);
    local_free = local_free + stat_partials_r[2u * ng + idx];
  }
  wg_peak[tid] = local_peak;
  wg_free[tid] = local_free;
  workgroupBarrier();

  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (tid < s) {
      wg_peak[tid] = max(wg_peak[tid], wg_peak[tid + s]);
      wg_free[tid] = wg_free[tid] + wg_free[tid + s];
    }
    workgroupBarrier();
  }

  let global_peak = wg_peak[0];
  let total_free = wg_free[0];
  var local_sq = 0.0;
  if (global_peak > 0.0) {
    for (var idx = tid; idx < ng; idx = idx + 64u) {
      let ratio = stat_partials_r[idx] / global_peak;
      local_sq = local_sq + stat_partials_r[ng + idx] * ratio * ratio;
    }
  }
  wg_sq[tid] = local_sq;
  workgroupBarrier();

  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (tid < s) {
      wg_sq[tid] = wg_sq[tid] + wg_sq[tid + s];
    }
    workgroupBarrier();
  }

  if (tid == 0u) {
    let denom = max(total_free * 3.0, 1.0);
    let mean_sq = wg_sq[0] / denom;
    let rms = max(global_peak * sqrt(max(mean_sq, TINY)), TINY);
    rms_out_r[0] = rms;
  }
}

// ---------- Pass 2: opt_encode (features -> input_encoder -> h0 & norm1(h0)) ----------
@group(0) @binding(0) var<uniform> op_e: OptParams;
@group(0) @binding(1) var<storage, read> raw_grad_e: array<f32>;
@group(0) @binding(2) var<storage, read> last_grad_e: array<f32>;
@group(0) @binding(3) var<storage, read> last_update_e: array<f32>;
@group(0) @binding(4) var<storage, read> log_scale_e: array<f32>;
@group(0) @binding(5) var<storage, read> pinned_e: array<u32>;
@group(0) @binding(6) var<storage, read> rms_e: array<f32>;
@group(0) @binding(7) var<storage, read> weights_e: array<f32>;
// hidden_buf stores: [0 .. V*96) = h0, [V*96 .. 2*V*96) = v_norm1
// AND when record_debug != 0, [2*V*96 .. 2*V*96 + V*9) = features! (7 storage buffers? Wait: count bindings: 1..8 = 8 storage buffers!)
@group(0) @binding(8) var<storage, read_write> hidden_buf_e: array<f32>;

@compute @workgroup_size(64)
fn opt_encode(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  if (v >= op_e.vertex_count) { return; }

  let rms = rms_e[0];
  let usx = max(exp(log_scale_e[0]), TINY);
  let usy = max(exp(log_scale_e[1]), TINY);
  let usz = max(exp(log_scale_e[2]), TINY);
  let is_pin = pinned_e[v] != 0u;

  let rg = load_vec3(&raw_grad_e, v);
  var lg = vec3<f32>(0.0);
  var lu = vec3<f32>(0.0);
  if (!is_pin) {
    lg = load_vec3(&last_grad_e, v);
    lu = load_vec3(&last_update_e, v);
  }

  var feat: array<f32, 9>;
  feat[0] = soft_clip(rg.x / rms);
  feat[1] = soft_clip(rg.y / rms);
  feat[2] = soft_clip(rg.z / rms);
  feat[3] = soft_clip(lg.x / rms);
  feat[4] = soft_clip(lg.y / rms);
  feat[5] = soft_clip(lg.z / rms);
  feat[6] = soft_clip(lu.x / usx);
  feat[7] = soft_clip(lu.y / usy);
  feat[8] = soft_clip(lu.z / usz);

  if (op_e.record_debug != 0u) {
    let fbase = 2u * op_e.vertex_count * WIDTH + v * 9u;
    for (var k = 0u; k < 9u; k++) {
      hidden_buf_e[fbase + k] = feat[k];
    }
  }

  var a0: array<f32, 96>;
  for (var o = 0u; o < WIDTH; o++) {
    var acc = weights_e[B_ENC0 + o];
    let wrow = W_ENC0 + o * 9u;
    for (var k = 0u; k < 9u; k++) {
      acc = acc + feat[k] * weights_e[wrow + k];
    }
    a0[o] = silu(acc);
  }

  var h0: array<f32, 96>;
  var sum = 0.0;
  let h0_base = v * WIDTH;
  for (var o = 0u; o < WIDTH; o++) {
    var acc = weights_e[B_ENC2 + o];
    let wrow = W_ENC2 + o * WIDTH;
    for (var k = 0u; k < WIDTH; k++) {
      acc = acc + a0[k] * weights_e[wrow + k];
    }
    h0[o] = acc;
    hidden_buf_e[h0_base + o] = acc;
    sum = sum + acc;
  }

  let mean = sum * (1.0 / 96.0);
  var sq = 0.0;
  for (var o = 0u; o < WIDTH; o++) {
    let d = h0[o] - mean;
    sq = sq + d * d;
  }
  let inv_std = inverseSqrt(sq * (1.0 / 96.0) + LN_EPS);
  let v_base = op_e.vertex_count * WIDTH + v * WIDTH;
  for (var o = 0u; o < WIDTH; o++) {
    let normed = (h0[o] - mean) * inv_std;
    hidden_buf_e[v_base + o] = normed * weights_e[W_NORM1 + o] + weights_e[B_NORM1 + o];
  }
}

// ---------- Pass 3: opt_graph_mlp_dir ----------
@group(0) @binding(0) var<uniform> op_u: OptParams;
@group(0) @binding(1) var<storage, read> weights_u: array<f32>;
@group(0) @binding(2) var<storage, read> row_ptr_u: array<u32>;
@group(0) @binding(3) var<storage, read> neighbors_u: array<u32>;
@group(0) @binding(4) var<storage, read> hidden_buf_u: array<f32>;
@group(0) @binding(5) var<storage, read_write> norm_out_u: array<f32>; // [V * 96]
@group(0) @binding(6) var<storage, read_write> dir_out_u: array<f32>; // [V * 3]

@compute @workgroup_size(64)
fn opt_graph_mlp_dir(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  if (v >= op_u.vertex_count) { return; }

  let start = row_ptr_u[v];
  let end = row_ptr_u[v + 1u];
  let deg = max(end - start, 1u);
  let inv_deg = 1.0 / f32(deg);
  let v_offset = op_u.vertex_count * WIDTH;

  var mean_nb: array<f32, 96>;
  for (var c = 0u; c < WIDTH; c++) {
    mean_nb[c] = 0.0;
  }
  for (var e = start; e < end; e++) {
    let nb = neighbors_u[e];
    let nb_base = v_offset + nb * WIDTH;
    for (var c = 0u; c < WIDTH; c++) {
      mean_nb[c] = mean_nb[c] + hidden_buf_u[nb_base + c];
    }
  }
  for (var c = 0u; c < WIDTH; c++) {
    mean_nb[c] = mean_nb[c] * inv_deg;
  }

  // r = h0 + projection(mean_nb)
  var r: array<f32, 96>;
  var r_sum = 0.0;
  let h0_base = v * WIDTH;
  for (var o = 0u; o < WIDTH; o++) {
    var acc = weights_u[B_PROJ + o];
    let wrow = W_PROJ + o * WIDTH;
    for (var k = 0u; k < WIDTH; k++) {
      acc = acc + mean_nb[k] * weights_u[wrow + k];
    }
    let val = hidden_buf_u[h0_base + o] + acc;
    r[o] = val;
    r_sum = r_sum + val;
  }

  // norm2(r)
  let r_mean = r_sum * (1.0 / 96.0);
  var r_sq = 0.0;
  for (var o = 0u; o < WIDTH; o++) {
    let d = r[o] - r_mean;
    r_sq = r_sq + d * d;
  }
  let r_inv_std = inverseSqrt(r_sq * (1.0 / 96.0) + LN_EPS);
  var n2: array<f32, 96>;
  for (var o = 0u; o < WIDTH; o++) {
    n2[o] = ((r[o] - r_mean) * r_inv_std) * weights_u[W_NORM2 + o] + weights_u[B_NORM2 + o];
  }

  // mlp: 96 -> 384 (GELU) -> 96 + r
  // Compute in 6 chunks of 64 or directly accumulate into h1[96] without storing 384 array!
  var h1: array<f32, 96>;
  for (var o = 0u; o < WIDTH; o++) {
    h1[o] = r[o] + weights_u[B_MLP2 + o];
  }
  for (var m = 0u; m < 384u; m++) {
    var acc = weights_u[B_MLP0 + m];
    let wrow0 = W_MLP0 + m * WIDTH;
    for (var k = 0u; k < WIDTH; k++) {
      acc = acc + n2[k] * weights_u[wrow0 + k];
    }
    let act = gelu(acc);
    for (var o = 0u; o < WIDTH; o++) {
      h1[o] = h1[o] + act * weights_u[W_MLP2 + o * 384u + m];
    }
  }

  // output_norm(h1)
  var h_sum = 0.0;
  for (var o = 0u; o < WIDTH; o++) {
    h_sum = h_sum + h1[o];
  }
  let h_mean = h_sum * (1.0 / 96.0);
  var h_sq = 0.0;
  for (var o = 0u; o < WIDTH; o++) {
    let d = h1[o] - h_mean;
    h_sq = h_sq + d * d;
  }
  let h_inv_std = inverseSqrt(h_sq * (1.0 / 96.0) + LN_EPS);
  var normd: array<f32, 96>;
  let out_base = v * WIDTH;
  for (var o = 0u; o < WIDTH; o++) {
    let val = ((h1[o] - h_mean) * h_inv_std) * weights_u[W_OUTNORM + o] + weights_u[B_OUTNORM + o];
    normd[o] = val;
    norm_out_u[out_base + o] = val;
  }

  // direction_head: 96 -> 96 (SiLU) -> 3 (tanh)
  var dh: array<f32, 96>;
  for (var o = 0u; o < WIDTH; o++) {
    var acc = weights_u[B_DIR0 + o];
    let wrow = W_DIR0 + o * WIDTH;
    for (var k = 0u; k < WIDTH; k++) {
      acc = acc + normd[k] * weights_u[wrow + k];
    }
    dh[o] = silu(acc);
  }
  var dir_v = vec3<f32>(0.0);
  for (var c = 0u; c < 3u; c++) {
    var acc = weights_u[B_DIR2 + c];
    let wrow = W_DIR2 + c * WIDTH;
    for (var k = 0u; k < WIDTH; k++) {
      acc = acc + dh[k] * weights_u[wrow + k];
    }
    let th = safe_tanh(acc);
    if (c == 0u) { dir_v.x = th; }
    else if (c == 1u) { dir_v.y = th; }
    else { dir_v.z = th; }
  }
  store_vec3(&dir_out_u, v, dir_v);
}

// ---------- Pass 4: opt_pool_mean (one workgroup of 96 threads reduces all V vertices) ----------
@group(0) @binding(0) var<uniform> op_p: OptParams;
@group(0) @binding(1) var<storage, read> norm_out_p: array<f32>;
@group(0) @binding(2) var<storage, read_write> pool_out_p: array<f32>; // [0..96)

@compute @workgroup_size(96)
fn opt_pool_mean(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= WIDTH) { return; }
  var sum = 0.0;
  let n = op_p.vertex_count;
  for (var v = 0u; v < n; v++) {
    sum = sum + norm_out_p[v * WIDTH + c];
  }
  pool_out_p[c] = sum / f32(max(n, 1u));
}

// ---------- Pass 5a: opt_scale_step (single invocation updates log_scale + records controller) ----------
@group(0) @binding(0) var<uniform> op_sc: OptParams;
@group(0) @binding(1) var<storage, read> weights_sc: array<f32>;
@group(0) @binding(2) var<storage, read> pool_sc: array<f32>;
@group(0) @binding(3) var<storage, read_write> log_scale_sc: array<f32>; // [0..2]=log_scale, [3..5]=last_controller

@compute @workgroup_size(1)
fn opt_scale_step() {
  var sh: array<f32, 96>;
  for (var o = 0u; o < WIDTH; o++) {
    var acc = weights_sc[B_SCALE0 + o];
    let wrow = W_SCALE0 + o * WIDTH;
    for (var k = 0u; k < WIDTH; k++) {
      acc = acc + pool_sc[k] * weights_sc[wrow + k];
    }
    sh[o] = silu(acc);
  }
  for (var c = 0u; c < 3u; c++) {
    var acc = weights_sc[B_SCALE2 + c];
    let wrow = W_SCALE2 + c * WIDTH;
    for (var k = 0u; k < WIDTH; k++) {
      acc = acc + sh[k] * weights_sc[wrow + k];
    }
    let ctrl = 2.0 * safe_tanh(acc * 0.5) - 1.0;
    log_scale_sc[3u + c] = ctrl;
    log_scale_sc[c] = max(log_scale_sc[c] + ctrl, MIN_LOG_SCALE);
  }
}

// ---------- Pass 5b: opt_apply_update ----------
@group(0) @binding(0) var<uniform> op_f: OptParams;
@group(0) @binding(1) var<storage, read> dir_f: array<f32>;
@group(0) @binding(2) var<storage, read> log_scale_f: array<f32>;
@group(0) @binding(3) var<storage, read> raw_grad_f: array<f32>;
@group(0) @binding(4) var<storage, read> pinned_f: array<u32>;
@group(0) @binding(5) var<storage, read_write> last_grad_f: array<f32>;
@group(0) @binding(6) var<storage, read_write> last_update_f: array<f32>;
@group(0) @binding(7) var<storage, read_write> candidate_f: array<f32>;
@group(0) @binding(8) var<storage, read_write> proposed_f: array<f32>;

// Wait: binding 1..8 = 8 storage buffers! Exact!
@compute @workgroup_size(64)
fn opt_apply_update(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  if (v >= op_f.vertex_count) { return; }

  let scale = vec3<f32>(exp(log_scale_f[0]), exp(log_scale_f[1]), exp(log_scale_f[2]));
  let d = load_vec3(&dir_f, v);
  let upd = scale * d;
  let rg = load_vec3(&raw_grad_f, v);

  store_vec3(&last_grad_f, v, rg);
  store_vec3(&last_update_f, v, upd);

  let cand = load_vec3_rw(&candidate_f, v);
  if (pinned_f[v] != 0u) {
    store_vec3(&proposed_f, v, cand);
  } else {
    store_vec3(&proposed_f, v, cand + upd);
  }
}

// ---------- Pass 6: Step Prepare & Step Finish helpers ----------
@group(0) @binding(0) var<uniform> op_pf: OptParams;
@group(0) @binding(1) var<storage, read> pos_pf: array<f32>;
@group(0) @binding(2) var<storage, read> pin_targets_pf: array<f32>;
@group(0) @binding(3) var<storage, read> pinned_pf: array<u32>;
@group(0) @binding(4) var<storage, read_write> vel_pf: array<f32>;
@group(0) @binding(5) var<storage, read_write> inertial_pf: array<f32>;
@group(0) @binding(6) var<storage, read_write> candidate_pf: array<f32>;

@compute @workgroup_size(64)
fn step_prepare(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  if (v >= op_pf.vertex_count) { return; }
  if (pinned_pf[v] != 0u) {
    let pt = load_vec3(&pin_targets_pf, v);
    store_vec3(&inertial_pf, v, pt);
    store_vec3(&candidate_pf, v, pt);
    return;
  }
  let p = load_vec3(&pos_pf, v);
  let vel = load_vec3_rw(&vel_pf, v);
  let inert = p + (op_pf.dt * op_pf.damping) * vel;
  store_vec3(&inertial_pf, v, inert);
  store_vec3(&candidate_pf, v, inert);
}

@compute @workgroup_size(64)
fn step_finish(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  if (v >= op_pf.vertex_count) { return; }
  let cand = load_vec3_rw(&candidate_pf, v);
  let prev = load_vec3(&pos_pf, v);
  let vel = (cand - prev) / op_pf.dt;
  store_vec3(&vel_pf, v, vel);
  // Note: candidate_pf holds new positions; solver swaps/copies candidate -> pos!
}
`;

export const NORMALS_STRAIN_WGSL = /* wgsl */ `
${COMMON_HELPERS_WGSL}

struct NSParams {
  vertex_count: u32,
  face_count: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> nsp: NSParams;
@group(0) @binding(1) var<storage, read> pos_ns: array<f32>;
@group(0) @binding(2) var<storage, read> faces_ns: array<u32>;
@group(0) @binding(3) var<storage, read> dm_ns: array<f32>;
@group(0) @binding(4) var<storage, read> area_ns: array<f32>;
@group(0) @binding(5) var<storage, read_write> accum_atomic_ns: array<atomic<u32>>; // 4 per vert: nx, ny, nz, area_sum
@group(0) @binding(6) var<storage, read_write> strain_atomic_ns: array<atomic<u32>>; // 2 per vert: strain_sum, weight_sum
@group(0) @binding(7) var<storage, read_write> out_normals_strain: array<f32>; // 4 floats/vert: nx, ny, nz, area; plus V floats strain? Separate!

@compute @workgroup_size(64)
fn ns_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < nsp.vertex_count * 4u) {
    atomicStore(&accum_atomic_ns[i], 0u);
  }
  if (i < nsp.vertex_count * 2u) {
    atomicStore(&strain_atomic_ns[i], 0u);
  }
}

@compute @workgroup_size(64)
fn ns_accumulate(@builtin(global_invocation_id) gid: vec3<u32>) {
  let f = gid.x;
  if (f >= nsp.face_count) { return; }

  let i = faces_ns[f * 3u];
  let j = faces_ns[f * 3u + 1u];
  let k = faces_ns[f * 3u + 2u];
  let xi = load_vec3(&pos_ns, i);
  let xj = load_vec3(&pos_ns, j);
  let xk = load_vec3(&pos_ns, k);

  let a = xj - xi;
  let b = xk - xi;
  let face_n = cross(a, b);
  let rest_area = area_ns[f];
  let third_area = rest_area / 3.0;

  let dm00 = dm_ns[f * 4u];
  let dm01 = dm_ns[f * 4u + 1u];
  let dm10 = dm_ns[f * 4u + 2u];
  let dm11 = dm_ns[f * 4u + 3u];
  let f0 = a * dm00 + b * dm10;
  let f1 = a * dm01 + b * dm11;
  let cr = cross(f0, f1);
  let area_ratio = sqrt(max(dot(cr, cr), 1.0e-10));
  let stretch = clamp(abs(area_ratio - 1.0) + 0.5 * abs(length(f0) - 1.0) + 0.5 * abs(length(f1) - 1.0), 0.0, 1.5);

  let verts = array<u32, 3>(i, j, k);
  for (var c = 0u; c < 3u; c++) {
    let v = verts[c];
    let base = v * 4u;
    atomic_add_f32(&accum_atomic_ns[base], face_n.x);
    atomic_add_f32(&accum_atomic_ns[base + 1u], face_n.y);
    atomic_add_f32(&accum_atomic_ns[base + 2u], face_n.z);
    atomic_add_f32(&accum_atomic_ns[base + 3u], third_area);
    atomic_add_f32(&strain_atomic_ns[v * 2u], stretch);
    atomic_add_f32(&strain_atomic_ns[v * 2u + 1u], 1.0);
  }
}

@compute @workgroup_size(64)
fn ns_finalize(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  if (v >= nsp.vertex_count) { return; }
  let base = v * 4u;
  let nx = bitcast<f32>(atomicLoad(&accum_atomic_ns[base]));
  let ny = bitcast<f32>(atomicLoad(&accum_atomic_ns[base + 1u]));
  let nz = bitcast<f32>(atomicLoad(&accum_atomic_ns[base + 2u]));
  let area_w = bitcast<f32>(atomicLoad(&accum_atomic_ns[base + 3u]));
  let raw_n = vec3<f32>(nx, ny, nz);
  let len = length(raw_n);
  let n = select(vec3<f32>(0.0, 1.0, 0.0), raw_n / len, len > 1.0e-9);
  out_normals_strain[base] = n.x;
  out_normals_strain[base + 1u] = n.y;
  out_normals_strain[base + 2u] = n.z;
  out_normals_strain[base + 3u] = area_w;

  let s_sum = bitcast<f32>(atomicLoad(&strain_atomic_ns[v * 2u]));
  let s_cnt = max(bitcast<f32>(atomicLoad(&strain_atomic_ns[v * 2u + 1u])), 1.0);
  // Store normalized scalar strain starting at vertex_count * 4u
  out_normals_strain[nsp.vertex_count * 4u + v] = s_sum / s_cnt;
}
`;

export const BODY_CONTACT_WGSL = /* wgsl */ `
${COMMON_HELPERS_WGSL}
${CONTACT_GEOM_WGSL}

struct BodyParams {
  cloth_vertex_count: u32,
  body_face_count: u32,
  table_size: u32,
  bucket_cap: u32,

  cell_size: f32,
  query_radius: f32,
  plane_y: f32,
  _pad0: f32,

  plane_normal: vec4<f32>,
  plane_disp: vec4<f32>,
};

fn body_hash_cell(cx: i32, cy: i32, cz: i32, table_size: u32) -> u32 {
  let ux = bitcast<u32>(cx) * 73856093u;
  let uy = bitcast<u32>(cy) * 19349663u;
  let uz = bitcast<u32>(cz) * 83492791u;
  return (ux ^ uy ^ uz) & (table_size - 1u);
}

@group(0) @binding(0) var<uniform> bp_pl: BodyParams;
@group(0) @binding(1) var<storage, read> cloth_pos_pl: array<f32>;
@group(0) @binding(2) var<storage, read_write> body_planes_pl: array<f32>;

@compute @workgroup_size(64)
fn body_plane_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  if (v >= bp_pl.cloth_vertex_count) { return; }
  let p = load_vec3(&cloth_pos_pl, v);
  let n = normalize(bp_pl.plane_normal.xyz);
  let origin = vec3<f32>(0.0, bp_pl.plane_y, 0.0);
  let signed_dist = dot(p - origin, n);
  let proj = p - signed_dist * n;
  let base = v * 9u;
  body_planes_pl[base] = proj.x;
  body_planes_pl[base + 1u] = proj.y;
  body_planes_pl[base + 2u] = proj.z;
  body_planes_pl[base + 3u] = bp_pl.plane_disp.x;
  body_planes_pl[base + 4u] = bp_pl.plane_disp.y;
  body_planes_pl[base + 5u] = bp_pl.plane_disp.z;
  body_planes_pl[base + 6u] = n.x;
  body_planes_pl[base + 7u] = n.y;
  body_planes_pl[base + 8u] = n.z;
}

@group(0) @binding(0) var<uniform> bp_clr: BodyParams;
@group(0) @binding(1) var<storage, read_write> body_bucket_counts_clr: array<atomic<u32>>;

@compute @workgroup_size(64)
fn body_hash_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < bp_clr.table_size) {
    atomicStore(&body_bucket_counts_clr[i], 0u);
  }
}

@group(0) @binding(0) var<uniform> bp_ins: BodyParams;
@group(0) @binding(1) var<storage, read> body_pos_ins: array<f32>;
@group(0) @binding(2) var<storage, read> body_faces_ins: array<u32>;
@group(0) @binding(3) var<storage, read_write> body_bucket_counts_ins: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> body_bucket_items_ins: array<u32>;

@compute @workgroup_size(64)
fn body_hash_insert(@builtin(global_invocation_id) gid: vec3<u32>) {
  let f = gid.x;
  if (f >= bp_ins.body_face_count) { return; }
  let i0 = body_faces_ins[f * 3u];
  let i1 = body_faces_ins[f * 3u + 1u];
  let i2 = body_faces_ins[f * 3u + 2u];
  let a = load_vec3(&body_pos_ins, i0);
  let b = load_vec3(&body_pos_ins, i1);
  let c = load_vec3(&body_pos_ins, i2);
  let center = (a + b + c) * (1.0 / 3.0);
  let inv = 1.0 / bp_ins.cell_size;
  let h = body_hash_cell(i32(floor(center.x * inv)), i32(floor(center.y * inv)), i32(floor(center.z * inv)), bp_ins.table_size);
  let slot = atomicAdd(&body_bucket_counts_ins[h], 1u);
  if (slot < bp_ins.bucket_cap) {
    body_bucket_items_ins[h * bp_ins.bucket_cap + slot] = f;
  }
}

@group(0) @binding(0) var<uniform> bp_q: BodyParams;
@group(0) @binding(1) var<storage, read> cloth_pos_q: array<f32>;
@group(0) @binding(2) var<storage, read> body_pos_q: array<f32>;
@group(0) @binding(3) var<storage, read> body_prev_pos_q: array<f32>;
@group(0) @binding(4) var<storage, read> body_faces_q: array<u32>;
@group(0) @binding(5) var<storage, read> body_bucket_counts_q: array<u32>;
@group(0) @binding(6) var<storage, read> body_bucket_items_q: array<u32>;
@group(0) @binding(7) var<storage, read_write> body_planes_q: array<f32>;

@compute @workgroup_size(64)
fn body_mesh_query(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  if (v >= bp_q.cloth_vertex_count) { return; }

  let p = load_vec3(&cloth_pos_q, v);
  let inv = 1.0 / bp_q.cell_size;
  let cx = i32(floor(p.x * inv));
  let cy = i32(floor(p.y * inv));
  let cz = i32(floor(p.z * inv));
  let r = bp_q.query_radius;
  let r2 = r * r;

  var best_d2 = r2;
  var found = false;
  var best_pt = vec3<f32>(0.0, -1.0e5, 0.0);
  var best_disp = vec3<f32>(0.0);
  var best_norm = vec3<f32>(0.0, 1.0, 0.0);

  for (var dz = -1; dz <= 1; dz++) {
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        let h = body_hash_cell(cx + dx, cy + dy, cz + dz, bp_q.table_size);
        let cnt = min(body_bucket_counts_q[h], bp_q.bucket_cap);
        for (var s = 0u; s < cnt; s++) {
          let f = body_bucket_items_q[h * bp_q.bucket_cap + s];
          let i0 = body_faces_q[f * 3u];
          let i1 = body_faces_q[f * 3u + 1u];
          let i2 = body_faces_q[f * 3u + 2u];
          let a = load_vec3(&body_pos_q, i0);
          let b = load_vec3(&body_pos_q, i1);
          let c = load_vec3(&body_pos_q, i2);
          let lo = min(a, min(b, c));
          let hi = max(a, max(b, c));
          let gap = max(max(lo - p, p - hi), vec3<f32>(0.0));
          if (dot(gap, gap) > best_d2) { continue; }
          let ct = closest_point_tri(a, b, c, p);
          let diff = p - ct.closest;
          let d2 = dot(diff, diff);
          if (d2 < best_d2) {
            best_d2 = d2;
            found = true;
            best_pt = ct.closest;
            let raw_fn = cross(b - a, c - a);
            let fn_len = length(raw_fn);
            let face_n = select(vec3<f32>(0.0, 1.0, 0.0), raw_fn / fn_len, fn_len > 1.0e-9);
            if (d2 <= 1.0e-12 || dot(diff, face_n) < 0.0) {
              best_norm = face_n;
            } else {
              best_norm = diff / sqrt(d2);
            }
            let pa = load_vec3(&body_prev_pos_q, i0);
            let pb = load_vec3(&body_prev_pos_q, i1);
            let pc = load_vec3(&body_prev_pos_q, i2);
            best_disp = ct.bary.x * (a - pa) + ct.bary.y * (b - pb) + ct.bary.z * (c - pc);
          }
        }
      }
    }
  }

  let base = v * 9u;
  if (!found) {
    body_planes_q[base] = p.x;
    body_planes_q[base + 1u] = p.y - 10.0;
    body_planes_q[base + 2u] = p.z;
    body_planes_q[base + 3u] = 0.0;
    body_planes_q[base + 4u] = 0.0;
    body_planes_q[base + 5u] = 0.0;
    body_planes_q[base + 6u] = 0.0;
    body_planes_q[base + 7u] = 1.0;
    body_planes_q[base + 8u] = 0.0;
  } else {
    body_planes_q[base] = best_pt.x;
    body_planes_q[base + 1u] = best_pt.y;
    body_planes_q[base + 2u] = best_pt.z;
    body_planes_q[base + 3u] = best_disp.x;
    body_planes_q[base + 4u] = best_disp.y;
    body_planes_q[base + 5u] = best_disp.z;
    body_planes_q[base + 6u] = best_norm.x;
    body_planes_q[base + 7u] = best_norm.y;
    body_planes_q[base + 8u] = best_norm.z;
  }
}
`;

#!/usr/bin/env python3
"""Export curated ANNY body pack + girth table for Drapeform Track A.

Deterministic, schema-valid output:
  assets/bodies/<pack_id>/body-pack.json
  assets/bodies/<pack_id>/girth_table.json
  assets/bodies/<pack_id>/tier1_measurement_mlp.fp16.bin
  assets/bodies/<pack_id>/bodies/<slot>.mesh.bin
  assets/bodies/<pack_id>/bodies/<slot>.bvh.bin

Run (WSL, factory venv):
  UV_PROJECT_ENVIRONMENT=/home/mehul/.cache/drapeform/venv-factory-python \
    uv run --no-sync python scripts/export_anny_bodies.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch

# anny 0.6.2 (deprecated API name but functional; emits DeprecationWarning)
from anny import Anthropometry, create_fullbody_model

PACK_ID = "anny-female-who-v1"
ENGINE = "naver_anny"
ENGINE_VERSION = "0.6.2"
SCHEMA_VERSION = "1.0.1"

# 6 curated slots (schema min 6). Phenotypes/local_changes mirror the golden
# fixture for reproducible, curated coverage (XS..2XL).
SLOTS: list[dict] = [
    {
        "slot_id": "xs_petite",
        "label": "XS Petite",
        "size_code": "XS",
        "anny_phenotype": {"gender": 1.0, "age": 0.45, "muscle": 0.35, "weight": 0.22, "height": 0.25, "proportions": 0.45},
        "local_changes": {"measure-bust-circ-incr": -0.25, "breast-point-incr": -0.15, "measure-waist-circ-incr": -0.15, "measure-hips-circ-incr": -0.15},
    },
    {
        "slot_id": "s_athletic",
        "label": "S Athletic",
        "size_code": "S",
        "anny_phenotype": {"gender": 1.0, "age": 0.45, "muscle": 0.68, "weight": 0.34, "height": 0.48, "proportions": 0.50},
        "local_changes": {"measure-bust-circ-incr": -0.10, "breast-trans-up": 0.15, "measure-waist-circ-incr": -0.10},
    },
    {
        "slot_id": "m_balanced",
        "label": "M Balanced",
        "size_code": "M",
        "anny_phenotype": {"gender": 1.0, "age": 0.48, "muscle": 0.45, "weight": 0.50, "height": 0.52, "proportions": 0.55},
        "local_changes": {"measure-bust-circ-incr": 0.05, "measure-waist-circ-incr": 0.0, "measure-hips-circ-incr": 0.05},
    },
    {
        "slot_id": "l_hourglass",
        "label": "L Hourglass",
        "size_code": "L",
        "anny_phenotype": {"gender": 1.0, "age": 0.50, "muscle": 0.42, "weight": 0.62, "height": 0.58, "proportions": 0.78},
        "local_changes": {"measure-bust-circ-incr": 0.30, "breast-point-incr": 0.25, "measure-waist-circ-incr": -0.15, "measure-hips-circ-incr": 0.35},
    },
    {
        "slot_id": "xl_curvy",
        "label": "XL Curvy",
        "size_code": "XL",
        "anny_phenotype": {"gender": 1.0, "age": 0.52, "muscle": 0.36, "weight": 0.76, "height": 0.55, "proportions": 0.72},
        "local_changes": {"measure-bust-circ-incr": 0.40, "measure-waist-circ-incr": 0.20, "measure-hips-circ-incr": 0.45, "buttocks-volume-incr": 0.30},
    },
    {
        "slot_id": "2xl_plus",
        "label": "2XL Plus",
        "size_code": "2XL",
        "anny_phenotype": {"gender": 1.0, "age": 0.54, "muscle": 0.32, "weight": 0.86, "height": 0.54, "proportions": 0.68},
        "local_changes": {"measure-bust-circ-incr": 0.50, "measure-waist-circ-incr": 0.30, "measure-hips-circ-incr": 0.55, "buttocks-volume-incr": 0.40},
    },
]


def anny_to_drapeform(v_anny: np.ndarray) -> np.ndarray:
    """Convert ANNY vertices (Z-up, meters) to Drapeform (Y-up, meters).

    ANNY: X lateral, Y depth, Z up (height = Zmax-Zmin).
    Drapeform contract: right-handed, +Y up, +Z forward, origin at floor midpoint
    between feet. Mapping (x, z, -y) preserves right-handedness and maps
    ANNY up -> Drapeform up. Then ground (y_min=0) and center X/Z.
    """
    v = np.stack([v_anny[:, 0], v_anny[:, 2], -v_anny[:, 1]], axis=1).astype(np.float64)
    v[:, 1] -= v[:, 1].min()  # feet on floor
    v[:, 0] -= (v[:, 0].min() + v[:, 0].max()) / 2.0
    v[:, 2] -= (v[:, 2].min() + v[:, 2].max()) / 2.0
    return v


def ring_circumference(v: np.ndarray, ring: list[int]) -> float:
    pts = v[np.asarray(ring, dtype=np.int64)]
    rolled = np.roll(pts, -1, axis=0)
    return float(np.linalg.norm(rolled - pts, axis=1).sum())


def order_ring_by_angle(v: np.ndarray, indices: list[int]) -> list[int]:
    pts = v[np.asarray(indices, dtype=np.int64)]
    cx, cz = float(pts[:, 0].mean()), float(pts[:, 2].mean())
    angles = np.arctan2(pts[:, 2] - cz, pts[:, 0] - cx)
    order = np.argsort(angles)
    return [int(indices[i]) for i in order]


def slice_circumference_at_y(v: np.ndarray, faces: np.ndarray, y_target: float) -> tuple[float, np.ndarray]:
    """Circumference of mesh cross-section at horizontal plane y=y_target.

    Returns (circumference_m, loop_points Nx3 ordered). Uses triangle-plane
    intersections chained into loops; keeps the longest loop (main torso).
    """
    tris = v[faces]  # (F,3,3)
    yy = tris[:, :, 1]
    below = yy < y_target
    above = yy >= y_target
    crosses = below.any(axis=1) & above.any(axis=1)
    tri_idx = np.where(crosses)[0]
    segs = []
    for t in tri_idx:
        pts_t = tris[t]
        yt = yy[t]
        edges = [(0, 1), (1, 2), (2, 0)]
        hits = []
        for a, b in edges:
            ya, yb = yt[a], yt[b]
            if (ya < y_target) == (yb < y_target):
                continue
            denom = (yb - ya)
            if abs(denom) < 1e-12:
                continue
            tparam = (y_target - ya) / denom
            if tparam < -1e-6 or tparam > 1.0 + 1e-6:
                continue
            p = pts_t[a] + tparam * (pts_t[b] - pts_t[a])
            hits.append(p)
        if len(hits) == 2:
            segs.append((hits[0], hits[1]))
    if not segs:
        return 0.0, np.zeros((0, 3), dtype=np.float64)

    # chain segments into loops by endpoint proximity
    used = [False] * len(segs)
    loops = []
    eps = 1e-5
    for i in range(len(segs)):
        if used[i]:
            continue
        loop = [segs[i][0], segs[i][1]]
        used[i] = True
        extended = True
        while extended:
            extended = False
            end = loop[-1]
            for j in range(len(segs)):
                if used[j]:
                    continue
                a, b = segs[j]
                if np.linalg.norm(a - end) < eps:
                    loop.append(b); used[j] = True; extended = True; break
                if np.linalg.norm(b - end) < eps:
                    loop.append(a); used[j] = True; extended = True; break
        if len(loop) >= 3:
            loops.append(np.array(loop, dtype=np.float64))

    if not loops:
        return 0.0, np.zeros((0, 3), dtype=np.float64)
    # keep longest loop (main torso)
    best = max(loops, key=lambda pts: (float(np.linalg.norm(np.roll(pts,-1,axis=0)-pts,axis=1).sum()), len(pts)))
    circ = float(np.linalg.norm(np.roll(best, -1, axis=0) - best, axis=1).sum())
    return circ, best


def ring_from_slice(v: np.ndarray, faces: np.ndarray, y_target: float, max_points: int = 64) -> tuple[float, list[int]]:
    """Return (circumference_m, vertex_index_ring) from a horizontal slice."""
    circ, pts = slice_circumference_at_y(v, faces, y_target)
    if len(pts) == 0:
        ring = find_ring_near_y_fallback(v, y_target, band=0.012, max_points=max_points)
        c = ring_circumference(v, ring)
        return c, ring
    if len(pts) > max_points:
        sel = np.linspace(0, len(pts) - 1, max_points, dtype=int)
        pts = pts[sel]
    ring = []
    for p in pts:
        d = np.linalg.norm(v - p[None, :], axis=1)
        ring.append(int(np.argmin(d)))
    # dedupe preserving order
    seen = set(); deduped = []
    for idx in ring:
        if idx not in seen:
            seen.add(idx); deduped.append(idx)
    if len(deduped) < 3:
        ring = find_ring_near_y_fallback(v, y_target, band=0.012, max_points=max_points)
        return ring_circumference(v, ring), ring
    return circ, deduped


def find_ring_near_y_fallback(v: np.ndarray, y_target: float, band: float, max_points: int = 64) -> list[int]:
    """Fallback angular-binned vertex ring near y_target."""
    y = v[:, 1]
    mask = np.abs(y - y_target) <= band
    idx = np.where(mask)[0]
    if len(idx) < max_points:
        mask = np.abs(y - y_target) <= band * 2.0
        idx = np.where(mask)[0]
    if len(idx) == 0:
        idx = np.argsort(np.abs(y - y_target))[:max_points]
    pts = v[idx]
    cx, cz = float(pts[:, 0].mean()), float(pts[:, 2].mean())
    angles = np.arctan2(pts[:, 2] - cz, pts[:, 0] - cx)
    ydist = np.abs(pts[:, 1] - y_target)
    radii = np.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 2] - cz) ** 2)
    med_r = float(np.median(radii))
    keep = radii <= (med_r * 1.6 + 1e-6)
    if keep.sum() >= max_points // 2:
        idx, pts, angles, ydist, radii = idx[keep], pts[keep], angles[keep], ydist[keep], radii[keep]
    n_bins = max_points
    bins: dict[int, int] = {}
    for i, (ang, yd) in enumerate(zip(angles, ydist)):
        b = int(((ang + math.pi) / (2 * math.pi)) * n_bins) % n_bins
        prev = bins.get(b)
        if prev is None or yd < ydist[prev]:
            bins[b] = i
    chosen = [int(idx[bins[k]]) for k in sorted(bins.keys())]
    if len(chosen) < 3:
        chosen = [int(x) for x in idx[: max(3, min(len(idx), max_points))]]
    return order_ring_by_angle(v, chosen)


def build_bvh_bin(positions: np.ndarray, faces: np.ndarray) -> bytes:
    """Minimal deterministic binary BVH-like blob (flat per-triangle AABBs).

    Format (little-endian):
      magic[4] = b'DBVH'
      uint32 version = 1
      uint32 tri_count
      then tri_count records of: float32 minx,miny,minz,maxx,maxy,maxz,uint32 tri_index
    """
    tris = positions[faces]  # (F,3,3)
    mins = tris.min(axis=1)
    maxs = tris.max(axis=1)
    out = bytearray()
    out += struct.pack("<4sII", b"DBVH", 1, faces.shape[0])
    for i in range(faces.shape[0]):
        out += struct.pack(
            "<6fI",
            float(mins[i, 0]),
            float(mins[i, 1]),
            float(mins[i, 2]),
            float(maxs[i, 0]),
            float(maxs[i, 1]),
            float(maxs[i, 2]),
            int(i),
        )
    return bytes(out)


def write_mesh_bin(path: Path, positions: np.ndarray, faces: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(positions.astype("<f4").tobytes())
        f.write(faces.astype("<u4").tobytes())


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=None, help="Repo root (default: inferred from script location)")
    args = ap.parse_args()

    repo = Path(args.out_root).resolve() if args.out_root else Path(__file__).resolve().parents[3]
    out_dir = repo / "assets" / "bodies" / PACK_ID
    bodies_dir = out_dir / "bodies"
    bodies_dir.mkdir(parents=True, exist_ok=True)

    print("Loading ANNY model (triangulated, unified topology)...")
    model = create_fullbody_model(
        rig="default",
        topology="default",
        local_changes="default",
        triangulate_faces=True,
        all_phenotypes=False,
    )
    faces = model.faces.detach().cpu().numpy().astype(np.uint32)
    anth = Anthropometry(model)

    # Topology hash from faces + counts (stable for unified topology).
    topo_bytes = faces.astype("<u4").tobytes() + struct.pack("<II", int(model.template_vertices.shape[0]), int(faces.shape[0]))
    topology_sha256 = sha256_bytes(topo_bytes)

    curated_bodies = []
    girth_rows = []

    # Waist ring in ANNY vertex index space; valid because topology is unified.
    waist_ring_anny = [int(i) for i in anth.waist_vertex_indices]

    for slot in SLOTS:
        slot_id = slot["slot_id"]
        print(f"Generating {slot_id}...")
        ph = dict(slot["anny_phenotype"])
        lc = dict(slot.get("local_changes") or {})
        # filter local_changes to known labels (defensive)
        lc = {k: float(v) for k, v in lc.items() if k in model.local_change_labels}
        out = model(pose_parameters=None, phenotype_kwargs=ph, local_changes_kwargs=lc if lc else None)
        v_anny = out["vertices"][0].detach().cpu().numpy().astype(np.float64)  # (N,3) Z-up

        # Convert to drapeform coords
        v = anny_to_drapeform(v_anny)
        v_h = float(v[:, 1].max() - v[:, 1].min())

        # Measurement planes as fractions of height (deterministic heuristics)
        y_low_hip = 0.52 * v_h
        y_waist = 0.62 * v_h
        y_underbust = 0.72 * v_h
        y_bust = 0.76 * v_h

        # Rings (vertex indices in unified topology) + girths from plane-slice (robust).
        waist_ring = waist_ring_anny[:]
        bust_circ_m, bust_ring = ring_from_slice(v, faces, y_bust, max_points=48)
        underbust_circ_m, underbust_ring = ring_from_slice(v, faces, y_underbust, max_points=48)
        low_hip_circ_m, low_hip_ring = ring_from_slice(v, faces, y_low_hip, max_points=48)
        high_hip_circ_m, high_hip_ring = ring_from_slice(v, faces, 0.57 * v_h, max_points=48)

        # Girths (meters -> cm)
        bust_cm = bust_circ_m * 100.0
        underbust_cm = underbust_circ_m * 100.0
        waist_cm = ring_circumference(v, waist_ring) * 100.0  # ANNY waist ring
        low_hip_cm = low_hip_circ_m * 100.0
        high_hip_cm = high_hip_circ_m * 100.0
        waist_anny_cm = float(anth.waist_circumference(out["vertices"]).item()) * 100.0
        height_cm = v_h * 100.0

        girth_rows.append(
            {
                "slot_id": slot_id,
                "label": slot["label"],
                "size_code": slot["size_code"],
                "height_cm": round(height_cm, 3),
                "bust_cm": round(bust_cm, 3),
                "underbust_cm": round(underbust_cm, 3),
                "waist_cm": round(waist_cm, 3),
                "high_hip_cm": round(high_hip_cm, 3),
                "low_hip_cm": round(low_hip_cm, 3),
                "waist_anny_cm": round(waist_anny_cm, 3),
            }
        )

        # Write mesh bin (float32 positions + uint32 faces)
        mesh_path = bodies_dir / f"{slot_id}.mesh.bin"
        write_mesh_bin(mesh_path, v.astype(np.float32), faces)

        # Write BVH bin
        bvh_path = bodies_dir / f"{slot_id}.bvh.bin"
        bvh_path.write_bytes(build_bvh_bin(v.astype(np.float32), faces))

        curated_bodies.append(
            {
                "slot_id": slot_id,
                "label": slot["label"],
                "size_code": slot["size_code"],
                "anny_phenotype": slot["anny_phenotype"],
                **({"local_changes": slot["local_changes"]} if slot.get("local_changes") else {}),
                "measurements_cm": {
                    "height": round(height_cm, 3),
                    "bust": round(bust_cm, 3),
                    "underbust": round(underbust_cm, 3),
                    "waist": round(waist_cm, 3),
                    "low_hip": round(low_hip_cm, 3),
                },
                "mesh_bin_uri": f"bodies/{slot_id}.mesh.bin",
                "bvh_bin_uri": f"bodies/{slot_id}.bvh.bin",
            }
        )

    # Measurement loops (unified topology indices). Waist uses real ANNY ring.
    # Others derived from the m_balanced reference body for stable representative rings.
    ref_slot = SLOTS[2]
    ref_lc = {k: float(vv) for k, vv in (ref_slot.get("local_changes") or {}).items() if k in model.local_change_labels}
    out_ref = model(
        pose_parameters=None,
        phenotype_kwargs=dict(ref_slot["anny_phenotype"]),
        local_changes_kwargs=ref_lc or None,
    )
    v_ref = anny_to_drapeform(out_ref["vertices"][0].detach().cpu().numpy().astype(np.float64))
    v_h_ref = float(v_ref[:, 1].max() - v_ref[:, 1].min())
    _bust_c, bust_ring_ref = ring_from_slice(v_ref, faces, 0.76 * v_h_ref, max_points=48)
    _ub_c, underbust_ring_ref = ring_from_slice(v_ref, faces, 0.72 * v_h_ref, max_points=48)
    _hip_c, low_hip_ring_ref = ring_from_slice(v_ref, faces, 0.52 * v_h_ref, max_points=48)
    measurement_loops = [
        {"loop_id": "bust", "vertex_ring": bust_ring_ref, "who_min_cm": 74.0, "who_max_cm": 138.0},
        {"loop_id": "underbust", "vertex_ring": underbust_ring_ref, "who_min_cm": 63.0, "who_max_cm": 118.0},
        {"loop_id": "waist", "vertex_ring": waist_ring_anny, "who_min_cm": 56.0, "who_max_cm": 124.0},
        {"loop_id": "low_hip", "vertex_ring": low_hip_ring_ref, "who_min_cm": 80.0, "who_max_cm": 148.0},
    ]

    # Tier-1 MLP placeholder (deterministic fp16 bytes) — real trained weights land later.
    mlp_path = out_dir / "tier1_measurement_mlp.fp16.bin"
    if not mlp_path.exists():
        rng = np.random.default_rng(42)
        w = (rng.standard_normal(4736).astype(np.float16) * np.float16(0.01))
        mlp_path.write_bytes(w.tobytes())

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "pack_id": PACK_ID,
        "engine": ENGINE,
        "engine_version": ENGINE_VERSION,
        "license": "Apache-2.0",
        "coordinate_system": {"units": "meters", "up_axis": "+Y", "forward_axis": "+Z", "handedness": "right"},
        "topology": {
            "unified_topology": True,
            "vertex_count": int(model.template_vertices.shape[0]),
            "face_count": int(faces.shape[0]),
            "topology_sha256": topology_sha256,
        },
        "measurement_loops": measurement_loops,
        "tier1_mlp": {
            "weights_uri": "tier1_measurement_mlp.fp16.bin",
            "quantization": "fp16",
            "input_features": ["height_cm", "bust_cm", "waist_cm", "hip_cm", "shape_card_id"],
            "hidden_dims": [64, 64],
            "output_phenotype_dim": 6,
        },
        "curated_bodies": curated_bodies,
    }

    (out_dir / "body-pack.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "girth_table.json").write_text(
        json.dumps(
            {
                "schema": "drapeform.anny-girth-table.v1",
                "pack_id": PACK_ID,
                "engine_version": ENGINE_VERSION,
                "coordinate_system": manifest["coordinate_system"],
                "slots": girth_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f'Wrote {out_dir / "body-pack.json"}')
    print(f'Wrote {out_dir / "girth_table.json"}')
    print(f"Slots: {len(curated_bodies)}  verts={manifest['topology']['vertex_count']} faces={manifest['topology']['face_count']}")
    for row in girth_rows:
        print(f"  {row['slot_id']}: h={row['height_cm']} bust={row['bust_cm']} waist={row['waist_cm']} hip={row['low_hip_cm']}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Emit the deterministic NeDO stitch+contact parity fixture (Neon Step 3.2).

Outputs:
  tests/physics-bench/nedo-stitch-contact-fixture.json

Ground truth for Track B WGSL parity (max_abs_diff < 1e-3 FP32):
- two 2x2 cloth panels (8 verts, 4 tris) in one mesh
- 2 stitch rows (rest-aligned seam pairs; r=0 and r=1 exercise both force
  branches of the stitch gradient)
- fixed body plane (y=0, normal +Y) with deterministic contact (some verts
  within body_contact_radius => nonzero body_contact/body_friction terms)
- exact warp-kernel energy gradient (all 8 physical terms + stitch term)
- 1-iteration LearnedOptimizer deltas from that gradient

CPU-only, fully deterministic (no RNG). Runs with the factory venv.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT = ROOT / "vendor" / "nedo" / "checkpoints" / "2026-12-05.pt"
FIXTURE_PATH = ROOT / "tests" / "physics-bench" / "nedo-stitch-contact-fixture.json"


def _ensure_triton_importable() -> None:
    try:
        import triton  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    class _Any:
        def __init__(self, name: str = "") -> None:
            self._name = name

        def __call__(self, *args, **kwargs):
            return _Any(self._name)

        def __getattr__(self, item):
            return _Any(f"{self._name}.{item}")

        def __getitem__(self, item):
            return _Any(self._name)

    def _passthrough(fn=None, **kwargs):
        return fn if fn is not None else (lambda g: g)

    class _StubModule(types.ModuleType):
        def __getattr__(self, name):
            if name == "jit":
                return _passthrough
            if name in ("autotune", "heuristics"):
                def _decorator(*args, **kwargs):
                    if args and callable(args[0]) and len(args) == 1 and not kwargs:
                        return args[0]
                    return _passthrough
                return _decorator
            if name == "Config":
                return lambda *a, **k: _Any("triton.Config")
            if name == "language":
                return sys.modules.get("triton.language")
            return _Any(f"{self.__name__}.{name}")

    for full in (
        "triton",
        "triton.language",
        "triton.language.extra",
        "triton.language.extra.cuda",
        "triton.language.extra.cuda.libdevice",
    ):
        module = _StubModule(full)
        module.__path__ = []
        sys.modules[full] = module
    sys.modules["triton"].language = sys.modules["triton.language"]
    sys.modules["triton.language"].extra = sys.modules["triton.language.extra"]
    sys.modules["triton.language.extra"].cuda = sys.modules["triton.language.extra.cuda"]
    sys.modules["triton.language.extra.cuda"].libdevice = sys.modules[
        "triton.language.extra.cuda.libdevice"
    ]
    print("[shim] triton not installed - import-time stub active (no triton kernel runs here)")


def _patch_warp_cpu_stream() -> None:
    """CPU compatibility for Energy/StitchEnergy launch path (fixture runs on CPU)."""
    import warp as wp

    original_stream = wp.ScopedStream

    @contextlib.contextmanager
    def _scoped(stream, sync_enter: bool = True, sync_exit: bool = True):
        if stream is None:
            yield
        else:
            with original_stream(stream, sync_enter=sync_enter, sync_exit=sync_exit):
                yield

    wp.ScopedStream = _scoped

    original_get_stream = wp.get_stream

    def _get_stream(device):
        try:
            return original_get_stream(device)
        except RuntimeError:
            return None

    wp.get_stream = _get_stream


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_two_panels() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two 2x2 panels (4 verts, 2 tris each) in the XZ plane at y=0.05.

    Panel A: x in {0,0.1}, z in {0,0.1}  (verts 0-3)
    Panel B: x in {0.1,0.2}, z in {0,0.1} (verts 4-7), coincident seam at x=0.1
    """
    rest = torch.tensor([
        [0.0, 0.05, 0.0],   # v0  A
        [0.1, 0.05, 0.0],   # v1  A seam
        [0.0, 0.05, 0.1],   # v2  A
        [0.1, 0.05, 0.1],   # v3  A seam
        [0.1, 0.05, 0.0],   # v4  B seam (coincident with v1 at rest)
        [0.2, 0.05, 0.0],   # v5  B
        [0.1, 0.05, 0.1],   # v6  B seam (coincident with v3 at rest)
        [0.2, 0.05, 0.1],   # v7  B
    ], dtype=torch.float32)
    faces = torch.tensor([
        [0, 1, 3], [0, 3, 2],   # panel A
        [4, 5, 7], [4, 7, 6],   # panel B
    ], dtype=torch.long)
    # 2 stitch pairs: A seam verts -> points on B seam edge (v4, v6)
    stitch_indices = torch.tensor([
        [1, 4, 6],  # i=v1, j=v4, k=v6, r=0.0 => gap = x1 - x4
        [3, 4, 6],  # i=v3, j=v4, k=v6, r=1.0 => gap = x3 - x6
    ], dtype=torch.long)
    stitch_ratios = torch.tensor([0.0, 1.0], dtype=torch.float32)
    return rest, faces, stitch_indices, stitch_ratios


def build_body_plane_contact(candidate: torch.Tensor):
    """Fixed horizontal plane at y=0, normal +Y (body below, cloth above).

    collision_points = projection of each cloth vertex onto the plane.
    displacement = 0 (static body). clearance = 0.
    """
    from nedo.state import BodyContact

    v = candidate.shape[0]
    plane_y = 0.0
    points = candidate.clone()
    points[:, 1] = plane_y
    displacement = torch.zeros(v, 3)
    face_ids = torch.zeros(v, dtype=torch.long)
    bary = torch.zeros(v, 3)
    bary[:, 0] = 1.0
    normals = torch.zeros(v, 3)
    normals[:, 1] = 1.0  # outward from body = +Y
    clearance = torch.zeros(v)
    return BodyContact.single(points, displacement, face_ids, bary, normals, clearance)


def main() -> None:
    if not CHECKPOINT.exists():
        raise SystemExit(f"checkpoint not found: {CHECKPOINT}")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)

    sys.path.insert(0, str(ROOT / "vendor" / "nedo"))
    _ensure_triton_importable()
    _patch_warp_cpu_stream()

    from nedo.energy import StitchEnergy
    from nedo.energy.physical import Energy, TERM_NAMES
    from nedo.model import ModelBuilder
    from nedo.nn.network import LearnedOptimizer, MeshGraph, node_features
    from nedo.state import History

    rest, faces, stitch_indices, stitch_ratios = build_two_panels()
    vcount = len(rest)
    pinned = torch.zeros(vcount, dtype=torch.bool)  # free cloth; plane provides contact

    model = ModelBuilder(rest, faces, pinned=pinned).build()

    # Deterministic deformation (no RNG): pushes some verts into the body-plane
    # contact radius (0.002) and opens the seam so stitch energy is nonzero.
    # v0: y -> 0.001 (inside radius 0.002, gap=0.001 => contact active)
    # v2: y -> 0.0015 (inside radius)
    # v5: y -> 0.003 (outside radius, no contact) — exercises the non-contact path
    # seam verts v1/v3 shifted in x/z so stitch gaps are nonzero
    candidate = rest.clone()
    offsets = torch.tensor([
        [0.002, -0.049,  0.001],   # v0: y = 0.001 (contact)
        [0.006,  0.010, -0.004],   # v1: opens seam gap
        [-0.003, -0.0485, 0.002],  # v2: y = 0.0015 (contact)
        [-0.005, 0.012,  0.003],   # v3: opens seam gap
        [0.001,  0.008,  0.001],   # v4: seam counterpart moves
        [0.004, -0.047, -0.002],   # v5: y = 0.003 (outside radius)
        [-0.002, 0.009, -0.001],   # v6
        [0.003,  0.020,  0.002],   # v7: free, above plane
    ], dtype=torch.float32)
    candidate = candidate + offsets
    inertial = rest + offsets * 0.4
    current = rest + offsets * 0.1

    body_contact = build_body_plane_contact(candidate)

    # Wrap with StitchEnergy (same path as infer.py). No body attachments.
    stitch_stiffness = 100.0
    attachment_ids = torch.empty(0, dtype=torch.long)
    attachment_stiffness = 0.0
    energy = StitchEnergy(
        Energy(model), stitch_indices, stitch_ratios, stitch_stiffness,
        attachment_ids, attachment_stiffness,
    )

    total, terms = energy.evaluate(candidate, inertial, current, body_contact, cloth_pairs=None)
    grad = energy.gradient(candidate, inertial, current, body_contact, cloth_pairs=None)
    if not torch.isfinite(grad).all():
        raise SystemExit("non-finite values in energy gradient")

    # Graph built exactly as solver.py (directed edges both ways + self loops).
    loops = torch.arange(vcount).expand(2, -1)
    edges = torch.cat((model.edges.T, model.edges.T.flip(0), loops), dim=1)
    graph = MeshGraph.build(edges, vcount)

    cfg = checkpoint["config"]["network"]
    net = LearnedOptimizer(**cfg)
    net.load_state_dict(checkpoint["network"])
    net.eval()

    grad_b = grad.unsqueeze(0)
    history = History.zeros(torch.zeros(1, vcount, 3), cfg["initial_scale"])
    with torch.no_grad():
        features, _raw_gradient = node_features(gradient=grad_b, history=history, pinned=pinned)
        hidden, direction = net.encode(features.flatten(0, 1), graph)
        controller = net.scale_controller(hidden.unsqueeze(0).mean(dim=1, keepdim=True))
        update, next_history = net(gradient=grad_b, history=history, pinned=pinned, graph=graph)

    for name, tensor in (
        ("features", features), ("direction", direction), ("update", update),
        ("gradient", grad), ("next_last_gradient", next_history.last_gradient),
        ("next_last_update", next_history.last_update), ("next_log_scale", next_history.log_scale),
    ):
        if not torch.isfinite(tensor).all():
            raise SystemExit(f"non-finite values in {name}")

    # Sanity: stitch and body contact must actually contribute (else fixture is useless).
    if float(terms.get("stitch", torch.tensor(0.0))) <= 0.0:
        raise SystemExit("stitch term is zero — fixture would not exercise stitches")
    if float(terms.get("body_contact", torch.tensor(0.0))) <= 0.0:
        raise SystemExit("body_contact term is zero — fixture would not exercise contact")

    fixture = {
        "schema": "drapeform.nedo-stitch-contact-fixture.v1",
        "generator": "packages/factory-python/scripts/export_nedo_stitch_contact_fixture.py",
        "device": "cpu",
        "dtype": "float32",
        "tolerance": {"max_abs_diff": 1e-3},
        "checkpoint": {
            "path": "vendor/nedo/checkpoints/2026-12-05.pt",
            "sha256": sha256_file(CHECKPOINT),
            "network_config": cfg,
        },
        "mesh": {
            "vertices": vcount,
            "rest": rest.tolist(),
            "faces": faces.tolist(),
            "pinned": pinned.tolist(),
            "candidate": candidate.tolist(),
            "inertial": inertial.tolist(),
            "current": current.tolist(),
        },
        "stitches": {
            "indices": stitch_indices.tolist(),
            "ratios": stitch_ratios.tolist(),
            "stiffness": stitch_stiffness,
            "attachment_ids": attachment_ids.tolist(),
            "attachment_stiffness": attachment_stiffness,
            "note": "two seam pairs on a shared edge; r=0 and r=1 cover both stitch-gradient branches",
        },
        "body_plane": {
            "type": "plane",
            "y": 0.0,
            "normal": [0.0, 1.0, 0.0],
            "body_contact_radius": float(model.config.body_contact_radius),
            "body_contact_stiffness": float(model.config.body_contact_stiffness),
            "friction": float(model.material.friction),
            "displacement": [0.0, 0.0, 0.0],
            "note": "fixed plane; collision_points are per-vertex projections (x,0,z), normals +Y, zero displacement",
        },
        "graph": {
            "neighbors": graph.neighbors.tolist(),
            "row_ptr": graph.row_ptr.tolist(),
            "build": "cat((edges.T, edges.T.flip(0), arange(V).expand(2,-1))) as in vendor/nedo/nedo/solver/solver.py",
        },
        "energy": {
            "total": float(total),
            "terms": {name: float(terms[name]) for name in list(TERM_NAMES) + ["stitch"] if name in terms},
            "gradient": grad.tolist(),
        },
        "optimizer_iteration": {
            "features": features.tolist(),
            "direction": direction.tolist(),
            "scale_controller": controller.tolist(),
            "update_delta": update.tolist(),
            "next_last_gradient": next_history.last_gradient.tolist(),
            "next_last_update": next_history.last_update.tolist(),
            "next_log_scale": next_history.log_scale.tolist(),
        },
    }

    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")
    print(f"[fixture] total={float(total):.6e} terms={{" + ", ".join(f"{k}:{float(v):.4e}" for k, v in terms.items()) + "}}")
    print(f"[fixture] grad |max|={grad.abs().max().item():.6e} update |max|={update.abs().max().item():.6e}")
    print(f"[fixture] -> {FIXTURE_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

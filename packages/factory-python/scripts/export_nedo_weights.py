#!/usr/bin/env python3
"""Export the vendored NeDO checkpoint to flat weight binaries + manifest,
and emit the deterministic physics-bench parity fixture for Track B.

Outputs (repo-root relative):
  assets/weights/nedo-2026-12-05.fp32.bin        454,296 B (113,574 params)
  assets/weights/nedo-2026-12-05.fp16.bin        227,148 B (113,574 params)
  assets/weights/nedo-2026-12-05.manifest.json   tensor offsets / sha256
  tests/physics-bench/nedo-parity-fixture.json   mesh slice + exact energy
                                                 gradients + 1-iteration deltas

Run with the Track A venv (WSL):
  /home/mehul/.cache/drapeform/venv-factory-python/bin/python \
      packages/factory-python/scripts/export_nedo_weights.py

Everything is CPU float32 and fully deterministic (no RNG): the fixture is the
ground truth Track B's WGSL solver must match at max_abs_diff < 1e-3.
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
WEIGHTS_DIR = ROOT / "assets" / "weights"
FIXTURE_PATH = ROOT / "tests" / "physics-bench" / "nedo-parity-fixture.json"
STEM = "nedo-2026-12-05"

EXPECTED_PARAMS = 113_574
EXPECTED_FP16_BYTES = 227_148


# --------------------------------------------------------------------------
# Import shims: the fixture path never executes triton kernels or CUDA warp
# streams, but `import nedo` pulls modules whose *module level* imports both.
# --------------------------------------------------------------------------
def _ensure_triton_importable() -> None:
    try:
        import triton  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    class _Any:  # permissive placeholder for triton attribute chains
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
        module.__path__ = []  # mark as package so dotted imports resolve
        sys.modules[full] = module
    sys.modules["triton"].language = sys.modules["triton.language"]
    sys.modules["triton.language"].extra = sys.modules["triton.language.extra"]
    sys.modules["triton.language.extra"].cuda = sys.modules["triton.language.extra.cuda"]
    sys.modules["triton.language.extra.cuda"].libdevice = sys.modules[
        "triton.language.extra.cuda.libdevice"
    ]
    print("[shim] triton not installed - import-time stub active (no triton kernel runs here)")


def _patch_warp_cpu_stream() -> None:
    """CPU compatibility for the Energy launch path (fixture runs on CPU only):

    - warp_stream(device) returns None off-CUDA -> wp.ScopedStream(None) no-op.
    - KernelLauncher calls wp.get_stream(dev), which raises for CPU devices in
      warp 1.20 ("Device cpu is not a CUDA device") -> return None (default
      stream) so wp.launch runs synchronously on the CPU device.
    """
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


# --------------------------------------------------------------------------
# Weights export
# --------------------------------------------------------------------------
def export_weights(checkpoint: dict) -> dict:
    state: dict[str, torch.Tensor] = checkpoint["network"]
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    fp32_path = WEIGHTS_DIR / f"{STEM}.fp32.bin"
    fp16_path = WEIGHTS_DIR / f"{STEM}.fp16.bin"

    tensors, offset32, offset16, total = [], 0, 0, 0
    with fp32_path.open("wb") as f32, fp16_path.open("wb") as f16:
        for name, tensor in state.items():
            if tensor.dtype != torch.float32:
                raise SystemExit(f"unexpected dtype for {name}: {tensor.dtype}")
            cpu = tensor.detach().cpu().contiguous()
            raw32 = cpu.numpy().tobytes()               # float32, native LE
            raw16 = cpu.to(torch.float16).numpy().tobytes()
            f32.write(raw32)
            f16.write(raw16)
            numel = tensor.numel()
            tensors.append({
                "name": name,
                "shape": list(tensor.shape),
                "dtype": "float32",
                "numel": numel,
                "offset_bytes_fp32": offset32,
                "offset_bytes_fp16": offset16,
            })
            offset32 += len(raw32)
            offset16 += len(raw16)
            total += numel

    if total != EXPECTED_PARAMS:
        raise SystemExit(f"param count mismatch: {total} != {EXPECTED_PARAMS}")
    if fp16_path.stat().st_size != EXPECTED_FP16_BYTES:
        raise SystemExit(
            f"fp16 size mismatch: {fp16_path.stat().st_size} != {EXPECTED_FP16_BYTES}"
        )

    manifest = {
        "schema": "drapeform.nedo-weights-manifest.v1",
        "generator": "packages/factory-python/scripts/export_nedo_weights.py",
        "checkpoint": {
            "path": "vendor/nedo/checkpoints/2026-12-05.pt",
            "sha256": sha256_file(CHECKPOINT),
            "network_config": checkpoint["config"]["network"],
        },
        "param_count": total,
        "tensor_order": "checkpoint state_dict insertion order (tensors[] below); "
                        "both binaries are the raw concatenation in this order",
        "files": {
            "fp32": {"path": f"assets/weights/{STEM}.fp32.bin",
                     "bytes": fp32_path.stat().st_size, "sha256": sha256_file(fp32_path)},
            "fp16": {"path": f"assets/weights/{STEM}.fp16.bin",
                     "bytes": fp16_path.stat().st_size, "sha256": sha256_file(fp16_path)},
        },
        "tensors": tensors,
    }
    manifest_path = WEIGHTS_DIR / f"{STEM}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"[weights] {total} params -> {fp32_path.name} ({offset32} B), "
          f"{fp16_path.name} ({offset16} B), {manifest_path.name}")
    return manifest


# --------------------------------------------------------------------------
# Parity fixture
# --------------------------------------------------------------------------
def build_grid() -> tuple[torch.Tensor, torch.Tensor]:
    """3x3 vertex grid in the XZ plane (Y-up), spacing 0.1 m, 8 triangles."""
    rest = torch.zeros(9, 3)
    for r in range(3):
        for c in range(3):
            rest[r * 3 + c] = torch.tensor([c * 0.1, 0.0, r * 0.1])
    faces = []
    for r in range(2):
        for c in range(2):
            v00 = r * 3 + c
            v01, v10, v11 = v00 + 1, v00 + 3, v00 + 4
            faces.extend([[v00, v01, v11], [v00, v11, v10]])
    return rest, torch.tensor(faces, dtype=torch.long)


def export_fixture(checkpoint: dict) -> dict:
    sys.path.insert(0, str(ROOT / "vendor" / "nedo"))
    _ensure_triton_importable()
    _patch_warp_cpu_stream()

    from nedo.energy.physical import Energy, TERM_NAMES
    from nedo.model import ModelBuilder
    from nedo.nn.network import LearnedOptimizer, MeshGraph, node_features
    from nedo.state import History

    rest, faces = build_grid()
    pinned = torch.tensor([True, True, True] + [False] * 6)

    model = ModelBuilder(rest, faces, pinned=pinned).build()

    # Deterministic deformation (no RNG): index-arithmetic offsets + center pull.
    idx = torch.arange(9)
    disp = torch.stack((
        0.004 * ((idx * 7) % 5 - 2),
        -0.006 * ((idx * 3) % 5 - 2),
        0.005 * ((idx * 11) % 5 - 2),
    ), dim=-1)
    candidate = rest + disp
    candidate[4] += torch.tensor([0.03, -0.05, 0.02])
    inertial = rest + disp * 0.5
    current = rest.clone()

    energy = Energy(model)
    total, terms = energy.evaluate(candidate, inertial, current, cloth_pairs=None)
    grad = energy.gradient(candidate, inertial, current, cloth_pairs=None)
    if not torch.isfinite(grad).all():
        raise SystemExit("non-finite values in energy gradient")

    # Mirror Solver.__init__ graph construction exactly (solver.py L43-46).
    loops = torch.arange(len(rest)).expand(2, -1)
    edges = torch.cat((model.edges.T, model.edges.T.flip(0), loops), dim=1)
    graph = MeshGraph.build(edges, len(rest))

    cfg = checkpoint["config"]["network"]
    net = LearnedOptimizer(**cfg)
    net.load_state_dict(checkpoint["network"])
    net.eval()

    grad_b = grad.unsqueeze(0)  # (1, V, 3)
    history = History.zeros(torch.zeros(1, len(rest), 3), cfg["initial_scale"])
    with torch.no_grad():
        features, raw_gradient = node_features(
            gradient=grad_b, history=history, pinned=pinned)
        hidden, direction = net.encode(features.flatten(0, 1), graph)
        controller = net.scale_controller(hidden.unsqueeze(0).mean(dim=1, keepdim=True))
        update, next_history = net(
            gradient=grad_b, history=history, pinned=pinned, graph=graph)

    for name, tensor in (
        ("features", features), ("direction", direction),
        ("update", update), ("gradient", grad),
        ("next_last_gradient", next_history.last_gradient),
        ("next_last_update", next_history.last_update),
        ("next_log_scale", next_history.log_scale),
    ):
        if not torch.isfinite(tensor).all():
            raise SystemExit(f"non-finite values in {name}")

    fixture = {
        "schema": "drapeform.nedo-parity-fixture.v1",
        "generator": "packages/factory-python/scripts/export_nedo_weights.py",
        "device": "cpu",
        "dtype": "float32",
        "tolerance": {"max_abs_diff": 1e-3},
        "checkpoint": {
            "path": "vendor/nedo/checkpoints/2026-12-05.pt",
            "sha256": sha256_file(CHECKPOINT),
            "network_config": cfg,
        },
        "mesh": {
            "vertices": 9,
            "rest": rest.tolist(),
            "faces": faces.tolist(),
            "pinned": pinned.tolist(),
            "candidate": candidate.tolist(),
            "inertial": inertial.tolist(),
            "current": current.tolist(),
        },
        "graph": {
            "neighbors": graph.neighbors.tolist(),
            "row_ptr": graph.row_ptr.tolist(),
            "build": "cat((edges.T, edges.T.flip(0), arange(V).expand(2,-1))) "
                     "as in vendor/nedo/nedo/solver/solver.py",
        },
        "energy": {
            "total": float(total),
            "terms": {name: float(terms[name]) for name in TERM_NAMES},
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
    print(f"[fixture] energy total={float(total):.6e} "
          f"terms={{{', '.join(f'{k}: {float(terms[k]):.4e}' for k in TERM_NAMES)}}}")
    print(f"[fixture] update |max|={update.abs().max().item():.6e} "
          f"-> {FIXTURE_PATH.relative_to(ROOT)}")
    return fixture


def main() -> None:
    if not CHECKPOINT.exists():
        raise SystemExit(f"checkpoint not found: {CHECKPOINT}")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    export_weights(checkpoint)
    export_fixture(checkpoint)
    print("[done] weight export + parity fixture written")


if __name__ == "__main__":
    main()

# `@drapeform/factory-python` (`drapeform-factory`)

Track A offline Python factory for pattern-to-NeDO mesh generation, CUDA draping/baking, `naver/anny` body export, and POD SKU indexing.

## Virtual Environment Placement (WSL2 Performance)

Because the monorepo lives on `/mnt/c/...` (9P filesystem), keep the Python `.venv` and heavy ML caches on native Linux `ext4` rather than inside `/mnt/c/`:

```bash
export UV_PROJECT_ENVIRONMENT=/home/mehul/.cache/drapeform/venv-factory-python
```

### Run Schema & Factory Tests

```bash
UV_PROJECT_ENVIRONMENT=/home/mehul/.cache/drapeform/venv-factory-python uv run --no-sync pytest -v
```

### Track A Physics Dependencies (`nedo`, `anny`, `warp-lang`, `torch`)

- **Pinned `vendor/nedo` upstream SHA: `d8584335350e9171096d852378e55f47f60b82b8`** (origin `https://github.com/zhojyu/nedo`). `vendor/` is gitignored — this SHA is the source of record for which upstream revision the factory targets. Bump it here whenever the vendored clone moves.
- `anny==0.6.2`, `warp-lang==1.20.0` (verified on `cuda:0` RTX 4050 Laptop GPU), `torch==2.6.0+cpu`, and `nedo==0.1.0` (`vendor/nedo`) are installed in `/home/mehul/.cache/drapeform/venv-factory-python`.
- `nedo` imports `triton` (`nedo/collision/hash.py`, `nedo/nn/fused.py`), so full `nedo` CUDA simulation in Track A requires swapping `torch+cpu` for a CUDA-enabled PyTorch wheel + `triton` (`uv sync --extra physics`, downloading ~3.1 GB CUDA wheels).

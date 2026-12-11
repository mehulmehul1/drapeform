# Drapeform Foundation — preserved data (clean slate, 2026-12-12)

Kept by Mehul's instruction: "keep only the data foundation — printfiles
archive + catalog-index/* + bodies + weights, rest delete all of it, clean slate".

## Kept here (`drapeform-foundation/`)

- `catalog-index/` — from `drapeform-track-d` @ `b9b3656` (feat/track-d-catalog-pipeline)
  - `catalog-master.json` — 599 Printful products (163 DTG / 183 AOP / 134 soft / 119 rigid), 238 template-matched
  - `local-templates-index.json` — 22 garments, panel dims/DPI/SHA-256/islands/vector flags
  - `fabric-presets.json` — 83 clusters → 9 archetypes
  - `snapshots/`, `printful-manual-overrides.json`, `seam-qa-report.json`, `batch-bake-readiness.json`
- `bodies/anny-female-who-v1/` — from `drapeform` master @ `959f0eb`: 7 slots (mesh+bvh bins), girth table, measurement MLP, vertex AO
- `weights/` — NeDO 2026-12-05 fp32 (454,296 B) + fp16 (227,148 B) + manifest
- `templates-raw/printful-high-waisted-bikini/` — bikini manifest + 4 clean silhouette masks (top/bottom front/back; originals also in `Downloads\Generated Image December 09, 2026 - *.png`)

## Kept in place (not moved)

- `PROJECTS\pussydukaan\printfiles\` — original Printful template archive (~452 MB, 331 indexed files / 195 unique SHA-256 / 22 garments; disk now 337 files)

## Deleted 2026-12-12 (local only)

All six local worktrees: `drapeform`, `drapeform-track-d`, `drapeform-engine-stages`,
`drapeform-nedo-core`, `drapeform-track-e`, `drapeform-track-f` — all code,
branches and untracked builds/bakes in them. GitHub remote
`github.com/mehulmehul1/drapeform` was NOT touched (backup; purge separately if wanted).
WSL venvs/wheel cache under `~/.cache/drapeform/` were left in place (environment cache, recreatable).

## Source commits for recovery (remote, if ever needed)

- master `959f0eb`, track-d `b9b3656`, track-a/b/e/f and engine-stages branches on origin.

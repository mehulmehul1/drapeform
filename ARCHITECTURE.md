# Drapeform Architecture Specification (Frozen Track 0 Contract)

> Status: **FROZEN (v1.0.1)** — Track 0 contract shared across Track A (`factory-python`), Track B (`engine-webgpu`), and Track C (`shopify-app`). Breaking changes require bumping `schema_version` in `@drapeform/schema` and `drapeform_schema`.

---

## 1. Coordinate System & Units

- **Linear Units**: **SI meters (`m`)** everywhere in 3D geometry, rest shapes, body meshes, physics integration, contact radii, and hanging fixtures.
  - Conversion reference for 2D Printful printfiles: `meters_per_pixel = 0.0254 / dpi` (for 150 DPI templates: `1 px = 0.000169333 m`; `3375 x 2850 px = 0.5715 m x 0.4826 m` print canvas).
- **Handedness & Axes**: **Right-handed, Y-up**:
  - `+Y`: Vertical up (gravity acts along `-Y`, `g = 9.81 m/s^2`).
  - `+Z`: Forward / toward viewer (front of garment/body faces `+Z`).
  - `+X`: Wearer's left (viewer's right when looking from `+Z`).
- **Body Origin**: `(0, 0, 0)` at floor plane midpoint between feet (`y = 0.0` = standing floor). Garment ghost-mannequin & ANNY-fitted rest poses share this world origin; hanging fixtures (`clothesline`, `brass_hanger`) transform via explicit attachment anchors.
- **Vertex Winding**: Counter-clockwise (CCW) outward-facing front normals in 3D.

---

## 2. UV Conventions & Printful Pattern Mapping

- **1:1 Printful Template UV Space**:
  - UV origin follows WebGPU / Three.js texture convention: **`(0, 0)` bottom-left, `(1, 1)` top-right** (`flipY = true` when loading PNGs, or explicit `v = 1.0 - (py / height_px)`).
  - Normalized pixel mapping:
    - `u = px / template_width_px`
    - `v = 1.0 - (py / template_height_px)`
  - Every `panel` in `.dfg` records:
    - `panel_id`: canonical identifier (e.g. `top_front`, `top_back`, `bottom_front`, `bottom_back`, `gusset_liner`, `strap_left`, `strap_right`).
    - `template_side`: `front` | `back` | `all_over` | `sleeve_left` | `sleeve_right` | `inside_label`.
    - `template_px_dimensions`: `{ width: 3375, height: 2850 }` (for High-Waisted Bikini Printful templates).
    - `dpi`: `150` (nominal; exact PNG header `150.0124` normalized within tolerance).
    - `uv_bounds`: `{ u_min, v_min, u_max, v_max }` non-overlapping bounds inside `[0, 1]^2` (or per-panel atlas sub-rect when combining front/back textures).
    - `bleed_px`: Printful cut-and-sew bleed margin in template pixels so 3D seam trim aligns with true cut lines rather than outer bleed.
- **Seam & Stitch IDs**:
  - Standard seam vocabulary: `side_left`, `side_right`, `shoulder_left`, `shoulder_right`, `underband_join`, `crotch_front`, `crotch_back`, `waistband_join`, `armhole_left`, `armhole_right`, `center_front`, `center_back`.
  - Every stitch constraint in the binary buffer maps directly to `nedo.energy.stitch.StitchEnergy`: `(i, j, k, ratio)` where gap $g = (x_i - x_j) - r(x_k - x_j)$ with stiffness $k_{\text{stitch}}$.

---

## 3. Fabric Physics & TSL Shader Presets

Drapeform locks three canonical POD fabric profiles:

| Preset ID | Fiber & Weight | Density (`kg/m^2`) | NeDO `tri_ke` | NeDO `tri_ka` | NeDO `edge_ke` | Friction (`body` / `cloth`) | TSL Shader & Relief |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `eu_rpet_230` | EU 88% rPET / 12% Elastane Microfiber Tricot, 230 GSM | `0.230` | `18.0` | `36.0` | `0.0015` | `0.55` / `0.35` | Anisotropic tricot sheen, crisp sublimation ink curve, `zigzag_elastic` 3D stitch relief |
| `us_poly_290` | US/MX 78% Polyester / 22% Elastane Compression Tricot, 290 GSM | `0.290` | `28.0` | `56.0` | `0.0025` | `0.60` / `0.38` | Higher compression recovery, denser satin-matte sheen, `coverstitch` 3D relief |
| `dtg_cotton_180` | 100% Ring-Spun Combed Cotton Jersey (DTG), 180 GSM | `0.180` | `45.0` | `90.0` | `0.0040` | `0.72` / `0.50` | Matte cotton micro-fuzz BRDF, DTG ink absorption curve, `flatlock` / `lockstitch` seam relief |

*(NeDO physical engine reference: `vendor/nedo/nedo/energy/physical.py`, C1-extended Neo-Hookean membrane `bulk = tri_ka + tri_ke`, hinge bending `edge_ke`, `dt = 1/300 s`, `gravity = 9.81 m/s^2`, `body_contact_radius = 0.002 m`, `cloth_contact_radius = 0.002 m`.)*

---

## 4. `.dfg` Package Layout (Drapeform Garment Package)

A built garment in `assets/catalog-built/<garment_id>/` is a self-contained directory (or zipped `.dfg` archive):

```text
<garment_id>/
├── manifest.json            # Validated against @drapeform/schema (Zod) & drapeform_schema (Pydantic)
├── mesh.bin                 # Interleaved/chunked binary buffers (little-endian):
│                            #   positions_rest (f32x3), uv0 (f32x2), triangles (u32x3),
│                            #   edges (u32x2), hinges (u32x4), bending_weight (f32),
│                            #   stitches (u32x3 + f32 ratio), lra_tethers (u32x2 + f32 max_len),
│                            #   boundary_loops (u32[])
├── nedo_weights.fp16.bin    # Quantized FP16 NeDO LearnedOptimizer weights (113,574 params, 227,148 B, width=96, depth=1)
├── fallback_frames.bin      # Pre-baked WebGL2 pose/fixture vertex delta frames (float16)
├── preview.webp             # Static poster image for Theme App Block (LCP-safe)
└── garment.glb              # Optional standard glTF 2.0 export for static/AR preview
```

### Real-time WebGPU NeDO Budget (Track B)
- Vertex budget: **2,500 – 4,000 vertices** per garment SKU.
- Iteration budget: **10 – 20 NeDO steps per animation frame** (WGSL compute shaders: energy gradients for inertia, membrane, bending, stitch, body/cloth contact + Divide-and-Truncate DAT collision + LearnedOptimizer `width=96, depth=1` MLP + global scale controller).
- Silent fallback: If `navigator.gpu` is unavailable or adapter creation fails, `engine-webgpu` falls back to `WebGL2` rendering `fallback_frames.bin` + TSL/GLSL material shaders with zero user-facing errors.

---

## 5. Body Pack Format (`assets/bodies/<pack_id>/`)

- **Source Engine**: `naver/anny` (`>= 0.6.2`, Apache 2.0), WHO-calibrated single unified topology.
- **Manifest (`body-pack.json`)**: Validated against `BodyPackManifestSchema` (Zod & Pydantic).
- **Curated Diverse Slots** (6–8 slots): `xs_petite`, `s_athletic`, `m_balanced`, `l_hourglass`, `xl_curvy`, `2xl_plus`, `3xl_curvy` (each carrying ANNY phenotype vector, WHO anthropometric measurements in `m`/`cm`, resting mesh buffer ref, and collision BVH/sphere-tree ref).
- **ANNY Phenotypes & Local Changes (`v1.0.1`)**:
  - `anny_phenotype`: Strictly the 6 macro phenotype axes exposed by `anny >= 0.6.2` (`gender`, `age`, `muscle`, `weight`, `height`, `proportions` in `[0, 1]`).
  - `local_changes` *(optional)*: `Record<string, number>` (values in `[-1, 1]`) targeting `model.local_change_labels` from `anny.Anny(local_changes="default")` (e.g., `measure-bust-circ-incr`, `breast-point-incr`, `measure-waist-circ-incr`, `measure-hips-circ-incr`) for bust, waist, and hip refinements.
- **Tier-1 Browser Measurement MLP**: Compact browser weights mapping shopper slider inputs (height, bust, waist, hip, shape card) to ANNY phenotype parameters for instant body morphing.

---

## 6. Monorepo & Track Boundaries

```text
drapeform/
├── ARCHITECTURE.md               # This frozen contract (Track 0)
├── package.json                  # pnpm workspace root
├── pnpm-workspace.yaml
├── packages/
│   ├── schema/                   # Track 0: Frozen Zod (TS) + Pydantic v2 (Py) contracts & golden fixtures
│   ├── factory-python/           # Track A: Pattern-to-NeDO builder, ANNY body exporter, CUDA baker, POD API indexer
│   ├── engine-webgpu/            # Track B: WebGPU WGSL NeDO solver, TSL fabric shaders, Studio fixtures, WebGL2 fallback
│   └── shopify-app/              # Track C: Remix/React Router Shopify App (Internal + Public), Printful/Printify OAuth, Theme App Extension
├── assets/
│   ├── templates-raw/            # Raw POD printfile guidelines (Printful PNG/PSD/PDF)
│   ├── bodies/                   # Built ANNY body packs & Tier-1 MLP weights
│   └── catalog-built/            # Built .dfg garment packages
└── tests/
    ├── physics-bench/            # NeDO CUDA vs WebGPU parity & energy convergence tests
    ├── visual-qa/                # Playwright WebGPU/WebGL2 visual & Lighthouse QA
    └── shopify-e2e/              # Shopify App OAuth, GraphQL, GDPR webhook & Theme Block E2E
```

### Track Ownership Rules
1. **Track A (`factory-python`)** produces `.dfg` packages and Body Packs conforming strictly to `drapeform_schema`. It never couples to Shopify UI or browser DOM APIs.
2. **Track B (`engine-webgpu`)** consumes `.dfg` and Body Packs validated by `@drapeform/schema`. It exports a framework-agnostic TypeScript/WebGPU studio API (`Ghost Mannequin`, `ANNY Body`, `Sunlit Clothesline`, `Brushed Brass Resort Hanger`) + WebGL2 fallback.
3. **Track C (`shopify-app`)** mounts `engine-webgpu` inside the Theme App Extension & App Admin, manages POD OAuth + GraphQL Admin sync, and enforces Shopify 2026 compliance.

---

## 7. Shopify 2026 Compliance Checklist (Track C)

- [ ] **GraphQL Admin API Only**: Zero REST Admin API calls; pinned GraphQL API version (`2026-01` or latest stable).
- [ ] **Dual Dev Dashboard Targets**: Single codebase supporting `"Drapeform Internal"` (Custom distribution) and `"Drapeform"` (Public App Store distribution) via environment/TOML target config.
- [ ] **Theme App Extension Performance**: Render static `preview.webp` poster first; lazy-load WebGPU/WebGL2 bundle on interaction or viewport idle; **Lighthouse performance score drop < 10 points**.
- [ ] **Expiring Offline Tokens**: Token exchange & refresh flow implemented per Shopify 2026 expiring offline access token spec.
- [ ] **Shopify Billing API**: GraphQL `appSubscriptionCreate` / `appUsageRecordCreate` gating for Public distribution.
- [ ] **Mandatory GDPR / Privacy Webhooks**: HMAC-verified handlers for `customers/data_request`, `customers/redact`, and `shop/redact`.
- [ ] **Declared `allowed_sources` in `shopify.app.toml`**: Explicit CSP / app proxy / CDN origin allowlist declared in `shopify.app.toml`.

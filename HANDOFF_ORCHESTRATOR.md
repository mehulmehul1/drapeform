# Drapeform — Full Handoff to Main Orchestrator Agent

**From:** SubQ (data-foundation / catalog ingest workstream)
**Date:** 2026-12-12
**Repo:** `github.com/mehulmehul1/drapeform` (PRIVATE, sole branch `main`)
**Roots:**
- Foundation repo (git): `PROJECTS\drapeform-foundation\`
- Printful catalog downloads (not git): `PROJECTS\drapeform-catalog\`
- Printify catalog downloads (not git): `PROJECTS\drapeform-catalog-printify\`
- Own-store templates (not git, untouched): `PROJECTS\pussydukaan\printfiles\`

---

## 1. Starting point & clean slate (2026-12-12)

Inherited state: a sprawling multi-branch/multi-worktree drapeform repo (master + feat/track-a/b/d/e/f + engine-stages + a Devin branch), with earlier-session work (schema v1.1.0, bikini builders v2.0–v2.2, catalog harvest, CUDA bake setup).

Mehul ordered a clean slate: **keep only the data foundation, delete everything else.**

### Preserved (to `drapeform-foundation\`, verified after copy)
- `catalog-index\` — `catalog-master.json` (599 Printful products: 163 DTG / 183 AOP / 134 soft / 119 rigid; 238 template-matched), `local-templates-index.json` (22 local garments, panel dims/DPI/SHA/islands), `fabric-presets.json` (83 clusters → 9 archetypes), snapshots, manual overrides (7), seam QA.
- `bodies\anny-female-who-v1\` — 7 ANNY slots (mesh+bvh bins), girth table, measurement MLP, vertex AO.
- `weights\` — NeDO 2026-12-05 fp32+fp16+manifest.
- `templates-raw\...\clean-masks\` — bikini clean silhouette masks + manifest.
- `PRESERVED.md` — provenance (source commits track-d `b9b3656`, master `959f0eb`).
- `pussydukaan\printfiles\` left in place untouched (337 files, 452,445,512 B).

### Deleted
- All 6 local worktrees (`drapeform`, `drapeform-track-d`, `drapeform-engine-stages`, `drapeform-nedo-core`, `drapeform-track-e`, `drapeform-track-f`) — all code, branches, untracked builds/bakes.
- GitHub: `gh repo delete` blocked (403, token lacks `delete_repo` scope) → instead deleted all 7 old remote branches + old `master`, force-pushed foundation commit `de112a3` as sole branch `main`, set default branch to `main`, updated description. Repo remains PRIVATE.
- **Old code is not recoverable from GitHub anymore** (history replaced; objects unreachable). Local clones were deleted in the same wipe.

### Not deleted (deliberate)
- GitHub repo shell/name/settings (needs `delete_repo` scope grant + `gh repo delete`).
- WSL caches: `~/.cache/drapeform/` venvs (incl. CUDA torch/triton factory venv) + wheel cache.

### Own-store marking (Mehul's instruction)
- `pussydukaan\printfiles\` = Mehul's **own store** templates (22 garments). Marked in `printfiles\OWN_STORE_README.md` and machine-readably in `catalog-index\store-ownership.json` (committed `85d4685`).
- Drapeform Studio catalog downloads go to separate roots (`drapeform-catalog\`, `drapeform-catalog-printify\`). The one jersey test download initially placed in `printfiles\` was **moved out** to `drapeform-catalog\Boxy_Jersey_customer_templates\` to keep the marking clean.

---

## 2. Printful guideline templates — browser discovery + bulk download

### How (discovery chain)
1. Public Printful Catalog API v2 has **no guideline/template-zip endpoint** (9 ops: products, variants, prices, availability, categories, sizes, images, mockup-styles/templates). Product Templates API = user's own saved templates, not blanks.
2. Dashboard product pages (`/dashboard/custom/...#guidelines`) are powered by an **internal logged-in GraphQL**: `POST /graphql?getGuidelinesAndTemplates`, variables = `{"productId": <id>}` only. Response: `data.singleProducts.singleProduct.guidelinesAndTemplates[].templates[].downloadUrl` → public S3 zips at `printful.s3-accelerate.amazonaws.com/upload/guideline/*.zip` (downloadable unauthenticated once URL known).
3. Driving your logged-in Comet browser via CDP websocket (`ws://127.0.0.1:9222/devtools/browser/<guid>`; Comet 404s HTTP `/json/*` paths but the browser websocket works; **restart Comet launched with `--remote-debugging-port=9222` fixes `/json/version` and changes the GUID — always re-read it**). Tab-suspender extension suspends idle Printful tabs — use fresh/un-suspended targets in a separate window.
4. Clicking the "File guidelines" tab is flaky (Vue hydration races, smooth-scroll shifts, two same-text elements: small Technique-side link scrolls, bottom tab activates). **Solution: capture the GraphQL payload once (Network postData on a fresh tab), then replay it per productId in page context — no clicks.** Replay template saved during the session (`pf_gql_template.json`, 961 B).

### Bulk execution
- Script: `cdp_bulk3.mjs` (Node + CDP + tar). Per product: replay GraphQL → unique downloadUrls → download zip(s) → untar into `drapeform-catalog\<zip-stem>\` (excluding `__MACOSX`) → per-product `manifest.json` (status, techniques, urls, folders, files, bytes), resumable.
- Filename fixes along the way: URL-decode stems, sanitize Windows-illegal `"` quotes, URL-encode spaces/`+` with retry candidates (one 403 cured this way), retry pass for quota/encoding failures.
- **Result: 598/598 numeric products downloaded** (4445 files, 8,794,563,622 B, 554 guideline folders + `_api`). The 599th catalog record (`high-waisted-bikini`, slug id — our built bikini) is the sole no-zip; its templates already exist in own-store `printfiles`. AOP 182 and DTG/soft/rigid 416 were run as separate batches with the same runner.
- Zips verified: pajama zip contents byte-match the corresponding own-store folder (PDF 24,152,839 B) — `printfiles` folders are exactly these guideline zips unzipped.

---

## 3. Printful API bulk — sizes, charts, images

- Auth: token from `Downloads\printfulapi.txt`, read in-process only (never printed/logged/committed).
- Endpoints proven:
  - `GET /v2/catalog-products/{id}/sizes` → `size_tables[]`: `measure_yourself` (body) + `product_measure` (flat A/B/C/D…), each with `unit`, per-size values, **`image_url` diagram** (CDN), `image_description`. This is the Image-1-style chart, via API — no scraping.
  - `GET /v2/catalog-products/{id}?selling_region_name=worldwide` → 200 (mandatory param; `US`/`us` 400 "Invalid Selling Region specified"). Fields: image, sizes, colors, techniques, placements, description. **No structured GSM field in v2.**
  - `GET /v2/catalog-products/{id}/images` → per-variant placement template images + flat/ghost/on-model photos.
- Script `pf_bulk_api.mjs`: paced (~650 ms/call, under 120/min), resumable manifest `_api\manifest.json`.
- **Result: 598/598 done.** 450 products have size tables (407 product-measure, 348 body-measure); 148 genuinely have no size guide (placemats, patches, coloring books… — first pass counted them failed (147), patched to record `no_size_guide` stub + continue, retry passed). Files in `drapeform-catalog\_api\`: sizes 598, products 598, images-json 598 (225 MB), size-images 687, product-images 598, template-images 1090 (deduped by URL hash). Full photo sets from `/images` were **not** downloaded — URLs preserved in saved JSON.

---

## 4. Extraction layer — Scripts 1 & 2 (AOP, per Mehul's confirmed plan)

Location: `drapeform-catalog\catalog-extracted\scripts\` (patched from the plan Mehul pasted; originals not kept).

### Script 1 — `01_fetch_printful_specs.py` → `catalog-extracted\specs\`
Patches vs plan: reads `external_id` (plan looked for `id` fields that don't exist in catalog-master → would skip everything); product call uses `?selling_region_name=worldwide`; prefers `_api\` cache JSON, live API only as fallback.
Output: 182/182 `product_spec.json` (cm-normalized product + body measurements, fabric profile parsed from description: composition %, GSM, spandex, lined).
Numbers: 158 with product charts, 148 with body charts, GSM parsed 144 (38 archetype defaults), lined 47.

### Script 2 — `02_extract_templates.py` → `catalog-extracted\templates\`
Patches vs plan: **manifest-driven** (plan assumed 182 top-level SKU folders; reality is 555 zip-stem folders with packs shared across products — input now from `drapeform-catalog\manifest.json` product→folders), PNG-first mask sourcing (PSD only fills gaps), `--inspect-only` inventory, `--samples` force mode, resumable per-SKU manifests.
Inventory (182 AOP SKUs): PSD in 178, PNG 176, PDF 115, AI 40, nested zip 8.
**Mask engineering (the hard part):** Printful templates use two alpha conventions — (a) opaque black garment on transparent ground, (b) transparent garment hole on opaque black surround. v1 corner-alpha logic → both-wrong (solid black / empty); v2 luminance largest-component → 100% fill on convention (b). Final: alpha-polarity selected by corner alpha → largest component → hole-fill, with border-frame exclusion (all-edges-touching thin frames rejected) + morphological-closing fallback for open line-art (teddy 805). Visually verified: bikini top (deep-V/straps/underbust), jersey front panel silhouettes correct. Known residue: guide-text pixels leave small white notches at mask edges (cleanup belongs to Script 3).
**Vector layers:** PyMuPDF drawings from PDF/AI classified into `bleed_outline / safe_print_area / internal_seams / fold_lines` → per-panel `.svg`. Result: 285 SVG files, 116 SKUs; non-empty: safe-area 147 files/371 paths, internal-seams 261/4204, fold-lines 130/917, **bleed_outline 0** (classifier gap on tall multi-panel guideline sheets), 24 empty SVGs.
**Final extraction numbers:** 182/182 SKUs with ≥1 clean panel, 984 clean panels, needs_review [], PNG-mask SKUs 174, PSD-mask SKUs 9, vector-SVG SKUs 116. Archetypes: crewneck_tee_top 55, unclassified_aop 31, leggings_pants 23, hoodie_sweatshirt 20, shorts_swim_trunks 14, dress_skirt 10, bikini_two_piece 9, sports_bra_crop 6, button_up_shirt_pajama 6, jacket_bomber_windbreaker 5, one_piece_swimsuit 3.
Report: `catalog-extracted\extraction_report.json` (regenerated from per-SKU manifests after a sample-mode overwrite incident).

### Deps
WSL factory venv (`~/.cache/drapeform/venv-factory-python`): PyMuPDF 2.2 (pre-existing), psd-tools 1.28 (installed this session), pillow/numpy/requests present; shapely skipped (unused). Pure CPU.

---

## 5. Printify replication (in progress at handoff)

- Auth: token from `Downloads\printifyapi.txt`, in-process only. ⚠️ **Mehul pasted this token in chat — recommend rotation + move to `.secrets\printify-api-token`.** Printful token likewise still in Downloads as plain text.
- API mapping (proven by tests):
  - Catalog = **blueprints (3,123) × print providers**, not flat products. List: `GET /v1/catalog/blueprints.json` (one call, 5.6 MB).
  - Detail `/v1/catalog/blueprints/{id}.json`: title/description/brand/model/images/tags/features/care — **no print areas, no template URLs**.
  - `GET /v1/catalog/blueprints/{id}/size_guide.json`: `{sizes[], types:[{name, units:"length", ranges:[{from,to}]}]}` — product measurements only, **no body charts, no diagram image**, values in tenths of mm, mostly `from`-only.
  - Providers `/print_providers.json` per blueprint; variants per provider `/print_providers/{pid}/variants.json`: `{title, options{color,size}, placeholders:[{position, decoration_method, width, height}]}` — print-area pixel dims, **provider-specific** (verified: same variant differs across providers).
  - Blueprint images = on-model mockup PNGs (~4.6 MB, verified visually), not blank templates. **Printify has no guideline-zip/PSD/PNG template files via API** — Script 2-style extraction has no source files; dashboard template investigation was not done.
- Bulk script `printify_bulk.mjs` → `PROJECTS\drapeform-catalog-printify\_api\` (`details/`, `size-guides/`, `providers/`, `variants/<bp>_<provider>.json`, first mockup per blueprint deduped by URL hash into `images/`, SVG icons deduped into `icons/`), resumable per-stage manifest, paced 650 ms under the 100/min limit (429 retry with backoff).
- **Status at handoff:** pilot 3/3 clean. Full run was killed by a server restart at 2,309/3,123 done, then relaunched (resumes by stage) and reached **2,689 done + 1 partial of 3,123** (`manifest.json` updated_at 2026-12-12T07:01:31Z; details 2,317 files at last count). Completion + failure-retry + registry update still pending — check `manifest.json` counts before reporting final.

---

## 6. What was NOT done (explicit)

1. **Script 3 (`garment-blueprint.json` generation)** — designed as next step (specs + templates → blueprints → Studio catalog load), not started. Awaiting Mehul's go.
2. **PSD→SVG vector extraction** — PSDs contributed raster masks only (9 SKUs). SVG layers come from PDF/AI drawings only. A contour-trace Script 2b (composite garment-only vs guide-only → traced SVG) was proposed verbally, not built.
3. **`bleed_outline` layer** — 0 files classified as bleed (classifier gap). Masks carry the silhouette; bleed outline as vector remains unextracted.
4. **Mask guide-notch cleanup** — guide text pixels leave small holes/notches in mask edges; morphological cleanup belongs to Script 3.
5. **Extraction beyond AOP** — Script 2 ran AOP-only (182) per confirmed plan. DTG/soft/rigid guideline files are downloaded (598/598) but not extracted to masks/SVGs.
6. **Printful `/images` full photo sets** — JSON saved for all 598; only template-placement images (deduped) + 1 main product image per product downloaded. Flat/ghost/on-model photos remain URL-only.
7. **Printify completion** — bulk resume still finishing (see §5); no Printify template files exist to extract; no Printify browser-dashboard template investigation; Printify variants for *all* providers is the long tail (resumable script handles it).
8. **Structured GSM** — Printful v2 has none; GSM values are parsed from description text (144/182 AOP) or archetype defaults (38) — estimates, flagged `gsm_source` per spec.
9. **GitHub repo shell deletion** — blocked by missing `delete_repo` scope; branch/content purge is complete, repo name/settings remain.
10. **Token rotation/hygiene** — Printify token was pasted in chat (rotate recommended); Printful token still plain-text in Downloads. Neither token was ever committed (secret scans clean before every push).
11. **Any Drapeform Studio code** — clean slate = data only. No engine/schema/app code was rebuilt; old code was deleted locally *and* purged from GitHub (unrecoverable from remote).

## 7. Key paths cheat-sheet

| What | Where |
|---|---|
| Foundation (git `main`) | `PROJECTS\drapeform-foundation\` — `catalog-index/`, `bodies/`, `weights/`, `PRESERVED.md`, `HANDOFF_ORCHESTRATOR.md` |
| Own-store templates | `PROJECTS\pussydukaan\printfiles\` (+ `OWN_STORE_README.md`) |
| Printful guideline downloads | `PROJECTS\drapeform-catalog\<zip-stem>\` + `manifest.json` |
| Printful API dumps | `drapeform-catalog\_api\{sizes,products,images-json,size-images,product-images,template-images}\` + `_api\manifest.json` |
| Extraction outputs | `drapeform-catalog\catalog-extracted\{specs,templates,scripts}\` + `extraction_report.json` |
| Printify dumps | `PROJECTS\drapeform-catalog-printify\_api\{details,size-guides,providers,variants,images,icons}\` + `manifest.json` |
| Ownership registry | `drapeform-foundation\catalog-index\store-ownership.json` |
| Bulk/extract scripts | Session Temp (`AppData\Local\Temp\opencode\cdp_bulk3.mjs`, `pf_bulk_api.mjs`, `printify_bulk.mjs`) + patched 01/02 in `catalog-extracted\scripts\` |
| Tokens (never commit) | `Downloads\printfulapi.txt`, `Downloads\printifyapi.txt` |

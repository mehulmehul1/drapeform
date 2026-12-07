import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import {
  DfgManifestSchema,
  type FabricPresetId,
  type FixtureMode,
  type SizeCode,
} from "@drapeform/schema";
import { resolveWorkspaceRoot } from "../../config/distribution.js";
import type {
  CustomPngValidation,
  CustomUploadResult,
  DfgCatalogEntry,
  DrapeformViewerPayload,
  PodCatalogProduct,
  SkuMatchResult,
} from "./types.js";

const PNG_MAGIC = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;

export const ALL_BODY_SLOTS = [
  "xs_petite",
  "s_athletic",
  "m_balanced",
  "l_hourglass",
  "xl_curvy",
  "2xl_plus",
  "3xl_curvy",
] as const;

export const ALL_FIXTURE_MODES: FixtureMode[] = [
  "ghost_mannequin",
  "anny_body",
  "clothesline",
  "brass_hanger",
];

export const SWIMWEAR_FABRIC_PRESETS: FabricPresetId[] = [
  "eu_rpet_230",
  "us_poly_290",
];

const KNOWN_CATALOG_ALIASES: Record<string, string[]> = {
  "printful-high-waisted-bikini": [
    "298",
    "PF-AOP-HW-BIKINI-SET",
    "printful-aop-high-waisted-bikini",
    "high-waisted-bikini",
    "bikini_high_waist",
    "high_waisted_bikini_set",
    "PF-298",
  ],
};

export function resolveCatalogBuiltDir(workspaceRoot?: string): string {
  const root = resolveWorkspaceRoot(workspaceRoot);
  return resolve(root, "assets/catalog-built");
}

export function loadBuiltDfgCatalog(workspaceRoot?: string): DfgCatalogEntry[] {
  const catalogDir = resolveCatalogBuiltDir(workspaceRoot);
  if (!existsSync(catalogDir)) {
    throw new Error(`Built DFG catalog directory not found at ${catalogDir}`);
  }

  const entries: DfgCatalogEntry[] = [];
  for (const dirent of readdirSync(catalogDir, { withFileTypes: true })) {
    if (!dirent.isDirectory()) continue;
    const assetDir = resolve(catalogDir, dirent.name);
    const manifestPath = resolve(assetDir, "manifest.json");
    if (!existsSync(manifestPath)) continue;

    const raw = JSON.parse(readFileSync(manifestPath, "utf8")) as unknown;
    const manifest = DfgManifestSchema.parse(raw);
    const aliases = Array.from(
      new Set([
        manifest.garment_id,
        manifest.pod.sku,
        manifest.pod.product_id,
        manifest.pod.archetype,
        ...(KNOWN_CATALOG_ALIASES[manifest.garment_id] ?? []),
      ]),
    );

    entries.push({
      garmentId: manifest.garment_id,
      manifestPath,
      assetDir,
      manifest,
      aliases,
    });
  }

  if (entries.length === 0) {
    throw new Error(`No valid .dfg manifests found under ${catalogDir}`);
  }

  return entries;
}

export function buildViewerPayloadFromEntry(options: {
  entry: DfgCatalogEntry;
  product?: PodCatalogProduct;
  assetBaseUrl?: string;
  source?: "pod_sync" | "direct_png_upload";
  overrideFrontUrl?: string;
  overrideBackUrl?: string;
  fabricPreset?: FabricPresetId;
}): DrapeformViewerPayload {
  const baseUrl = (options.assetBaseUrl ?? "/apps/drapeform").replace(/\/+$/, "");
  const garmentId = options.entry.garmentId;
  const manifest = options.entry.manifest;

  const placements = options.product?.placements ?? [];
  const frontPlacement =
    placements.find((p) => p.placement === "top_front") ??
    placements.find((p) => p.placement.includes("front"));
  const backPlacement =
    placements.find((p) => p.placement === "top_back") ??
    placements.find((p) => p.placement.includes("back"));

  const availablePresets: FabricPresetId[] =
    manifest.fabric.preset_id === "dtg_cotton_180"
      ? ["dtg_cotton_180"]
      : SWIMWEAR_FABRIC_PRESETS;

  const activePreset =
    options.fabricPreset && availablePresets.includes(options.fabricPreset)
      ? options.fabricPreset
      : manifest.fabric.preset_id;

  return {
    schema_version: "1.0.1",
    source: options.source ?? "pod_sync",
    garment_id: garmentId,
    dfg_manifest_url: `${baseUrl}/assets/${garmentId}/manifest.json`,
    mesh_bin_url: `${baseUrl}/assets/${garmentId}/${manifest.buffers.mesh_bin_uri}`,
    weights_fp16_url: `${baseUrl}/weights/${manifest.nedo.weights_ref.split("/").pop()}`,
    poster_webp_url: `${baseUrl}/assets/${garmentId}/${manifest.fallback_cache.poster_webp_uri}`,
    engine_bundle_url: `${baseUrl}/engine/drapeform-engine.js`,
    pod: {
      provider: options.product?.provider ?? manifest.pod.provider,
      sku: options.product?.sku ?? manifest.pod.sku,
      catalog_product_id:
        options.product?.catalogProductId ?? manifest.pod.product_id,
      store_product_id:
        options.product?.storeProductId ?? manifest.pod.product_id,
      archetype: options.product?.archetype ?? manifest.pod.archetype,
    },
    print_maps: {
      front_url: options.overrideFrontUrl ?? frontPlacement?.imageUrl ?? null,
      back_url: options.overrideBackUrl ?? backPlacement?.imageUrl ?? null,
      placements,
    },
    fabric: {
      active_preset: activePreset,
      available_presets: availablePresets,
    },
    fixtures: {
      default_mode: "ghost_mannequin",
      supported_modes: ALL_FIXTURE_MODES,
      fallback_cache_modes: manifest.fallback_cache.supported_modes,
    },
    body_slots: {
      default_slot: "m_balanced",
      available_slots: [...ALL_BODY_SLOTS],
    },
    sizes: manifest.pod.sizes as SizeCode[],
    generated_at: new Date().toISOString(),
  };
}

export function matchPodProductToDfg(
  product: PodCatalogProduct,
  options: {
    catalog?: DfgCatalogEntry[];
    workspaceRoot?: string;
    assetBaseUrl?: string;
  } = {},
): SkuMatchResult {
  const startedAt = performance.now();
  const catalog = options.catalog ?? loadBuiltDfgCatalog(options.workspaceRoot);

  const norm = (val: string) => val.trim().toLowerCase();
  const targetSku = norm(product.sku);
  const targetCatalogId = norm(product.catalogProductId);
  const targetArchetype = norm(product.archetype);

  let matchedEntry: DfgCatalogEntry | undefined;
  let matchStrategy: SkuMatchResult["matchStrategy"] = "fallback";
  let confidence = 0.5;

  for (const entry of catalog) {
    const aliasSet = new Set(entry.aliases.map(norm));
    if (aliasSet.has(targetSku)) {
      matchedEntry = entry;
      matchStrategy = "sku";
      confidence = 1.0;
      break;
    }
    if (aliasSet.has(targetCatalogId)) {
      matchedEntry = entry;
      matchStrategy = "catalog_product_id";
      confidence = 0.98;
      break;
    }
    if (aliasSet.has(targetArchetype)) {
      matchedEntry = entry;
      matchStrategy = "archetype";
      confidence = 0.92;
      break;
    }
  }

  const matched = Boolean(matchedEntry);
  const entry = matchedEntry ?? catalog[0]!;
  const payload = buildViewerPayloadFromEntry({
    entry,
    product,
    assetBaseUrl: options.assetBaseUrl,
    source: "pod_sync",
  });

  return {
    matched,
    matchStrategy,
    confidence,
    entry,
    payload,
    elapsedMs: Number((performance.now() - startedAt).toFixed(2)),
  };
}

export function validatePngBuffer(bytes: Buffer): CustomPngValidation {
  if (bytes.length < 24) {
    return {
      valid: false,
      width: 0,
      height: 0,
      byteLength: bytes.length,
      bitDepth: 0,
      colorType: 0,
      sha256: "",
      error: "File is too small to be a valid PNG",
    };
  }
  if (bytes.length > MAX_UPLOAD_BYTES) {
    return {
      valid: false,
      width: 0,
      height: 0,
      byteLength: bytes.length,
      bitDepth: 0,
      colorType: 0,
      sha256: "",
      error: `PNG exceeds maximum allowed upload size (${MAX_UPLOAD_BYTES} bytes)`,
    };
  }
  if (!bytes.subarray(0, 8).equals(PNG_MAGIC)) {
    return {
      valid: false,
      width: 0,
      height: 0,
      byteLength: bytes.length,
      bitDepth: 0,
      colorType: 0,
      sha256: "",
      error: "Invalid PNG magic header; only PNG files are accepted for UV print fallback",
    };
  }
  const chunkType = bytes.subarray(12, 16).toString("ascii");
  if (chunkType !== "IHDR") {
    return {
      valid: false,
      width: 0,
      height: 0,
      byteLength: bytes.length,
      bitDepth: 0,
      colorType: 0,
      sha256: "",
      error: "Missing PNG IHDR header chunk",
    };
  }

  const width = bytes.readUInt32BE(16);
  const height = bytes.readUInt32BE(20);
  const bitDepth = bytes[24] ?? 8;
  const colorType = bytes[25] ?? 6;
  if (width <= 0 || height <= 0) {
    return {
      valid: false,
      width,
      height,
      byteLength: bytes.length,
      bitDepth,
      colorType,
      sha256: "",
      error: "PNG width and height must be positive",
    };
  }

  const sha256 = createHash("sha256").update(bytes).digest("hex");
  return {
    valid: true,
    width,
    height,
    byteLength: bytes.length,
    bitDepth,
    colorType,
    sha256,
  };
}

export function processDirectPngUpload(options: {
  filename: string;
  bytes: Buffer;
  garmentId?: string;
  fabricPreset?: FabricPresetId;
  workspaceRoot?: string;
  assetBaseUrl?: string;
  catalog?: DfgCatalogEntry[];
}): CustomUploadResult {
  const startedAt = performance.now();
  const validation = validatePngBuffer(options.bytes);
  if (!validation.valid) {
    throw new Error(validation.error ?? "Invalid PNG upload");
  }

  const catalog = options.catalog ?? loadBuiltDfgCatalog(options.workspaceRoot);
  const entry =
    (options.garmentId
      ? catalog.find((e) => e.garmentId === options.garmentId)
      : undefined) ?? catalog[0]!;

  const baseUrl = (options.assetBaseUrl ?? "/apps/drapeform").replace(/\/+$/, "");
  const uploadId = `upl_${validation.sha256.slice(0, 16)}`;
  const assetUrl = `${baseUrl}/uploads/${uploadId}/${encodeURIComponent(options.filename)}`;

  const payload = buildViewerPayloadFromEntry({
    entry,
    assetBaseUrl: baseUrl,
    source: "direct_png_upload",
    overrideFrontUrl: assetUrl,
    overrideBackUrl: assetUrl,
    fabricPreset: options.fabricPreset,
  });

  return {
    uploadId,
    filename: options.filename,
    validation,
    dataUrlOrAssetUrl: assetUrl,
    payload,
    elapsedMs: Number((performance.now() - startedAt).toFixed(2)),
  };
}

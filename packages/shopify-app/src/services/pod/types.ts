import type {
  DfgManifest,
  FabricPresetId,
  FixtureMode,
  PodProvider,
  SizeCode,
} from "@drapeform/schema";

export type PodAdapterMode = "live" | "fixture";

export interface PodPrintPlacement {
  placement: string;
  imageUrl: string;
  widthPx: number;
  heightPx: number;
  dpi: number;
}

export interface PodProductVariant {
  variantId: string;
  sku: string;
  size: SizeCode;
  colorName?: string;
}

export interface PodCatalogProduct {
  provider: PodProvider;
  catalogProductId: string;
  storeProductId: string;
  sku: string;
  title: string;
  archetype: string;
  productType: string;
  placements: PodPrintPlacement[];
  variants: PodProductVariant[];
  sourceMode: PodAdapterMode;
}

export interface DrapeformViewerPayload {
  schema_version: "1.0.1";
  source: "pod_sync" | "direct_png_upload";
  garment_id: string;
  dfg_manifest_url: string;
  mesh_bin_url: string;
  weights_fp16_url: string;
  poster_webp_url: string;
  engine_bundle_url: string;
  pod: {
    provider: PodProvider;
    sku: string;
    catalog_product_id: string;
    store_product_id: string;
    archetype: string;
  };
  print_maps: {
    front_url: string | null;
    back_url: string | null;
    placements: PodPrintPlacement[];
  };
  fabric: {
    active_preset: FabricPresetId;
    available_presets: FabricPresetId[];
  };
  fixtures: {
    default_mode: FixtureMode;
    supported_modes: FixtureMode[];
    fallback_cache_modes: FixtureMode[];
  };
  body_slots: {
    default_slot:
      | "xs_petite"
      | "s_athletic"
      | "m_balanced"
      | "l_hourglass"
      | "xl_curvy"
      | "2xl_plus"
      | "3xl_curvy";
    available_slots: Array<
      | "xs_petite"
      | "s_athletic"
      | "m_balanced"
      | "l_hourglass"
      | "xl_curvy"
      | "2xl_plus"
      | "3xl_curvy"
    >;
  };
  sizes: SizeCode[];
  generated_at: string;
}

export interface DfgCatalogEntry {
  garmentId: string;
  manifestPath: string;
  assetDir: string;
  manifest: DfgManifest;
  aliases: string[];
}

export interface SkuMatchResult {
  matched: boolean;
  matchStrategy: "sku" | "catalog_product_id" | "archetype" | "fallback";
  confidence: number;
  entry: DfgCatalogEntry;
  payload: DrapeformViewerPayload;
  elapsedMs: number;
}

export interface CustomPngValidation {
  valid: boolean;
  width: number;
  height: number;
  byteLength: number;
  bitDepth: number;
  colorType: number;
  sha256: string;
  error?: string;
}

export interface CustomUploadResult {
  uploadId: string;
  filename: string;
  validation: CustomPngValidation;
  dataUrlOrAssetUrl: string;
  payload: DrapeformViewerPayload;
  elapsedMs: number;
}

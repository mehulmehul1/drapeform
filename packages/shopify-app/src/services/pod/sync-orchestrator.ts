import type { FabricPresetId, PodProvider } from "@drapeform/schema";
import {
  ShopifyGraphqlClient,
  type MetafieldWriteResult,
} from "../../shopify/graphql-client.js";
import type { ShopProductRegistry } from "../../shopify/webhooks.js";
import { PrintfulAdapter } from "./printful-adapter.js";
import { PrintifyAdapter } from "./printify-adapter.js";
import {
  matchPodProductToDfg,
  processDirectPngUpload,
} from "./sku-matcher.js";
import type {
  CustomUploadResult,
  DrapeformViewerPayload,
  PodCatalogProduct,
  SkuMatchResult,
} from "./types.js";

export interface SyncedProductRecord {
  shop: string;
  productGid: string;
  numericProductId: string;
  provider: PodProvider;
  payload: DrapeformViewerPayload;
  metafieldWrite: MetafieldWriteResult;
  syncedAt: string;
}

export class InMemoryShopProductRegistry implements ShopProductRegistry {
  private readonly records = new Map<string, SyncedProductRecord>();
  private readonly uploads = new Map<
    string,
    { filename: string; bytes: Buffer; contentType: string }
  >();

  put(record: SyncedProductRecord): void {
    this.records.set(`${record.shop}::${record.numericProductId}`, record);
  }

  get(shop: string, productIdOrGid: string): SyncedProductRecord | undefined {
    const numericId = extractNumericProductId(productIdOrGid);
    return this.records.get(`${shop}::${numericId}`);
  }

  getByNumericId(numericId: string): SyncedProductRecord | undefined {
    for (const record of this.records.values()) {
      if (record.numericProductId === numericId) return record;
    }
    return undefined;
  }

  listByShop(shop: string): SyncedProductRecord[] {
    return Array.from(this.records.values()).filter((r) => r.shop === shop);
  }

  deleteByShop(shop: string): number {
    let count = 0;
    for (const [key, value] of this.records.entries()) {
      if (value.shop === shop) {
        this.records.delete(key);
        count += 1;
      }
    }
    return count;
  }

  saveUpload(uploadId: string, filename: string, bytes: Buffer): void {
    this.uploads.set(uploadId, {
      filename,
      bytes,
      contentType: "image/png",
    });
  }

  getUpload(
    uploadId: string,
  ): { filename: string; bytes: Buffer; contentType: string } | undefined {
    return this.uploads.get(uploadId);
  }
}

export function extractNumericProductId(productIdOrGid: string): string {
  const parts = productIdOrGid.split("/");
  return parts[parts.length - 1] || productIdOrGid;
}

export function toProductGid(productIdOrGid: string): string {
  if (productIdOrGid.startsWith("gid://shopify/Product/")) {
    return productIdOrGid;
  }
  return `gid://shopify/Product/${productIdOrGid}`;
}

export interface SyncPodProductOptions {
  shop: string;
  provider?: PodProvider;
  shopifyProductId?: string;
  skuOverride?: string;
  assetBaseUrl?: string;
  workspaceRoot?: string;
  graphqlClient?: ShopifyGraphqlClient;
  registry?: InMemoryShopProductRegistry;
  fixtureMode?: boolean;
}

export interface SyncPodProductResult {
  product: PodCatalogProduct;
  match: SkuMatchResult;
  metafieldWrite: MetafieldWriteResult;
  record: SyncedProductRecord;
  totalElapsedMs: number;
}

export async function syncPodCatalogToShopify(
  options: SyncPodProductOptions,
): Promise<SyncPodProductResult> {
  const startedAt = performance.now();
  const provider = options.provider ?? "printful";
  const productGid = toProductGid(options.shopifyProductId ?? "9900298001");
  const numericProductId = extractNumericProductId(productGid);

  let products: PodCatalogProduct[];
  if (provider === "printify") {
    const adapter = new PrintifyAdapter({ fixtureMode: options.fixtureMode });
    products = await adapter.listStoreProducts();
  } else {
    const adapter = new PrintfulAdapter({ fixtureMode: options.fixtureMode });
    products = await adapter.listStoreProducts();
  }

  const chosen =
    (options.skuOverride
      ? products.find(
          (p) => p.sku.toLowerCase() === options.skuOverride!.toLowerCase(),
        )
      : undefined) ?? products[0];

  if (!chosen) {
    throw new Error(`No products returned from POD provider '${provider}'`);
  }

  const match = matchPodProductToDfg(chosen, {
    workspaceRoot: options.workspaceRoot,
    assetBaseUrl: options.assetBaseUrl,
  });

  const client =
    options.graphqlClient ??
    new ShopifyGraphqlClient({
      shop: options.shop,
      fixtureMode: options.fixtureMode,
    });

  await client.ensureDrapeformMetafieldDefinition();
  const metafieldWrite = await client.writeViewerPayloadMetafield(
    productGid,
    match.payload,
  );

  const record: SyncedProductRecord = {
    shop: options.shop,
    productGid,
    numericProductId,
    provider,
    payload: match.payload,
    metafieldWrite,
    syncedAt: new Date().toISOString(),
  };

  options.registry?.put(record);

  return {
    product: chosen,
    match,
    metafieldWrite,
    record,
    totalElapsedMs: Number((performance.now() - startedAt).toFixed(2)),
  };
}

export async function syncCustomPngFallbackToShopify(options: {
  shop: string;
  shopifyProductId?: string;
  filename: string;
  bytes: Buffer;
  garmentId?: string;
  fabricPreset?: FabricPresetId;
  assetBaseUrl?: string;
  workspaceRoot?: string;
  graphqlClient?: ShopifyGraphqlClient;
  registry?: InMemoryShopProductRegistry;
  fixtureMode?: boolean;
}): Promise<{
  upload: CustomUploadResult;
  metafieldWrite: MetafieldWriteResult;
  record: SyncedProductRecord;
}> {
  const productGid = toProductGid(options.shopifyProductId ?? "9900298001");
  const numericProductId = extractNumericProductId(productGid);

  const upload = processDirectPngUpload({
    filename: options.filename,
    bytes: options.bytes,
    garmentId: options.garmentId,
    fabricPreset: options.fabricPreset,
    workspaceRoot: options.workspaceRoot,
    assetBaseUrl: options.assetBaseUrl,
  });

  options.registry?.saveUpload(upload.uploadId, upload.filename, options.bytes);

  const client =
    options.graphqlClient ??
    new ShopifyGraphqlClient({
      shop: options.shop,
      fixtureMode: options.fixtureMode,
    });

  await client.ensureDrapeformMetafieldDefinition();
  const metafieldWrite = await client.writeViewerPayloadMetafield(
    productGid,
    upload.payload,
  );

  const record: SyncedProductRecord = {
    shop: options.shop,
    productGid,
    numericProductId,
    provider: "custom",
    payload: upload.payload,
    metafieldWrite,
    syncedAt: new Date().toISOString(),
  };

  options.registry?.put(record);

  return {
    upload,
    metafieldWrite,
    record,
  };
}

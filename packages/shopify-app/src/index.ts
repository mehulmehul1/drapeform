import {
  DfgManifestSchema,
  type DfgManifest,
  type PodProvider,
} from "@drapeform/schema";
import type { AppDistributionTarget } from "./config/distribution.js";

export * from "./config/distribution.js";
export * from "./shopify/graphql-client.js";
export * from "./shopify/session-storage.js";
export * from "./shopify/billing.js";
export * from "./shopify/webhooks.js";
export * from "./shopify/oauth.js";
export * from "./services/pod/types.js";
export * from "./services/pod/fixtures.js";
export * from "./services/pod/printful-adapter.js";
export * from "./services/pod/printify-adapter.js";
export * from "./services/pod/sku-matcher.js";
export * from "./services/pod/sync-orchestrator.js";
export * from "./server.js";

export interface ShopifyProductSyncPlan {
  target: AppDistributionTarget;
  shopifyProductGid: string;
  podProvider: PodProvider;
  garment: DfgManifest;
}

export function buildProductSyncPlan(
  target: AppDistributionTarget,
  shopifyProductGid: string,
  rawGarment: unknown,
): ShopifyProductSyncPlan {
  const garment = DfgManifestSchema.parse(rawGarment);
  return {
    target,
    shopifyProductGid,
    podProvider: garment.pod.provider,
    garment,
  };
}

import {
  DfgManifestSchema,
  type DfgManifest,
  type PodProvider,
} from "@drapeform/schema";

export type AppDistributionTarget = "internal" | "public";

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

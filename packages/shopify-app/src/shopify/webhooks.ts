import { createHmac, timingSafeEqual } from "node:crypto";
import type { DrapeformSessionStorage } from "./session-storage.js";

export type ShopifyWebhookTopic =
  | "customers/data_request"
  | "customers/redact"
  | "shop/redact"
  | "app/uninstalled"
  | "products/update"
  | "app_subscriptions/update";

export interface WebhookAuditEntry {
  receivedAt: string;
  topic: string;
  shop: string;
  hmacVerified: boolean;
  actionTaken: string;
  purgedSessionsCount: number;
  purgedProductMappingsCount: number;
}

export interface ShopProductRegistry {
  deleteByShop(shop: string): number;
}

export function computeShopifyWebhookHmac(
  rawBody: Buffer | string,
  secret: string,
): string {
  const bytes = typeof rawBody === "string" ? Buffer.from(rawBody, "utf8") : rawBody;
  return createHmac("sha256", secret).update(bytes).digest("base64");
}

export function verifyShopifyWebhookHmac(
  rawBody: Buffer | string,
  hmacHeader: string | null | undefined,
  secret: string,
): boolean {
  if (!hmacHeader || !secret) return false;
  const expected = computeShopifyWebhookHmac(rawBody, secret);
  const actualBuf = Buffer.from(hmacHeader.trim(), "utf8");
  const expectedBuf = Buffer.from(expected, "utf8");
  if (actualBuf.length !== expectedBuf.length) {
    return false;
  }
  return timingSafeEqual(actualBuf, expectedBuf);
}

export interface HandleWebhookInput {
  topic: string;
  shop: string;
  rawBody: Buffer | string;
  hmacHeader: string | null | undefined;
  secret: string;
  sessionStorage: DrapeformSessionStorage;
  productRegistry?: ShopProductRegistry;
  auditLog?: WebhookAuditEntry[];
}

export interface HandleWebhookResult {
  status: 200 | 400 | 401;
  ok: boolean;
  topic: string;
  shop: string;
  message: string;
  purgedSessionsCount: number;
  purgedProductMappingsCount: number;
}

export async function handleShopifyWebhook(
  input: HandleWebhookInput,
): Promise<HandleWebhookResult> {
  const normalizedTopic = normalizeWebhookTopic(input.topic);
  if (!verifyShopifyWebhookHmac(input.rawBody, input.hmacHeader, input.secret)) {
    return {
      status: 401,
      ok: false,
      topic: normalizedTopic,
      shop: input.shop,
      message: "Invalid or missing X-Shopify-Hmac-Sha256 signature",
      purgedSessionsCount: 0,
      purgedProductMappingsCount: 0,
    };
  }

  let payload: Record<string, unknown> = {};
  try {
    const rawStr =
      typeof input.rawBody === "string"
        ? input.rawBody
        : input.rawBody.toString("utf8");
    payload = rawStr.trim() ? (JSON.parse(rawStr) as Record<string, unknown>) : {};
  } catch {
    return {
      status: 400,
      ok: false,
      topic: normalizedTopic,
      shop: input.shop,
      message: "Webhook body is not valid JSON",
      purgedSessionsCount: 0,
      purgedProductMappingsCount: 0,
    };
  }

  const shopDomain =
    input.shop ||
    (typeof payload.shop_domain === "string" ? payload.shop_domain : "unknown");

  let purgedSessionsCount = 0;
  let purgedProductMappingsCount = 0;
  let actionTaken = "acknowledged";

  switch (normalizedTopic) {
    case "customers/data_request": {
      actionTaken =
        "confirmed_zero_customer_pii_stored;returned_garment_metadata_compliance_notice";
      break;
    }
    case "customers/redact": {
      actionTaken =
        "confirmed_zero_customer_pii_retained;redaction_complete";
      break;
    }
    case "shop/redact": {
      purgedSessionsCount = await input.sessionStorage.purgeShop(shopDomain);
      purgedProductMappingsCount = input.productRegistry
        ? input.productRegistry.deleteByShop(shopDomain)
        : 0;
      actionTaken = "purged_shop_sessions_and_product_mappings";
      break;
    }
    case "app/uninstalled": {
      purgedSessionsCount = await input.sessionStorage.purgeShop(shopDomain);
      actionTaken = "purged_shop_sessions_on_uninstall";
      break;
    }
    default: {
      actionTaken = `processed_${normalizedTopic.replace(/\//g, "_")}`;
      break;
    }
  }

  input.auditLog?.push({
    receivedAt: new Date().toISOString(),
    topic: normalizedTopic,
    shop: shopDomain,
    hmacVerified: true,
    actionTaken,
    purgedSessionsCount,
    purgedProductMappingsCount,
  });

  return {
    status: 200,
    ok: true,
    topic: normalizedTopic,
    shop: shopDomain,
    message: actionTaken,
    purgedSessionsCount,
    purgedProductMappingsCount,
  };
}

export function normalizeWebhookTopic(rawTopic: string): string {
  const cleaned = rawTopic.trim();
  if (cleaned.includes("/")) return cleaned.toLowerCase();
  return cleaned.toLowerCase().replace(/_/g, "/");
}

import { describe, expect, it, vi } from "vitest";
import { computeShopifyWebhookHmac } from "../shopify/webhooks.js";
import { sharedRegistry } from "../../app/registry.server.js";
import { action } from "../../app/routes/webhooks.shop.redact.js";

vi.mock("../../app/shopify.server.js", () => ({
  authenticate: {
    webhook: vi.fn(async () => ({
      shop: "privacy-framework.myshopify.com",
      topic: "shop/redact",
    })),
  },
  drapeformSessionStorage: {
    purgeShop: vi.fn(async () => 1),
  },
}));

describe("React Router GDPR webhook wiring", () => {
  it("passes the shared product registry to shop/redact purging", async () => {
    const shop = "privacy-framework.myshopify.com";
    process.env.SHOPIFY_API_SECRET = "framework-webhook-secret";
    sharedRegistry.put({
      shop,
      productGid: "gid://shopify/Product/9900298001",
      numericProductId: "9900298001",
      provider: "printful",
      payload: { garment_id: "printful-high-waisted-bikini" } as never,
      metafieldWrite: { mode: "skipped" } as never,
      syncedAt: new Date().toISOString(),
    });
    expect(sharedRegistry.listByShop(shop)).toHaveLength(1);

    const rawBody = JSON.stringify({ shop_domain: shop });
    const request = new Request("http://localhost/webhooks/shop/redact", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Shopify-Hmac-Sha256": computeShopifyWebhookHmac(rawBody, "framework-webhook-secret"),
      },
      body: rawBody,
    });
    const response = await action({ request } as never);
    expect(response.status).toBe(200);
    const body = await response.json() as { purgedProductMappingsCount: number };
    expect(body.purgedProductMappingsCount).toBe(1);
    expect(sharedRegistry.listByShop(shop)).toHaveLength(0);
  });
});

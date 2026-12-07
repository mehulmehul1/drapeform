import { mkdtempSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { Session } from "@shopify/shopify-api";
import {
  SHOPIFY_PINNED_API_VERSION,
  loadDistributionConfig,
  parseStaticEgressIps,
} from "../config/distribution.js";
import {
  createAppSubscription,
  getBillingPolicy,
  recordTryOnUsageCharge,
} from "../shopify/billing.js";
import {
  ShopifyGraphqlClient,
  ShopifyRestForbiddenError,
  assertGraphqlOnlyUrl,
} from "../shopify/graphql-client.js";
import {
  DrapeformSessionStorage,
  isSessionExpiringSoon,
  refreshExpiringOfflineSession,
} from "../shopify/session-storage.js";
import {
  computeShopifyOAuthHmac,
  createOAuthState,
  validateOAuthCallback,
} from "../shopify/oauth.js";
import {
  computeShopifyWebhookHmac,
  handleShopifyWebhook,
  verifyShopifyWebhookHmac,
} from "../shopify/webhooks.js";

describe("Shopify 2026 Compliance & Dual-Distribution Config", () => {
  it("validates both shopify.app.internal.toml and shopify.app.public.toml against 2026-01 schema", () => {
    const internal = loadDistributionConfig("internal");
    expect(internal.target).toBe("internal");
    expect(internal.apiVersion).toBe(SHOPIFY_PINNED_API_VERSION);
    expect(internal.billingRequired).toBe(false);
    expect(internal.toml.name).toBe("Drapeform Internal");
    expect(internal.allowedSources).toContain("https://cdn.drapeform.app");
    expect(internal.gdprComplianceTopics).toEqual(
      expect.arrayContaining([
        "customers/data_request",
        "customers/redact",
        "shop/redact",
      ]),
    );

    const publicCfg = loadDistributionConfig("public");
    expect(publicCfg.target).toBe("public");
    expect(publicCfg.apiVersion).toBe(SHOPIFY_PINNED_API_VERSION);
    expect(publicCfg.billingRequired).toBe(true);
    expect(publicCfg.toml.name).toBe("Drapeform");
    expect(publicCfg.staticEgress.required).toBe(true);
  });

  it("parses and validates static outbound IPv4/CIDR egress pools", () => {
    const parsed = parseStaticEgressIps("203.0.113.10/32, 198.51.100.24");
    expect(parsed.mode).toBe("configured");
    expect(parsed.configuredIps).toEqual(["203.0.113.10/32", "198.51.100.24"]);

    expect(() => parseStaticEgressIps("not-an-ip")).toThrow(/Invalid static egress IP/);
  });

  it("forbids REST Admin API URLs and pins GraphQL 2026-01", async () => {
    expect(() =>
      assertGraphqlOnlyUrl("https://shop.myshopify.com/admin/api/2026-01/products.json"),
    ).toThrow(ShopifyRestForbiddenError);

    expect(() =>
      assertGraphqlOnlyUrl("https://shop.myshopify.com/admin/api/2025-10/graphql.json"),
    ).toThrow(/2026-01/);

    const client = new ShopifyGraphqlClient({
      shop: "drapeform-dev.myshopify.com",
      fixtureMode: true,
    });
    expect(client.endpoint).toBe(
      "https://drapeform-dev.myshopify.com/admin/api/2026-01/graphql.json",
    );
    const shopInfo = await client.fetchShopInfo();
    expect(shopInfo.myshopifyDomain).toBe("drapeform-dev.myshopify.com");
    expect(shopInfo.mode).toBe("fixture");
  });

  it("dispatches live GraphQL requests with X-Shopify-Access-Token to 2026-01 endpoint", async () => {
    let capturedUrl = "";
    let capturedToken = "";
    const client = new ShopifyGraphqlClient({
      shop: "mehul-swim.myshopify.com",
      accessToken: "shpat_live_test_token",
      fetchImpl: async (url, init) => {
        capturedUrl = String(url);
        const headers = init?.headers as Record<string, string>;
        capturedToken = headers["X-Shopify-Access-Token"] ?? "";
        return new Response(
          JSON.stringify({
            data: {
              shop: {
                id: "gid://shopify/Shop/42",
                name: "Mehul Swim",
                myshopifyDomain: "mehul-swim.myshopify.com",
                plan: { displayName: "Shopify" },
              },
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      },
    });

    const info = await client.fetchShopInfo();
    expect(capturedUrl).toBe(
      "https://mehul-swim.myshopify.com/admin/api/2026-01/graphql.json",
    );
    expect(capturedToken).toBe("shpat_live_test_token");
    expect(info.mode).toBe("live");
    expect(info.name).toBe("Mehul Swim");
  });

  it("refreshes expiring offline sessions via grant_type=refresh_token and persists updated tokens", async () => {
    const storage = new DrapeformSessionStorage();
    const nowMs = Date.UTC(2026, 11, 7, 6, 0, 0);
    const expiringSession = new Session({
      id: "offline_mehul-swim.myshopify.com",
      shop: "mehul-swim.myshopify.com",
      state: "state_1",
      isOnline: false,
      scope: "read_products,write_products",
      accessToken: "shpat_old_expiring",
      expires: new Date(nowMs + 60_000),
      refreshToken: "shprt_refresh_abc",
      refreshTokenExpires: new Date(nowMs + 86_400_000),
    });
    await storage.storeSession(expiringSession);
    expect(isSessionExpiringSoon(expiringSession, 300, nowMs)).toBe(true);

    let receivedGrantType = "";
    const result = await refreshExpiringOfflineSession({
      session: expiringSession,
      storage,
      apiKey: "test-api-key",
      apiSecret: "test-api-secret",
      nowMs,
      fetchImpl: async (_url, init) => {
        const body = JSON.parse(String(init?.body ?? "{}")) as {
          grant_type?: string;
        };
        receivedGrantType = body.grant_type ?? "";
        return new Response(
          JSON.stringify({
            access_token: "shpat_fresh_token",
            expires_in: 3600,
            refresh_token: "shprt_refresh_next",
            refresh_token_expires_in: 86400 * 30,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      },
    });

    expect(receivedGrantType).toBe("refresh_token");
    expect(result.refreshed).toBe(true);
    expect(result.session.accessToken).toBe("shpat_fresh_token");
    const persisted = await storage.loadSession("offline_mehul-swim.myshopify.com");
    expect(persisted?.accessToken).toBe("shpat_fresh_token");
    expect(persisted?.refreshToken).toBe("shprt_refresh_next");
  });

  it("gates Billing API mutations to public distribution while exempting internal", async () => {
    expect(getBillingPolicy("internal").required).toBe(false);
    expect(getBillingPolicy("public").required).toBe(true);

    const client = new ShopifyGraphqlClient({
      shop: "drapeform-dev.myshopify.com",
      fixtureMode: true,
    });

    const internalSub = await createAppSubscription(client, {
      distribution: "internal",
      planId: "starter",
      returnUrl: "https://internal.drapeform.app/app/billing",
    });
    expect(internalSub.status).toBe("exempt");

    const publicSub = await createAppSubscription(client, {
      distribution: "public",
      planId: "pro",
      returnUrl: "https://app.drapeform.app/app/billing",
    });
    expect(publicSub.status).toBe("pending_confirmation");
    expect(publicSub.confirmationUrl).toContain("confirm_recurring");

    const usage = await recordTryOnUsageCharge(client, {
      distribution: "public",
      subscriptionLineItemId: "gid://shopify/AppSubscriptionLineItem/1",
      amountUsd: 0.08,
      description: "Extra WebGPU 3D Try-On",
    });
    expect(usage.recorded).toBe(true);
  });



  it("persists Shopify session tokens with owner-only file permissions", async () => {
    const dir = mkdtempSync(join(tmpdir(), "drapeform-session-test-"));
    const path = join(dir, "sessions.json");
    const storage = new DrapeformSessionStorage(path);
    await storage.storeSession(
      new Session({
        id: "offline_permissions-shop.myshopify.com",
        shop: "permissions-shop.myshopify.com",
        state: "s",
        isOnline: false,
        accessToken: "shpat_secret",
        refreshToken: "shprt_secret",
      }),
    );
    expect(statSync(path).mode & 0o777).toBe(0o600);
  });

  it("uses signed expiring OAuth state nonces without shared memory", () => {
    const secret = "oauth-state-unit-secret";
    const shop = "stateless-oauth.myshopify.com";
    const nowMs = Date.UTC(2026, 11, 7, 8, 30, 0);
    const { state } = createOAuthState(shop, secret, nowMs);
    expect(state).toMatch(/^v1\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+$/);

    const params = new URLSearchParams({
      code: "unit-code",
      shop,
      state,
      timestamp: Math.floor(nowMs / 1000).toString(),
    });
    params.set("hmac", computeShopifyOAuthHmac(params, secret));
    expect(validateOAuthCallback({ searchParams: params, apiSecret: secret, nowMs })).toMatchObject({
      shop,
      code: "unit-code",
      state,
    });

    const wrongSecretState = createOAuthState(shop, "wrong-secret", nowMs).state;
    const tamperedParams = new URLSearchParams({
      code: "unit-code",
      shop,
      state: wrongSecretState,
      timestamp: Math.floor(nowMs / 1000).toString(),
    });
    tamperedParams.set("hmac", computeShopifyOAuthHmac(tamperedParams, secret));
    expect(() =>
      validateOAuthCallback({ searchParams: tamperedParams, apiSecret: secret, nowMs }),
    ).toThrow(/state is invalid/);

    const expiredMs = nowMs + 601_000;
    const expiredParams = new URLSearchParams({
      code: "unit-code",
      shop,
      state,
      timestamp: Math.floor(expiredMs / 1000).toString(),
    });
    expiredParams.set("hmac", computeShopifyOAuthHmac(expiredParams, secret));
    expect(() =>
      validateOAuthCallback({ searchParams: expiredParams, apiSecret: secret, nowMs: expiredMs }),
    ).toThrow(/expired/);
  });

  it("enforces raw-body HMAC-SHA256 on GDPR webhooks and purges shop data on shop/redact", async () => {
    const storage = new DrapeformSessionStorage();
    await storage.storeSession(
      new Session({
        id: "offline_redacted-shop.myshopify.com",
        shop: "redacted-shop.myshopify.com",
        state: "s",
        isOnline: false,
        accessToken: "shpat_bye",
      }),
    );
    await storage.storeSession(
      new Session({
        id: "offline_keep-shop.myshopify.com",
        shop: "keep-shop.myshopify.com",
        state: "s",
        isOnline: false,
        accessToken: "shpat_keep",
      }),
    );

    const secret = "webhook-secret-2026";
    const body = JSON.stringify({ shop_domain: "redacted-shop.myshopify.com" });
    const hmac = computeShopifyWebhookHmac(body, secret);
    expect(verifyShopifyWebhookHmac(body, hmac, secret)).toBe(true);
    expect(verifyShopifyWebhookHmac(body, "tampered", secret)).toBe(false);

    const rejected = await handleShopifyWebhook({
      topic: "shop/redact",
      shop: "redacted-shop.myshopify.com",
      rawBody: body,
      hmacHeader: "tampered",
      secret,
      sessionStorage: storage,
    });
    expect(rejected.status).toBe(401);

    const dataReq = await handleShopifyWebhook({
      topic: "customers/data_request",
      shop: "redacted-shop.myshopify.com",
      rawBody: body,
      hmacHeader: hmac,
      secret,
      sessionStorage: storage,
    });
    expect(dataReq.status).toBe(200);

    const redacted = await handleShopifyWebhook({
      topic: "shop/redact",
      shop: "redacted-shop.myshopify.com",
      rawBody: body,
      hmacHeader: hmac,
      secret,
      sessionStorage: storage,
    });
    expect(redacted.status).toBe(200);
    expect(redacted.purgedSessionsCount).toBe(1);
    expect(await storage.findSessionsByShop("redacted-shop.myshopify.com")).toHaveLength(0);
    expect(await storage.findSessionsByShop("keep-shop.myshopify.com")).toHaveLength(1);
  });
});

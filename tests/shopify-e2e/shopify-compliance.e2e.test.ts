import { existsSync, readdirSync, readFileSync, rmSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { Session } from "@shopify/shopify-api";
import {
  computeShopifyOAuthHmac,
  computeShopifyWebhookHmac,
  startDrapeformServer,
} from "@drapeform/shopify-app";

function collectSourceFiles(dir: string): string[] {
  const out: string[] = [];
  for (const name of readdirSync(dir)) {
    if (name === "node_modules" || name === "dist" || name === "__tests__") continue;
    const full = resolve(dir, name);
    const st = statSync(full);
    if (st.isDirectory()) {
      out.push(...collectSourceFiles(full));
    } else if (/\.(ts|tsx|js|jsx|liquid)$/.test(name)) {
      out.push(full);
    }
  }
  return out;
}

describe("Shopify E2E — Compliance, POD Sync <1s & GDPR Webhooks", () => {
  it("runs Printful fixture sync -> SKU auto-match -> Theme payload generation under 1 second", async () => {
    const app = await startDrapeformServer({
      distribution: "internal",
      webhookSecret: "e2e-secret-2026",
    });

    try {
      const healthRes = await fetch(`${app.url}/health`);
      expect(healthRes.status).toBe(200);
      const health = (await healthRes.json()) as {
        ok: boolean;
        distribution: string;
        apiVersion: string;
      };
      expect(health.ok).toBe(true);
      expect(health.distribution).toBe("internal");
      expect(health.apiVersion).toBe("2026-01");

      const started = performance.now();
      const syncRes = await fetch(`${app.url}/api/sync/pod`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          shop: "e2e-swim.myshopify.com",
          provider: "printful",
          productId: "9900298001",
        }),
      });
      const elapsedMs = performance.now() - started;
      expect(syncRes.status).toBe(200);
      expect(elapsedMs).toBeLessThan(1000);

      const syncJson = (await syncRes.json()) as {
        match: {
          matched: boolean;
          entry: { garmentId: string };
          payload: {
            schema_version: string;
            poster_webp_url: string;
            engine_bundle_url: string;
          };
        };
      };
      expect(syncJson.match.matched).toBe(true);
      expect(syncJson.match.entry.garmentId).toBe("printful-high-waisted-bikini");
      expect(syncJson.match.payload.schema_version).toBe("1.0.1");

      // Poster asset served cleanly through App Proxy path
      const posterRes = await fetch(syncJson.match.payload.poster_webp_url);
      expect(posterRes.status).toBe(200);
      expect(posterRes.headers.get("content-type")).toBe("image/webp");
      const posterBytes = new Uint8Array(await posterRes.arrayBuffer());
      expect(posterBytes.byteLength).toBeGreaterThan(12);
      expect(Buffer.from(posterBytes.subarray(0, 4)).toString("ascii")).toBe("RIFF");
      expect(Buffer.from(posterBytes.subarray(8, 12)).toString("ascii")).toBe("WEBP");

      // Theme Block JSON payload endpoint matches
      const themeRes = await fetch(
        `${app.url}/api/theme-payload/9900298001?shop=e2e-swim.myshopify.com`,
      );
      expect(themeRes.status).toBe(200);
    } finally {
      await app.close();
    }
  });

  it("supports direct PNG upload fallback end-to-end when POD APIs are skipped", async () => {
    const app = await startDrapeformServer({
      distribution: "internal",
      webhookSecret: "e2e-secret-2026",
    });

    try {
      const buf = Buffer.alloc(33);
      Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).copy(buf, 0);
      buf.writeUInt32BE(13, 8);
      buf.write("IHDR", 12, "ascii");
      buf.writeUInt32BE(3375, 16);
      buf.writeUInt32BE(2850, 20);
      buf[24] = 8;
      buf[25] = 6;

      const uploadRes = await fetch(`${app.url}/api/upload/png`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          shop: "e2e-swim.myshopify.com",
          productId: "9900298002",
          filename: "tropical-hibiscus-3375x2850.png",
          base64Png: buf.toString("base64"),
          fabricPreset: "us_poly_290",
        }),
      });
      expect(uploadRes.status).toBe(200);
      const uploaded = (await uploadRes.json()) as {
        upload: {
          validation: { width: number; height: number };
          payload: { source: string; print_maps: { front_url: string } };
        };
      };
      expect(uploaded.upload.validation.width).toBe(3375);
      expect(uploaded.upload.payload.source).toBe("direct_png_upload");

      const servedPng = await fetch(uploaded.upload.payload.print_maps.front_url);
      expect(servedPng.status).toBe(200);
      expect(servedPng.headers.get("content-type")).toBe("image/png");
    } finally {
      await app.close();
    }
  });

  it("enforces HMAC on GDPR webhooks and purges shop sessions & product mappings on shop/redact", async () => {
    const secret = "e2e-secret-2026";
    const app = await startDrapeformServer({
      distribution: "public",
      webhookSecret: secret,
    });

    try {
      await app.sessionStorage.storeSession(
        new Session({
          id: "offline_gdpr-shop.myshopify.com",
          shop: "gdpr-shop.myshopify.com",
          state: "s",
          isOnline: false,
          accessToken: "shpat_to_redact",
        }),
      );

      await fetch(`${app.url}/api/sync/pod`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          shop: "gdpr-shop.myshopify.com",
          provider: "printful",
          productId: "77001",
        }),
      });

      const body = JSON.stringify({
        shop_id: 77001,
        shop_domain: "gdpr-shop.myshopify.com",
      });
      const badRes = await fetch(`${app.url}/webhooks/shop/redact`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Shopify-Topic": "shop/redact",
          "X-Shopify-Shop-Domain": "gdpr-shop.myshopify.com",
          "X-Shopify-Hmac-Sha256": "invalid-hmac",
        },
        body,
      });
      expect(badRes.status).toBe(401);

      const goodHmac = computeShopifyWebhookHmac(body, secret);
      const redactRes = await fetch(`${app.url}/webhooks/shop/redact`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Shopify-Topic": "shop/redact",
          "X-Shopify-Shop-Domain": "gdpr-shop.myshopify.com",
          "X-Shopify-Hmac-Sha256": goodHmac,
        },
        body,
      });
      expect(redactRes.status).toBe(200);
      const redactJson = (await redactRes.json()) as {
        purgedSessionsCount: number;
        purgedProductMappingsCount: number;
      };
      expect(redactJson.purgedSessionsCount).toBe(1);
      expect(redactJson.purgedProductMappingsCount).toBe(1);

      const afterThemeRes = await fetch(
        `${app.url}/api/theme-payload/77001?shop=gdpr-shop.myshopify.com`,
      );
      expect(afterThemeRes.status).toBe(404);
    } finally {
      await app.close();
    }
  });


  it("returns 404 for directory-shaped static asset paths without interrupting the server", async () => {
    const app = await startDrapeformServer({
      distribution: "internal",
      webhookSecret: "e2e-secret-2026",
    });
    try {
      const directoryRes = await fetch(`${app.url}/apps/drapeform/weights/`);
      expect(directoryRes.status).toBe(404);
      const healthRes = await fetch(`${app.url}/health`);
      expect(healthRes.status).toBe(200);
    } finally {
      await app.close();
    }
  });

  it("completes the OAuth install flow with a mocked Shopify token exchange and stores an expiring offline session", async () => {
    const secret = "oauth-e2e-secret-2026";
    const priorSecret = process.env.SHOPIFY_API_SECRET;
    const sessionPath = "/tmp/drapeform-oauth-e2e-sessions.json";
    rmSync(sessionPath, { force: true });
    process.env.SHOPIFY_API_SECRET = secret;
    process.env.DRAPEFORM_SESSION_STORAGE_PATH = sessionPath;

    const tokenRequests: Array<{ url: string; body: Record<string, unknown> }> = [];
    const app = await startDrapeformServer({
      distribution: "internal",
      webhookSecret: secret,
      oauthFetchImpl: async (url, init) => {
        tokenRequests.push({
          url: String(url),
          body: JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>,
        });
        return new Response(
          JSON.stringify({
            access_token: "shpat_oauth_e2e_token",
            scope: "read_products,write_products,read_themes,read_files,write_files",
            expires_in: 3600,
            refresh_token: "shprt_oauth_e2e_refresh",
            refresh_token_expires_in: 86400 * 30,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      },
    });

    try {
      const shop = "oauth-e2e.myshopify.com";
      const installRes = await fetch(
        `${app.url}/auth/install?shop=${encodeURIComponent(shop)}`,
        { redirect: "manual" },
      );
      expect(installRes.status).toBe(302);
      const authorizeUrl = new URL(installRes.headers.get("location") ?? "");
      expect(authorizeUrl.host).toBe(shop);
      expect(authorizeUrl.pathname).toBe("/admin/oauth/authorize");
      expect(authorizeUrl.searchParams.get("client_id")).toBe(
        "00000000000000000000000000000001",
      );
      expect(authorizeUrl.searchParams.get("scope")).toBe(
        "read_products,write_products,read_themes,read_files,write_files",
      );
      expect(authorizeUrl.searchParams.get("redirect_uri")).toBe(
        "https://internal.drapeform.app/auth/callback",
      );
      const state = authorizeUrl.searchParams.get("state") ?? "";
      expect(state).toMatch(/^v1\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+$/);

      const callbackParams = new URLSearchParams({
        code: "mocked-oauth-code",
        shop,
        state,
        timestamp: Math.floor(Date.now() / 1000).toString(),
      });
      callbackParams.set("hmac", computeShopifyOAuthHmac(callbackParams, secret));
      const callbackRes = await fetch(
        `${app.url}/auth/callback?${callbackParams.toString()}`,
        { redirect: "manual" },
      );
      expect(callbackRes.status).toBe(302);
      expect(callbackRes.headers.get("location")).toBe(
        `/dashboard?shop=${encodeURIComponent(shop)}`,
      );
      const dashboardRes = await fetch(callbackRes.headers.get("location") ? `${app.url}${callbackRes.headers.get("location")}` : "");
      expect(dashboardRes.status).toBe(200);
      expect(await dashboardRes.text()).toContain(`shop: ${JSON.stringify(shop)}`);

      expect(tokenRequests).toHaveLength(1);
      expect(tokenRequests[0]?.url).toBe(
        `https://${shop}/admin/oauth/access_token`,
      );
      expect(tokenRequests[0]?.body).toMatchObject({
        client_id: "00000000000000000000000000000001",
        client_secret: secret,
        code: "mocked-oauth-code",
      });

      const sessions = await app.sessionStorage.findSessionsByShop(shop);
      expect(sessions).toHaveLength(1);
      expect(sessions[0]?.isOnline).toBe(false);
      expect(sessions[0]?.accessToken).toBe("shpat_oauth_e2e_token");
      expect(sessions[0]?.refreshToken).toBe("shprt_oauth_e2e_refresh");
      expect(sessions[0]?.expires?.getTime()).toBeGreaterThan(Date.now());
      expect(existsSync(sessionPath)).toBe(true);

      const secondInstall = await fetch(
        `${app.url}/auth/install?shop=${encodeURIComponent(shop)}`,
        { redirect: "manual" },
      );
      const secondState = new URL(secondInstall.headers.get("location") ?? "").searchParams.get("state") ?? "";
      const tamperedParams = new URLSearchParams({
        code: "mocked-oauth-code",
        shop,
        state: secondState,
        timestamp: Math.floor(Date.now() / 1000).toString(),
        hmac: "tampered",
      });
      const tamperedRes = await fetch(
        `${app.url}/auth/callback?${tamperedParams.toString()}`,
        { redirect: "manual" },
      );
      expect(tamperedRes.status).toBe(401);
    } finally {
      if (priorSecret === undefined) {
        delete process.env.SHOPIFY_API_SECRET;
      } else {
        process.env.SHOPIFY_API_SECRET = priorSecret;
      }
      delete process.env.DRAPEFORM_SESSION_STORAGE_PATH;
      rmSync(sessionPath, { force: true });
      await app.close();
    }
  });

  it("verifies zero REST Admin API calls across packages/shopify-app source", () => {
    const shopifyAppRoot = resolve(import.meta.dirname, "../../packages/shopify-app");
    const files = [
      ...collectSourceFiles(resolve(shopifyAppRoot, "src")),
      ...collectSourceFiles(resolve(shopifyAppRoot, "app")),
    ];
    expect(files.length).toBeGreaterThan(8);

    const forbiddenRestCall = /\/admin\/api\/[^/]+\/(?!graphql\.json)[a-z0-9_/-]+\.json/i;
    for (const file of files) {
      const content = readFileSync(file, "utf8");
      expect(content).not.toMatch(forbiddenRestCall);
      expect(content).not.toContain("@shopify/shopify-api/rest/admin");
    }
  });
});

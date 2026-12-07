import { readdirSync, readFileSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "../../packages/shopify-app/node_modules/vitest/dist/index.js";
import { Session } from "../../packages/shopify-app/node_modules/@shopify/shopify-api/dist/esm/lib/index.mjs";
import {
  computeShopifyWebhookHmac,
  startDrapeformServer,
} from "../../packages/shopify-app/dist/src/index.js";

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

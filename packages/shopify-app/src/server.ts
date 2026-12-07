import { readFileSync, statSync } from "node:fs";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import { extname, normalize, resolve } from "node:path";
import type { FabricPresetId, PodProvider } from "@drapeform/schema";
import {
  loadDistributionConfig,
  resolvePackageRoot,
  resolveWorkspaceRoot,
  type AppDistributionTarget,
  type DistributionConfig,
} from "./config/distribution.js";
import { loadBuiltDfgCatalog } from "./services/pod/sku-matcher.js";
import {
  InMemoryShopProductRegistry,
  syncCustomPngFallbackToShopify,
  syncPodCatalogToShopify,
} from "./services/pod/sync-orchestrator.js";
import type { DrapeformViewerPayload } from "./services/pod/types.js";
import {
  createAppSubscription,
  getBillingPolicy,
  type DrapeformPlanId,
} from "./shopify/billing.js";
import { ShopifyGraphqlClient } from "./shopify/graphql-client.js";
import {
  buildShopifyOAuthAuthorizeUrl,
  createOAuthState,
  exchangeOAuthCodeForOfflineSession,
  hasOAuthStateCapacity,
  pruneOAuthStates,
  validateOAuthCallback,
  type OAuthStateRecord,
} from "./shopify/oauth.js";
import { DrapeformSessionStorage } from "./shopify/session-storage.js";
import { handleShopifyWebhook, type WebhookAuditEntry } from "./shopify/webhooks.js";

export interface DrapeformServerOptions {
  port?: number;
  host?: string;
  distribution?: AppDistributionTarget;
  webhookSecret?: string;
  packageRoot?: string;
  workspaceRoot?: string;
  sessionStorage?: DrapeformSessionStorage;
  productRegistry?: InMemoryShopProductRegistry;
  oauthTokenExchangeUrl?: string;
  oauthFetchImpl?: typeof fetch;
}

export interface DrapeformServerInstance {
  server: Server;
  url: string;
  port: number;
  config: DistributionConfig;
  sessionStorage: DrapeformSessionStorage;
  productRegistry: InMemoryShopProductRegistry;
  webhookAuditLog: WebhookAuditEntry[];
  close: () => Promise<void>;
}

const MIME_TYPES: Record<string, string> = {
  ".json": "application/json; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".webp": "image/webp",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".bin": "application/octet-stream",
  ".html": "text/html; charset=utf-8",
};

function readRawBody(req: IncomingMessage): Promise<Buffer> {
  return new Promise((resolveBody, rejectBody) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk: Buffer) => chunks.push(chunk));
    req.on("end", () => resolveBody(Buffer.concat(chunks)));
    req.on("error", rejectBody);
  });
}

function isRegularFile(path: string): boolean {
  try {
    return statSync(path).isFile();
  } catch {
    return false;
  }
}

function sendJson(
  res: ServerResponse,
  statusCode: number,
  body: unknown,
  extraHeaders: Record<string, string> = {},
): void {
  const json = JSON.stringify(body, null, 2);
  res.writeHead(statusCode, {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
    ...extraHeaders,
  });
  res.end(json);
}

function sendHtml(res: ServerResponse, statusCode: number, html: string): void {
  res.writeHead(statusCode, {
    "Content-Type": "text/html; charset=utf-8",
    "Cache-Control": "no-store",
  });
  res.end(html);
}

function renderDashboardHtml(
  config: DistributionConfig,
  records: ReturnType<InMemoryShopProductRegistry["listByShop"]>,
  shop: string,
): string {
  const billing = getBillingPolicy(config.target);
  const shopJson = JSON.stringify(shop).replace(/</g, "\\u003c");
  const rows = records
    .map(
      (r) =>
        `<tr><td>${escapeHtml(r.productGid)}</td><td>${escapeHtml(r.payload.pod.sku)}</td><td>${escapeHtml(r.payload.garment_id)}</td><td>${escapeHtml(r.payload.source)}</td></tr>`,
    )
    .join("");

  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Drapeform Merchant Console (${escapeHtml(config.target)})</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #f6f6f7; color: #111827; }
    .grid { display: grid; gap: 16px; max-width: 960px; margin: 0 auto; }
    .card { background: #fff; border: 1px solid #e5e7eb; border-radius: 12px; padding: 18px; }
    .badge { display: inline-block; padding: 3px 10px; border-radius: 999px; background: #eef2ff; color: #3730a3; font-size: 12px; font-weight: 600; }
    .dropzone { border: 2px dashed #6366f1; border-radius: 10px; padding: 20px; text-align: center; background: #f8fafc; cursor: pointer; }
    table { width: 100%; border-collapse: collapse; font-size: 14px; }
    th, td { text-align: left; border-bottom: 1px solid #e5e7eb; padding: 8px; }
    button { background: #111827; color: #fff; border: 0; border-radius: 8px; padding: 10px 14px; cursor: pointer; font-weight: 600; }
  </style>
</head>
<body>
  <div class="grid">
    <div class="card">
      <h1>Drapeform — 3D Garment Studio</h1>
      <p>
        <span class="badge">Distribution: ${escapeHtml(config.target)}</span>
        <span class="badge">Admin GraphQL: ${escapeHtml(config.apiVersion)}</span>
        <span class="badge">Billing: ${billing.required ? "Required (App Store)" : "Exempt (Internal)"}</span>
      </p>
      <button id="sync-printful-btn" type="button">Sync Printful Catalog 298 (Fixture/Live)</button>
      <pre id="sync-output" style="margin-top:12px;background:#f8fafc;padding:10px;border-radius:8px;overflow:auto;"></pre>
    </div>
    <div class="card">
      <h2>Direct PNG Print Fallback (Drag & Drop)</h2>
      <div id="png-dropzone" class="dropzone">
        Drop high-res 3375x2850 PNG pattern or select file:
        <input id="png-file-input" type="file" accept="image/png" />
      </div>
      <pre id="upload-output" style="margin-top:12px;background:#f8fafc;padding:10px;border-radius:8px;overflow:auto;"></pre>
    </div>
    <div class="card">
      <h2>Synced Product Payloads</h2>
      <table>
        <thead><tr><th>Product GID</th><th>POD SKU</th><th>Matched .dfg</th><th>Source</th></tr></thead>
        <tbody>${rows || "<tr><td colspan='4'>No products synced yet</td></tr>"}</tbody>
      </table>
    </div>
  </div>
  <script>
    document.getElementById('sync-printful-btn')?.addEventListener('click', async () => {
      const res = await fetch('/api/sync/pod', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ provider: 'printful', shop: ${shopJson}, productId: '9900298001' })
      });
      document.getElementById('sync-output').textContent = await res.text();
    });
  </script>
</body>
</html>`;
}

function renderStorefrontPreviewHtml(
  payload: DrapeformViewerPayload,
  baseUrl: string,
): string {
  const payloadJson = JSON.stringify(payload).replace(/</g, "\\u003c");
  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Drapeform Storefront Preview — ${escapeHtml(payload.garment_id)}</title>
  <link rel="stylesheet" href="${baseUrl}/extension/assets/drapeform-viewer.css" />
</head>
<body style="margin:0;padding:24px;font-family:system-ui,sans-serif;background:#fafafa;">
  <main style="max-width:720px;margin:0 auto;">
    <section
      class="drapeform-block"
      data-drapeform-root
      data-garment-id="${escapeHtml(payload.garment_id)}"
      data-engine-url="${escapeHtml(payload.engine_bundle_url)}"
      data-manifest-url="${escapeHtml(payload.dfg_manifest_url)}"
      data-poster-url="${escapeHtml(payload.poster_webp_url)}"
    >
      <div class="drapeform-stage" data-drapeform-stage>
        <img
          class="drapeform-poster"
          data-drapeform-poster
          src="${escapeHtml(payload.poster_webp_url)}"
          alt="Drapeform 3D Garment Preview"
          loading="eager"
          decoding="async"
        />
        <button
          type="button"
          class="drapeform-launch-btn"
          data-drapeform-launch
        >
          View in 3D / Fit on Body
        </button>
        <div class="drapeform-canvas-host" data-drapeform-canvas-host hidden></div>
      </div>

      <div class="drapeform-controls" data-drapeform-controls>
        <label class="drapeform-control">
          <span>Fabric</span>
          <select data-drapeform-fabric aria-label="Fabric preset">
            ${payload.fabric.available_presets
              .map(
                (p) =>
                  `<option value="${escapeHtml(p)}"${p === payload.fabric.active_preset ? " selected" : ""}>${escapeHtml(p)}</option>`,
              )
              .join("")}
          </select>
        </label>
        <label class="drapeform-control">
          <span>Fixture</span>
          <select data-drapeform-fixture aria-label="Fixture mode">
            ${payload.fixtures.supported_modes
              .map(
                (m) =>
                  `<option value="${escapeHtml(m)}"${m === payload.fixtures.default_mode ? " selected" : ""}>${escapeHtml(m)}</option>`,
              )
              .join("")}
          </select>
        </label>
        <label class="drapeform-control">
          <span>Body Slot</span>
          <select data-drapeform-body-slot aria-label="Body slot">
            ${payload.body_slots.available_slots
              .map(
                (s) =>
                  `<option value="${escapeHtml(s)}"${s === payload.body_slots.default_slot ? " selected" : ""}>${escapeHtml(s)}</option>`,
              )
              .join("")}
          </select>
        </label>
      </div>
      <div class="drapeform-status" data-drapeform-status>Static poster ready (0 KB 3D JS loaded)</div>
      <script type="application/json" data-drapeform-payload>${payloadJson}</script>
    </section>
  </main>
  <script src="${baseUrl}/extension/assets/drapeform-loader.js" defer></script>
</body>
</html>`;
}

function escapeHtml(input: string): string {
  return input
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export async function startDrapeformServer(
  options: DrapeformServerOptions = {},
): Promise<DrapeformServerInstance> {
  const packageRoot = resolvePackageRoot(options.packageRoot);
  const workspaceRoot = resolveWorkspaceRoot(options.workspaceRoot ?? packageRoot);
  const config = loadDistributionConfig(
    options.distribution ??
      ((process.env.DRAPEFORM_DISTRIBUTION as AppDistributionTarget) || "internal"),
    packageRoot,
  );
  const sessionStorage =
    options.sessionStorage ??
    new DrapeformSessionStorage(process.env.DRAPEFORM_SESSION_STORAGE_PATH);
  const productRegistry =
    options.productRegistry ?? new InMemoryShopProductRegistry();
  const webhookAuditLog: WebhookAuditEntry[] = [];
  const pendingOAuthStates = new Map<string, OAuthStateRecord>();
  const webhookSecret =
    options.webhookSecret ??
    process.env.SHOPIFY_API_SECRET ??
    "drapeform-dev-webhook-secret";

  const catalogBuiltRoot = resolve(workspaceRoot, "assets/catalog-built");
  const weightsRoot = resolve(workspaceRoot, "assets/weights");
  const extensionRoot = resolve(packageRoot, "extensions/drapeform-viewer");

  const server = createServer(async (req, res) => {
    try {
      const requestUrl = new URL(
        req.url ?? "/",
        `http://${req.headers.host ?? "127.0.0.1"}`,
      );
      const pathname = requestUrl.pathname;
      const method = (req.method ?? "GET").toUpperCase();
      const originBase = `http://${req.headers.host ?? "127.0.0.1"}`;

      if (method === "GET" && pathname === "/health") {
        sendJson(res, 200, {
          ok: true,
          service: "@drapeform/shopify-app",
          distribution: config.target,
          apiVersion: config.apiVersion,
          staticEgress: config.staticEgress,
        });
        return;
      }

      if (method === "GET" && pathname === "/auth/install") {
        try {
          const shop = requestUrl.searchParams.get("shop") ?? "";
          pruneOAuthStates(pendingOAuthStates);
          if (!hasOAuthStateCapacity(pendingOAuthStates)) {
            sendJson(res, 429, {
              ok: false,
              error: "Too many pending OAuth installs; retry after states expire",
            });
            return;
          }
          const { state, record } = createOAuthState(shop);
          pendingOAuthStates.set(state, record);
          const apiSecret = process.env.SHOPIFY_API_SECRET ?? "drapeform-dev-placeholder-secret";
          const authorizeUrl = buildShopifyOAuthAuthorizeUrl(
            {
              apiKey: process.env.SHOPIFY_API_KEY ?? config.toml.client_id,
              apiSecret,
              appUrl: process.env.SHOPIFY_APP_URL ?? config.toml.application_url,
              scopes: config.scopes,
              tokenExchangeUrl: options.oauthTokenExchangeUrl,
              fetchImpl: options.oauthFetchImpl,
            },
            record.shop,
            state,
          );
          res.writeHead(302, { Location: authorizeUrl, "Cache-Control": "no-store" });
          res.end();
        } catch (error) {
          sendJson(res, 400, {
            ok: false,
            error: error instanceof Error ? error.message : String(error),
          });
        }
        return;
      }

      if (method === "GET" && (pathname === "/auth/callback" || pathname === "/auth/shopify/callback")) {
        try {
          const apiSecret = process.env.SHOPIFY_API_SECRET ?? "drapeform-dev-placeholder-secret";
          const oauthConfig = {
            apiKey: process.env.SHOPIFY_API_KEY ?? config.toml.client_id,
            apiSecret,
            appUrl: process.env.SHOPIFY_APP_URL ?? config.toml.application_url,
            scopes: config.scopes,
            tokenExchangeUrl: options.oauthTokenExchangeUrl,
            fetchImpl: options.oauthFetchImpl,
          };
          const callback = validateOAuthCallback({
            searchParams: requestUrl.searchParams,
            apiSecret,
            pendingStates: pendingOAuthStates,
          });
          const session = await exchangeOAuthCodeForOfflineSession({
            config: oauthConfig,
            shop: callback.shop,
            code: callback.code,
          });
          await sessionStorage.storeSession(session);
          res.writeHead(302, {
            Location: `/dashboard?shop=${encodeURIComponent(session.shop)}`,
            "Cache-Control": "no-store",
          });
          res.end();
        } catch (error) {
          sendJson(res, 401, {
            ok: false,
            error: error instanceof Error ? error.message : String(error),
          });
        }
        return;
      }

      if (method === "GET" && (pathname === "/" || pathname === "/dashboard")) {
        const shop =
          requestUrl.searchParams.get("shop") ?? "drapeform-dev.myshopify.com";
        sendHtml(
          res,
          200,
          renderDashboardHtml(config, productRegistry.listByShop(shop), shop),
        );
        return;
      }

      if (method === "POST" && pathname === "/api/sync/pod") {
        const raw = await readRawBody(req);
        const body = raw.length
          ? (JSON.parse(raw.toString("utf8")) as {
              shop?: string;
              provider?: PodProvider;
              productId?: string;
              sku?: string;
            })
          : {};
        const shop = body.shop ?? "drapeform-dev.myshopify.com";
        const result = await syncPodCatalogToShopify({
          shop,
          provider: body.provider ?? "printful",
          shopifyProductId: body.productId ?? "9900298001",
          skuOverride: body.sku,
          assetBaseUrl: `${originBase}/apps/drapeform`,
          workspaceRoot,
          registry: productRegistry,
        });
        sendJson(res, 200, result);
        return;
      }

      if (method === "POST" && pathname === "/api/upload/png") {
        const raw = await readRawBody(req);
        const body = JSON.parse(raw.toString("utf8")) as {
          shop?: string;
          productId?: string;
          filename?: string;
          base64Png?: string;
          garmentId?: string;
          fabricPreset?: FabricPresetId;
        };
        if (!body.base64Png) {
          sendJson(res, 400, { ok: false, error: "base64Png is required" });
          return;
        }
        const bytes = Buffer.from(body.base64Png, "base64");
        const outcome = await syncCustomPngFallbackToShopify({
          shop: body.shop ?? "drapeform-dev.myshopify.com",
          shopifyProductId: body.productId ?? "9900298001",
          filename: body.filename ?? "custom-print.png",
          bytes,
          garmentId: body.garmentId,
          fabricPreset: body.fabricPreset,
          assetBaseUrl: `${originBase}/apps/drapeform`,
          workspaceRoot,
          registry: productRegistry,
        });
        sendJson(res, 200, outcome);
        return;
      }

      if (method === "GET" && pathname.startsWith("/api/theme-payload/")) {
        const productId = pathname.replace("/api/theme-payload/", "");
        const shop =
          requestUrl.searchParams.get("shop") ?? "drapeform-dev.myshopify.com";
        const existing = productRegistry.get(shop, productId);
        if (!existing) {
          sendJson(res, 404, { ok: false, error: "Product payload not synced" });
          return;
        }
        sendJson(res, 200, existing.payload);
        return;
      }

      if (method === "POST" && pathname === "/api/billing/subscribe") {
        const raw = await readRawBody(req);
        const body = JSON.parse(raw.toString("utf8")) as {
          shop?: string;
          planId?: DrapeformPlanId;
          returnUrl?: string;
        };
        const shop = body.shop ?? "drapeform-dev.myshopify.com";
        const client = new ShopifyGraphqlClient({ shop, fixtureMode: true });
        const outcome = await createAppSubscription(client, {
          distribution: config.target,
          planId: body.planId ?? "starter",
          returnUrl:
            body.returnUrl ?? `${config.toml.application_url}/app/billing`,
          test: true,
        });
        sendJson(res, 200, outcome);
        return;
      }

      if (method === "POST" && pathname.startsWith("/webhooks/")) {
        const rawBody = await readRawBody(req);
        const headerTopic = req.headers["x-shopify-topic"];
        const pathTopic = pathname.replace("/webhooks/", "");
        const topic =
          typeof headerTopic === "string" && headerTopic
            ? headerTopic
            : pathTopic;
        const shopHeader = req.headers["x-shopify-shop-domain"];
        const shop = typeof shopHeader === "string" ? shopHeader : "";
        const hmacHeader = req.headers["x-shopify-hmac-sha256"];
        const result = await handleShopifyWebhook({
          topic,
          shop,
          rawBody,
          hmacHeader: typeof hmacHeader === "string" ? hmacHeader : undefined,
          secret: webhookSecret,
          sessionStorage,
          productRegistry,
          auditLog: webhookAuditLog,
        });
        sendJson(res, result.status, result);
        return;
      }

      if (method === "GET" && pathname.startsWith("/storefront-preview/")) {
        const productId = pathname.replace("/storefront-preview/", "");
        const shop =
          requestUrl.searchParams.get("shop") ?? "drapeform-dev.myshopify.com";
        let payload = productRegistry.get(shop, productId)?.payload;
        if (!payload) {
          const synced = await syncPodCatalogToShopify({
            shop,
            provider: "printful",
            shopifyProductId: productId,
            assetBaseUrl: `${originBase}/apps/drapeform`,
            workspaceRoot,
            registry: productRegistry,
          });
          payload = synced.match.payload;
        }
        sendHtml(
          res,
          200,
          renderStorefrontPreviewHtml(payload, `${originBase}/apps/drapeform`),
        );
        return;
      }

      if (
        method === "GET" &&
        (pathname.startsWith("/apps/drapeform/") ||
          pathname.startsWith("/proxy/"))
      ) {
        const sub = pathname
          .replace(/^\/apps\/drapeform/, "")
          .replace(/^\/proxy/, "");

        if (sub === "/engine/drapeform-engine.js") {
          const bundledEnginePath = resolve(
            workspaceRoot,
            "packages/engine-webgpu/dist/browser.js",
          );
          if (isRegularFile(bundledEnginePath)) {
            res.writeHead(200, {
              "Content-Type": "application/javascript; charset=utf-8",
              "Cache-Control": "public, max-age=300",
            });
            res.end(readFileSync(bundledEnginePath));
            return;
          }
          sendJson(res, 503, {
            ok: false,
            error: "Engine bundle missing; run pnpm --filter @drapeform/engine-webgpu build",
          });
          return;
        }

        if (sub.startsWith("/uploads/")) {
          const parts = sub.replace("/uploads/", "").split("/");
          const uploadId = parts[0] ?? "";
          const uploaded = productRegistry.getUpload(uploadId);
          if (!uploaded) {
            sendJson(res, 404, { ok: false, error: "Upload not found" });
            return;
          }
          res.writeHead(200, { "Content-Type": uploaded.contentType });
          res.end(uploaded.bytes);
          return;
        }

        if (sub.startsWith("/extension/assets/")) {
          const rel = normalize(sub.replace("/extension/assets/", "")).replace(
            /^(\.\.[/\\])+/,
            "",
          );
          const filePath = resolve(extensionRoot, "assets", rel);
          if (
            filePath.startsWith(resolve(extensionRoot, "assets")) &&
            isRegularFile(filePath)
          ) {
            const mime =
              MIME_TYPES[extname(filePath)] ?? "application/octet-stream";
            res.writeHead(200, { "Content-Type": mime });
            res.end(readFileSync(filePath));
            return;
          }
        }

        if (sub.startsWith("/weights/")) {
          const rel = normalize(sub.replace("/weights/", "")).replace(
            /^(\.\.[/\\])+/,
            "",
          );
          const filePath = resolve(weightsRoot, rel);
          if (filePath.startsWith(weightsRoot) && isRegularFile(filePath)) {
            const mime =
              MIME_TYPES[extname(filePath)] ?? "application/octet-stream";
            res.writeHead(200, { "Content-Type": mime });
            res.end(readFileSync(filePath));
            return;
          }
        }

        if (sub.startsWith("/assets/")) {
          const rel = normalize(sub.replace("/assets/", "")).replace(
            /^(\.\.[/\\])+/,
            "",
          );
          const filePath = resolve(catalogBuiltRoot, rel);
          if (filePath.startsWith(catalogBuiltRoot) && isRegularFile(filePath)) {
            const mime =
              MIME_TYPES[extname(filePath)] ?? "application/octet-stream";
            res.writeHead(200, { "Content-Type": mime });
            res.end(readFileSync(filePath));
            return;
          }
        }

        sendJson(res, 404, { ok: false, error: `Proxy route not found: ${sub}` });
        return;
      }

      sendJson(res, 404, { ok: false, error: `Route not found: ${pathname}` });
    } catch (error) {
      sendJson(res, 500, {
        ok: false,
        error: error instanceof Error ? error.message : String(error),
      });
    }
  });

  await new Promise<void>((resolveListen) => {
    server.listen(options.port ?? 0, options.host ?? "127.0.0.1", () =>
      resolveListen(),
    );
  });

  const addr = server.address();
  const actualPort =
    typeof addr === "object" && addr ? addr.port : (options.port ?? 0);
  const url = `http://${options.host ?? "127.0.0.1"}:${actualPort}`;

  return {
    server,
    url,
    port: actualPort,
    config,
    sessionStorage,
    productRegistry,
    webhookAuditLog,
    close: () =>
      new Promise<void>((resolveClose, rejectClose) => {
        server.close((err) => (err ? rejectClose(err) : resolveClose()));
      }),
  };
}

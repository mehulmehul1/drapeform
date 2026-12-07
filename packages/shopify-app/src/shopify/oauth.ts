import { createHmac, randomBytes, timingSafeEqual } from "node:crypto";
import { Session } from "@shopify/shopify-api";

export interface ShopifyOAuthConfig {
  apiKey: string;
  apiSecret: string;
  appUrl: string;
  scopes: string[];
  redirectPath?: string;
  tokenExchangeUrl?: string;
  fetchImpl?: typeof fetch;
}

export interface OAuthStateRecord {
  shop: string;
  createdAtMs: number;
}

const SHOP_DOMAIN_RE = /^[a-z0-9][a-z0-9-]*\.myshopify\.com$/i;

export function assertValidShopDomain(shop: string): string {
  const normalized = shop.trim().toLowerCase();
  if (!SHOP_DOMAIN_RE.test(normalized)) {
    throw new Error(`Invalid Shopify shop domain '${shop}'`);
  }
  return normalized;
}

export function pruneOAuthStates(
  pendingStates: Map<string, OAuthStateRecord>,
  nowMs = Date.now(),
  stateTtlMs = 10 * 60 * 1000,
  maxEntries = 1000,
): void {
  for (const [state, record] of pendingStates.entries()) {
    if (nowMs - record.createdAtMs > stateTtlMs) {
      pendingStates.delete(state);
    }
  }
  while (pendingStates.size >= maxEntries) {
    const oldest = pendingStates.keys().next().value;
    if (oldest === undefined) break;
    pendingStates.delete(oldest);
  }
}

export function createOAuthState(shop: string): { state: string; record: OAuthStateRecord } {
  return {
    state: randomBytes(24).toString("hex"),
    record: { shop: assertValidShopDomain(shop), createdAtMs: Date.now() },
  };
}

export function buildShopifyOAuthAuthorizeUrl(
  config: ShopifyOAuthConfig,
  shop: string,
  state: string,
): string {
  const redirectUri = new URL(config.redirectPath ?? "/auth/callback", config.appUrl);
  const url = new URL(`https://${assertValidShopDomain(shop)}/admin/oauth/authorize`);
  url.searchParams.set("client_id", config.apiKey);
  url.searchParams.set("scope", config.scopes.join(","));
  url.searchParams.set("redirect_uri", redirectUri.toString());
  url.searchParams.set("state", state);
  return url.toString();
}

function canonicalizeAdminOauthQuery(searchParams: URLSearchParams): string {
  const normalized = new Map<string, string>();
  for (const [key, value] of searchParams.entries()) {
    if (key === "hmac" || key === "signature") continue;
    const existing = normalized.get(key);
    normalized.set(key, existing === undefined ? value : `${existing},${value}`);
  }
  const canonical = new URLSearchParams();
  for (const key of Array.from(normalized.keys()).sort((a, b) => a.localeCompare(b))) {
    canonical.append(key, normalized.get(key)!);
  }
  return canonical.toString().replace(/\+/g, "%20");
}

export function computeShopifyOAuthHmac(
  searchParams: URLSearchParams,
  apiSecret: string,
): string {
  return createHmac("sha256", apiSecret)
    .update(canonicalizeAdminOauthQuery(searchParams))
    .digest("hex");
}

export function verifyShopifyOAuthHmac(
  searchParams: URLSearchParams,
  apiSecret: string,
): boolean {
  const supplied = searchParams.get("hmac");
  if (!supplied) return false;
  const expected = computeShopifyOAuthHmac(searchParams, apiSecret);
  const a = Buffer.from(supplied, "utf8");
  const b = Buffer.from(expected, "utf8");
  return a.length === b.length && timingSafeEqual(a, b);
}

export function validateOAuthCallback(params: {
  searchParams: URLSearchParams;
  apiSecret: string;
  pendingStates: Map<string, OAuthStateRecord>;
  nowMs?: number;
  stateTtlMs?: number;
}): { shop: string; code: string; state: string } {
  const { searchParams, apiSecret, pendingStates } = params;
  const nowMs = params.nowMs ?? Date.now();
  const stateTtlMs = params.stateTtlMs ?? 10 * 60 * 1000;
  const shopRaw = searchParams.get("shop") ?? "";
  const code = searchParams.get("code") ?? "";
  const state = searchParams.get("state") ?? "";

  if (!code) throw new Error("OAuth callback is missing 'code'");
  if (!state) throw new Error("OAuth callback is missing 'state'");
  const shop = assertValidShopDomain(shopRaw);
  const timestamp = Number(searchParams.get("timestamp") ?? "");
  if (!Number.isInteger(timestamp) || Math.abs(Math.floor(nowMs / 1000) - timestamp) > 90) {
    throw new Error("OAuth callback timestamp is missing or outside the 90 second tolerance");
  }
  if (!verifyShopifyOAuthHmac(searchParams, apiSecret)) {
    throw new Error("OAuth callback HMAC validation failed");
  }

  const pending = pendingStates.get(state);
  if (!pending || pending.shop !== shop || nowMs - pending.createdAtMs > stateTtlMs) {
    throw new Error("OAuth callback state is unknown, expired, or shop-mismatched");
  }
  pendingStates.delete(state);
  return { shop, code, state };
}

export interface ShopifyTokenExchangeResponse {
  access_token: string;
  scope?: string;
  expires_in?: number;
  refresh_token?: string;
  refresh_token_expires_in?: number;
  associated_user_scope?: string;
}

export async function exchangeOAuthCodeForOfflineSession(params: {
  config: ShopifyOAuthConfig;
  shop: string;
  code: string;
  nowMs?: number;
}): Promise<Session> {
  const nowMs = params.nowMs ?? Date.now();
  const shop = assertValidShopDomain(params.shop);
  const endpoint =
    params.config.tokenExchangeUrl ?? `https://${shop}/admin/oauth/access_token`;
  const fetchImpl = params.config.fetchImpl ?? fetch;
  const response = await fetchImpl(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify({
      client_id: params.config.apiKey,
      client_secret: params.config.apiSecret,
      code: params.code,
    }),
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(`Shopify OAuth token exchange failed (${response.status}): ${text}`);
  }
  const token = (await response.json()) as ShopifyTokenExchangeResponse;
  if (!token.access_token) {
    throw new Error("Shopify OAuth token exchange response missing access_token");
  }

  return new Session({
    id: `offline_${shop}`,
    shop,
    state: "offline",
    isOnline: false,
    scope: token.scope ?? params.config.scopes.join(","),
    accessToken: token.access_token,
    expires: token.expires_in ? new Date(nowMs + token.expires_in * 1000) : undefined,
    refreshToken: token.refresh_token,
    refreshTokenExpires: token.refresh_token_expires_in
      ? new Date(nowMs + token.refresh_token_expires_in * 1000)
      : undefined,
  });
}

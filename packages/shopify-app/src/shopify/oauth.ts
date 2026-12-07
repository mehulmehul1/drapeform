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

const SHOP_DOMAIN_RE = /^[a-z0-9][a-z0-9-]*\.myshopify\.com$/i;

export function assertValidShopDomain(shop: string): string {
  const normalized = shop.trim().toLowerCase();
  if (!SHOP_DOMAIN_RE.test(normalized)) {
    throw new Error(`Invalid Shopify shop domain '${shop}'`);
  }
  return normalized;
}

export interface OAuthStateRecord {
  shop: string;
  createdAtMs: number;
  nonce: string;
}

function base64UrlEncode(input: Buffer | string): string {
  return Buffer.from(input).toString("base64url");
}

function signOAuthStatePayload(payload: string, apiSecret: string): string {
  return createHmac("sha256", apiSecret).update(payload).digest("base64url");
}

function encodeOAuthState(record: OAuthStateRecord, apiSecret: string): string {
  const payload = base64UrlEncode(JSON.stringify(record));
  return `v1.${payload}.${signOAuthStatePayload(payload, apiSecret)}`;
}

function decodeOAuthState(state: string, apiSecret: string): OAuthStateRecord {
  const parts = state.split(".");
  if (parts.length !== 3 || parts[0] !== "v1") {
    throw new Error("OAuth state has an invalid format");
  }
  const [, payload, signature] = parts;
  const expected = signOAuthStatePayload(payload!, apiSecret);
  const actualBuf = Buffer.from(signature ?? "", "utf8");
  const expectedBuf = Buffer.from(expected, "utf8");
  if (actualBuf.length !== expectedBuf.length || !timingSafeEqual(actualBuf, expectedBuf)) {
    throw new Error("OAuth state signature validation failed");
  }
  let parsed: Partial<OAuthStateRecord>;
  try {
    parsed = JSON.parse(Buffer.from(payload!, "base64url").toString("utf8")) as Partial<OAuthStateRecord>;
  } catch {
    throw new Error("OAuth state payload is not valid JSON");
  }
  if (
    typeof parsed.shop !== "string" ||
    typeof parsed.createdAtMs !== "number" ||
    !Number.isInteger(parsed.createdAtMs) ||
    typeof parsed.nonce !== "string" ||
    !/^[a-f0-9]{48}$/.test(parsed.nonce)
  ) {
    throw new Error("OAuth state payload is malformed");
  }
  return {
    shop: assertValidShopDomain(parsed.shop),
    createdAtMs: parsed.createdAtMs,
    nonce: parsed.nonce,
  };
}

export function createOAuthState(
  shop: string,
  apiSecret: string,
  nowMs = Date.now(),
): { state: string; record: OAuthStateRecord } {
  const record = {
    shop: assertValidShopDomain(shop),
    createdAtMs: nowMs,
    nonce: randomBytes(24).toString("hex"),
  };
  return { state: encodeOAuthState(record, apiSecret), record };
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
  nowMs?: number;
  stateTtlMs?: number;
}): { shop: string; code: string; state: string } {
  const { searchParams, apiSecret } = params;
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

  let stateRecord: OAuthStateRecord;
  try {
    stateRecord = decodeOAuthState(state, apiSecret);
  } catch (error) {
    throw new Error(`OAuth callback state is invalid: ${error instanceof Error ? error.message : String(error)}`);
  }
  if (stateRecord.shop !== shop || nowMs - stateRecord.createdAtMs > stateTtlMs || stateRecord.createdAtMs > nowMs + 30_000) {
    throw new Error("OAuth callback state is expired or shop-mismatched");
  }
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

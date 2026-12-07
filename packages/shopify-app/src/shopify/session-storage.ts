import "@shopify/shopify-api/adapters/node";
import { chmodSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import {
  ApiVersion,
  LogSeverity,
  RequestedTokenType,
  Session,
  shopifyApi,
} from "@shopify/shopify-api";
import { SHOPIFY_PINNED_API_VERSION } from "../config/distribution.js";

export interface SerializedSession {
  id: string;
  shop: string;
  state: string;
  isOnline: boolean;
  scope?: string;
  expires?: string;
  accessToken?: string;
  refreshToken?: string;
  refreshTokenExpires?: string;
}

export class DrapeformSessionStorage {
  private readonly sessions = new Map<string, Session>();
  private readonly persistencePath?: string;

  constructor(persistencePath?: string) {
    this.persistencePath = persistencePath;
    if (persistencePath && existsSync(persistencePath)) {
      const raw = JSON.parse(
        readFileSync(persistencePath, "utf8"),
      ) as SerializedSession[];
      for (const item of raw) {
        this.sessions.set(item.id, deserializeSession(item));
      }
    }
  }

  async storeSession(session: Session): Promise<boolean> {
    this.sessions.set(session.id, cloneSession(session));
    this.flush();
    return true;
  }

  async loadSession(id: string): Promise<Session | undefined> {
    const found = this.sessions.get(id);
    return found ? cloneSession(found) : undefined;
  }

  async deleteSession(id: string): Promise<boolean> {
    const deleted = this.sessions.delete(id);
    this.flush();
    return deleted;
  }

  async deleteSessions(ids: string[]): Promise<boolean> {
    for (const id of ids) {
      this.sessions.delete(id);
    }
    this.flush();
    return true;
  }

  async findSessionsByShop(shop: string): Promise<Session[]> {
    const result: Session[] = [];
    for (const session of this.sessions.values()) {
      if (session.shop === shop) {
        result.push(cloneSession(session));
      }
    }
    return result;
  }

  async purgeShop(shop: string): Promise<number> {
    let removed = 0;
    for (const [id, session] of this.sessions.entries()) {
      if (session.shop === shop) {
        this.sessions.delete(id);
        removed += 1;
      }
    }
    this.flush();
    return removed;
  }

  listAll(): Session[] {
    return Array.from(this.sessions.values()).map(cloneSession);
  }

  private flush(): void {
    if (!this.persistencePath) return;
    mkdirSync(dirname(this.persistencePath), { recursive: true, mode: 0o700 });
    const serialized: SerializedSession[] = Array.from(
      this.sessions.values(),
    ).map(serializeSession);
    writeFileSync(
      this.persistencePath,
      JSON.stringify(serialized, null, 2),
      { encoding: "utf8", mode: 0o600 },
    );
    chmodSync(this.persistencePath, 0o600);
  }
}

function serializeSession(session: Session): SerializedSession {
  return {
    id: session.id,
    shop: session.shop,
    state: session.state,
    isOnline: session.isOnline,
    scope: session.scope,
    expires: session.expires?.toISOString(),
    accessToken: session.accessToken,
    refreshToken: session.refreshToken,
    refreshTokenExpires: session.refreshTokenExpires?.toISOString(),
  };
}

function deserializeSession(raw: SerializedSession): Session {
  return new Session({
    id: raw.id,
    shop: raw.shop,
    state: raw.state,
    isOnline: raw.isOnline,
    scope: raw.scope,
    expires: raw.expires ? new Date(raw.expires) : undefined,
    accessToken: raw.accessToken,
    refreshToken: raw.refreshToken,
    refreshTokenExpires: raw.refreshTokenExpires
      ? new Date(raw.refreshTokenExpires)
      : undefined,
  });
}

function cloneSession(session: Session): Session {
  return deserializeSession(serializeSession(session));
}

export function isSessionExpiringSoon(
  session: Session,
  skewSeconds = 300,
  nowMs = Date.now(),
): boolean {
  if (!session.expires) return false;
  return session.expires.getTime() - nowMs <= skewSeconds * 1000;
}

export interface RefreshSessionOptions {
  session: Session;
  storage: DrapeformSessionStorage;
  apiKey: string;
  apiSecret: string;
  appUrl?: string;
  fetchImpl?: typeof fetch;
  nowMs?: number;
}

export interface RefreshSessionResult {
  session: Session;
  refreshed: boolean;
  reason: "still_valid" | "refreshed_via_grant" | "no_refresh_token";
}

export async function refreshExpiringOfflineSession(
  options: RefreshSessionOptions,
): Promise<RefreshSessionResult> {
  const {
    session,
    storage,
    apiKey,
    apiSecret,
    fetchImpl,
    nowMs = Date.now(),
  } = options;

  if (!isSessionExpiringSoon(session, 300, nowMs)) {
    return { session, refreshed: false, reason: "still_valid" };
  }

  if (!session.refreshToken) {
    return { session, refreshed: false, reason: "no_refresh_token" };
  }

  if (
    session.refreshTokenExpires &&
    session.refreshTokenExpires.getTime() <= nowMs
  ) {
    throw new Error(
      `Offline refresh token for shop '${session.shop}' is expired; re-authentication required`,
    );
  }

  let updatedSession: Session;

  if (fetchImpl) {
    const response = await fetchImpl(
      `https://${session.shop}/admin/oauth/access_token`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          client_id: apiKey,
          client_secret: apiSecret,
          grant_type: "refresh_token",
          refresh_token: session.refreshToken,
        }),
      },
    );
    if (!response.ok) {
      const text = await response.text();
      throw new Error(
        `Shopify refresh_token exchange failed (${response.status}): ${text}`,
      );
    }
    const tokenJson = (await response.json()) as {
      access_token: string;
      scope?: string;
      expires_in?: number;
      refresh_token?: string;
      refresh_token_expires_in?: number;
    };

    updatedSession = new Session({
      id: session.id,
      shop: session.shop,
      state: session.state,
      isOnline: false,
      scope: tokenJson.scope ?? session.scope,
      accessToken: tokenJson.access_token,
      expires: tokenJson.expires_in
        ? new Date(nowMs + tokenJson.expires_in * 1000)
        : session.expires,
      refreshToken: tokenJson.refresh_token ?? session.refreshToken,
      refreshTokenExpires: tokenJson.refresh_token_expires_in
        ? new Date(nowMs + tokenJson.refresh_token_expires_in * 1000)
        : session.refreshTokenExpires,
    });
  } else {
    const hostUrl = new URL(options.appUrl ?? "https://internal.drapeform.app");
    const api = shopifyApi({
      apiKey,
      apiSecretKey: apiSecret,
      apiVersion: ApiVersion.January26,
      isEmbeddedApp: true,
      hostName: hostUrl.host,
      hostScheme: hostUrl.protocol.replace(":", "") as "https" | "http",
      logger: { level: LogSeverity.Error },
    });
    const refreshed = await api.auth.refreshToken({
      shop: session.shop,
      refreshToken: session.refreshToken,
    });
    updatedSession = refreshed.session;
  }

  await storage.storeSession(updatedSession);
  return {
    session: updatedSession,
    refreshed: true,
    reason: "refreshed_via_grant",
  };
}

export async function exchangeForExpiringOfflineToken(params: {
  shop: string;
  sessionToken: string;
  apiKey: string;
  apiSecret: string;
  appUrl: string;
  storage?: DrapeformSessionStorage;
}): Promise<Session> {
  const url = new URL(params.appUrl);
  const api = shopifyApi({
    apiKey: params.apiKey,
    apiSecretKey: params.apiSecret,
    apiVersion: ApiVersion.January26,
    isEmbeddedApp: true,
    hostName: url.host,
    hostScheme: url.protocol.replace(":", "") as "https" | "http",
    logger: { level: LogSeverity.Error },
  });

  if (api.config.apiVersion !== SHOPIFY_PINNED_API_VERSION) {
    throw new Error(`Expected pinned API version ${SHOPIFY_PINNED_API_VERSION}`);
  }

  const { session } = await api.auth.tokenExchange({
    shop: params.shop,
    sessionToken: params.sessionToken,
    requestedTokenType: RequestedTokenType.OfflineAccessToken,
    expiring: true,
  });

  if (params.storage) {
    await params.storage.storeSession(session);
  }
  return session;
}

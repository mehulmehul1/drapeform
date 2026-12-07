import type { SizeCode } from "@drapeform/schema";
import { PRINTFUL_FIXTURE_PRODUCTS } from "./fixtures.js";
import type { PodAdapterMode, PodCatalogProduct } from "./types.js";

export interface PrintfulAdapterOptions {
  accessToken?: string;
  clientId?: string;
  clientSecret?: string;
  baseUrl?: string;
  fetchImpl?: typeof fetch;
  fixtureMode?: boolean;
}

export interface PrintfulOAuthTokenResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  refresh_token?: string;
}

export interface PrintfulCatalogProductV2 {
  id: number;
  name: string;
  type: string;
  brand?: string;
  variants?: Array<{ id: number; name?: string; size?: string }>;
}

export interface PrintfulStoreProductSummary {
  id: number;
  external_id?: string;
  name: string;
  sku?: string;
  catalog_product_id?: number;
  thumbnail_url?: string;
  sync_variants?: Array<{
    id: number;
    sku?: string;
    size?: string;
    product?: { product_id?: number };
    files?: Array<{
      type?: string;
      preview_url?: string;
      url?: string;
      dpi?: number;
      width?: number;
      height?: number;
    }>;
  }>;
}

export interface PrintfulFileUploadResult {
  id: string;
  url: string;
  filename: string;
  mode: PodAdapterMode;
}

const VALID_SIZES = new Set<SizeCode>(["XS", "S", "M", "L", "XL", "2XL", "3XL"]);

function normalizeSize(raw?: string): SizeCode {
  const upper = (raw ?? "M").toUpperCase();
  return VALID_SIZES.has(upper as SizeCode) ? (upper as SizeCode) : "M";
}

export class PrintfulAdapter {
  readonly baseUrl: string;
  readonly mode: PodAdapterMode;
  private accessToken?: string;
  private readonly clientId?: string;
  private readonly clientSecret?: string;
  private readonly fetchImpl: typeof fetch;

  constructor(options: PrintfulAdapterOptions = {}) {
    this.accessToken = options.accessToken ?? process.env.PRINTFUL_ACCESS_TOKEN;
    this.clientId = options.clientId ?? process.env.PRINTFUL_CLIENT_ID;
    this.clientSecret = options.clientSecret ?? process.env.PRINTFUL_CLIENT_SECRET;
    this.baseUrl = (options.baseUrl ?? "https://api.printful.com").replace(/\/+$/, "");
    this.fetchImpl = options.fetchImpl ?? fetch;

    const forceFixture =
      options.fixtureMode ?? process.env.DRAPEFORM_FIXTURE_MODE === "true";
    const hasCreds = Boolean(
      this.accessToken || (this.clientId && this.clientSecret),
    );
    this.mode = !forceFixture && hasCreds ? "live" : "fixture";
  }

  async ensureAccessToken(): Promise<string> {
    if (this.mode === "fixture") {
      return "fixture-printful-token";
    }
    if (this.accessToken) {
      return this.accessToken;
    }
    const response = await this.fetchImpl(`${this.baseUrl}/oauth/token`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        grant_type: "client_credentials",
        client_id: this.clientId,
        client_secret: this.clientSecret,
      }),
    });
    if (!response.ok) {
      throw new Error(
        `Printful OAuth 2.0 token request failed (${response.status})`,
      );
    }
    const token = (await response.json()) as PrintfulOAuthTokenResponse;
    this.accessToken = token.access_token;
    return this.accessToken;
  }

  async fetchCatalogProductV2(
    catalogProductId: string | number = 298,
  ): Promise<PrintfulCatalogProductV2> {
    if (this.mode === "fixture") {
      const fixture =
        PRINTFUL_FIXTURE_PRODUCTS.find(
          (p) => p.catalogProductId === String(catalogProductId),
        ) ?? PRINTFUL_FIXTURE_PRODUCTS[0]!;
      return {
        id: Number(fixture.catalogProductId),
        name: fixture.title,
        type: fixture.productType,
        variants: fixture.variants.map((v) => ({
          id: Number(v.variantId),
          size: v.size,
        })),
      };
    }

    const token = await this.ensureAccessToken();
    const res = await this.fetchImpl(
      `${this.baseUrl}/v2/catalog-products/${catalogProductId}`,
      {
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: "application/json",
        },
      },
    );
    if (!res.ok) {
      throw new Error(
        `Printful v2 catalog-products/${catalogProductId} failed (${res.status})`,
      );
    }
    const json = (await res.json()) as { data?: PrintfulCatalogProductV2 };
    if (!json.data) {
      throw new Error("Printful v2 catalog-products returned empty data");
    }
    return json.data;
  }

  async listStoreProducts(): Promise<PodCatalogProduct[]> {
    if (this.mode === "fixture") {
      return PRINTFUL_FIXTURE_PRODUCTS;
    }

    const token = await this.ensureAccessToken();
    const res = await this.fetchImpl(`${this.baseUrl}/store/products`, {
      headers: {
        Authorization: `Bearer ${token}`,
        Accept: "application/json",
      },
    });
    if (!res.ok) {
      throw new Error(`Printful store/products failed (${res.status})`);
    }
    const listJson = (await res.json()) as {
      result?: PrintfulStoreProductSummary[];
    };
    const items = listJson.result ?? [];
    if (items.length === 0) {
      return [];
    }

    const mapped: PodCatalogProduct[] = [];
    for (const item of items) {
      const detailRes = await this.fetchImpl(
        `${this.baseUrl}/store/products/${item.id}`,
        {
          headers: {
            Authorization: `Bearer ${token}`,
            Accept: "application/json",
          },
        },
      );
      const detailJson = detailRes.ok
        ? ((await detailRes.json()) as {
            result?: {
              sync_product?: PrintfulStoreProductSummary;
              sync_variants?: PrintfulStoreProductSummary["sync_variants"];
            };
          })
        : {};
      const syncVariants =
        detailJson.result?.sync_variants ?? item.sync_variants ?? [];
      const firstCatalogId =
        syncVariants[0]?.product?.product_id ?? item.catalog_product_id ?? 298;

      const placements = syncVariants
        .flatMap((variant) => variant.files ?? [])
        .filter((f) => Boolean(f.url || f.preview_url))
        .map((f) => ({
          placement: f.type ?? "front",
          imageUrl: f.url ?? f.preview_url ?? "",
          widthPx: f.width ?? 3375,
          heightPx: f.height ?? 2850,
          dpi: f.dpi ?? 150,
        }));

      mapped.push({
        provider: "printful",
        catalogProductId: String(firstCatalogId),
        storeProductId: String(item.id),
        sku:
          item.sku ??
          syncVariants[0]?.sku ??
          (String(firstCatalogId) === "298"
            ? "PF-AOP-HW-BIKINI-SET"
            : `PF-${item.id}`),
        title: item.name,
        archetype:
          String(firstCatalogId) === "298"
            ? "high_waisted_bikini_set"
            : "custom_printful_garment",
        productType: "Swimwear",
        placements,
        variants: syncVariants.map((v) => ({
          variantId: String(v.id),
          sku: v.sku ?? `PF-${v.id}`,
          size: normalizeSize(v.size),
        })),
        sourceMode: "live",
      });
    }

    return mapped;
  }

  async registerPrintFile(params: {
    filename: string;
    url: string;
  }): Promise<PrintfulFileUploadResult> {
    if (this.mode === "fixture") {
      return {
        id: `pf-file-fixture-${Date.now()}`,
        url: params.url,
        filename: params.filename,
        mode: "fixture",
      };
    }

    const token = await this.ensureAccessToken();
    const res = await this.fetchImpl(`${this.baseUrl}/v2/files`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ url: params.url, filename: params.filename }),
    });
    if (!res.ok) {
      throw new Error(`Printful v2/files upload failed (${res.status})`);
    }
    const json = (await res.json()) as {
      data?: { id?: string | number; url?: string };
    };
    return {
      id: String(json.data?.id ?? `pf-file-${Date.now()}`),
      url: json.data?.url ?? params.url,
      filename: params.filename,
      mode: "live",
    };
  }
}

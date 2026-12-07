import { PRINTIFY_FIXTURE_PRODUCTS } from "./fixtures.js";
import type { PodAdapterMode, PodCatalogProduct } from "./types.js";

export interface PrintifyAdapterOptions {
  apiToken?: string;
  shopId?: string;
  baseUrl?: string;
  fetchImpl?: typeof fetch;
  fixtureMode?: boolean;
}

export interface PrintifyBlueprint {
  id: number;
  title: string;
  description?: string;
  brand?: string;
}

export class PrintifyAdapter {
  readonly baseUrl: string;
  readonly mode: PodAdapterMode;
  private readonly apiToken?: string;
  private readonly shopId?: string;
  private readonly fetchImpl: typeof fetch;

  constructor(options: PrintifyAdapterOptions = {}) {
    this.apiToken = options.apiToken ?? process.env.PRINTIFY_API_TOKEN;
    this.shopId = options.shopId ?? process.env.PRINTIFY_SHOP_ID;
    this.baseUrl = (options.baseUrl ?? "https://api.printify.com").replace(/\/+$/, "");
    this.fetchImpl = options.fetchImpl ?? fetch;

    const forceFixture =
      options.fixtureMode ?? process.env.DRAPEFORM_FIXTURE_MODE === "true";
    this.mode =
      !forceFixture && Boolean(this.apiToken && this.shopId) ? "live" : "fixture";
  }

  async listBlueprints(): Promise<PrintifyBlueprint[]> {
    if (this.mode === "fixture") {
      return PRINTIFY_FIXTURE_PRODUCTS.map((p) => ({
        id: Number(p.catalogProductId),
        title: p.title,
        brand: "Printify Fixture",
      }));
    }

    const res = await this.fetchImpl(`${this.baseUrl}/v1/catalog/blueprints.json`, {
      headers: {
        Authorization: `Bearer ${this.apiToken}`,
        Accept: "application/json",
      },
    });
    if (!res.ok) {
      throw new Error(`Printify v1 catalog blueprints failed (${res.status})`);
    }
    return (await res.json()) as PrintifyBlueprint[];
  }

  async listStoreProducts(): Promise<PodCatalogProduct[]> {
    if (this.mode === "fixture") {
      return PRINTIFY_FIXTURE_PRODUCTS;
    }

    const res = await this.fetchImpl(
      `${this.baseUrl}/v1/shops/${this.shopId}/products.json`,
      {
        headers: {
          Authorization: `Bearer ${this.apiToken}`,
          Accept: "application/json",
        },
      },
    );
    if (!res.ok) {
      throw new Error(`Printify v1 shop products failed (${res.status})`);
    }
    const json = (await res.json()) as {
      data?: Array<{
        id: string;
        title: string;
        blueprint_id: number;
        variants?: Array<{ id: number; sku: string; title?: string }>;
        print_areas?: Array<{
          placeholders?: Array<{
            position: string;
            images?: Array<{
              src?: string;
              width?: number;
              height?: number;
            }>;
          }>;
        }>;
      }>;
    };

    return (json.data ?? []).map((item) => {
      const placements = (item.print_areas ?? []).flatMap((area) =>
        (area.placeholders ?? []).flatMap((ph) =>
          (ph.images ?? [])
            .filter((img) => Boolean(img.src))
            .map((img) => ({
              placement: ph.position,
              imageUrl: img.src ?? "",
              widthPx: img.width ?? 4500,
              heightPx: img.height ?? 5100,
              dpi: 300,
            })),
        ),
      );

      return {
        provider: "printify",
        catalogProductId: String(item.blueprint_id),
        storeProductId: item.id,
        sku: item.variants?.[0]?.sku ?? `PY-${item.blueprint_id}`,
        title: item.title,
        archetype: "dtg_unisex_tee",
        productType: "Apparel",
        placements,
        variants: (item.variants ?? []).map((v) => ({
          variantId: String(v.id),
          sku: v.sku,
          size: "M" as const,
        })),
        sourceMode: "live",
      };
    });
  }
}

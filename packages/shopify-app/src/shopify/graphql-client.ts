import { SHOPIFY_PINNED_API_VERSION } from "../config/distribution.js";
import type { DrapeformViewerPayload } from "../services/pod/types.js";

export const SHOPIFY_GRAPHQL_API_VERSION = SHOPIFY_PINNED_API_VERSION;

const REST_ADMIN_PATH_PATTERN = /\/admin\/(?:api\/[^/]+\/)?[^?#]+\.json(?:$|[?#])/i;

export class ShopifyRestForbiddenError extends Error {
  constructor(urlOrOperation: string) {
    super(
      `Drapeform 2026 compliance violation: REST Admin API usage is strictly forbidden (${urlOrOperation}). Use GraphQL Admin API ${SHOPIFY_GRAPHQL_API_VERSION}.`,
    );
    this.name = "ShopifyRestForbiddenError";
  }
}

export function assertGraphqlOnlyUrl(url: string): void {
  const parsed = new URL(url);
  if (
    REST_ADMIN_PATH_PATTERN.test(parsed.pathname) &&
    !parsed.pathname.endsWith("/graphql.json")
  ) {
    throw new ShopifyRestForbiddenError(url);
  }
  if (!parsed.pathname.endsWith(`/admin/api/${SHOPIFY_GRAPHQL_API_VERSION}/graphql.json`)) {
    throw new Error(
      `Shopify Admin GraphQL endpoint must target /admin/api/${SHOPIFY_GRAPHQL_API_VERSION}/graphql.json (received ${parsed.pathname})`,
    );
  }
}

export interface GraphqlResponse<T> {
  data?: T;
  errors?: Array<{ message: string; extensions?: Record<string, unknown> }>;
  extensions?: Record<string, unknown>;
}

export interface ShopifyGraphqlClientOptions {
  shop: string;
  accessToken?: string;
  apiVersion?: typeof SHOPIFY_GRAPHQL_API_VERSION;
  fetchImpl?: typeof fetch;
  fixtureMode?: boolean;
}

export interface ShopInfoResult {
  id: string;
  name: string;
  myshopifyDomain: string;
  planDisplayName: string;
  mode: "live" | "fixture";
}

export interface MetafieldWriteResult {
  mode: "live" | "fixture";
  productGid: string;
  metafieldId: string;
  namespace: "drapeform";
  key: "viewer_payload";
  apiVersion: typeof SHOPIFY_GRAPHQL_API_VERSION;
  endpoint: string;
  userErrors: Array<{ field?: string[]; message: string }>;
}

export const SHOP_INFO_QUERY = `#graphql
  query DrapeformShopInfo {
    shop {
      id
      name
      myshopifyDomain
      plan {
        displayName
      }
    }
  }
`;

export const METAFIELD_DEFINITION_CREATE_MUTATION = `#graphql
  mutation DrapeformCreateViewerMetafieldDefinition($definition: MetafieldDefinitionInput!) {
    metafieldDefinitionCreate(definition: $definition) {
      createdDefinition {
        id
        name
        namespace
        key
      }
      userErrors {
        field
        message
      }
    }
  }
`;

export const METAFIELDS_SET_MUTATION = `#graphql
  mutation DrapeformSetViewerPayload($metafields: [MetafieldsSetInput!]!) {
    metafieldsSet(metafields: $metafields) {
      metafields {
        id
        namespace
        key
        type
        value
        updatedAt
      }
      userErrors {
        field
        message
      }
    }
  }
`;

export class ShopifyGraphqlClient {
  readonly shop: string;
  readonly apiVersion = SHOPIFY_GRAPHQL_API_VERSION;
  readonly endpoint: string;
  readonly mode: "live" | "fixture";
  private readonly accessToken?: string;
  private readonly fetchImpl: typeof fetch;
  private readonly fixtureMetafields = new Map<string, DrapeformViewerPayload>();

  constructor(options: ShopifyGraphqlClientOptions) {
    this.shop = options.shop;
    this.accessToken = options.accessToken;
    this.fetchImpl = options.fetchImpl ?? fetch;
    this.endpoint = `https://${this.shop}/admin/api/${this.apiVersion}/graphql.json`;
    assertGraphqlOnlyUrl(this.endpoint);

    const forceFixture = options.fixtureMode ?? false;
    this.mode = !forceFixture && Boolean(this.accessToken) ? "live" : "fixture";
  }

  async query<TData = Record<string, unknown>>(
    document: string,
    variables: Record<string, unknown> = {},
  ): Promise<GraphqlResponse<TData>> {
    assertGraphqlOnlyUrl(this.endpoint);

    if (this.mode === "fixture") {
      return this.executeFixtureQuery<TData>(document, variables);
    }

    const response = await this.fetchImpl(this.endpoint, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Shopify-Access-Token": this.accessToken ?? "",
      },
      body: JSON.stringify({ query: document, variables }),
    });

    if (!response.ok) {
      const body = await response.text();
      throw new Error(
        `Shopify GraphQL ${this.apiVersion} request failed (${response.status}): ${body}`,
      );
    }

    return (await response.json()) as GraphqlResponse<TData>;
  }

  async fetchShopInfo(): Promise<ShopInfoResult> {
    const res = await this.query<{
      shop: {
        id: string;
        name: string;
        myshopifyDomain: string;
        plan: { displayName: string };
      };
    }>(SHOP_INFO_QUERY);

    if (res.errors?.length) {
      throw new Error(res.errors.map((e) => e.message).join("; "));
    }
    const shop = res.data?.shop;
    if (!shop) {
      throw new Error("Shopify GraphQL shop query returned empty payload");
    }
    return {
      id: shop.id,
      name: shop.name,
      myshopifyDomain: shop.myshopifyDomain,
      planDisplayName: shop.plan.displayName,
      mode: this.mode,
    };
  }

  async ensureDrapeformMetafieldDefinition(): Promise<{
    definitionId: string;
    mode: "live" | "fixture";
  }> {
    const res = await this.query<{
      metafieldDefinitionCreate: {
        createdDefinition: { id: string } | null;
        userErrors: Array<{ field?: string[]; message: string }>;
      };
    }>(METAFIELD_DEFINITION_CREATE_MUTATION, {
      definition: {
        name: "Drapeform 3D Viewer Payload",
        namespace: "drapeform",
        key: "viewer_payload",
        type: "json",
        ownerType: "PRODUCT",
        access: {
          storefront: "PUBLIC_READ",
        },
      },
    });

    const created = res.data?.metafieldDefinitionCreate;
    return {
      definitionId:
        created?.createdDefinition?.id ??
        "gid://shopify/MetafieldDefinition/drapeform-viewer-payload",
      mode: this.mode,
    };
  }

  async writeViewerPayloadMetafield(
    productGid: string,
    payload: DrapeformViewerPayload,
  ): Promise<MetafieldWriteResult> {
    if (!productGid.startsWith("gid://shopify/Product/")) {
      throw new Error(
        `Expected Shopify Product GID (gid://shopify/Product/...), got '${productGid}'`,
      );
    }

    const res = await this.query<{
      metafieldsSet: {
        metafields: Array<{
          id: string;
          namespace: string;
          key: string;
          value: string;
        }>;
        userErrors: Array<{ field?: string[]; message: string }>;
      };
    }>(METAFIELDS_SET_MUTATION, {
      metafields: [
        {
          ownerId: productGid,
          namespace: "drapeform",
          key: "viewer_payload",
          type: "json",
          value: JSON.stringify(payload),
        },
      ],
    });

    if (res.errors?.length) {
      throw new Error(res.errors.map((e) => e.message).join("; "));
    }

    const result = res.data?.metafieldsSet;
    const userErrors = result?.userErrors ?? [];
    if (userErrors.length > 0) {
      throw new Error(
        `metafieldsSet userErrors: ${userErrors.map((e) => e.message).join("; ")}`,
      );
    }

    const first = result?.metafields?.[0];
    return {
      mode: this.mode,
      productGid,
      metafieldId: first?.id ?? `gid://shopify/Metafield/fixture-${Date.now()}`,
      namespace: "drapeform",
      key: "viewer_payload",
      apiVersion: this.apiVersion,
      endpoint: this.endpoint,
      userErrors,
    };
  }

  getFixtureMetafield(productGid: string): DrapeformViewerPayload | undefined {
    return this.fixtureMetafields.get(productGid);
  }

  private executeFixtureQuery<TData>(
    document: string,
    variables: Record<string, unknown>,
  ): GraphqlResponse<TData> {
    if (document.includes("DrapeformShopInfo")) {
      return {
        data: {
          shop: {
            id: "gid://shopify/Shop/1000001",
            name: "Drapeform Dev Swimwear",
            myshopifyDomain: this.shop,
            plan: { displayName: "Developer Preview" },
          },
        } as TData,
      };
    }

    if (document.includes("DrapeformCreateViewerMetafieldDefinition")) {
      return {
        data: {
          metafieldDefinitionCreate: {
            createdDefinition: {
              id: "gid://shopify/MetafieldDefinition/9001",
              name: "Drapeform 3D Viewer Payload",
              namespace: "drapeform",
              key: "viewer_payload",
            },
            userErrors: [],
          },
        } as TData,
      };
    }

    if (document.includes("DrapeformSetViewerPayload")) {
      const inputs = (variables.metafields ?? []) as Array<{
        ownerId: string;
        namespace: string;
        key: string;
        type: string;
        value: string;
      }>;
      const saved = inputs.map((input, idx) => {
        if (input.namespace === "drapeform" && input.key === "viewer_payload") {
          this.fixtureMetafields.set(
            input.ownerId,
            JSON.parse(input.value) as DrapeformViewerPayload,
          );
        }
        return {
          id: `gid://shopify/Metafield/${9100 + idx}`,
          namespace: input.namespace,
          key: input.key,
          type: input.type,
          value: input.value,
          updatedAt: new Date().toISOString(),
        };
      });

      return {
        data: {
          metafieldsSet: {
            metafields: saved,
            userErrors: [],
          },
        } as TData,
      };
    }

    if (document.includes("appSubscriptionCreate")) {
      const name = String(variables.name ?? "Drapeform Plan");
      return {
        data: {
          appSubscriptionCreate: {
            confirmationUrl: `https://${this.shop}/admin/charges/99001/confirm_recurring`,
            appSubscription: {
              id: "gid://shopify/AppSubscription/99001",
              name,
              status: "PENDING",
            },
            userErrors: [],
          },
        } as TData,
      };
    }

    if (document.includes("appUsageRecordCreate")) {
      return {
        data: {
          appUsageRecordCreate: {
            appUsageRecord: {
              id: `gid://shopify/AppUsageRecord/${Date.now()}`,
              description: String(variables.description ?? "3D Try-On session"),
            },
            userErrors: [],
          },
        } as TData,
      };
    }

    return {
      data: {} as TData,
    };
  }
}

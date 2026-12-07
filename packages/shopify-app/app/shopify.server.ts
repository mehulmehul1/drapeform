import {
  ApiVersion,
  AppDistribution,
  BillingInterval,
  shopifyApp,
  type AdminContext,
  type LoginError,
  type WebhookContext,
} from "@shopify/shopify-app-react-router/server";
import {
  loadDistributionConfig,
  type AppDistributionTarget,
} from "../src/config/distribution.js";
import { DRAPEFORM_BILLING_PLANS } from "../src/shopify/billing.js";
import { DrapeformSessionStorage } from "../src/shopify/session-storage.js";

const target =
  (process.env.DRAPEFORM_DISTRIBUTION as AppDistributionTarget | undefined) ??
  "internal";
const distributionConfig = loadDistributionConfig(target);

export const drapeformSessionStorage = new DrapeformSessionStorage(
  process.env.DRAPEFORM_SESSION_STORAGE_PATH,
);

const shopify = shopifyApp({
  apiKey:
    process.env.SHOPIFY_API_KEY || distributionConfig.toml.client_id,
  apiSecretKey:
    process.env.SHOPIFY_API_SECRET || "drapeform-dev-placeholder-secret",
  apiVersion: ApiVersion.January26,
  scopes:
    process.env.SCOPES?.split(",").map((s) => s.trim()).filter(Boolean) ??
    distributionConfig.scopes,
  appUrl:
    process.env.SHOPIFY_APP_URL || distributionConfig.toml.application_url,
  authPathPrefix: "/auth",
  sessionStorage: drapeformSessionStorage,
  distribution:
    target === "public"
      ? AppDistribution.AppStore
      : AppDistribution.SingleMerchant,
  future: {
    expiringOfflineAccessTokens: true,
  },
  billing:
    target === "public"
      ? {
          [DRAPEFORM_BILLING_PLANS.starter.name]: {
            lineItems: [
              {
                amount: DRAPEFORM_BILLING_PLANS.starter.monthlyUsd,
                currencyCode: "USD",
                interval: BillingInterval.Every30Days,
              },
            ],
          },
          [DRAPEFORM_BILLING_PLANS.pro.name]: {
            lineItems: [
              {
                amount: DRAPEFORM_BILLING_PLANS.pro.monthlyUsd,
                currencyCode: "USD",
                interval: BillingInterval.Every30Days,
              },
            ],
          },
        }
      : undefined,
});

export const apiVersion = ApiVersion.January26;

export const addDocumentResponseHeaders = (
  request: Request,
  headers: Headers,
): void => {
  shopify.addDocumentResponseHeaders(request, headers);
};

export const authenticate: {
  admin: (request: Request) => Promise<AdminContext>;
  webhook: (request: Request) => Promise<WebhookContext>;
} = {
  admin: (request) =>
    shopify.authenticate.admin(request) as unknown as Promise<AdminContext>,
  webhook: (request) => shopify.authenticate.webhook(request),
};

export const login = (request: Request): Promise<LoginError | never> =>
  shopify.login(request);

export const sessionStorage: DrapeformSessionStorage = drapeformSessionStorage;

export const boundary = {
  error: (error: unknown): string => {
    const message =
      error instanceof Error ? error.message : "Unexpected Shopify route error";
    return `Drapeform Error: ${message}`;
  },
  headers: (headersArgs: {
    loaderHeaders?: Headers;
    parentHeaders?: Headers;
    actionHeaders?: Headers;
  }): Headers => {
    return (
      headersArgs.loaderHeaders ?? headersArgs.parentHeaders ?? new Headers()
    );
  },
};

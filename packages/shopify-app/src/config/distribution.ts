import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { parse as parseToml } from "smol-toml";
import { z } from "zod";

export type AppDistributionTarget = "internal" | "public";

export const SHOPIFY_PINNED_API_VERSION = "2026-01" as const;

export const MANDATORY_GDPR_TOPICS = [
  "customers/data_request",
  "customers/redact",
  "shop/redact",
] as const;

const WebhookSubscriptionSchema = z.object({
  topics: z.array(z.string().min(1)).optional(),
  compliance_topics: z.array(z.string().min(1)).optional(),
  uri: z.string().min(1),
});

export const ShopifyAppTomlSchema = z.object({
  client_id: z.string().min(1),
  name: z.string().min(1),
  handle: z.string().min(1),
  application_url: z.string().url(),
  embedded: z.boolean(),
  extension_directories: z.array(z.string().min(1)).min(1),
  web_directories: z.array(z.string().min(1)).min(1),
  allowed_sources: z.array(z.string().url()).min(1),
  build: z.object({
    automatically_update_urls_on_dev: z.boolean(),
    include_config_on_deploy: z.boolean(),
  }),
  access: z.object({
    admin: z.object({
      direct_api_mode: z.enum(["online", "offline"]),
      embedded_app_direct_api_access: z.boolean(),
    }),
  }),
  access_scopes: z.object({
    scopes: z.string().min(1),
  }),
  auth: z.object({
    redirect_urls: z.array(z.string().url()).min(1),
  }),
  webhooks: z.object({
    api_version: z.literal(SHOPIFY_PINNED_API_VERSION),
    subscriptions: z.array(WebhookSubscriptionSchema).min(3),
  }),
  app_proxy: z.object({
    url: z.string().url(),
    subpath: z.string().min(1),
    prefix: z.enum(["apps", "a", "community", "tools"]),
  }),
  pos: z.object({
    embedded: z.boolean(),
  }),
});

export type ShopifyAppToml = z.infer<typeof ShopifyAppTomlSchema>;

export interface StaticEgressConfig {
  required: true;
  configuredIps: string[];
  mode: "configured" | "unconfigured-local";
  documentationNote: string;
}

export interface DistributionConfig {
  target: AppDistributionTarget;
  tomlPath: string;
  toml: ShopifyAppToml;
  apiVersion: typeof SHOPIFY_PINNED_API_VERSION;
  billingRequired: boolean;
  scopes: string[];
  gdprComplianceTopics: string[];
  allowedSources: string[];
  staticEgress: StaticEgressConfig;
}

const IPV4_CIDR_RE =
  /^(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\/(?:3[0-2]|[12]?\d))?$/;

export function resolvePackageRoot(startDir?: string): string {
  const candidates = [
    startDir,
    process.cwd(),
    resolve(process.cwd(), "packages/shopify-app"),
    resolve(process.cwd(), "../../packages/shopify-app"),
    resolve(import.meta.dirname, "../.."),
    resolve(import.meta.dirname, "../../.."),
  ].filter((v): v is string => Boolean(v));

  for (const candidate of candidates) {
    if (
      existsSync(resolve(candidate, "shopify.app.internal.toml")) &&
      existsSync(resolve(candidate, "shopify.app.public.toml"))
    ) {
      return candidate;
    }
  }
  throw new Error(
    `Unable to locate shopify-app package root containing shopify.app.internal.toml from: ${candidates.join(", ")}`,
  );
}

export function resolveWorkspaceRoot(startDir?: string): string {
  let dir = resolve(startDir ?? resolvePackageRoot());
  for (let i = 0; i < 6; i++) {
    if (existsSync(resolve(dir, "pnpm-workspace.yaml"))) {
      return dir;
    }
    const parent = resolve(dir, "..");
    if (parent === dir) break;
    dir = parent;
  }
  return resolve(resolvePackageRoot(startDir), "../..");
}

export function parseStaticEgressIps(
  raw = process.env.DRAPEFORM_STATIC_EGRESS_IPS ?? "",
): StaticEgressConfig {
  const ips = raw
    .split(",")
    .map((entry) => entry.trim())
    .filter(Boolean);

  for (const ip of ips) {
    if (!IPV4_CIDR_RE.test(ip)) {
      throw new Error(
        `Invalid static egress IP/CIDR entry '${ip}' in DRAPEFORM_STATIC_EGRESS_IPS`,
      );
    }
  }

  return {
    required: true,
    configuredIps: ips,
    mode: ips.length > 0 ? "configured" : "unconfigured-local",
    documentationNote:
      "Production Shopify Admin GraphQL 2026-01, Printful, and Printify outbound requests must route via fixed NAT static egress IPs.",
  };
}

export function loadDistributionConfig(
  target: AppDistributionTarget = (process.env.DRAPEFORM_DISTRIBUTION as AppDistributionTarget) ||
    "internal",
  packageRoot?: string,
): DistributionConfig {
  if (target !== "internal" && target !== "public") {
    throw new Error(
      `Unsupported DRAPEFORM_DISTRIBUTION '${String(target)}'; expected 'internal' or 'public'`,
    );
  }

  const root = resolvePackageRoot(packageRoot);
  const filename =
    target === "internal" ? "shopify.app.internal.toml" : "shopify.app.public.toml";
  const tomlPath = resolve(root, filename);
  const rawToml = readFileSync(tomlPath, "utf8");
  const parsed = parseToml(rawToml);
  const toml = ShopifyAppTomlSchema.parse(parsed);

  const gdprComplianceTopics = Array.from(
    new Set(
      toml.webhooks.subscriptions.flatMap((sub) => sub.compliance_topics ?? []),
    ),
  );

  for (const topic of MANDATORY_GDPR_TOPICS) {
    if (!gdprComplianceTopics.includes(topic)) {
      throw new Error(
        `${filename} is missing mandatory GDPR compliance topic '${topic}'`,
      );
    }
  }

  if (target === "public") {
    const regularTopics = toml.webhooks.subscriptions.flatMap(
      (sub) => sub.topics ?? [],
    );
    if (!regularTopics.includes("app_subscriptions/update")) {
      throw new Error(
        "shopify.app.public.toml must subscribe to 'app_subscriptions/update' for public billing compliance",
      );
    }
  }

  const scopes = toml.access_scopes.scopes
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);

  return {
    target,
    tomlPath,
    toml,
    apiVersion: toml.webhooks.api_version,
    billingRequired: target === "public",
    scopes,
    gdprComplianceTopics,
    allowedSources: toml.allowed_sources,
    staticEgress: parseStaticEgressIps(),
  };
}

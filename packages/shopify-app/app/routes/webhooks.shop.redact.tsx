import type { ActionFunctionArgs } from "react-router";
import { handleShopifyWebhook } from "../../src/shopify/webhooks.js";
import { sharedRegistry } from "../registry.server.js";
import { authenticate, drapeformSessionStorage } from "../shopify.server.js";

export async function action({ request }: ActionFunctionArgs) {
  const rawClone = request.clone();
  const { shop, topic } = await authenticate.webhook(request);
  const rawBody = Buffer.from(await rawClone.arrayBuffer());
  const hmacHeader = rawClone.headers.get("X-Shopify-Hmac-Sha256");

  const result = await handleShopifyWebhook({
    topic,
    shop,
    rawBody,
    hmacHeader,
    secret: process.env.SHOPIFY_API_SECRET ?? "",
    sessionStorage: drapeformSessionStorage,
    productRegistry: sharedRegistry,
  });

  return Response.json(result, { status: 200 });
}

import type { FabricPresetId, PodProvider } from "@drapeform/schema";
import {
  Form,
  useActionData,
  useLoaderData,
  type ActionFunctionArgs,
  type LoaderFunctionArgs,
} from "react-router";
import { loadDistributionConfig } from "../../src/config/distribution.js";
import {
  InMemoryShopProductRegistry,
  syncCustomPngFallbackToShopify,
  syncPodCatalogToShopify,
} from "../../src/services/pod/sync-orchestrator.js";
import { getBillingPolicy } from "../../src/shopify/billing.js";
import { authenticate } from "../shopify.server.js";

const sharedRegistry = new InMemoryShopProductRegistry();

export async function loader({ request }: LoaderFunctionArgs) {
  const { session } = await authenticate.admin(request);
  const distribution = loadDistributionConfig();
  const billing = getBillingPolicy(distribution.target);
  return {
    shop: session.shop,
    distribution: distribution.target,
    apiVersion: distribution.apiVersion,
    billing,
    syncedProducts: sharedRegistry.listByShop(session.shop),
  };
}

export async function action({ request }: ActionFunctionArgs) {
  const { session } = await authenticate.admin(request);
  const formData = await request.formData();
  const intent = String(formData.get("intent") ?? "sync_pod");

  if (intent === "upload_png") {
    const file = formData.get("artwork");
    if (!(file instanceof File)) {
      return { ok: false, error: "Select a PNG print file first." };
    }
    const bytes = Buffer.from(await file.arrayBuffer());
    const result = await syncCustomPngFallbackToShopify({
      shop: session.shop,
      shopifyProductId: String(formData.get("productId") ?? "9900298001"),
      filename: file.name || "custom-print.png",
      bytes,
      fabricPreset:
        (formData.get("fabricPreset") as FabricPresetId | null) ?? "eu_rpet_230",
      registry: sharedRegistry,
    });
    return {
      ok: true,
      mode: "direct_png_upload",
      garmentId: result.upload.payload.garment_id,
      elapsedMs: result.upload.elapsedMs,
    };
  }

  const provider =
    (formData.get("provider") as PodProvider | null) ?? "printful";
  const result = await syncPodCatalogToShopify({
    shop: session.shop,
    provider,
    shopifyProductId: String(formData.get("productId") ?? "9900298001"),
    registry: sharedRegistry,
  });

  return {
    ok: true,
    mode: "pod_sync",
    garmentId: result.match.payload.garment_id,
    sku: result.product.sku,
    elapsedMs: result.totalElapsedMs,
  };
}

export default function MerchantDashboard() {
  const data = useLoaderData<typeof loader>();
  const actionData = useActionData<typeof action>();

  return (
    <main style={{ padding: "24px", fontFamily: "system-ui, sans-serif" }}>
      <h1>Drapeform — Embedded 3D Studio</h1>
      <p>
        Shop: <strong>{data.shop}</strong> | Distribution:{" "}
        <strong>{data.distribution}</strong> | GraphQL:{" "}
        <strong>{data.apiVersion}</strong> | Billing:{" "}
        <strong>{data.billing.required ? "App Store Plans" : "Exempt"}</strong>
      </p>

      <section style={{ marginTop: "16px" }}>
        <h2>POD Catalog Auto-Sync</h2>
        <Form method="post">
          <input type="hidden" name="intent" value="sync_pod" />
          <input type="hidden" name="provider" value="printful" />
          <input type="hidden" name="productId" value="9900298001" />
          <button type="submit">Sync Printful Catalog 298</button>
        </Form>
      </section>

      <section style={{ marginTop: "24px" }}>
        <h2>Direct PNG Drag-and-Drop Fallback</h2>
        <Form method="post" encType="multipart/form-data">
          <input type="hidden" name="intent" value="upload_png" />
          <input type="hidden" name="productId" value="9900298001" />
          <input type="file" name="artwork" accept="image/png" />
          <button type="submit">Attach PNG Print to .dfg</button>
        </Form>
      </section>

      {actionData ? (
        <pre style={{ marginTop: "16px" }}>
          {JSON.stringify(actionData, null, 2)}
        </pre>
      ) : null}
    </main>
  );
}

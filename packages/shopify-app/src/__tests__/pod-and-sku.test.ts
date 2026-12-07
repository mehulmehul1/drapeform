import { describe, expect, it } from "vitest";
import { PrintfulAdapter } from "../services/pod/printful-adapter.js";
import { PrintifyAdapter } from "../services/pod/printify-adapter.js";
import {
  loadBuiltDfgCatalog,
  matchPodProductToDfg,
  processDirectPngUpload,
  validatePngBuffer,
} from "../services/pod/sku-matcher.js";
import { syncPodCatalogToShopify } from "../services/pod/sync-orchestrator.js";

function makeSyntheticPng(width: number, height: number): Buffer {
  // Valid PNG signature + 25-byte IHDR chunk header
  const buf = Buffer.alloc(33);
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).copy(buf, 0);
  buf.writeUInt32BE(13, 8);
  buf.write("IHDR", 12, "ascii");
  buf.writeUInt32BE(width, 16);
  buf.writeUInt32BE(height, 20);
  buf[24] = 8; // bit depth
  buf[25] = 6; // RGBA
  return buf;
}

describe("POD Sync Adapters, SKU Auto-Matcher & Direct PNG Fallback", () => {
  it("loads Track A built .dfg catalog via @drapeform/schema 1.0.1", () => {
    const catalog = loadBuiltDfgCatalog();
    const bikini = catalog.find(
      (entry) => entry.garmentId === "printful-high-waisted-bikini",
    );
    expect(bikini).toBeDefined();
    expect(bikini?.manifest.schema_version).toBe("1.0.1");
    expect(bikini?.manifest.nedo.param_count).toBe(113574);
  });

  it("runs Printful & Printify adapters cleanly in deterministic fixture mode", async () => {
    const printful = new PrintfulAdapter({ fixtureMode: true });
    expect(printful.mode).toBe("fixture");
    const catalog298 = await printful.fetchCatalogProductV2(298);
    expect(catalog298.id).toBe(298);
    const pfProducts = await printful.listStoreProducts();
    expect(pfProducts[0]?.sku).toBe("PF-AOP-HW-BIKINI-SET");

    const printify = new PrintifyAdapter({ fixtureMode: true });
    expect(printify.mode).toBe("fixture");
    const blueprints = await printify.listBlueprints();
    expect(blueprints[0]?.id).toBe(12);
    const pyProducts = await printify.listStoreProducts();
    expect(pyProducts[0]?.provider).toBe("printify");
  });

  it("auto-matches Printful catalog 298 / SKU PF-AOP-HW-BIKINI-SET in under 1 second", async () => {
    const result = await syncPodCatalogToShopify({
      shop: "drapeform-dev.myshopify.com",
      provider: "printful",
      shopifyProductId: "9900298001",
      fixtureMode: true,
    });

    expect(result.match.matched).toBe(true);
    expect(result.match.entry.garmentId).toBe("printful-high-waisted-bikini");
    expect(result.totalElapsedMs).toBeLessThan(1000);
    expect(result.match.payload.print_maps.front_url).toContain("top_front");
    expect(result.match.payload.print_maps.back_url).toContain("top_back");
    expect(result.match.payload.fabric.available_presets).toEqual([
      "eu_rpet_230",
      "us_poly_290",
    ]);
    expect(result.match.payload.fixtures.supported_modes).toEqual([
      "ghost_mannequin",
      "anny_body",
      "clothesline",
      "brass_hanger",
    ]);
    expect(result.metafieldWrite.namespace).toBe("drapeform");
    expect(result.metafieldWrite.key).toBe("viewer_payload");
  });

  it("matches Printful SKU by catalog_product_id even when SKU is merchant-customized", () => {
    const match = matchPodProductToDfg({
      provider: "printful",
      catalogProductId: "298",
      storeProductId: "custom-99",
      sku: "MY-BRAND-CORAL-BIKINI-01",
      title: "Custom Bikini",
      archetype: "swimwear_set",
      productType: "Swimwear",
      placements: [],
      variants: [],
      sourceMode: "fixture",
    });

    expect(match.matched).toBe(true);
    expect(match.matchStrategy).toBe("catalog_product_id");
    expect(match.entry.garmentId).toBe("printful-high-waisted-bikini");
  });

  it("validates direct PNG uploads and builds a viewer payload without POD API keys", () => {
    expect(validatePngBuffer(Buffer.from("not-a-png")).valid).toBe(false);

    const png = makeSyntheticPng(3375, 2850);
    const check = validatePngBuffer(png);
    expect(check.valid).toBe(true);
    expect(check.width).toBe(3375);
    expect(check.height).toBe(2850);

    const uploaded = processDirectPngUpload({
      filename: "coral-pattern-3375x2850.png",
      bytes: png,
      fabricPreset: "us_poly_290",
    });
    expect(uploaded.payload.source).toBe("direct_png_upload");
    expect(uploaded.payload.garment_id).toBe("printful-high-waisted-bikini");
    expect(uploaded.payload.fabric.active_preset).toBe("us_poly_290");
    expect(uploaded.payload.print_maps.front_url).toContain("coral-pattern-3375x2850.png");
  });
});

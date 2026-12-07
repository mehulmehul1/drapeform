import type { PodCatalogProduct } from "./types.js";

export const PRINTFUL_FIXTURE_PRODUCTS: PodCatalogProduct[] = [
  {
    provider: "printful",
    catalogProductId: "298",
    storeProductId: "pf-store-298001",
    sku: "PF-AOP-HW-BIKINI-SET",
    title: "All-Over Print High-Waisted Bikini (Resort Coral Reef)",
    archetype: "high_waisted_bikini_set",
    productType: "Swimwear",
    sourceMode: "fixture",
    placements: [
      {
        placement: "top_front",
        imageUrl: "https://files.cdn.printful.com/fixtures/bikini-298/top_front_3375x2850.png",
        widthPx: 3375,
        heightPx: 2850,
        dpi: 150,
      },
      {
        placement: "top_back",
        imageUrl: "https://files.cdn.printful.com/fixtures/bikini-298/top_back_3375x2850.png",
        widthPx: 3375,
        heightPx: 2850,
        dpi: 150,
      },
      {
        placement: "bottom_front",
        imageUrl: "https://files.cdn.printful.com/fixtures/bikini-298/bottom_front_3375x2850.png",
        widthPx: 3375,
        heightPx: 2850,
        dpi: 150,
      },
      {
        placement: "bottom_back",
        imageUrl: "https://files.cdn.printful.com/fixtures/bikini-298/bottom_back_3375x2850.png",
        widthPx: 3375,
        heightPx: 2850,
        dpi: 150,
      },
    ],
    variants: [
      { variantId: "9511", sku: "PF-AOP-HW-BIKINI-SET-XS", size: "XS" },
      { variantId: "9512", sku: "PF-AOP-HW-BIKINI-SET-S", size: "S" },
      { variantId: "9513", sku: "PF-AOP-HW-BIKINI-SET-M", size: "M" },
      { variantId: "9514", sku: "PF-AOP-HW-BIKINI-SET-L", size: "L" },
      { variantId: "9515", sku: "PF-AOP-HW-BIKINI-SET-XL", size: "XL" },
      { variantId: "9516", sku: "PF-AOP-HW-BIKINI-SET-2XL", size: "2XL" },
    ],
  },
];

export const PRINTIFY_FIXTURE_PRODUCTS: PodCatalogProduct[] = [
  {
    provider: "printify",
    catalogProductId: "12",
    storeProductId: "py-store-12001",
    sku: "PY-DTG-COTTON-180-TEE",
    title: "Printify Unisex Jersey Short Sleeve Tee (DTG 180gsm)",
    archetype: "dtg_unisex_tee",
    productType: "Apparel",
    sourceMode: "fixture",
    placements: [
      {
        placement: "front",
        imageUrl: "https://images-api.printify.com/fixtures/blueprint-12/front_4500x5100.png",
        widthPx: 4500,
        heightPx: 5100,
        dpi: 300,
      },
      {
        placement: "back",
        imageUrl: "https://images-api.printify.com/fixtures/blueprint-12/back_4500x5100.png",
        widthPx: 4500,
        heightPx: 5100,
        dpi: 300,
      },
    ],
    variants: [
      { variantId: "12101", sku: "PY-DTG-COTTON-180-TEE-S", size: "S" },
      { variantId: "12102", sku: "PY-DTG-COTTON-180-TEE-M", size: "M" },
      { variantId: "12103", sku: "PY-DTG-COTTON-180-TEE-L", size: "L" },
    ],
  },
];

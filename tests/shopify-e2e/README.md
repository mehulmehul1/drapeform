# Shopify E2E Suite (`tests/shopify-e2e/`)

End-to-end verification for Drapeform Shopify App (Internal + Public targets):
- GraphQL Admin `2026-01` sync & zero-REST compliance scan
- Printful catalog `298` / `PF-AOP-HW-BIKINI-SET` SKU auto-matcher (`< 1s`)
- Direct PNG drag-and-drop fallback validation
- GDPR webhook raw-body HMAC-SHA256 verification & `shop/redact` purge
- Headless Chromium Playwright storefront verification (static `poster.webp` first, zero eager 3D JS before click, dynamic lazy-load on click, fabric/fixture/body controls)

## Run

```bash
pnpm --filter @drapeform/shopify-app build
pnpm --dir tests/shopify-e2e test
```

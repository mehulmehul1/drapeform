import { defineConfig } from "../../packages/shopify-app/node_modules/vitest/dist/config.js";

export default defineConfig({
  test: {
    testTimeout: 30000,
    hookTimeout: 20000,
  },
});

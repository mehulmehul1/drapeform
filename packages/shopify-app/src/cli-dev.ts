import { startDrapeformServer } from "./server.js";

const port = Number(process.env.PORT ?? 3456);
const instance = await startDrapeformServer({ port });

console.log(
  `[drapeform/shopify-app] listening on ${instance.url} (distribution=${instance.config.target}, api=${instance.config.apiVersion})`,
);

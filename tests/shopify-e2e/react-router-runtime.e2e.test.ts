import { spawn, type ChildProcess } from "node:child_process";
import { createServer } from "node:net";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

function allocatePort(): Promise<number> {
  return new Promise((resolvePromise, rejectPromise) => {
    const server = createServer();
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      const port = typeof address === "object" && address ? address.port : 0;
      server.close(() => resolvePromise(port));
    });
    server.on("error", rejectPromise);
  });
}

async function waitForProcessExit(child: ChildProcess): Promise<void> {
  if (child.exitCode !== null) return;
  await new Promise<void>((resolvePromise) => {
    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      resolvePromise();
    }, 3000);
    child.once("exit", () => {
      clearTimeout(timer);
      resolvePromise();
    });
  });
}

describe("React Router production runtime", () => {
  it("serves the framework-mode Shopify app locally from build/server/index.js", async () => {
    const appRoot = resolve(import.meta.dirname, "../../packages/shopify-app");
    const serverBuild = resolve(appRoot, "build/server/index.js");
    const serveBin = resolve(appRoot, "node_modules/.bin/react-router-serve");
    expect(existsSync(serverBuild)).toBe(true);
    expect(existsSync(serveBin)).toBe(true);

    const port = await allocatePort();
    const child = spawn(serveBin, [serverBuild], {
      cwd: appRoot,
      env: { ...process.env, PORT: String(port), HOST: "127.0.0.1" },
      stdio: ["ignore", "pipe", "pipe"],
    });
    let output = "";
    child.stdout?.on("data", (chunk) => (output += String(chunk)));
    child.stderr?.on("data", (chunk) => (output += String(chunk)));

    try {
      let response: Response | null = null;
      for (let attempt = 0; attempt < 60 && !response; attempt++) {
        try {
          response = await fetch(`http://127.0.0.1:${port}/auth/login`);
        } catch {
          await new Promise((resolvePromise) => setTimeout(resolvePromise, 100));
        }
      }
      expect(response, output).not.toBeNull();
      expect(response!.status).toBe(200);
      const html = await response!.text();
      expect(html).toContain("Drapeform Merchant Sign-In");
      expect(html).toContain("entry.client");

      const rootRes = await fetch(`http://127.0.0.1:${port}/?shop=test.myshopify.com`, {
        redirect: "manual",
      });
      expect(rootRes.status).toBe(302);
      expect(rootRes.headers.get("location")).toBe("/app?shop=test.myshopify.com");

      const engineRes = await fetch(`http://127.0.0.1:${port}/proxy/engine/drapeform-engine.js`);
      expect(engineRes.status).toBe(200);
      expect(engineRes.headers.get("content-type")).toContain("application/javascript");
      expect((await engineRes.text()).length).toBeGreaterThan(100_000);

      const weightsRes = await fetch(`http://127.0.0.1:${port}/proxy/weights/nedo-2026-12-05.fp16.bin`);
      expect(weightsRes.status).toBe(200);
      expect((await weightsRes.arrayBuffer()).byteLength).toBeGreaterThan(100_000);

      const manifestRes = await fetch(`http://127.0.0.1:${port}/proxy/assets/printful-high-waisted-bikini/manifest.json`);
      expect(manifestRes.status).toBe(200);
      expect((await manifestRes.json() as { garment_id?: string }).garment_id).toBe("printful-high-waisted-bikini");
    } finally {
      child.kill("SIGTERM");
      await waitForProcessExit(child);
    }
  });
});

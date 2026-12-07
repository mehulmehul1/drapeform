import { existsSync, readdirSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { startDrapeformServer } from "@drapeform/shopify-app";

import { chromium } from "playwright";

function resolveChromiumExecutable(): string | undefined {
  if (process.env.CHROME_PATH && existsSync(process.env.CHROME_PATH)) {
    return process.env.CHROME_PATH;
  }
  const managedRoot = "/opt/.devin/chrome/chrome";
  if (existsSync(managedRoot)) {
    const versions = readdirSync(managedRoot)
      .filter((entry) => entry.startsWith("linux-"))
      .sort()
      .reverse();
    for (const version of versions) {
      const candidate = resolve(managedRoot, version, "chrome-linux64/chrome");
      if (existsSync(candidate)) return candidate;
    }
  }
  const fallbackCandidates = [
    "/usr/bin/google-chrome-stable",
    "/usr/bin/google-chrome",
    "/opt/google/chrome/chrome",
    "/opt/.devin/google-chrome.sh",
    "/home/mehul/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome",
    "/home/mehul/.cache/ms-playwright/chromium-1223/chrome-linux64/chrome",
  ];
  return fallbackCandidates.find((p) => existsSync(p));
}

function resolvePlaywrightLdLibraryPath(): string | undefined {
  const homeDir = process.env.HOME;
  if (!homeDir) return process.env.LD_LIBRARY_PATH;
  const localLibRoot = resolve(homeDir, ".local/playwright-libs/usr/lib/x86_64-linux-gnu");
  const localNssRoot = resolve(localLibRoot, "nss");
  const candidates = [localLibRoot, localNssRoot].filter((p) => existsSync(p));
  if (candidates.length === 0) return process.env.LD_LIBRARY_PATH;
  return [
    ...candidates,
    ...(process.env.LD_LIBRARY_PATH ? [process.env.LD_LIBRARY_PATH] : []),
  ].join(":");
}

describe("Storefront Theme Block E2E — Zero Eager 3D JS & Interactive Click-Load", () => {
  it("renders static WebP poster with zero 3D engine JS requests until user click, then mounts and updates controls", async () => {
    const executablePath = resolveChromiumExecutable();
    expect(executablePath).toBeTruthy();

    // Verify loader asset size stays tiny (< 5 KB for Lighthouse < 10 pt impact)
    const loaderPath = resolve(
      import.meta.dirname,
      "../../packages/shopify-app/extensions/drapeform-viewer/assets/drapeform-loader.js",
    );
    expect(statSync(loaderPath).size).toBeLessThan(5120);

    const app = await startDrapeformServer({
      distribution: "internal",
      webhookSecret: "e2e-playwright-secret",
    });

    const ldLibraryPath = resolvePlaywrightLdLibraryPath();
    const browser = await chromium.launch({
      executablePath,
      headless: true,
      args: ["--no-sandbox", "--disable-dev-shm-usage"],
      env: {
        ...process.env,
        ...(ldLibraryPath ? { LD_LIBRARY_PATH: ldLibraryPath } : {}),
      },
    });

    try {
      const page = await browser.newPage();
      const requestedUrls: string[] = [];
      page.on("request", (req) => {
        requestedUrls.push(req.url());
      });

      await page.goto(`${app.url}/storefront-preview/9900298001`, {
        waitUntil: "networkidle",
      });

      // 1. Static poster.webp must be visible immediately
      const poster = page.locator("[data-drapeform-poster]");
      await poster.waitFor({ state: "visible" });
      const posterDims = await poster.evaluate((img: HTMLImageElement) => ({
        complete: img.complete,
        naturalWidth: img.naturalWidth,
        src: img.currentSrc,
      }));
      expect(posterDims.complete).toBe(true);
      expect(posterDims.naturalWidth).toBeGreaterThan(0);
      expect(posterDims.src).toContain("poster.webp");

      // 2. ZERO 3D engine JS requests prior to user click
      expect(
        requestedUrls.some((url) => url.includes("drapeform-engine.js")),
      ).toBe(false);

      // 3. Click "View in 3D / Fit on Body" -> lazy loads 3D engine
      await page.locator("[data-drapeform-launch]").click();
      await page.locator("[data-engine-mounted='true']").waitFor({
        state: "visible",
      });

      expect(
        requestedUrls.some((url) => url.includes("drapeform-engine.js")),
      ).toBe(true);

      const canvasCount = await page.locator("[data-drapeform-canvas]").count();
      expect(canvasCount).toBe(1);

      // 4. Switch fabric, fixture, and body slot live
      await page.locator("[data-drapeform-fabric]").selectOption("us_poly_290");
      await page.locator("[data-drapeform-fixture]").selectOption("anny_body");
      await page.locator("[data-drapeform-body-slot]").selectOption("l_hourglass");

      const host = page.locator("[data-drapeform-canvas-host]");
      expect(await host.getAttribute("data-fabric")).toBe("us_poly_290");
      expect(await host.getAttribute("data-fixture")).toBe("anny_body");
      expect(await host.getAttribute("data-body-slot")).toBe("l_hourglass");
    } finally {
      await browser.close();
      await app.close();
    }
  });
});

import { existsSync, mkdirSync, readdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { PNG } from "pngjs";
import { chromium, type Browser, type Page } from "playwright";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { startDrapeformServer, type DrapeformServerInstance } from "@drapeform/shopify-app";

const ARTIFACT_DIR = resolve(import.meta.dirname, "artifacts");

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
  for (const candidate of [
    "/usr/bin/google-chrome-stable",
    "/usr/bin/google-chrome",
    "/opt/google/chrome/chrome",
    "/opt/.devin/google-chrome.sh",
  ]) {
    if (existsSync(candidate)) return candidate;
  }
  return undefined;
}

function pixelVariance(pngBuffer: Buffer): { variance: number; mean: number; uniqueColors: number } {
  const png = PNG.sync.read(pngBuffer);
  const values: number[] = [];
  const colors = new Set<string>();
  for (let i = 0; i < png.data.length; i += 4) {
    const r = png.data[i]!;
    const g = png.data[i + 1]!;
    const b = png.data[i + 2]!;
    values.push((r + g + b) / 3);
    if (colors.size < 10000) colors.add(`${r},${g},${b}`);
  }
  const mean = values.reduce((acc, x) => acc + x, 0) / values.length;
  const variance = values.reduce((acc, x) => acc + (x - mean) * (x - mean), 0) / values.length;
  return { variance, mean, uniqueColors: colors.size };
}

async function canvasPixelVariance(page: Page): Promise<{ variance: number; mean: number; uniqueColors: number }> {
  const canvas = page.locator("[data-drapeform-canvas]");
  await canvas.waitFor({ state: "visible" });
  const shot = await canvas.screenshot();
  return pixelVariance(shot);
}

async function openStorefront(page: Page, app: DrapeformServerInstance): Promise<string[]> {
  const engineRequests: string[] = [];
  page.on("request", (request) => {
    if (request.url().includes("drapeform-engine.js")) engineRequests.push(request.url());
  });
  await page.goto(`${app.url}/storefront-preview/9900298001?nedoIterations=1`, { waitUntil: "networkidle" });
  await page.locator("[data-drapeform-poster]").waitFor({ state: "visible" });
  return engineRequests;
}

async function mountEngine(page: Page): Promise<void> {
  await page.locator("[data-drapeform-launch]").click();
  await page.locator("[data-engine-mounted='true']").waitFor({ state: "visible" });
  await page.waitForTimeout(250);
}

async function waitSolverFrame(page: Page, minimumFrame = 1): Promise<void> {
  await page.waitForFunction(
    (minimum) =>
      Number(
        document
          .querySelector("[data-drapeform-canvas-host]")
          ?.getAttribute("data-solver-frame") ?? "0",
      ) >= minimum,
    minimumFrame,
    { timeout: 15000 },
  );
}

describe("Track B visual QA — lazy engine, WebGPU, WebGL2 fallback, studio fixtures", () => {
  let app: DrapeformServerInstance;
  let browser: Browser;

  beforeAll(async () => {
    mkdirSync(ARTIFACT_DIR, { recursive: true });
    const executablePath = resolveChromiumExecutable();
    expect(executablePath, "Chrome executable for Playwright").toBeTruthy();
    app = await startDrapeformServer({
      distribution: "internal",
      webhookSecret: "visual-qa-secret",
    });
    browser = await chromium.launch({
      executablePath,
      headless: true,
      args: [
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--enable-unsafe-webgpu",
        "--enable-features=Vulkan",
        "--enable-unsafe-swiftshader",
        "--use-angle=swiftshader",
        "--use-vulkan=swiftshader",
        "--use-webgpu-adapter=swiftshader",
      ],
    });
  }, 30000);

  afterAll(async () => {
    await browser?.close();
    await app?.close();
  });

  it("loads poster first with exactly zero eager 3D engine JavaScript", async () => {
    const page = await browser.newPage();
    const engineRequests = await openStorefront(page, app);
    const poster = page.locator("[data-drapeform-poster]");
    const naturalWidth = await poster.evaluate((img: HTMLImageElement) => img.naturalWidth);
    expect(naturalWidth).toBeGreaterThan(0);
    expect(engineRequests).toHaveLength(0);

    await mountEngine(page);
    expect(engineRequests.length).toBe(1);
    const report = {
      initial_engine_js_bytes: 0,
      initial_engine_request_count: 0,
      post_click_engine_request_count: engineRequests.length,
      engine_url_path: engineRequests[0] ? new URL(engineRequests[0]).pathname : null,
    };
    writeFileSync(resolve(ARTIFACT_DIR, "lazy-load-network.json"), JSON.stringify(report, null, 2));
    await page.close();
  });

  it("renders non-zero pixel variance on the WebGPU canvas path", async () => {
    const page = await browser.newPage();
    await openStorefront(page, app);
    await mountEngine(page);
    await waitSolverFrame(page, 1);
    const backend = await page.locator("[data-drapeform-canvas-host]").getAttribute("data-backend");
    const solver = await page.locator("[data-drapeform-canvas-host]").getAttribute("data-solver");
    const solverFrame = await page.locator("[data-drapeform-canvas-host]").getAttribute("data-solver-frame");
    const solverMaxDelta = await page.locator("[data-drapeform-canvas-host]").getAttribute("data-solver-max-delta");
    const pixels = await canvasPixelVariance(page);
    const report = { backend, solver, solverFrame, solverMaxDelta, solverIterations: 1, ...pixels };
    writeFileSync(resolve(ARTIFACT_DIR, "webgpu-pixels.json"), JSON.stringify(report, null, 2));
    await page.screenshot({ path: resolve(ARTIFACT_DIR, "webgpu-ghost-mannequin.png"), fullPage: true });
    expect(backend).toBe("webgpu");
    expect(solver).toBe("running");
    expect(Number(solverFrame)).toBeGreaterThanOrEqual(1);
    expect(Number(solverMaxDelta)).toBeGreaterThan(0);
    expect(pixels.variance).toBeGreaterThan(0);
    expect(pixels.uniqueColors).toBeGreaterThan(3);
    const initialHost = page.locator("[data-drapeform-canvas-host]");
    expect(await initialHost.getAttribute("data-material-density")).toBe("0.230");
    expect(await initialHost.getAttribute("data-material-tri-ke")).toBe("220.000");

    const priorFrame = Number(solverFrame);
    await page.locator("[data-drapeform-fabric]").selectOption("us_poly_290");
    await waitSolverFrame(page, priorFrame + 1);
    const host = page.locator("[data-drapeform-canvas-host]");
    expect(await host.getAttribute("data-fabric")).toBe("us_poly_290");
    expect(await host.getAttribute("data-material-density")).toBe("0.290");
    expect(await host.getAttribute("data-material-tri-ke")).toBe("28.000");
    await page.close();
  });

  it("renders non-zero pixel variance when navigator.gpu is forced undefined", async () => {
    const page = await browser.newPage();
    await page.addInitScript(() => {
      Object.defineProperty(window.navigator, "gpu", { value: undefined, configurable: true });
    });
    await openStorefront(page, app);
    await mountEngine(page);
    const backend = await page.locator("[data-drapeform-canvas-host]").getAttribute("data-backend");
    const pixels = await canvasPixelVariance(page);
    const report = { backend, forcedNavigatorGpuUndefined: true, ...pixels };
    writeFileSync(resolve(ARTIFACT_DIR, "webgl2-fallback-pixels.json"), JSON.stringify(report, null, 2));
    await page.screenshot({ path: resolve(ARTIFACT_DIR, "webgl2-forced-fallback.png"), fullPage: true });
    expect(backend).toBe("webgl2-fallback");
    expect(pixels.variance).toBeGreaterThan(0);
    expect(pixels.uniqueColors).toBeGreaterThan(8);
    await page.close();
  });

  it("switches through Ghost Mannequin, ANNY Body, Sunlit Clothesline, and Brushed Brass Resort Hanger", async () => {
    const page = await browser.newPage();
    await openStorefront(page, app);
    await mountEngine(page);
    const host = page.locator("[data-drapeform-canvas-host]");
    const fixtureReports: Array<Record<string, unknown>> = [];
    for (const fixture of ["ghost_mannequin", "anny_body", "clothesline", "brass_hanger"]) {
      const priorFrame = Number((await host.getAttribute("data-solver-frame")) ?? "0");
      await page.locator("[data-drapeform-fixture]").selectOption(fixture);
      expect(await host.getAttribute("data-fixture")).toBe(fixture);
      await waitSolverFrame(page, priorFrame + 1);
      const pixels = await canvasPixelVariance(page);
      fixtureReports.push({ fixture, ...pixels });
      await page.screenshot({ path: resolve(ARTIFACT_DIR, `fixture-${fixture}.png`), fullPage: true });
      expect(pixels.variance).toBeGreaterThan(0);
    }
    writeFileSync(resolve(ARTIFACT_DIR, "fixture-modes.json"), JSON.stringify(fixtureReports, null, 2));
    await page.close();
  });
});

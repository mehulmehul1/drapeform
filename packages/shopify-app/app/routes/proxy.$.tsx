import { readFileSync, statSync } from "node:fs";
import { extname, normalize, resolve } from "node:path";
import type { LoaderFunctionArgs } from "react-router";
import {
  resolvePackageRoot,
  resolveWorkspaceRoot,
} from "../../src/config/distribution.js";

const MIME_TYPES: Record<string, string> = {
  ".json": "application/json; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".webp": "image/webp",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".bin": "application/octet-stream",
};

function isRegularFile(path: string): boolean {
  try {
    return statSync(path).isFile();
  } catch {
    return false;
  }
}

function resolveInside(root: string, rel: string): string | null {
  const cleaned = normalize(rel).replace(/^(\.\.[/\\])+/, "");
  const filePath = resolve(root, cleaned);
  return filePath.startsWith(root) && isRegularFile(filePath) ? filePath : null;
}

export function loader({ params }: LoaderFunctionArgs) {
  const sub = params["*"] ?? "";
  const packageRoot = resolvePackageRoot();
  const workspaceRoot = resolveWorkspaceRoot(packageRoot);
  let filePath: string | null = null;

  if (sub === "engine/drapeform-engine.js") {
    const candidate = resolve(workspaceRoot, "packages/engine-webgpu/dist/browser.js");
    filePath = isRegularFile(candidate) ? candidate : null;
  } else if (sub.startsWith("assets/")) {
    filePath = resolveInside(
      resolve(workspaceRoot, "assets/catalog-built"),
      sub.replace(/^assets\//, ""),
    );
  } else if (sub.startsWith("weights/")) {
    filePath = resolveInside(
      resolve(workspaceRoot, "assets/weights"),
      sub.replace(/^weights\//, ""),
    );
  } else if (sub.startsWith("extension/assets/")) {
    filePath = resolveInside(
      resolve(packageRoot, "extensions/drapeform-viewer/assets"),
      sub.replace(/^extension\/assets\//, ""),
    );
  }

  if (!filePath) {
    return new Response(JSON.stringify({ ok: false, error: "Proxy asset not found" }), {
      status: 404,
      headers: { "Content-Type": "application/json; charset=utf-8" },
    });
  }

  return new Response(readFileSync(filePath), {
    status: 200,
    headers: {
      "Content-Type": MIME_TYPES[extname(filePath)] ?? "application/octet-stream",
      "Cache-Control": sub === "engine/drapeform-engine.js" ? "public, max-age=300" : "public, max-age=3600",
    },
  });
}

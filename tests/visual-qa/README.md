# Visual QA Suite (`tests/visual-qa/`)

Playwright WebGPU / WebGL2 visual regression across Ghost Mannequin, ANNY Body, Sunlit Clothesline, and Brushed Brass Resort Hanger modes.

Run from the workspace root:

```bash
pnpm --filter @drapeform/engine-webgpu build
pnpm --filter @drapeform/visual-qa test
```

The suite writes exact pixel/network reports and screenshots to `tests/visual-qa/artifacts/`. On Linux headless Chromium it uses SwiftShader WebGPU flags verified for canvas presentation (`--use-angle=swiftshader --use-vulkan=swiftshader --use-webgpu-adapter=swiftshader`).

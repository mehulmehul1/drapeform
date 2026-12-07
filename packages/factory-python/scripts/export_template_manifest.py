#!/usr/bin/env python3
"""Emit assets/templates-raw/printful-high-waisted-bikini/manifest.json

Only the four canonical panel PNGs from the AOP High-Waisted Bikini *set*
guideline are recorded (Top/Bottom x Front/Back). Every other copy in the
Printful bundle (3 PDFs, 8 PSDs, and the 12 duplicate PNGs spread across
*_guideline/ and All_PNG_Templates/) is byte-identical or is a layered source
not needed by the factory, so the raw tree stays out of git: only this
manifest is tracked, with sha256 so Track A can verify the local files.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "assets" / "templates-raw" / "printful-high-waisted-bikini"
SET = BASE / "AOP_High_Waisted_bikini_set_guideline"

CANONICAL = [
    ("top_front", "Top", "High_Waisted_Bikini_Top_Front_Template.png"),
    ("top_back", "Top", "High_Waisted_Bikini_Top_Back_Template.png"),
    ("bottom_front", "Bottom", "High_Waisted_Bikini_Bottom_Front_Template.png"),
    ("bottom_back", "Bottom", "High_Waisted_Bikini_Bottom_Back_Template.png"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    panels = []
    for panel_id, group, name in CANONICAL:
        path = SET / group / name
        if not path.exists():
            raise SystemExit(f"missing canonical panel: {path}")
        with Image.open(path) as im:
            width, height = im.size
            mode = im.mode
        panels.append(
            {
                "panel_id": panel_id,
                "path": path.relative_to(ROOT).as_posix(),
                "width_px": width,
                "height_px": height,
                "dpi": 150,
                "color_mode": mode,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )

    manifest = {
        "schema": "drapeform.printful-template-manifest.v1",
        "generator": "packages/factory-python/scripts/export_template_manifest.py",
        "source": {
            "vendor": "Printful",
            "product": "AOP High-Waisted Bikini",
            "bundle": "assets/templates-raw/printful-high-waisted-bikini/ (local only, gitignored)",
            "canonical_set": "AOP_High_Waisted_bikini_set_guideline/",
        },
        "uv_space": {
            "width_px": 3375,
            "height_px": 2850,
            "dpi": 150,
            "note": "1:1 Printful print space; ARCHITECTURE.md §2",
        },
        "panels": panels,
        "untracked_raw_globs": ["*.psd", "*.pdf", "*.png"],
        "why_untracked": (
            "The bundle is 44.69 MB (97.6% of the repo) and almost entirely "
            "duplicated: 8 PSDs and 12 PNG copies repeat the same four panels, "
            "plus 3 PDF guidelines. Only the four canonical set-guideline PNGs "
            "are needed by the factory, and they are verified here by sha256."
        ),
    }

    out = BASE / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for p in panels:
        print(f"{p['panel_id']:>12}  {p['width_px']}x{p['height_px']} @{p['dpi']}dpi "
              f"{p['bytes']:>9,} B  {p['sha256'][:16]}")
    print(f"[manifest] -> {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()

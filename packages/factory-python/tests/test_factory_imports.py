from __future__ import annotations

import json
from pathlib import Path

from drapeform_factory import BodyPackManifest, DfgManifest
import drapeform_schema


def test_factory_imports_schema() -> None:
    assert drapeform_schema.DfgManifest is DfgManifest
    assert drapeform_schema.BodyPackManifest is BodyPackManifest

    fixtures_dir = Path(__file__).resolve().parents[2] / "schema" / "fixtures"
    bikini = json.loads((fixtures_dir / "valid-bikini-dfg.json").read_text(encoding="utf-8"))
    parsed = DfgManifest.model_validate(bikini)
    assert parsed.nedo.checkpoint_id == "2026-12-05"

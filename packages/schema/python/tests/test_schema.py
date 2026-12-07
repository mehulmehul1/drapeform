from __future__ import annotations

import json
from pathlib import Path
import pytest
from pydantic import ValidationError

from drapeform_schema import AnnyPhenotype, BodyPackManifest, DfgManifest

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures"


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def test_valid_bikini_dfg() -> None:
    manifest = DfgManifest.model_validate(load_fixture("valid-bikini-dfg.json"))
    assert manifest.schema_version == "1.0.1"
    assert manifest.nedo.param_count == 113574
    assert manifest.garment_id == "printful-high-waisted-bikini-eu"
    assert len(manifest.panels) == 4
    assert len(manifest.seams) == 7
    assert manifest.buffers.stitch_count == 200


def test_valid_body_pack() -> None:
    pack = BodyPackManifest.model_validate(load_fixture("valid-body-pack.json"))
    assert pack.schema_version == "1.0.1"
    assert pack.pack_id == "anny-female-who-v1"
    assert len(pack.curated_bodies) == 7
    assert pack.topology.unified_topology is True
    assert pack.curated_bodies[0].local_changes is not None
    assert pack.curated_bodies[0].local_changes["measure-bust-circ-incr"] == -0.25


def test_anny_phenotype_strict_six_axes() -> None:
    with pytest.raises(ValidationError):
        AnnyPhenotype.model_validate(
            {
                "gender": 1.0,
                "age": 0.5,
                "muscle": 0.5,
                "weight": 0.5,
                "height": 0.5,
                "proportions": 0.5,
                "cupsize": 0.5,
            }
        )


def test_invalid_missing_seam_rejected() -> None:
    with pytest.raises(ValidationError) as exc_info:
        DfgManifest.model_validate(load_fixture("invalid-missing-seam.json"))
    assert "Multi-panel garments must define at least one seam" in str(exc_info.value)

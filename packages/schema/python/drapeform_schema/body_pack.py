from __future__ import annotations

from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .dfg import CoordinateSystem, SchemaVersion, SizeCode

MeasurementLoopId = Literal[
    "bust",
    "underbust",
    "waist",
    "high_hip",
    "low_hip",
    "torso_length",
    "shoulder_width",
    "height",
]

CuratedSlotId = Literal[
    "xs_petite",
    "s_athletic",
    "m_balanced",
    "l_hourglass",
    "xl_curvy",
    "2xl_plus",
    "3xl_curvy",
]


class AnnyPhenotype(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gender: float = Field(ge=0, le=1)
    age: float = Field(ge=0, le=1)
    muscle: float = Field(ge=0, le=1)
    weight: float = Field(ge=0, le=1)
    height: float = Field(ge=0, le=1)
    proportions: float = Field(ge=0, le=1)


class MeasurementLoop(BaseModel):
    loop_id: MeasurementLoopId
    vertex_ring: list[int] = Field(min_length=3)
    who_min_cm: float = Field(gt=0)
    who_max_cm: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_loop(self) -> "MeasurementLoop":
        if any(idx < 0 for idx in self.vertex_ring):
            raise ValueError("vertex_ring indices must be non-negative")
        if self.who_max_cm <= self.who_min_cm:
            raise ValueError("who_max_cm must be strictly greater than who_min_cm")
        return self


class Tier1MeasurementMlp(BaseModel):
    weights_uri: str = Field(min_length=1)
    quantization: Literal["fp16", "fp32"]
    input_features: list[str] = Field(min_length=1)
    hidden_dims: list[int] = Field(min_length=1)
    output_phenotype_dim: int = Field(gt=0)

    @model_validator(mode="after")
    def check_dims(self) -> "Tier1MeasurementMlp":
        if any(d <= 0 for d in self.hidden_dims):
            raise ValueError("hidden_dims must all be > 0")
        return self


class AnthropometricMeasurementsCm(BaseModel):
    height: float = Field(gt=0)
    bust: float = Field(gt=0)
    underbust: float = Field(gt=0)
    waist: float = Field(gt=0)
    low_hip: float = Field(gt=0)


class CuratedBodySlot(BaseModel):
    slot_id: CuratedSlotId
    label: str = Field(min_length=1)
    size_code: SizeCode
    anny_phenotype: AnnyPhenotype
    local_changes: dict[str, Annotated[float, Field(ge=-1, le=1)]] | None = None
    measurements_cm: AnthropometricMeasurementsCm

    @model_validator(mode="after")
    def validate_local_changes_keys(self) -> "CuratedBodySlot":
        if self.local_changes is not None:
            for key in self.local_changes:
                if not key:
                    raise ValueError("local_changes keys must be non-empty strings")
        return self
    mesh_bin_uri: str = Field(min_length=1)
    bvh_bin_uri: str = Field(min_length=1)


class BodyTopology(BaseModel):
    unified_topology: Literal[True]
    vertex_count: int = Field(gt=0)
    face_count: int = Field(gt=0)
    topology_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class BodyPackManifest(BaseModel):
    schema_version: SchemaVersion
    pack_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    engine: Literal["naver_anny"]
    engine_version: str = Field(min_length=1)
    license: Literal["Apache-2.0"]
    coordinate_system: CoordinateSystem
    topology: BodyTopology
    measurement_loops: list[MeasurementLoop] = Field(min_length=1)
    tier1_mlp: Tier1MeasurementMlp
    curated_bodies: list[CuratedBodySlot] = Field(min_length=6, max_length=8)

    @model_validator(mode="after")
    def validate_invariants(self) -> "BodyPackManifest":
        for loop in self.measurement_loops:
            for v_idx in loop.vertex_ring:
                if v_idx >= self.topology.vertex_count:
                    raise ValueError(
                        f"Measurement loop '{loop.loop_id}' references vertex {v_idx} >= topology.vertex_count ({self.topology.vertex_count})"
                    )

        slot_ids: set[str] = set()
        for body in self.curated_bodies:
            if body.slot_id in slot_ids:
                raise ValueError(f"Duplicate curated body slot_id '{body.slot_id}'")
            slot_ids.add(body.slot_id)

        return self

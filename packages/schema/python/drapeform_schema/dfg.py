from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, model_validator

SchemaVersion = Literal["1.0.1"]
SizeCode = Literal["XS", "S", "M", "L", "XL", "2XL", "3XL"]
PodProvider = Literal["printful", "printify", "custom"]
PodTrack = Literal["0A_aop_cut_and_sew", "0B_dtg_parametric"]
FabricPresetId = Literal["eu_rpet_230", "us_poly_290", "dtg_cotton_180"]
StitchType = Literal["zigzag_elastic", "coverstitch", "flatlock", "lockstitch"]
FixtureMode = Literal["ghost_mannequin", "anny_body", "clothesline", "brass_hanger"]


class CoordinateSystem(BaseModel):
    units: Literal["meters"]
    up_axis: Literal["+Y"]
    forward_axis: Literal["+Z"]
    handedness: Literal["right"]


class FabricPhysics(BaseModel):
    density_kg_m2: float = Field(gt=0)
    tri_ke: float = Field(gt=0)
    tri_ka: float = Field(gt=0)
    edge_ke: float = Field(ge=0)
    body_friction: float = Field(ge=0, le=2)
    cloth_friction: float = Field(ge=0, le=2)
    stretch_warp_pct: float = Field(ge=0)
    stretch_weft_pct: float = Field(ge=0)


class FabricShader(BaseModel):
    weave_family: Literal[
        "microfiber_tricot", "compression_tricot", "combed_cotton_jersey"
    ]
    ink_curve: Literal["sublimation_vivid", "dtg_matte"]
    roughness: float = Field(ge=0, le=1)
    sheen: float = Field(ge=0, le=1)
    anisotropy: float = Field(ge=0, le=1)
    normal_scale: float = Field(ge=0)
    default_stitch_relief: StitchType


class FabricSpec(BaseModel):
    preset_id: FabricPresetId
    composition: str = Field(min_length=1)
    gsm: float = Field(gt=0)
    physics: FabricPhysics
    shader: FabricShader


class TemplatePxDimensions(BaseModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class UvBounds(BaseModel):
    u_min: float = Field(ge=0, le=1)
    v_min: float = Field(ge=0, le=1)
    u_max: float = Field(ge=0, le=1)
    v_max: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def validate_bounds(self) -> "UvBounds":
        if self.u_max <= self.u_min:
            raise ValueError("uv_bounds.u_max must be strictly greater than u_min")
        if self.v_max <= self.v_min:
            raise ValueError("uv_bounds.v_max must be strictly greater than v_min")
        return self


class MetricBoundsM(BaseModel):
    width: float = Field(gt=0)
    height: float = Field(gt=0)


class VertexRange(BaseModel):
    start: int = Field(ge=0)
    count: int = Field(gt=0)


class PatternPanel(BaseModel):
    panel_id: str = Field(min_length=1)
    garment_piece: Literal["top", "bottom", "full", "sleeve", "liner"]
    template_side: Literal[
        "front", "back", "all_over", "sleeve_left", "sleeve_right", "inside_label"
    ]
    template_px_dimensions: TemplatePxDimensions
    dpi: float = Field(gt=0)
    bleed_px: float = Field(ge=0)
    uv_bounds: UvBounds
    metric_bounds_m: MetricBoundsM
    grain_axis: Literal["U", "V"]
    vertex_range: VertexRange


class SeamDefinition(BaseModel):
    seam_id: str = Field(min_length=1)
    panel_a: str = Field(min_length=1)
    panel_b: str = Field(min_length=1)
    stitch_type: StitchType
    stiffness: float = Field(gt=0)
    relief_mm: float = Field(ge=0)
    stitch_count: int = Field(gt=0)


class PositionsRestSlice(BaseModel):
    offset_bytes: int = Field(ge=0)
    byte_length: int = Field(gt=0)
    dtype: Literal["float32"]
    components: Literal[3]


class Uv0Slice(BaseModel):
    offset_bytes: int = Field(ge=0)
    byte_length: int = Field(gt=0)
    dtype: Literal["float32"]
    components: Literal[2]


class TrianglesSlice(BaseModel):
    offset_bytes: int = Field(ge=0)
    byte_length: int = Field(gt=0)
    dtype: Literal["uint32"]
    components: Literal[3]


class StitchesSlice(BaseModel):
    offset_bytes: int = Field(ge=0)
    byte_length: int = Field(ge=0)
    tuple_format: Literal["i_j_k_ratio"]


class RawByteSlice(BaseModel):
    offset_bytes: int = Field(ge=0)
    byte_length: int = Field(ge=0)


class BufferSections(BaseModel):
    positions_rest: PositionsRestSlice
    uv0: Uv0Slice
    triangles: TrianglesSlice
    stitches: StitchesSlice
    lra_tethers: RawByteSlice
    boundary_loops: RawByteSlice


class GarmentBuffers(BaseModel):
    mesh_bin_uri: str = Field(min_length=1)
    sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    vertex_count: int = Field(gt=0)
    triangle_count: int = Field(gt=0)
    edge_count: int = Field(gt=0)
    hinge_count: int = Field(ge=0)
    stitch_count: int = Field(ge=0)
    lra_tether_count: int = Field(ge=0)
    boundary_loop_count: int = Field(ge=0)
    sections: BufferSections


class HangingAttachment(BaseModel):
    attachment_id: str = Field(min_length=1)
    fixture_mode: FixtureMode
    anchor_kind: Literal[
        "clothesline_pin", "hanger_hook", "elastic_anchor", "collar_anchor"
    ]
    vertex_indices: list[int] = Field(min_length=1)
    local_offset_m: tuple[float, float, float]
    stiffness: float = Field(gt=0)

    @model_validator(mode="after")
    def check_indices_nonnegative(self) -> "HangingAttachment":
        if any(idx < 0 for idx in self.vertex_indices):
            raise ValueError("attachment vertex_indices must be non-negative")
        return self


class NedoNetworkConfig(BaseModel):
    width: int = Field(gt=0)
    depth: int = Field(ge=1)
    initial_scale: float = Field(gt=0)


class NedoSolverConfig(BaseModel):
    dt: float = Field(gt=0)
    target_iterations: int = Field(ge=1, le=60)
    body_contact_radius_m: float = Field(gt=0)
    cloth_contact_radius_m: float = Field(gt=0)
    dat_enabled: bool


class NedoConfig(BaseModel):
    checkpoint_id: str = Field(min_length=1)
    weights_ref: str = Field(min_length=1)
    quantization: Literal["fp16", "fp32"]
    param_count: int = Field(gt=0)
    network: NedoNetworkConfig
    solver: NedoSolverConfig


class FallbackCache(BaseModel):
    frames_uri: str = Field(min_length=1)
    format: Literal["float16_delta_v1"]
    frame_count: int = Field(ge=1)
    poster_webp_uri: str = Field(min_length=1)
    glb_uri: str | None = Field(default=None, min_length=1)
    supported_modes: list[FixtureMode] = Field(min_length=1)


class SizeScale(BaseModel):
    x: float = Field(gt=0)
    y: float = Field(gt=0)
    z: float = Field(gt=0)


class PodMetadata(BaseModel):
    provider: PodProvider
    sku: str = Field(min_length=1)
    product_id: str = Field(min_length=1)
    archetype: str = Field(min_length=1)
    track: PodTrack
    sizes: list[SizeCode] = Field(min_length=1)


class GradingSpec(BaseModel):
    base_size: SizeCode
    scale_factors: dict[SizeCode, SizeScale]


class DfgManifest(BaseModel):
    schema_version: SchemaVersion
    garment_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    title: str = Field(min_length=1)
    pod: PodMetadata
    coordinate_system: CoordinateSystem
    fabric: FabricSpec
    panels: list[PatternPanel] = Field(min_length=1)
    seams: list[SeamDefinition]
    buffers: GarmentBuffers
    attachments: list[HangingAttachment] = Field(min_length=1)
    nedo: NedoConfig
    fallback_cache: FallbackCache
    grading: GradingSpec

    @model_validator(mode="after")
    def validate_invariants(self) -> "DfgManifest":
        panel_ids: set[str] = set()
        for panel in self.panels:
            if panel.panel_id in panel_ids:
                raise ValueError(f"Duplicate panel_id '{panel.panel_id}'")
            panel_ids.add(panel.panel_id)
            if (
                panel.vertex_range.start + panel.vertex_range.count
                > self.buffers.vertex_count
            ):
                raise ValueError(
                    f"Panel '{panel.panel_id}' vertex_range exceeds buffers.vertex_count"
                )

        if len(self.panels) > 1 and len(self.seams) == 0:
            raise ValueError(
                "Multi-panel garments must define at least one seam connecting panels"
            )
        if len(self.seams) > 0 and self.buffers.stitch_count == 0:
            raise ValueError("Garments with seams must have buffers.stitch_count > 0")

        seam_ids: set[str] = set()
        seam_stitch_sum = 0
        for seam in self.seams:
            if seam.seam_id in seam_ids:
                raise ValueError(f"Duplicate seam_id '{seam.seam_id}'")
            seam_ids.add(seam.seam_id)
            if seam.panel_a not in panel_ids:
                raise ValueError(f"Unknown panel_a '{seam.panel_a}'")
            if seam.panel_b not in panel_ids:
                raise ValueError(f"Unknown panel_b '{seam.panel_b}'")
            seam_stitch_sum += seam.stitch_count

        if len(self.seams) > 0 and seam_stitch_sum != self.buffers.stitch_count:
            raise ValueError(
                f"buffers.stitch_count ({self.buffers.stitch_count}) must equal sum of seam.stitch_count ({seam_stitch_sum})"
            )

        for att in self.attachments:
            for v_idx in att.vertex_indices:
                if v_idx >= self.buffers.vertex_count:
                    raise ValueError(
                        f"Attachment '{att.attachment_id}' references vertex {v_idx} >= vertex_count ({self.buffers.vertex_count})"
                    )

        if self.grading.base_size not in self.pod.sizes:
            raise ValueError(
                f"grading.base_size '{self.grading.base_size}' must be listed in pod.sizes"
            )
        if self.grading.base_size not in self.grading.scale_factors:
            raise ValueError(
                f"grading.scale_factors must include base_size '{self.grading.base_size}'"
            )

        return self

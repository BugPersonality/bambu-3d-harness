"""Frozen cross-stage Pydantic v2 schemas for 3d-harness.

Shared by M1 (CAD/QA/Slicer), M2 (Project/Memory/Guards/Hardware),
M3 (3D Studio/MCP Server/Render Pack), and M4 (Plugin/Agents/Hooks).
All domain models use ``extra="forbid"`` to catch field-name drift early.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from harness.config import (
    AMS_FLUSH_WARN_RATIO,
    AMS_PLA_DRYING_MAX_TEMP_C,
    BED_FOOTPRINT_Z_MAX_MM,
    BUILD_VOLUME_MM,
    CUTTER_EXCLUSION_ZONE_MM,
    DEFAULT_PLATE_TYPE,
    EXTRUDER_CLEARANCE_DIST_TO_ROD_MM,
    EXTRUDER_CLEARANCE_HEIGHT_TO_LID_MM,
    EXTRUDER_CLEARANCE_HEIGHT_TO_ROD_MM,
    EXTRUDER_CLEARANCE_RADIUS_MM,
    GLB_UNITS,
    GLB_UP_AXIS,
    INCOMPATIBLE_MONOLITHIC_PAIRS,
    NOZZLE_DIAMETER_MM,
    OVERHANG_PLA_SAFE_DEG,
    OVERHANG_PLA_WARN_MAX_DEG,
    PLA_SENSITIVE_MATERIALS,
    PRINTER_MODEL,
    PURGE_EXCLUSION_Y_MM,
    SAFE_AMS_ENVELOPE_MM,
    WALL_TARGET_PLA_MM,
    WRAPPING_EXCLUDE_RECT_MM,
)


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def _normalize_sha256(value: str) -> str:
    return value.lower()


Sha256Hex = Annotated[
    str,
    Field(pattern=r"^[0-9a-fA-F]{64}$"),
    AfterValidator(_normalize_sha256),
]
HexColor = Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?$")]
VersionTag = Annotated[str, Field(pattern=r"^v\d{3}$")]
Vec3 = tuple[float, float, float]

MAX_AMS_SLOT: int = 16
AMS_2_PRO_MAX_TEMP_C = 65.0
VT_TRAY_SLOT: int = 254


def is_valid_ams_slot(slot: int) -> bool:
    """Return True iff ``slot`` is a valid multi-AMS slot (``1..16``) or ``vt_tray`` (``254``)."""
    if isinstance(slot, bool) or not isinstance(slot, int):
        return False
    return (1 <= slot <= MAX_AMS_SLOT) or slot == VT_TRAY_SLOT


class HarnessModel(BaseModel):
    """Base Pydantic model with strict unknown-field rejection."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------
class TrackType(StrEnum):
    """3D generation track selected in P0 Intake."""

    PARAMETRIC_CAD = "parametric_cad"
    ORGANIC_SCULPT = "organic_sculpt"
    HYBRID_ASSEMBLY = "hybrid_assembly"


class CeremonyTier(StrEnum):
    """Workflow ceremony depth."""

    T1_EXPRESS = "T1_express"
    T2_STUDIO = "T2_studio"


class ProjectPhase(StrEnum):
    """Lifecycle phases mapped across P0-P6 and the 3D Studio stage bar."""

    INTAKE = "intake"
    CONCEPT = "concept"
    MODEL = "model"
    QA = "qa"
    SLICE = "slice"
    REVIEW = "review"
    PREFLIGHT = "preflight"
    PRINT = "print"
    RETRO = "retro"
    DONE = "done"


class MaterialId(StrEnum):
    """Canonical material identifiers used in calibration, QA, and AMS."""

    PLA_BASIC = "pla_basic"
    PETG_CF = "petg_cf"
    PLA_PLUS = "pla_plus"
    TPU = "tpu"


def normalize_material_id(raw: str | MaterialId) -> str:
    """Normalize a material label (e.g. ``'PLA Basic'`` -> ``'pla_basic'``)."""
    cleaned = "_".join(str(raw).strip().lower().replace("-", "_").split())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    aliases = {
        "pla": str(MaterialId.PLA_BASIC),
        "pla_basic": str(MaterialId.PLA_BASIC),
        "pla+": str(MaterialId.PLA_PLUS),
        "pla_plus": str(MaterialId.PLA_PLUS),
        "petg_cf": str(MaterialId.PETG_CF),
        "petgcf": str(MaterialId.PETG_CF),
        "tpu": str(MaterialId.TPU),
    }
    return aliases.get(cleaned, cleaned)


def has_incompatible_monolithic_materials(materials: Sequence[str | MaterialId]) -> bool:
    """Return True if ``materials`` mixes incompatible polymers (e.g. PLA + PETG-CF)."""
    normalized = {normalize_material_id(m) for m in materials if str(m).strip()}
    raw_lower = {str(m).strip().lower() for m in materials if str(m).strip()}
    tokens = normalized | raw_lower
    for pair in INCOMPATIBLE_MONOLITHIC_PAIRS:
        if pair.issubset(tokens):
            return True
    has_pla = any("pla" in t for t in tokens)
    has_petg = any("petg" in t for t in tokens)
    return has_pla and has_petg


class FitClass(StrEnum):
    """CAD per-side mechanical clearance classes."""

    PRESS = "press"
    SNUG = "snug"
    SLIDING = "sliding"


class ReviewVerdict(StrEnum):
    """Tier 3 independent VLM critic verdicts."""

    PASS = "PASS"
    CONCERNS = "CONCERNS"
    FAIL = "FAIL"


class Severity(StrEnum):
    """Diagnostic finding severity."""

    INFO = "info"
    WARN = "warn"
    FAIL = "fail"
    CRITICAL = "critical"


class PrinterConnectionMode(StrEnum):
    """Hardware integration phase / transport mode."""

    PHASE0_CLOUD = "phase0_cloud"
    PHASE1_LAN_DEV = "phase1_lan_dev"
    MOCK = "mock"


class PrinterRunState(StrEnum):
    """High-level Bambu Lab P2S gcode_state values."""

    IDLE = "IDLE"
    PREPARE = "PREPARE"
    RUNNING = "RUNNING"
    PAUSE = "PAUSE"
    FINISH = "FINISH"
    FAILED = "FAILED"
    OFFLINE = "OFFLINE"
    UNKNOWN = "UNKNOWN"


class WatchdogHealth(StrEnum):
    """High-level Phase P5 Live Print Watchdog state machine status."""

    IDLE = "idle"
    PREPARING = "preparing"
    GREEN = "green"
    YELLOW = "yellow"
    VERIFYING = "verifying"
    PAUSED_BY_WATCHDOG = "paused_by_watchdog"
    PAUSED_BY_PRINTER = "paused_by_printer"
    PAUSED_BY_USER = "paused_by_user"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"
    OFFLINE = "offline"


# ---------------------------------------------------------------------------
# Project State, Iterations, Locking & Concepts (state.json, params.json)
# ---------------------------------------------------------------------------
class IterationRef(HarnessModel):
    """Summary index entry for a single immutable iteration ``iterations/vNNN/``."""

    version: VersionTag
    created_at: datetime = Field(default_factory=utc_now)
    parent_version: VersionTag | None = None
    summary: str = ""
    material: str = MaterialId.PLA_BASIC
    is_locked: bool = False
    locked_at: datetime | None = None
    qa_geometry_ok: bool | None = None
    qa_slice_ok: bool | None = None
    review_verdict: ReviewVerdict | None = None
    model_sha256: Sha256Hex | None = None


class LockedItem(HarnessModel):
    """Immutable lock record enforced by ``lock_guard.py`` and PreToolUse hooks."""

    kind: Literal["iteration", "concept", "print_plate"] = "iteration"
    target: str = Field(min_length=1)
    rel_path: str = Field(min_length=1)
    locked_at: datetime = Field(default_factory=utc_now)
    locked_by: str = "user"
    reason: str = ""
    artifact_sha256: Sha256Hex | None = None


class ProjectState(HarnessModel):
    """Machine-readable project ledger stored in ``projects/<id>/state.json``."""

    schema_version: str = "1.0"
    project_id: str = Field(min_length=1)
    slug: str = Field(min_length=1)
    title: str = Field(min_length=1)
    goal: str = ""
    track: TrackType = TrackType.PARAMETRIC_CAD
    tier: CeremonyTier = CeremonyTier.T1_EXPRESS
    phase: ProjectPhase = ProjectPhase.INTAKE
    active_version: VersionTag | None = None
    active_agent: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    iterations: list[IterationRef] = Field(default_factory=list)
    locked: list[LockedItem] = Field(default_factory=list)
    selected_concept_id: str | None = None
    design_active_source_hash: Sha256Hex | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PlateMaterials(HarnessModel):
    material: str
    part_materials: list[str]


class IterationParams(HarnessModel):
    """Parameter snapshot saved in ``iterations/vNNN/params.json``."""

    version: VersionTag
    plate_ids: list[str] | None = None
    view_materials: dict[str, PlateMaterials] = Field(default_factory=dict)
    part_slots: list[int] | None = None
    part_colors_hex: list[str] | None = None
    center_xy: bool = True
    material: str = MaterialId.PLA_BASIC
    part_materials: list[str] = Field(default_factory=lambda: [str(MaterialId.PLA_BASIC)])
    calibration_profile_sha256: Sha256Hex | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


class ConceptOption(HarnessModel):
    """Single 2D concept candidate stored under ``concepts/`` (T2 Studio / Track B)."""

    concept_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    title: str
    image_rel_path: str
    prompt_summary: str = ""
    notes: str = ""


class ConceptSelection(HarnessModel):
    """User concept selection persisted to ``concepts/selection.json``."""

    selected_concept_id: str = Field(min_length=1)
    selected_at: datetime = Field(default_factory=utc_now)
    selected_by: str = "user"
    rationale: str = ""
    options: list[ConceptOption] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Workshop Calibration Profile (workshop/printer-calibration.json)
# ---------------------------------------------------------------------------
class ClearanceProfile(HarnessModel):
    """Per-side CAD clearance values in millimeters (slicer XY hole comp = 0.0)."""

    press_mm: float = Field(gt=0.0, le=1.0)
    snug_mm: float = Field(gt=0.0, le=1.0)
    sliding_mm: float = Field(gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_monotonic_clearances(self) -> ClearanceProfile:
        if not (self.press_mm <= self.snug_mm <= self.sliding_mm):
            msg = (
                "Clearances must satisfy press_mm <= snug_mm <= sliding_mm; "
                f"got ({self.press_mm}, {self.snug_mm}, {self.sliding_mm})"
            )
            raise ValueError(msg)
        return self


class MaterialMechanicsSpec(HarnessModel):
    """Conservative orthotropic FDM structural allowables for a filament material."""

    e_xy_mpa: float = Field(gt=0.0, allow_inf_nan=False)
    e_z_mpa: float = Field(gt=0.0, allow_inf_nan=False)
    sigma_xy_allow_mpa: float = Field(gt=0.0, allow_inf_nan=False)
    sigma_z_allow_mpa: float = Field(gt=0.0, allow_inf_nan=False)
    tau_xz_allow_mpa: float = Field(gt=0.0, allow_inf_nan=False)
    max_strain_pct: float = Field(gt=0.0, le=100.0, allow_inf_nan=False)


class MaterialCalibration(HarnessModel):
    """Per-material DfAM, thermal, and tolerance calibration."""

    material_id: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    clearances: ClearanceProfile
    min_wall_target_mm: float = Field(gt=0.0)
    overhang_safe_deg: float = Field(gt=0.0, lt=90.0)
    overhang_warn_max_deg: float = Field(gt=0.0, lt=90.0)
    bridge_max_mm: float = Field(gt=0.0)
    nozzle_temp_c: int = Field(ge=150, le=320)
    bed_temp_c: int = Field(ge=20, le=120)
    max_safe_drying_temp_c: float = Field(ge=30.0, le=100.0)
    recommended_drying_temp_c: float | None = Field(default=None, ge=30.0, le=100.0)
    recommended_drying_hours: float | None = Field(default=None, gt=0.0, le=24.0)
    requires_drying_before_print: bool = False
    softening_temp_vicat_c: float | None = Field(default=None, gt=0.0)
    ams_compatible: bool = True
    pressure_advance_k: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    flow_ratio: float | None = Field(default=None, ge=0.5, le=1.5, allow_inf_nan=False)
    mechanics: MaterialMechanicsSpec | None = None
    notes: str = ""

    @model_validator(mode="after")
    def _validate_overhang_angles(self) -> MaterialCalibration:
        if self.overhang_safe_deg >= self.overhang_warn_max_deg:
            msg = (
                f"overhang_safe_deg ({self.overhang_safe_deg}) must be strictly less than "
                f"overhang_warn_max_deg ({self.overhang_warn_max_deg})"
            )
            raise ValueError(msg)
        return self


class AmsSpoolSlotConfig(HarnessModel):
    """Baseline configured spool in a multi-AMS slot (1..16) or external ``vt_tray`` (254)."""

    slot: int = Field(ge=1, le=VT_TRAY_SLOT)
    material_id: str = Field(min_length=1)
    color_name: str = Field(min_length=1)
    color_hex: HexColor
    finish: Literal["satin", "matte_carbon", "gloss", "matte"] = "satin"

    @field_validator("slot")
    @classmethod
    def _validate_slot_bounds(cls, value: int) -> int:
        if not is_valid_ams_slot(value):
            raise ValueError(
                f"AMS slot must be in 1..{MAX_AMS_SLOT} (or {VT_TRAY_SLOT} for external vt_tray), "
                f"got {value}"
            )
        return value


class CalibrationProfile(HarnessModel):
    """Single source of truth for P2S tolerances & DfAM defaults."""

    schema_version: str = "1.0"
    printer_model: str = PRINTER_MODEL
    ams_model: str = "AMS 2 Pro"
    firmware_target: str = "01.03.00.00"
    nozzle_diameter_mm: float = Field(default=NOZZLE_DIAMETER_MM, gt=0.0, allow_inf_nan=False)
    nozzle_material: str = "hardened_steel"
    plate_type: str = DEFAULT_PLATE_TYPE
    build_volume_mm: Vec3 = BUILD_VOLUME_MM
    safe_ams_envelope_mm: Vec3 = SAFE_AMS_ENVELOPE_MM
    cutter_exclusion_zone_mm: tuple[float, float] = CUTTER_EXCLUSION_ZONE_MM
    purge_exclusion_y_mm: float = Field(default=PURGE_EXCLUSION_Y_MM, ge=0.0, allow_inf_nan=False)
    wrapping_exclude_rect_mm: tuple[float, float, float, float] | None = WRAPPING_EXCLUDE_RECT_MM
    extruder_clearance_radius_mm: float = Field(
        default=EXTRUDER_CLEARANCE_RADIUS_MM, gt=0.0, allow_inf_nan=False
    )
    extruder_clearance_height_to_rod_mm: float = Field(
        default=EXTRUDER_CLEARANCE_HEIGHT_TO_ROD_MM, gt=0.0, allow_inf_nan=False
    )
    extruder_clearance_dist_to_rod_mm: float = Field(
        default=EXTRUDER_CLEARANCE_DIST_TO_ROD_MM, gt=0.0, allow_inf_nan=False
    )
    extruder_clearance_height_to_lid_mm: float = Field(
        default=EXTRUDER_CLEARANCE_HEIGHT_TO_LID_MM, gt=0.0, allow_inf_nan=False
    )
    xy_hole_compensation_mm: float = 0.0
    xy_contour_compensation_mm: float = 0.0
    elefant_foot_compensation_mm: float = Field(default=0.15, ge=0.0, le=1.0)
    default_infill_pattern: str = "gyroid"
    default_infill_density_pct: int = Field(default=20, ge=0, le=100)
    flush_multiplier: float = Field(default=0.75, gt=0.0, le=2.0)
    ams_flush_warn_ratio: float = Field(default=AMS_FLUSH_WARN_RATIO, gt=0.0, le=1.0)
    ams_pla_max_dry_temp_c: float = Field(
        default=AMS_PLA_DRYING_MAX_TEMP_C, ge=30.0, le=48.0
    )
    has_external_24v_adapter: bool = False
    materials: dict[str, MaterialCalibration] = Field(min_length=1)
    ams_slots: list[AmsSpoolSlotConfig] = Field(default_factory=list)
    calibrated_at: str | None = None
    calibration_source: str = "initial_p2s_baseline"

    @model_validator(mode="after")
    def _validate_dimensions_and_slots(self) -> CalibrationProfile:
        if any(v <= 0 for v in self.build_volume_mm):
            raise ValueError("build_volume_mm dimensions must be positive")
        if any(v <= 0 for v in self.safe_ams_envelope_mm):
            raise ValueError("safe_ams_envelope_mm dimensions must be positive")
        if any(
            safe > full
            for safe, full in zip(self.safe_ams_envelope_mm, self.build_volume_mm, strict=True)
        ):
            raise ValueError("safe_ams_envelope_mm cannot exceed build_volume_mm")
        seen_slots = [s.slot for s in self.ams_slots]
        if len(seen_slots) != len(set(seen_slots)):
            raise ValueError("ams_slots contains duplicate slot indices")
        if self.wrapping_exclude_rect_mm is not None:
            x0, y0, x1, y1 = self.wrapping_exclude_rect_mm
            if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
                raise ValueError("wrapping_exclude_rect_mm coordinates must be finite")
            if x1 <= x0 or y1 <= y0:
                raise ValueError(
                    "wrapping_exclude_rect_mm must satisfy x1 > x0 and y1 > y0; "
                    f"got {self.wrapping_exclude_rect_mm}"
                )
        return self

    def get_clearance(self, material_id: str, fit: FitClass | str) -> float:
        """Look up per-side CAD clearance in mm for ``material_id`` and ``fit``."""
        if material_id not in self.materials:
            raise KeyError(f"Unknown material_id {material_id!r} in calibration profile")
        fit_enum = FitClass(fit)
        clearances = self.materials[material_id].clearances
        if fit_enum is FitClass.PRESS:
            return clearances.press_mm
        if fit_enum is FitClass.SNUG:
            return clearances.snug_mm
        return clearances.sliding_mm


# ---------------------------------------------------------------------------
# GLB Export & B-Rep Face Metadata (preview.glb asset.extras)
# ---------------------------------------------------------------------------
class BRepFaceMeta(HarnessModel):
    """Per-face triangle range & geometric metadata embedded in ``preview.glb``.

    ``first_tri`` and ``last_tri`` are **inclusive 0-based triangle indices**
    (``[first_tri, last_tri]``) into the mesh triangle array; for example, a face
    spanning 12 triangles starting at index 0 has ``first_tri=0, last_tri=11``.
    """

    face_id: int = Field(ge=0)
    first_tri: int = Field(ge=0)
    last_tri: int = Field(ge=0)
    geom_type: str = Field(min_length=1)
    area_mm2: float = Field(ge=0.0)
    center_cad_mm: Vec3
    normal_cad: Vec3
    part_index: int = Field(default=0, ge=0)
    material_id: str | None = None

    @model_validator(mode="after")
    def _validate_tri_range(self) -> BRepFaceMeta:
        if self.last_tri < self.first_tri:
            raise ValueError(
                f"last_tri ({self.last_tri}) must be >= first_tri ({self.first_tri})"
            )
        return self


class GlbAssetExtras(HarnessModel):
    """glTF 2.0 ``asset.extras`` payload for ``preview.glb`` (Y-up, meters)."""

    harness_up_axis: Literal["Y"] = GLB_UP_AXIS
    harness_units: Literal["m"] = GLB_UNITS
    source_bbox_mm: Vec3
    source_min_cad_mm: Vec3 = (0.0, 0.0, 0.0)
    source_max_cad_mm: Vec3 | None = None
    brep_faces: list[BRepFaceMeta] = Field(default_factory=list)
    triangle_count: int = Field(default=0, ge=0)
    source_format: str = "step"


# ---------------------------------------------------------------------------
# Tier 1 Geometry QA (qa-geometry.json)
# ---------------------------------------------------------------------------
class QAFinding(HarnessModel):
    """Structured diagnostic message emitted by Tier 1 QA."""

    code: str = Field(min_length=1)
    severity: Severity
    message: str = Field(min_length=1)
    location_cad_mm: Vec3 | None = None
    metric_value: float | None = None
    threshold_value: float | None = None
    suggestion: str = ""


class FloatingIsland(HarnessModel):
    """Unsupported floating cross-section detected by Z-slice analysis."""

    layer_z_mm: float
    centroid_cad_mm: Vec3
    area_mm2: float = Field(ge=0.0)


class WallThicknessSummary(HarnessModel):
    """Morphological 2D Z-slice wall thickness summary."""

    min_detected_mm: float | None = Field(default=None, ge=0.0)
    hard_fail_count: int = Field(default=0, ge=0)
    warn_count: int = Field(default=0, ge=0)
    below_target_count: int = Field(default=0, ge=0)
    target_mm: float = Field(default=WALL_TARGET_PLA_MM, gt=0.0)
    sample_layers_checked: int = Field(default=0, ge=0)
    thin_regions_cad_mm: list[Vec3] = Field(default_factory=list)


class OverhangSummary(HarnessModel):
    """Bed-aware overhang analysis matching the 3D Studio GLSL heatmap."""

    material: str = MaterialId.PLA_BASIC
    safe_angle_deg: float = OVERHANG_PLA_SAFE_DEG
    warn_max_angle_deg: float = OVERHANG_PLA_WARN_MAX_DEG
    bed_band_z_mm: float = BED_FOOTPRINT_Z_MAX_MM
    max_overhang_angle_deg: float = Field(default=0.0, ge=0.0, le=90.0)
    warn_area_mm2: float = Field(default=0.0, ge=0.0)
    high_risk_area_mm2: float = Field(default=0.0, ge=0.0)
    warn_triangle_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    high_risk_triangle_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    high_risk_regions_cad_mm: list[Vec3] = Field(default_factory=list)


class SolidStabilitySummary(HarnessModel):
    """Per-solid bed contact footprint, support radius, aspect ratio, and brim advisory."""

    solid_index: int = Field(ge=0)
    bed_contact_area_mm2: float = Field(ge=0.0)
    height_mm: float = Field(ge=0.0)
    support_radius_mm: float = Field(ge=0.0)
    aspect_ratio: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    com_inside_support_hull: bool
    auto_brim_recommended: bool = False


class StabilitySummary(HarnessModel):
    """Bed contact footprint, center of mass projection, and brim recommendation."""

    bed_contact_area_mm2: float = Field(ge=0.0)
    com_cad_mm: Vec3
    com_inside_support_hull: bool
    min_hull_radius_mm: float = Field(ge=0.0)
    height_to_radius_ratio: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    auto_brim_recommended: bool = False
    per_solid: list[SolidStabilitySummary] = Field(default_factory=list)


class GeometryQAReport(HarnessModel):
    """Tier 1 deterministic CAD + mesh + Z-slice QA report (``qa-geometry.json``)."""

    schema_version: str = "1.0"
    ok: bool
    status: Literal["pass", "warn", "fail"]
    checked_at: datetime = Field(default_factory=utc_now)
    material: str = MaterialId.PLA_BASIC
    part_materials: list[str] = Field(default_factory=lambda: [str(MaterialId.PLA_BASIC)])
    model_path: str = ""
    model_sha256: Sha256Hex | None = None
    step_path: str | None = None
    step_sha256: Sha256Hex | None = None
    bbox_mm: Vec3
    bbox_min_mm: Vec3 = (0.0, 0.0, 0.0)
    bbox_max_mm: Vec3 | None = None
    z_min_mm: float = 0.0
    volume_cm3: float = Field(default=0.0, ge=0.0)
    triangle_count: int = Field(default=0, ge=0)
    brep_valid: bool | None = None
    solid_count: int = Field(default=1, ge=0)
    mixed_incompatible_materials: bool = False
    exceeds_build_volume: bool = False
    exceeds_safe_ams_envelope: bool = False
    intersects_cutter_zone: bool = False
    is_watertight: bool = True
    is_manifold: bool = True
    repairs_applied: list[str] = Field(default_factory=list)
    walls: WallThicknessSummary | None = None
    overhangs: OverhangSummary | None = None
    floating_islands: list[FloatingIsland] = Field(default_factory=list)
    max_bridge_span_mm: float = Field(default=0.0, ge=0.0)
    max_cantilever_mm: float = Field(default=0.0, ge=0.0)
    stability: StabilitySummary | None = None
    footprint_image_path: str | None = None
    findings: list[QAFinding] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_ok_consistency(self) -> GeometryQAReport:
        if self.status == "fail" and self.ok:
            raise ValueError("GeometryQAReport cannot have ok=True when status='fail'")
        if self.status == "pass" and not self.ok:
            raise ValueError("GeometryQAReport cannot have ok=False when status='pass'")
        if self.mixed_incompatible_materials and self.ok:
            raise ValueError(
                "GeometryQAReport cannot have ok=True when mixed_incompatible_materials=True"
            )
        if self.exceeds_build_volume and self.ok:
            raise ValueError(
                "GeometryQAReport cannot have ok=True when exceeds_build_volume=True"
            )
        return self


# ---------------------------------------------------------------------------
# Tier 2 Headless Bambu Slicer QA (qa-slice.json)
# ---------------------------------------------------------------------------
class FilamentUsage(HarnessModel):
    """Per-slot filament & purge consumption parsed from ``slice_info.config``."""

    slot: int = Field(ge=1, le=VT_TRAY_SLOT)
    material: str = ""
    color_hex: HexColor | None = None
    used_g: float = Field(ge=0.0)
    used_m: float = Field(default=0.0, ge=0.0)
    flush_g: float = Field(default=0.0, ge=0.0)

    @field_validator("slot")
    @classmethod
    def _validate_slot_bounds(cls, value: int) -> int:
        if not is_valid_ams_slot(value):
            raise ValueError(
                f"Filament slot must be in 1..{MAX_AMS_SLOT} (or {VT_TRAY_SLOT} for external "
                f"vt_tray), got {value}"
            )
        return value


class SlicerWarning(HarnessModel):
    """Warning extracted from ``Metadata/slice_info.config``."""

    code: str
    message: str
    severity: Severity = Severity.WARN
    is_hard_fail: bool = False


class PlateObjectInfo(HarnessModel):
    """Single sliced object instance from ``Metadata/slice_info.config`` + ``plate_1.json``."""

    identify_id: int = Field(ge=0)
    name: str = Field(min_length=1)
    bbox_mm: tuple[float, float, float, float] | None = None
    area_mm2: float | None = Field(default=None, ge=0.0)
    skipped: bool = False


class SlicerQAReport(HarnessModel):
    """Tier 2 Bambu Studio CLI slicing report (``qa-slice.json``)."""

    schema_version: str = "1.0"
    source: Literal["unknown", "synthetic", "bambu_cli"] = "unknown"
    ok: bool
    status: Literal["pass", "warn", "fail", "slicer_unavailable"]
    checked_at: datetime = Field(default_factory=utc_now)
    slicer_version: str | None = None
    plate_path: str | None = None
    plate_sha256: Sha256Hex | None = None
    model_sha256: Sha256Hex | None = None
    estimated_time_s: int = Field(default=0, ge=0)
    layer_count: int = Field(default=0, ge=0)
    total_weight_g: float = Field(default=0.0, ge=0.0)
    total_flush_g: float = Field(default=0.0, ge=0.0)
    flush_ratio: float = Field(default=0.0, ge=0.0)
    flush_warning: bool = False
    filament_slots: list[int] = Field(default_factory=list)
    filament_usage: list[FilamentUsage] = Field(default_factory=list)
    toolchanges: list[str] = Field(default_factory=list)
    toolchange_count: int = Field(default=0, ge=0)
    label_object_enabled: bool = False
    plate_objects: list[PlateObjectInfo] = Field(default_factory=list)
    has_floating_region_warning: bool = False
    warnings: list[SlicerWarning] = Field(default_factory=list)
    message: str = ""

    @field_validator("filament_slots")
    @classmethod
    def _validate_filament_slots(cls, value: list[int]) -> list[int]:
        for slot in value:
            if not is_valid_ams_slot(slot):
                raise ValueError(
                    f"filament_slots entry must be in 1..{MAX_AMS_SLOT} "
                    f"(or {VT_TRAY_SLOT} for external vt_tray), got {slot}"
                )
        return value

    @property
    def active_usage(self) -> list[FilamentUsage]:
        return [u for u in self.filament_usage if u.used_g or u.used_m or u.flush_g]

    @model_validator(mode="after")
    def _validate_slicer_invariants(self) -> SlicerQAReport:
        if self.status in {"slicer_unavailable", "fail"} and self.ok:
            raise ValueError(f"SlicerQAReport cannot have ok=True when status={self.status!r}")
        if self.status == "pass" and not self.ok:
            raise ValueError("SlicerQAReport cannot have ok=False when status='pass'")
        if self.has_floating_region_warning and self.ok:
            raise ValueError(
                "SlicerQAReport cannot have ok=True when has_floating_region_warning=True"
            )
        return self


# ---------------------------------------------------------------------------
# Tier 3 Independent VLM Critic Review & Render Pack (review.json)
# ---------------------------------------------------------------------------
class RenderSheetArtifact(HarnessModel):
    """Single rendered diagnostic PNG sheet with integrity hash."""

    name: str = Field(min_length=1)
    rel_path: str = Field(min_length=1)
    sha256: Sha256Hex
    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)
    renderer: Literal["playwright_studio", "python_fallback"] = "playwright_studio"


class RenderPackManifest(HarnessModel):
    """Manifest of the 4 diagnostic render sheets for Tier 3 review."""

    iteration: VersionTag
    generated_at: datetime = Field(default_factory=utc_now)
    sheets: list[RenderSheetArtifact] = Field(default_factory=list)


class VqaCheckItem(HarnessModel):
    """Single falsifiable CADCodeVerify VQA check."""

    question: str = Field(min_length=1)
    expected: str = Field(min_length=1)
    observed: str = Field(min_length=1)
    status: Literal["PASS", "FAIL", "OCCLUDED"]
    evidence_sheet: str | None = None


class ReviewEvidenceHashes(HarnessModel):
    """SHA-256 proofs binding ``review.json`` to exact artifacts on disk."""

    model_sha256: Sha256Hex | None = None
    qa_geometry_sha256: Sha256Hex | None = None
    qa_slice_sha256: Sha256Hex | None = None
    plate_sha256: Sha256Hex | None = None
    render_sha256: dict[str, Sha256Hex] = Field(default_factory=dict)


class CriticReviewRecord(HarnessModel):
    """Fail-closed Tier 3 critic verdict persisted in ``iterations/vNNN/review.json``."""

    schema_version: str = "1.0"
    iteration: VersionTag
    view_revision: Sha256Hex | None = None
    reviewed_at: datetime = Field(default_factory=utc_now)
    reviewer_role: str = "critic-reviewer"
    verdict: ReviewVerdict
    summary: str = Field(min_length=1)
    blind_read_description: str = ""
    vqa_checks: list[VqaCheckItem] = Field(default_factory=list)
    defect_classes: list[str] = Field(default_factory=list)
    evidence: ReviewEvidenceHashes = Field(default_factory=ReviewEvidenceHashes)
    slicer_unavailable_acknowledged: bool = False
    recommended_actions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _enforce_pass_evidence_proofs(self) -> CriticReviewRecord:
        if self.verdict is ReviewVerdict.PASS:
            if self.evidence.model_sha256 is None:
                raise ValueError(
                    "CriticReviewRecord with verdict='PASS' requires evidence.model_sha256"
                )
            if self.evidence.qa_geometry_sha256 is None:
                raise ValueError(
                    "CriticReviewRecord with verdict='PASS' requires evidence.qa_geometry_sha256"
                )
            if not self.evidence.render_sha256:
                raise ValueError(
                    "CriticReviewRecord with verdict='PASS' must include at least one "
                    "render SHA-256 proof in evidence.render_sha256"
                )
        return self


# ---------------------------------------------------------------------------
# Decision Cards, 3D Spatial Feedback Pins & Circuit Breaker Escalation
# ---------------------------------------------------------------------------
class CameraFocusTarget(HarnessModel):
    """3D Studio camera target & overlay preset for Decision Card ``[Focus]``."""

    position_cad_mm: Vec3
    target_cad_mm: Vec3 | None = None
    overlay: Literal[
        "none", "overhang", "section_x", "section_y", "section_z", "gcode", "diff"
    ] = "none"
    brep_face_index: int | None = Field(default=None, ge=0)


class DecisionCard(HarnessModel):
    """Structured Mini-ADR appended to ``decisions.jsonl`` and shown in Studio."""

    id: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=utc_now)
    author: Literal["human", "agent"] = "agent"
    iteration: VersionTag | None = None
    category: Literal[
        "geometry",
        "material",
        "tolerance",
        "dfam",
        "orientation",
        "ams",
        "safety",
        "cost",
        "concept",
        "workflow",
        "slicer",
        "fit_test",
        "postmortem",
        "other",
    ] = "dfam"
    title: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    alternatives: list[str] = Field(default_factory=list)
    status: Literal["active", "superseded", "overridden"] = "active"
    supersedes: str | None = None
    focus: CameraFocusTarget | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)


class FeedbackPin(HarnessModel):
    """Single 3D spatial annotation placed via Shift+Click in 3D Studio."""

    pin_number: int = Field(ge=1)
    view_id: str = "default"
    view_revision: Sha256Hex | None = None
    cad_mm: Vec3
    normal_cad: Vec3
    brep_face_index: int | None = Field(default=None, ge=0)
    comment: str = Field(min_length=1)
    severity: Literal["note", "change", "blocker"] = "change"
    camera_position_cad_mm: Vec3 | None = None
    camera_target_cad_mm: Vec3 | None = None


class FeedbackSubmission(HarnessModel):
    """Human visual intervention stored in ``interventions/feedback_<id>.json``."""

    schema_version: str = "1.0"
    feedback_id: str = Field(min_length=1)
    project_id: str = Field(min_length=1)
    iteration: VersionTag
    created_at: datetime = Field(default_factory=utc_now)
    author: str = "user"
    pins: list[FeedbackPin] = Field(default_factory=list)
    general_comment: str = ""
    screenshot_rel_path: str | None = None
    screenshot_sha256: Sha256Hex | None = None
    sent_to_chat: bool = False


class EscalationOption(HarnessModel):
    """Actionable A/B/C decision option when a circuit breaker trips."""

    label: Literal["A", "B", "C"]
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    tradeoff: str = ""


class EscalationPacket(HarnessModel):
    """Structured escalation produced by ``circuit_breaker.py``."""

    project_id: str = Field(min_length=1)
    milestone: str = Field(min_length=1)
    triggered_at: datetime = Field(default_factory=utc_now)
    reason: Literal[
        "max_attempts_exceeded",
        "oscillation_detected",
        "monotonic_degradation",
        "project_failure_cap_exceeded",
    ]
    attempts_count: int = Field(ge=1)
    best_iteration: VersionTag | None = None
    state_hashes: list[str] = Field(default_factory=list)
    summary: str = Field(min_length=1)
    options: list[EscalationOption] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Hardware Telemetry, AMS Trays, Pre-Flight Safety Tickets & Ledger
# ---------------------------------------------------------------------------
class AmsTrayInfo(HarnessModel):
    """State of a single AMS tray (slots 1..16 across AMS 0..3) or external ``vt_tray`` (254)."""

    ams_id: int = Field(default=0, ge=0)
    slot: int = Field(ge=1, le=VT_TRAY_SLOT)
    tray_id: int | None = Field(default=None, ge=0, le=VT_TRAY_SLOT)
    present: bool = True
    material_type: str = ""
    tray_sub_brands: str = ""
    color_hex: HexColor | None = None
    remain_pct: int | None = Field(default=None, ge=0, le=100)
    nozzle_temp_min_c: int | None = Field(default=None, ge=0, le=350)
    nozzle_temp_max_c: int | None = Field(default=None, ge=0, le=350)
    drying_temp_c: float | None = Field(default=None, ge=0.0, le=100.0)
    drying_time_h: float | None = Field(default=None, ge=0.0, le=48.0)
    tag_uid: str | None = None
    tray_uuid: str | None = None

    @model_validator(mode="after")
    def _sync_slot_and_tray_id(self) -> AmsTrayInfo:
        # External virtual spool holder (MQTT vt_tray) uses tray_id=254
        if self.tray_id == VT_TRAY_SLOT:
            if self.slot not in {1, VT_TRAY_SLOT}:
                raise ValueError(
                    f"External spool (tray_id=254) requires slot=254 (or 1), got {self.slot}"
                )
            return self
        if self.slot == VT_TRAY_SLOT:
            if self.tray_id is None:
                self.tray_id = VT_TRAY_SLOT
                return self
            raise ValueError(
                f"External spool (slot=254) requires tray_id=254, got {self.tray_id}"
            )
        if not (1 <= self.slot <= MAX_AMS_SLOT):
            raise ValueError(
                f"AMS slot must be in 1..{MAX_AMS_SLOT} (or {VT_TRAY_SLOT} for external vt_tray), "
                f"got {self.slot}"
            )
        if self.slot <= 4:
            expected_tray_id = self.slot - 1
            if self.tray_id is None:
                self.tray_id = expected_tray_id
            elif self.tray_id != expected_tray_id:
                raise ValueError(
                    f"tray_id ({self.tray_id}) must equal slot - 1 ({expected_tray_id})"
                )
            return self

        derived_ams_id = (self.slot - 1) // 4
        expected_tray_id = (self.slot - 1) % 4
        if "ams_id" not in self.model_fields_set:
            self.ams_id = derived_ams_id
        elif self.ams_id != derived_ams_id:
            raise ValueError(
                f"ams_id ({self.ams_id}) conflicts with global slot {self.slot} "
                f"(expected ams_id={derived_ams_id})"
            )
        if self.tray_id is None:
            self.tray_id = expected_tray_id
        elif self.tray_id != expected_tray_id:
            raise ValueError(
                f"tray_id ({self.tray_id}) must equal (slot - 1) % 4 ({expected_tray_id}) "
                f"for global slot {self.slot}"
            )
        return self

    def is_unknown_material(self) -> bool:
        """Return True if a spool is loaded but neither RFID nor profile identifies it."""
        if not self.present:
            return False
        unknown_tokens = {"", "unknown", "none", "?", "n/a", "generic", "custom", "other"}
        mat = self.material_type.strip().lower()
        sub = self.tray_sub_brands.strip().lower()
        return mat in unknown_tokens and sub in unknown_tokens

    def is_pla_or_tpu(self) -> bool:
        """Return True if this loaded slot contains PLA or TPU (melts/warps > 48 C)."""
        if not self.present:
            return False
        candidates = (
            self.material_type.strip().lower(),
            self.tray_sub_brands.strip().lower(),
        )
        for text in candidates:
            if not text:
                continue
            if text in PLA_SENSITIVE_MATERIALS:
                return True
            if "pla" in text or "tpu" in text:
                return True
        return False

    def is_low_temp_meltable(self) -> bool:
        """Return True if this loaded slot contains PLA, TPU, PVA, or BVOH (unsafe > 48 C)."""
        if not self.present:
            return False
        if self.is_pla_or_tpu():
            return True
        combined = f"{self.material_type.strip().lower()} {self.tray_sub_brands.strip().lower()}"
        return "pva" in combined or "bvoh" in combined


class HmsAlert(HarnessModel):
    """Decoded Bambu Health Management System (HMS) alert."""

    code: str = Field(min_length=1)
    module: str = ""
    severity: Severity = Severity.WARN
    message: str = ""


class PrinterTelemetrySnapshot(HarnessModel):
    """Normalized P2S + AMS 2 Pro telemetry snapshot (``telemetry.json``)."""

    captured_at: datetime = Field(default_factory=utc_now)
    mode: PrinterConnectionMode = PrinterConnectionMode.MOCK
    online: bool = False
    printer_model: str = PRINTER_MODEL
    firmware_version: str | None = None
    state: PrinterRunState = PrinterRunState.UNKNOWN
    nozzle_diameter_mm: float | None = Field(
        default=NOZZLE_DIAMETER_MM, gt=0.0, allow_inf_nan=False
    )
    nozzle_temp_c: float = 0.0
    nozzle_target_c: float = 0.0
    bed_temp_c: float = 0.0
    bed_target_c: float = 0.0
    chamber_temp_c: float | None = None
    plate_type: str | None = None
    chamber_light_on: bool | None = None
    active_job_name: str | None = None
    progress_pct: int = Field(default=0, ge=0, le=100)
    layer_num: int = Field(default=0, ge=0)
    total_layer_num: int = Field(default=0, ge=0)
    remaining_time_min: int = Field(default=0, ge=0)
    ams_humidity_pct: int | None = Field(default=None, ge=0, le=100)
    ams_humidity_level: int | None = Field(default=None, ge=0, le=5)
    ams_temp_c: float | None = None
    ams_dry_time_remaining_min: int = Field(default=0, ge=0)
    primary_ams_id: int | None = Field(default=None, ge=0)
    ams_trays: list[AmsTrayInfo] = Field(default_factory=list)
    vt_tray: AmsTrayInfo | None = None
    hms_alerts: list[HmsAlert] = Field(default_factory=list)
    has_external_24v_adapter: bool = False
    bed_snapshot_path: str | None = None
    bed_snapshot_at: datetime | None = None
    stage_code: int | None = None
    stage_label: str | None = None
    print_error_code: str | None = None
    mc_print_error_code: str | None = None
    speed_level: int | None = Field(default=None, ge=1, le=4)
    skipped_object_ids: list[int] = Field(default_factory=list)
    active_ams_tray: int | None = Field(default=None, ge=0, le=255)
    xcam_enabled: bool | None = None
    xcam_spaghetti_detector: bool | None = None
    xcam_first_layer_inspector: bool | None = None
    xcam_buildplate_marker_detector: bool | None = None
    xcam_print_halt: bool | None = None
    xcam_halt_sensitivity: str | None = None


class PrintChecklistAck(HarnessModel):
    """Four mandatory human Pre-Flight checklist confirmations in 3D Studio."""

    bed_clear_confirmed: bool = False
    plate_clean_and_correct: bool = False
    material_and_ventilation_ok: bool = False
    nozzle_and_preview_verified: bool = False

    @property
    def all_confirmed(self) -> bool:
        """Return True only when all four physical checks are acknowledged."""
        return (
            self.bed_clear_confirmed
            and self.plate_clean_and_correct
            and self.material_and_ventilation_ok
            and self.nozzle_and_preview_verified
        )


class StagedPrintTicket(HarnessModel):
    """Agent-staged print ticket bound to ``plate.gcode.3mf`` SHA-256 (``staged.json``)."""

    schema_version: str = "1.0"
    ticket_id: str = Field(min_length=1)
    project_id: str = Field(min_length=1)
    iteration: VersionTag
    view_id: str = "default"
    view_revision: Sha256Hex | None = None
    evidence_sha256: Sha256Hex | None = None
    created_at: datetime = Field(default_factory=utc_now)
    plate_rel_path: str = Field(min_length=1)
    plate_sha256: Sha256Hex
    model_sha256: Sha256Hex
    material_ids: list[str] = Field(default_factory=lambda: [str(MaterialId.PLA_BASIC)])
    required_ams_slots: list[int] = Field(default_factory=list)
    filament_slots: list[int] = Field(default_factory=list)
    expected_nozzle_mm: float = Field(default=NOZZLE_DIAMETER_MM, gt=0.0)
    expected_plate_type: str = DEFAULT_PLATE_TYPE
    estimated_time_s: int = Field(default=0, ge=0)
    total_weight_g: float = Field(default=0.0, ge=0.0)
    flush_ratio: float = Field(default=0.0, ge=0.0)
    filament_usage: list[FilamentUsage] = Field(default_factory=list)
    label_object_enabled: bool = False
    plate_objects: list[PlateObjectInfo] = Field(default_factory=list)
    tier1_qa_ok: bool
    tier2_slice_ok: bool
    tier3_review_verdict: ReviewVerdict | None = None
    air_quality_advisory: str = Field(min_length=1)
    warnings: list[str] = Field(default_factory=list)
    status: Literal[
        "staged", "dispatching", "submitted", "simulated", "unknown",
        "started", "completed", "cancelled", "rejected",
    ] = "staged"

    @field_validator("required_ams_slots", "filament_slots")
    @classmethod
    def _validate_ticket_slots(cls, value: list[int]) -> list[int]:
        for slot in value:
            if not is_valid_ams_slot(slot):
                raise ValueError(
                    f"AMS slot must be in 1..{MAX_AMS_SLOT} "
                    f"(or {VT_TRAY_SLOT} for external vt_tray), got {slot}"
                )
        return value


class StagedAmsDryTicket(HarnessModel):
    """Staged AMS 2 Pro drying ticket with hard >48 C PLA-melt interlock metadata."""

    schema_version: str = "1.0"
    ticket_id: str = Field(min_length=1)
    ams_id: int = Field(default=0, ge=0)
    project_id: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    target_material: str = Field(min_length=1)
    temp_c: float = Field(ge=30.0, le=AMS_2_PRO_MAX_TEMP_C, multiple_of=1)
    duration_h: float = Field(ge=1.0, le=24.0, multiple_of=1)
    rotate_tray: bool = False
    requires_pla_removal: bool = False
    human_pla_removed_confirmed: bool = False
    has_external_24v_adapter: bool = False
    warnings: list[str] = Field(default_factory=list)
    status: Literal[
        "staged", "dispatching", "submitted", "simulated", "unknown",
        "started", "blocked", "completed", "cancelled",
    ] = "staged"

    @model_validator(mode="after")
    def _enforce_pla_removal_flag(self) -> StagedAmsDryTicket:
        if self.temp_c > AMS_PLA_DRYING_MAX_TEMP_C and not self.requires_pla_removal:
            raise ValueError(
                f"Drying at {self.temp_c} C (> {AMS_PLA_DRYING_MAX_TEMP_C} C) "
                "must set requires_pla_removal=True"
            )
        return self


class SafetyGateResult(HarnessModel):
    """Structured pass/block verdict returned by ``print_guard.py`` checks."""

    allowed: bool
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class LedgerEntry(HarnessModel):
    """Append-only flock-serialized audit entry in ``ledger.jsonl``."""

    timestamp: datetime = Field(default_factory=utc_now)
    event_type: Literal[
        "project_created",
        "phase_changed",
        "concept_selected",
        "decision_logged",
        "design_compiled",
        "iteration_created",
        "iteration_locked",
        "lock_denied",
        "cad_built",
        "topopt_previewed",
        "topopt_solved",
        "geometry_qa",
        "slicer_qa",
        "render_pack",
        "critic_review",
        "tier3_waived",
        "feedback_pin",
        "opened_in_bambu_studio",
        "bed_snapshot_captured",
        "print_staged",
        "print_submission",
        "print_started",
        "print_blocked",
        "print_paused",
        "print_resumed",
        "print_stopped",
        "objects_skipped",
        "watchdog_alert",
        "watchdog_auto_paused",
        "chamber_light_toggled",
        "print_completed",
        "print_failed",
        "ams_dry_staged",
        "ams_dry_submission",
        "ams_dry_started",
        "ams_dry_blocked",
        "circuit_breaker",
        "retro_harvest",
    ]
    project_id: str = Field(min_length=1)
    actor: str = "harness"
    iteration: VersionTag | None = None
    ticket_id: str | None = None
    status: Literal["ok", "warn", "fail", "blocked"] = "ok"
    artifact_sha256: Sha256Hex | None = None
    summary: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Phase P5 Live Print Watchdog, Edge CV, Air Timers & P6 Telemetry Log
# ---------------------------------------------------------------------------
class EdgeCvVerdict(HarnessModel):
    """Latest local PrintGuard ONNX/HTTP edge CV inference + harness EWMA state."""

    available: bool = False
    backend: Literal["none", "http", "onnx"] = "none"
    evaluated_at: datetime | None = None
    raw_score: float | None = Field(default=None, ge=0.0, le=1.0)
    ewma_score: float | None = Field(default=None, ge=0.0, le=1.0)
    ewma_alpha: float = Field(default=0.30, gt=0.0, le=1.0)
    yellow_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    verify_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    consecutive_defect_frames: int = Field(default=0, ge=0)
    required_consecutive_frames: int = Field(default=3, ge=1)
    defect_class: str | None = None
    masked_by_stage: bool = False
    status_note: str = ""


class WatchdogEvent(HarnessModel):
    """Structured anomaly, milestone, or operational event raised by the P5 Watchdog."""

    event_id: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=utc_now)
    severity: Severity = Severity.INFO
    category: Literal[
        "spaghetti",
        "nozzle_clumping",
        "nozzle_clog",
        "thermal_anomaly",
        "ams_fault",
        "build_plate_marker",
        "camera_degraded",
        "air_quality_2h_pla",
        "air_quality_post_print",
        "petg_cf_cooldown",
        "printer_paused_fault",
        "milestone",
        "verification",
        "watchdog_auto_pause",
        "human_action",
        "other",
    ] = "other"
    title: str = Field(min_length=1)
    message: str = Field(min_length=1)
    hms_codes: list[str] = Field(default_factory=list)
    print_error_code: str | None = None
    cv_raw_score: float | None = Field(default=None, ge=0.0, le=1.0)
    cv_ewma_score: float | None = Field(default=None, ge=0.0, le=1.0)
    snapshot_rel_url: str | None = None
    snapshot_sha256: Sha256Hex | None = None
    recommended_action: Literal[
        "monitor", "inspect", "pause", "skip_object", "ventilate", "wait_cooldown"
    ] = "monitor"
    auto_paused: bool = False
    acknowledged: bool = False


class WatchdogMilestoneSnapshot(HarnessModel):
    """Recorded bed camera snapshot for a print milestone or anomaly event."""

    milestone: Literal[
        "L001",
        "L003",
        "P25",
        "P50",
        "P75",
        "FINAL",
        "VERIFY",
        "HMS",
        "THERMAL",
        "AUTO_PAUSE",
        "MANUAL",
    ]
    captured_at: datetime = Field(default_factory=utc_now)
    layer_num: int = Field(default=0, ge=0)
    progress_pct: int = Field(default=0, ge=0, le=100)
    rel_path: str = Field(min_length=1)
    url: str | None = None
    sha256: Sha256Hex
    cv_raw_score: float | None = Field(default=None, ge=0.0, le=1.0)
    cv_ewma_score: float | None = Field(default=None, ge=0.0, le=1.0)
    note: str = ""


class AirQualityTimerState(HarnessModel):
    """15 m² home-office air quality & PETG-CF plate cooldown timer state."""

    material_profile: Literal["pla_basic", "petg_cf", "other"] = "pla_basic"
    window_ventilation_required: bool = False
    hepa_carbon_required: bool = True
    pla_2h_threshold_reached: bool = False
    elapsed_print_s: int = Field(default=0, ge=0)
    post_print_purify_active: bool = False
    post_print_purify_remaining_s: int = Field(default=0, ge=0)
    post_print_purify_target_s: int = Field(default=1200, ge=0)
    petg_cf_cooldown_active: bool = False
    bed_temp_c: float = 0.0
    bed_safe_to_remove: bool = False
    advisory_text: str = ""


class PrintWatchdogConfig(HarnessModel):
    """Runtime configuration contract for the Phase P5 Live Print Watchdog."""

    advisory_only: bool = True
    verify_interval_s: float = Field(default=25.0, ge=0.0)
    verify_required_frames: int = Field(default=2, ge=2)
    cv_sample_interval_s: float = Field(default=15.0, ge=0.0)
    nozzle_sustained_s: float = Field(default=30.0, ge=0.0)
    bed_sustained_s: float = Field(default=45.0, ge=0.0)
    led_warmup_s: float = Field(default=0.0, ge=0.0)


class PrintMonitorStatus(HarnessModel):
    """Live P5 print monitor snapshot embedded in ``StudioStatePayload`` & MCP status."""

    active: bool = False
    advisory_only: bool = True
    project_id: str | None = None
    print_id: str | None = None
    iteration: VersionTag | None = None
    health: WatchdogHealth = WatchdogHealth.IDLE
    updated_at: datetime = Field(default_factory=utc_now)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    camera_degraded: bool = False
    verifying_frames_collected: int = Field(default=0, ge=0)
    verifying_frames_required: int = Field(default=2, ge=1)
    latest_snapshot_url: str | None = None
    latest_snapshot_sha256: Sha256Hex | None = None
    latest_snapshot_at: datetime | None = None
    milestones: list[WatchdogMilestoneSnapshot] = Field(default_factory=list)
    edge_cv: EdgeCvVerdict = Field(default_factory=EdgeCvVerdict)
    air_timers: AirQualityTimerState = Field(default_factory=AirQualityTimerState)
    events: list[WatchdogEvent] = Field(default_factory=list)
    active_alerts: list[WatchdogEvent] = Field(default_factory=list)
    plate_objects: list[PlateObjectInfo] = Field(default_factory=list)
    label_object_enabled: bool = False
    skipped_object_ids: list[int] = Field(default_factory=list)
    can_pause: bool = False
    can_resume: bool = False
    can_stop: bool = False
    can_skip_objects: bool = False
    temp_history: list[tuple[int, float, float, float, float]] = Field(default_factory=list)
    telemetry_log_rel_path: str | None = None


class PrintTelemetrySample(HarnessModel):
    """Downsampled time-series telemetry sample persisted for P6 postmortem."""

    timestamp: datetime = Field(default_factory=utc_now)
    elapsed_s: int = Field(default=0, ge=0)
    state: PrinterRunState
    stage_code: int | None = None
    layer_num: int = Field(default=0, ge=0)
    progress_pct: int = Field(default=0, ge=0, le=100)
    nozzle_temp_c: float = 0.0
    nozzle_target_c: float = 0.0
    bed_temp_c: float = 0.0
    bed_target_c: float = 0.0
    chamber_temp_c: float | None = None
    ams_humidity_pct: int | None = None
    cv_ewma_score: float | None = Field(default=None, ge=0.0, le=1.0)


class PrintTelemetryLog(HarnessModel):
    """Durable P5 -> P6 telemetry handoff persisted to ``prints/pNNN/telemetry.json``."""

    schema_version: str = "1.0"
    project_id: str = Field(min_length=1)
    print_id: str = Field(min_length=1)
    iteration: VersionTag
    material_ids: list[str] = Field(default_factory=list)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    duration_s: int = Field(default=0, ge=0)
    final_health: WatchdogHealth = WatchdogHealth.IDLE
    final_printer_state: PrinterRunState = PrinterRunState.UNKNOWN
    max_layer_reached: int = Field(default=0, ge=0)
    total_layers: int = Field(default=0, ge=0)
    peak_nozzle_temp_c: float = 0.0
    peak_bed_temp_c: float = 0.0
    peak_chamber_temp_c: float | None = None
    max_ams_humidity_pct: int | None = None
    pause_count: int = Field(default=0, ge=0)
    auto_pause_count: int = Field(default=0, ge=0)
    skipped_object_ids: list[int] = Field(default_factory=list)
    hms_codes_seen: list[str] = Field(default_factory=list)
    print_errors_seen: list[str] = Field(default_factory=list)
    inferred_defects: list[str] = Field(default_factory=list)
    events: list[WatchdogEvent] = Field(default_factory=list)
    milestones: list[WatchdogMilestoneSnapshot] = Field(default_factory=list)
    snapshot_rel_paths: list[str] = Field(default_factory=list)
    samples: list[PrintTelemetrySample] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 3D Studio Wire State Contract (open_studio / app_get_studio_state / HTTP)
# ---------------------------------------------------------------------------
class StudioProjectSummary(HarnessModel):
    """Compact project list entry serialized inside :class:`StudioStatePayload`."""

    project_id: str = Field(min_length=1)
    slug: str = Field(min_length=1)
    title: str = ""
    phase: ProjectPhase
    active_iteration: VersionTag | None = None
    updated_at: datetime


class StudioRenderLink(HarnessModel):
    """Single diagnostic render PNG link inside :class:`StudioArtifacts`."""

    name: str = Field(min_length=1)
    url: str = Field(min_length=1)


class StudioViewStatus(HarnessModel):
    """Evidence for exactly one set of preview and manufacturing files."""

    view_revision: Sha256Hex | None = None
    preview_sha256: Sha256Hex | None = None
    slice_verified: bool = False
    preflight_ready: bool = False
    material_cost_rub: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    readiness_note: str = ""
    plate_gcode_3mf_url: str | None = None


class StudioViewAsset(StudioViewStatus):
    """Single selectable 3D model view (default, assembly, or plate) inside 3D Studio."""

    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    kind: Literal["default", "assembly", "plate"] = "plate"
    glb_url: str | None = None
    stl_url: str | None = None
    model_3mf_url: str | None = None
    qa_slice: SlicerQAReport | None = None


class StudioArtifacts(StudioViewStatus):
    """Loopback URLs for the active iteration's renderable and printable artifacts."""

    preview_glb_url: str | None = None
    prev_preview_glb_url: str | None = None
    model_stl_url: str | None = None
    model_3mf_url: str | None = None
    renders: list[StudioRenderLink] = Field(default_factory=list)
    view_assets: list[StudioViewAsset] = Field(default_factory=list)


class StudioStatePayload(HarnessModel):
    """Canonical state snapshot shared by MCP ``open_studio`` and ``/api/studio-state``."""

    asset_base_url: str
    projects: list[StudioProjectSummary] = Field(default_factory=list)
    unavailable_projects: list[str] = Field(default_factory=list)
    active_project_id: str | None = None
    active_iteration: VersionTag | None = None
    prev_iteration: VersionTag | None = None
    state: ProjectState | None = None
    artifacts: StudioArtifacts = Field(default_factory=StudioArtifacts)
    qa_geometry: GeometryQAReport | None = None
    qa_slice: SlicerQAReport | None = None
    review: CriticReviewRecord | None = None
    decisions: list[DecisionCard] = Field(default_factory=list)
    feedback_pins: list[FeedbackPin] = Field(default_factory=list)
    staged_print: StagedPrintTicket | None = None
    staged_ams_dry: StagedAmsDryTicket | None = None
    telemetry: PrinterTelemetrySnapshot | None = None
    print_monitor: PrintMonitorStatus | None = None
    calibration: CalibrationProfile | None = None
    bambu_studio_available: bool = False
    studio_mode: Literal["phase0_offline", "phase1_lan"] = "phase0_offline"


__all__ = [
    "AMS_2_PRO_MAX_TEMP_C",
    "MAX_AMS_SLOT",
    "VT_TRAY_SLOT",
    "AirQualityTimerState",
    "AmsSpoolSlotConfig",
    "AmsTrayInfo",
    "BRepFaceMeta",
    "CalibrationProfile",
    "CameraFocusTarget",
    "CeremonyTier",
    "ClearanceProfile",
    "ConceptOption",
    "ConceptSelection",
    "CriticReviewRecord",
    "DecisionCard",
    "EdgeCvVerdict",
    "EscalationOption",
    "EscalationPacket",
    "FeedbackPin",
    "FeedbackSubmission",
    "FilamentUsage",
    "FitClass",
    "FloatingIsland",
    "GeometryQAReport",
    "GlbAssetExtras",
    "HarnessModel",
    "HexColor",
    "HmsAlert",
    "IterationParams",
    "IterationRef",
    "LedgerEntry",
    "LockedItem",
    "MaterialCalibration",
    "MaterialId",
    "MaterialMechanicsSpec",
    "OverhangSummary",
    "PlateMaterials",
    "PlateObjectInfo",
    "PrintChecklistAck",
    "PrintMonitorStatus",
    "PrintTelemetryLog",
    "PrintTelemetrySample",
    "PrintWatchdogConfig",
    "PrinterConnectionMode",
    "PrinterRunState",
    "PrinterTelemetrySnapshot",
    "ProjectPhase",
    "ProjectState",
    "QAFinding",
    "RenderPackManifest",
    "RenderSheetArtifact",
    "ReviewEvidenceHashes",
    "ReviewVerdict",
    "SafetyGateResult",
    "Severity",
    "Sha256Hex",
    "SlicerQAReport",
    "SlicerWarning",
    "SolidStabilitySummary",
    "StabilitySummary",
    "StagedAmsDryTicket",
    "StagedPrintTicket",
    "StudioArtifacts",
    "StudioProjectSummary",
    "StudioRenderLink",
    "StudioStatePayload",
    "StudioViewAsset",
    "StudioViewStatus",
    "TrackType",
    "Vec3",
    "VersionTag",
    "VqaCheckItem",
    "WallThicknessSummary",
    "WatchdogEvent",
    "WatchdogHealth",
    "WatchdogMilestoneSnapshot",
    "has_incompatible_monolithic_materials",
    "is_valid_ams_slot",
    "normalize_material_id",
    "utc_now",
]

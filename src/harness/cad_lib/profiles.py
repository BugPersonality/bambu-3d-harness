"""P2S printer calibration profile loading and tolerance helpers.

Single source of truth for CAD clearances (with slicer ``xy_hole_compensation = 0.0``),
DfAM thresholds, and AMS 2 Pro material compatibility rules.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from harness.config import (
    AMS_FLUSH_WARN_RATIO,
    AMS_PLA_DRYING_MAX_TEMP_C,
    BED_FOOTPRINT_Z_MAX_MM,
    BRIDGE_MAX_PETG_CF_MM,
    BRIDGE_MAX_PLA_MM,
    BUILD_VOLUME_MM,
    CANTILEVER_MAX_MM,
    CUTTER_EXCLUSION_ZONE_MM,
    INCOMPATIBLE_MONOLITHIC_PAIRS,
    MESH_DEFLECTION_MM,
    NOZZLE_DIAMETER_MM,
    OVERHANG_PETG_CF_SAFE_DEG,
    OVERHANG_PETG_CF_WARN_MAX_DEG,
    OVERHANG_PLA_SAFE_DEG,
    OVERHANG_PLA_WARN_MAX_DEG,
    SAFE_AMS_ENVELOPE_MM,
    WALL_HARD_FAIL_MM,
    WALL_TARGET_PETG_CF_MM,
    WALL_TARGET_PLA_MM,
    WALL_WARN_MM,
    get_calibration_path,
)
from harness.contracts import (
    AmsSpoolSlotConfig,
    CalibrationProfile,
    ClearanceProfile,
    FitClass,
    MaterialCalibration,
    MaterialId,
)


def default_calibration_profile() -> CalibrationProfile:
    """Return the baseline P2S + AMS 2 Pro calibration profile matching ``workshop/``."""
    return CalibrationProfile(
        materials={
            str(MaterialId.PLA_BASIC): MaterialCalibration(
                material_id=str(MaterialId.PLA_BASIC),
                display_name="Bambu Lab PLA Basic",
                clearances=ClearanceProfile(press_mm=0.12, snug_mm=0.18, sliding_mm=0.28),
                min_wall_target_mm=WALL_TARGET_PLA_MM,
                overhang_safe_deg=OVERHANG_PLA_SAFE_DEG,
                overhang_warn_max_deg=OVERHANG_PLA_WARN_MAX_DEG,
                bridge_max_mm=BRIDGE_MAX_PLA_MM,
                nozzle_temp_c=220,
                bed_temp_c=55,
                max_safe_drying_temp_c=AMS_PLA_DRYING_MAX_TEMP_C,
                recommended_drying_temp_c=45.0,
                recommended_drying_hours=6.0,
                requires_drying_before_print=False,
                softening_temp_vicat_c=57.0,
                ams_compatible=True,
            ),
            str(MaterialId.PETG_CF): MaterialCalibration(
                material_id=str(MaterialId.PETG_CF),
                display_name="Bambu Lab PETG-CF",
                clearances=ClearanceProfile(press_mm=0.15, snug_mm=0.20, sliding_mm=0.30),
                min_wall_target_mm=WALL_TARGET_PETG_CF_MM,
                overhang_safe_deg=OVERHANG_PETG_CF_SAFE_DEG,
                overhang_warn_max_deg=OVERHANG_PETG_CF_WARN_MAX_DEG,
                bridge_max_mm=BRIDGE_MAX_PETG_CF_MM,
                nozzle_temp_c=260,
                bed_temp_c=70,
                max_safe_drying_temp_c=65.0,
                recommended_drying_temp_c=65.0,
                recommended_drying_hours=8.0,
                requires_drying_before_print=True,
                softening_temp_vicat_c=75.0,
                ams_compatible=True,
            ),
        },
        ams_slots=[
            AmsSpoolSlotConfig(
                slot=1,
                material_id=str(MaterialId.PLA_BASIC),
                color_name="Yellow",
                color_hex="#F4D03F",
                finish="satin",
            ),
            AmsSpoolSlotConfig(
                slot=2,
                material_id=str(MaterialId.PLA_BASIC),
                color_name="White",
                color_hex="#F8F9FA",
                finish="satin",
            ),
            AmsSpoolSlotConfig(
                slot=3,
                material_id=str(MaterialId.PLA_BASIC),
                color_name="Red",
                color_hex="#DC2626",
                finish="satin",
            ),
            AmsSpoolSlotConfig(
                slot=4,
                material_id=str(MaterialId.PETG_CF),
                color_name="Black",
                color_hex="#1F2937",
                finish="matte_carbon",
            ),
        ],
    )


def load_calibration_profile(
    path: Path | None = None,
    *,
    repo_root: Path | None = None,
) -> CalibrationProfile:
    """Load and validate ``workshop/printer-calibration.json``.

    Falls back to :func:`default_calibration_profile` only when no explicit ``path``
    was given and the default calibration file does not exist.
    """
    target = path if path is not None else get_calibration_path(repo_root)
    if target.is_file():
        return CalibrationProfile.model_validate_json(target.read_text(encoding="utf-8"))
    if path is not None:
        raise FileNotFoundError(f"Calibration profile not found: {target}")
    return default_calibration_profile()


def normalize_material_id(material: str | MaterialId) -> str:
    """Normalize a material identifier string (e.g., ``'PLA Basic'`` -> ``'pla_basic'``)."""
    raw = str(material).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "pla": str(MaterialId.PLA_BASIC),
        "pla_basic": str(MaterialId.PLA_BASIC),
        "pla+": str(MaterialId.PLA_PLUS),
        "pla_plus": str(MaterialId.PLA_PLUS),
        "petg_cf": str(MaterialId.PETG_CF),
        "petgcf": str(MaterialId.PETG_CF),
        "tpu": str(MaterialId.TPU),
    }
    return aliases.get(raw, raw)


def get_material_calibration(
    material: str | MaterialId = MaterialId.PLA_BASIC,
    *,
    profile: CalibrationProfile | None = None,
) -> MaterialCalibration:
    """Return the calibrated DfAM/thermal profile for ``material``."""
    cal = profile or load_calibration_profile()
    mat_id = normalize_material_id(material)
    if mat_id in cal.materials:
        return cal.materials[mat_id]
    if mat_id == str(MaterialId.PLA_PLUS) and str(MaterialId.PLA_BASIC) in cal.materials:
        return cal.materials[str(MaterialId.PLA_BASIC)]
    raise KeyError(
        f"Material {material!r} (normalized {mat_id!r}) not found in calibration profile"
    )


def get_clearance(
    material: str | MaterialId = MaterialId.PLA_BASIC,
    fit: FitClass | str = FitClass.SNUG,
    *,
    profile: CalibrationProfile | None = None,
) -> float:
    """Return per-side CAD clearance in mm for ``material`` and ``fit``."""
    cal = profile or load_calibration_profile()
    mat_id = normalize_material_id(material)
    if mat_id not in cal.materials and mat_id == str(MaterialId.PLA_PLUS):
        mat_id = str(MaterialId.PLA_BASIC)
    return cal.get_clearance(mat_id, fit)


def get_min_wall_mm(
    material: str | MaterialId = MaterialId.PLA_BASIC,
    *,
    profile: CalibrationProfile | None = None,
) -> float:
    """Return target minimum structural wall thickness in mm."""
    return get_material_calibration(material, profile=profile).min_wall_target_mm


def get_overhang_thresholds(
    material: str | MaterialId = MaterialId.PLA_BASIC,
    *,
    profile: CalibrationProfile | None = None,
) -> tuple[float, float]:
    """Return ``(safe_angle_deg, warn_max_angle_deg)`` from vertical."""
    mat = get_material_calibration(material, profile=profile)
    return (mat.overhang_safe_deg, mat.overhang_warn_max_deg)


def get_bridge_limit_mm(
    material: str | MaterialId = MaterialId.PLA_BASIC,
    *,
    profile: CalibrationProfile | None = None,
) -> float:
    """Return maximum unsupported bridge span in mm for ``material``."""
    return get_material_calibration(material, profile=profile).bridge_max_mm


def get_default_ams_slot(
    material: str | MaterialId = MaterialId.PLA_BASIC,
    *,
    profile: CalibrationProfile | None = None,
) -> AmsSpoolSlotConfig | None:
    """Return the first configured AMS 2 Pro slot matching ``material``."""
    cal = profile or load_calibration_profile()
    mat_id = normalize_material_id(material)
    for slot_cfg in cal.ams_slots:
        if normalize_material_id(slot_cfg.material_id) == mat_id:
            return slot_cfg
    return None


def get_ams_slot_config(
    slot: int,
    *,
    profile: CalibrationProfile | None = None,
) -> AmsSpoolSlotConfig:
    """Return the configured AMS 2 Pro spool entry for 1-based ``slot`` (1..4)."""
    cal = profile or load_calibration_profile()
    for slot_cfg in cal.ams_slots:
        if slot_cfg.slot == slot:
            return slot_cfg
    raise KeyError(f"AMS slot {slot} not configured in calibration profile")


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


__all__ = [
    "AMS_FLUSH_WARN_RATIO",
    "AMS_PLA_DRYING_MAX_TEMP_C",
    "BED_FOOTPRINT_Z_MAX_MM",
    "BRIDGE_MAX_PETG_CF_MM",
    "BRIDGE_MAX_PLA_MM",
    "BUILD_VOLUME_MM",
    "CANTILEVER_MAX_MM",
    "CUTTER_EXCLUSION_ZONE_MM",
    "MESH_DEFLECTION_MM",
    "NOZZLE_DIAMETER_MM",
    "OVERHANG_PETG_CF_SAFE_DEG",
    "OVERHANG_PETG_CF_WARN_MAX_DEG",
    "OVERHANG_PLA_SAFE_DEG",
    "OVERHANG_PLA_WARN_MAX_DEG",
    "SAFE_AMS_ENVELOPE_MM",
    "WALL_HARD_FAIL_MM",
    "WALL_TARGET_PETG_CF_MM",
    "WALL_TARGET_PLA_MM",
    "WALL_WARN_MM",
    "default_calibration_profile",
    "get_ams_slot_config",
    "get_bridge_limit_mm",
    "get_clearance",
    "get_default_ams_slot",
    "get_material_calibration",
    "get_min_wall_mm",
    "get_overhang_thresholds",
    "has_incompatible_monolithic_materials",
    "load_calibration_profile",
    "normalize_material_id",
]

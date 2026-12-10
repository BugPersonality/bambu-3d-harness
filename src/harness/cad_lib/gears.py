"""P2S-calibrated involute spur, helical, and herringbone gears via ``py_gearworks``.

Replaces ``bd_warehouse.gear.SpurGear`` (broken on ``build123d 0.14.0``) with native
Apache-2.0 ``py_gearworks`` involute geometry wrapped in Bambu Lab P2S DfAM guardrails:
- Automatic backlash compensation sourced from ``workshop/printer-calibration.json``
  (:func:`default_gear_backlash_mm`), splitting total meshing backlash evenly across a
  matched pair so gears run smoothly off the build plate with zero tooth interference.
- Helix angles bounded to ``<= 45 deg`` to remain self-supporting on P2S without supports.
- Exact center-distance (:func:`gear_center_distance`) and meshing-phase helpers
  (:func:`gear_mesh_phase_deg`).
- Canonical Z-up millimeter solids resting flat at ``Z_min = 0.0`` and centered on ``(0, 0)``.
"""

from __future__ import annotations

import math
from typing import Final

import build123d as bd
import py_gearworks as pgw

from harness.cad_lib.profiles import (
    get_clearance,
    load_calibration_profile,
)
from harness.contracts import CalibrationProfile, FitClass, MaterialId

MIN_GEAR_TEETH: Final[int] = 6
MIN_GEAR_MODULE_MM: Final[float] = 0.5
MAX_PRINTABLE_HELIX_ANGLE_DEG: Final[float] = 45.0


def default_gear_backlash_mm(
    material: str | MaterialId = MaterialId.PLA_BASIC,
    *,
    profile: CalibrationProfile | None = None,
) -> float:
    """Return P2S-calibrated total meshing pair backlash in mm (default: sliding clearance)."""
    cal = profile or load_calibration_profile()
    return float(get_clearance(material, FitClass.SLIDING, profile=cal))


def gear_pitch_diameter(
    teeth: int,
    module_mm: float = 2.0,
    *,
    helix_angle_deg: float = 0.0,
) -> float:
    """Return transverse pitch diameter (mm) for spur, helical, or herringbone gears."""
    if teeth < MIN_GEAR_TEETH:
        raise ValueError(f"teeth must be >= {MIN_GEAR_TEETH}, got {teeth}")
    if module_mm < MIN_GEAR_MODULE_MM:
        raise ValueError(f"module_mm must be >= {MIN_GEAR_MODULE_MM}, got {module_mm}")
    if abs(helix_angle_deg) >= 85.0:
        raise ValueError(f"|helix_angle_deg| must be < 85 deg, got {helix_angle_deg}")
    cos_beta = math.cos(math.radians(abs(helix_angle_deg)))
    return float(teeth) * float(module_mm) / cos_beta


def gear_center_distance(
    teeth_1: int,
    teeth_2: int,
    module_mm: float = 2.0,
    *,
    helix_angle_deg: float = 0.0,
    profile_shift_1: float = 0.0,
    profile_shift_2: float = 0.0,
    extra_clearance_mm: float = 0.0,
) -> float:
    """Return exact shaft center-to-center distance (mm) for a meshing external gear pair.

    Uses normal-system helical convention matching ``py_gearworks.HelicalGear``:
    ``a = 0.5 * (module_mm / cos(beta)) * (z1 + z2) + module_mm * (x1 + x2) + extra_clearance_mm``.
    """
    if teeth_1 < MIN_GEAR_TEETH or teeth_2 < MIN_GEAR_TEETH:
        raise ValueError(
            f"teeth_1 and teeth_2 must be >= {MIN_GEAR_TEETH}, got ({teeth_1}, {teeth_2})"
        )
    if module_mm < MIN_GEAR_MODULE_MM:
        raise ValueError(f"module_mm must be >= {MIN_GEAR_MODULE_MM}, got {module_mm}")
    if abs(helix_angle_deg) > MAX_PRINTABLE_HELIX_ANGLE_DEG:
        raise ValueError(
            f"|helix_angle_deg| must be <= {MAX_PRINTABLE_HELIX_ANGLE_DEG} deg, "
            f"got {helix_angle_deg}"
        )
    if extra_clearance_mm < 0.0:
        raise ValueError(f"extra_clearance_mm must be >= 0, got {extra_clearance_mm}")

    transverse_module = float(module_mm) / math.cos(math.radians(abs(helix_angle_deg)))
    nominal = 0.5 * transverse_module * float(teeth_1 + teeth_2)
    shift_term = float(module_mm) * float(profile_shift_1 + profile_shift_2)
    return float(nominal + shift_term + extra_clearance_mm)


def gear_mesh_phase_deg(
    teeth_1: int,
    teeth_2: int,
    *,
    gear1_angle_deg: float = 0.0,
) -> float:
    """Return meshing Z-rotation angle (deg) for gear 2 placed at ``(+center_distance, 0, 0)``.

    Matches ``py_gearworks`` phase convention where ``angle=0`` centers a tooth tip on ``+X``.
    """
    if teeth_1 < MIN_GEAR_TEETH or teeth_2 < MIN_GEAR_TEETH:
        raise ValueError("teeth_1 and teeth_2 must be >= 6")
    return (180.0 + 180.0 / float(teeth_2) - float(gear1_angle_deg) * (teeth_1 / teeth_2)) % 360.0


def _finalize_gear_part(
    raw_part: bd.Part,
    *,
    face_width_mm: float,
    root_radius_mm: float,
    bore_diameter_mm: float | None,
    hub_diameter_mm: float | None,
    hub_height_mm: float,
    material: str | MaterialId,
    bore_fit: FitClass | str,
    profile: CalibrationProfile,
) -> bd.Part:
    """Apply optional raised hub, P2S-calibrated shaft bore, and canonical ``Z_min = 0.0``."""
    part: bd.Part = raw_part if isinstance(raw_part, bd.Part) else bd.Part(raw_part.wrapped)
    bb = part.bounding_box()
    if abs(float(bb.min.Z)) > 1e-6:
        part = bd.Part((bd.Pos(0.0, 0.0, -float(bb.min.Z)) * part).wrapped)

    total_height = face_width_mm
    if hub_diameter_mm is not None and hub_height_mm > 0.0:
        if hub_diameter_mm <= 0.0:
            raise ValueError(f"hub_diameter_mm must be positive, got {hub_diameter_mm}")
        if hub_diameter_mm > 2.0 * root_radius_mm:
            raise ValueError(
                f"hub_diameter_mm ({hub_diameter_mm:.2f}) exceeds gear root diameter "
                f"({2.0 * root_radius_mm:.2f} mm)"
            )
        hub = bd.Pos(0.0, 0.0, face_width_mm - 0.5) * bd.Cylinder(
            radius=0.5 * hub_diameter_mm,
            height=hub_height_mm + 0.5,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
            mode=bd.Mode.PRIVATE,
        )
        part = bd.Part((part + hub).wrapped)
        total_height = face_width_mm + hub_height_mm

    if bore_diameter_mm is not None and bore_diameter_mm > 0.0:
        bore_c = get_clearance(material, bore_fit, profile=profile)
        eff_bore_d = bore_diameter_mm + 2.0 * bore_c
        max_safe_bore = 2.0 * root_radius_mm - 2.4
        if eff_bore_d >= max_safe_bore:
            raise ValueError(
                f"Calibrated bore ({eff_bore_d:.2f} mm) leaves insufficient radial wall "
                f"inside root diameter ({2.0 * root_radius_mm:.2f} mm)"
            )
        cutter = bd.Pos(0.0, 0.0, -0.5) * bd.Cylinder(
            radius=0.5 * eff_bore_d,
            height=total_height + 1.0,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
            mode=bd.Mode.PRIVATE,
        )
        part = bd.Part((part - cutter).wrapped)

    return part


def _validate_common_gear_args(
    teeth: int,
    module_mm: float,
    face_width_mm: float,
    pressure_angle_deg: float,
    backlash_mm: float | None,
) -> None:
    if teeth < MIN_GEAR_TEETH:
        raise ValueError(f"teeth must be >= {MIN_GEAR_TEETH}, got {teeth}")
    if module_mm < MIN_GEAR_MODULE_MM:
        raise ValueError(f"module_mm must be >= {MIN_GEAR_MODULE_MM} mm, got {module_mm}")
    if face_width_mm <= 0.0:
        raise ValueError(f"face_width_mm must be positive, got {face_width_mm}")
    if not (14.5 <= pressure_angle_deg <= 30.0):
        raise ValueError(
            f"pressure_angle_deg must be in 14.5..30.0 deg, got {pressure_angle_deg}"
        )
    if backlash_mm is not None and backlash_mm < 0.0:
        raise ValueError(f"backlash_mm must be >= 0, got {backlash_mm}")


def printable_spur_gear(
    teeth: int = 20,
    module_mm: float = 2.0,
    face_width_mm: float = 8.0,
    *,
    pressure_angle_deg: float = 20.0,
    backlash_mm: float | None = None,
    profile_shift: float = 0.0,
    bore_diameter_mm: float | None = 5.0,
    hub_diameter_mm: float | None = None,
    hub_height_mm: float = 0.0,
    root_fillet_coeff: float = 0.2,
    enable_undercut: bool | None = None,
    angle_deg: float = 0.0,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    bore_fit: FitClass | str = FitClass.SNUG,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a P2S-calibrated involute spur gear centered on ``(0, 0)``, resting at ``Z = 0.0``.

    ``backlash_mm`` specifies total meshing pair backlash in mm (defaults to P2S sliding
    clearance from ``workshop/printer-calibration.json``); half is cut on each gear so a
    matched pair positioned at :func:`gear_center_distance` runs cleanly with zero interference.
    """
    _validate_common_gear_args(teeth, module_mm, face_width_mm, pressure_angle_deg, backlash_mm)
    cal = profile or load_calibration_profile()
    pair_backlash = (
        float(backlash_mm)
        if backlash_mm is not None
        else default_gear_backlash_mm(material, profile=cal)
    )
    # Split total pair backlash equally across both meshing gears; py_gearworks uses m_t * coeff
    per_gear_backlash_coeff = (0.5 * pair_backlash) / float(module_mm)
    undercut = (teeth < 17) if enable_undercut is None else bool(enable_undercut)

    gear = pgw.SpurGear(
        number_of_teeth=int(teeth),
        height=float(face_width_mm),
        module=float(module_mm),
        angle=math.radians(float(angle_deg)),
        pressure_angle=math.radians(float(pressure_angle_deg)),
        backlash=per_gear_backlash_coeff,
        profile_shift=float(profile_shift),
        enable_undercut=undercut,
        root_fillet=0.0 if undercut else float(root_fillet_coeff),
        z_anchor=0.0,
    )
    raw = gear.build_part()
    root_r = 0.5 * float(teeth) * float(module_mm) - (1.2 - float(profile_shift)) * float(module_mm)
    return _finalize_gear_part(
        raw,
        face_width_mm=float(face_width_mm),
        root_radius_mm=root_r,
        bore_diameter_mm=bore_diameter_mm,
        hub_diameter_mm=hub_diameter_mm,
        hub_height_mm=float(hub_height_mm),
        material=material,
        bore_fit=bore_fit,
        profile=cal,
    )


def printable_helical_gear(
    teeth: int = 20,
    module_mm: float = 2.0,
    face_width_mm: float = 10.0,
    *,
    helix_angle_deg: float = 20.0,
    pressure_angle_deg: float = 20.0,
    backlash_mm: float | None = None,
    profile_shift: float = 0.0,
    bore_diameter_mm: float | None = 5.0,
    hub_diameter_mm: float | None = None,
    hub_height_mm: float = 0.0,
    root_fillet_coeff: float = 0.2,
    enable_undercut: bool | None = None,
    angle_deg: float = 0.0,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    bore_fit: FitClass | str = FitClass.SNUG,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a P2S-calibrated involute helical gear (normal module) resting at ``Z = 0.0``.

    Use opposite-sign ``helix_angle_deg`` (e.g. ``+20.0`` and ``-20.0``) for a parallel-shaft
    meshing pair placed at :func:`gear_center_distance` with :func:`gear_mesh_phase_deg`.
    """
    _validate_common_gear_args(teeth, module_mm, face_width_mm, pressure_angle_deg, backlash_mm)
    if abs(helix_angle_deg) < 1.0 or abs(helix_angle_deg) > MAX_PRINTABLE_HELIX_ANGLE_DEG:
        raise ValueError(
            f"|helix_angle_deg| must be in 1.0..{MAX_PRINTABLE_HELIX_ANGLE_DEG} deg, "
            f"got {helix_angle_deg}"
        )

    cal = profile or load_calibration_profile()
    pair_backlash = (
        float(backlash_mm)
        if backlash_mm is not None
        else default_gear_backlash_mm(material, profile=cal)
    )
    beta_rad = math.radians(float(helix_angle_deg))
    transverse_module = float(module_mm) / math.cos(abs(beta_rad))
    per_gear_backlash_coeff = (0.5 * pair_backlash) / transverse_module
    undercut = (teeth < 17) if enable_undercut is None else bool(enable_undercut)

    gear = pgw.HelicalGear(
        number_of_teeth=int(teeth),
        helix_angle=beta_rad,
        herringbone=False,
        height=float(face_width_mm),
        module=float(module_mm),
        angle=math.radians(float(angle_deg)),
        pressure_angle=math.radians(float(pressure_angle_deg)),
        backlash=per_gear_backlash_coeff,
        profile_shift=float(profile_shift),
        enable_undercut=undercut,
        root_fillet=0.0 if undercut else float(root_fillet_coeff),
        z_anchor=0.0,
    )
    raw = gear.build_part()
    root_r = 0.5 * float(teeth) * transverse_module - (1.2 - float(profile_shift)) * float(
        module_mm
    )
    return _finalize_gear_part(
        raw,
        face_width_mm=float(face_width_mm),
        root_radius_mm=root_r,
        bore_diameter_mm=bore_diameter_mm,
        hub_diameter_mm=hub_diameter_mm,
        hub_height_mm=float(hub_height_mm),
        material=material,
        bore_fit=bore_fit,
        profile=cal,
    )


def printable_herringbone_gear(
    teeth: int = 20,
    module_mm: float = 2.0,
    face_width_mm: float = 12.0,
    *,
    helix_angle_deg: float = 20.0,
    pressure_angle_deg: float = 20.0,
    backlash_mm: float | None = None,
    profile_shift: float = 0.0,
    bore_diameter_mm: float | None = 5.0,
    hub_diameter_mm: float | None = None,
    hub_height_mm: float = 0.0,
    root_fillet_coeff: float = 0.2,
    enable_undercut: bool | None = None,
    angle_deg: float = 0.0,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    bore_fit: FitClass | str = FitClass.SNUG,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a P2S-calibrated double-helical herringbone gear (zero axial thrust) at ``Z = 0.0``.

    Use opposite-sign ``helix_angle_deg`` (e.g. ``+20.0`` and ``-20.0``) for a parallel-shaft
    meshing pair placed at :func:`gear_center_distance` with :func:`gear_mesh_phase_deg`.
    """
    _validate_common_gear_args(teeth, module_mm, face_width_mm, pressure_angle_deg, backlash_mm)
    if abs(helix_angle_deg) < 1.0 or abs(helix_angle_deg) > MAX_PRINTABLE_HELIX_ANGLE_DEG:
        raise ValueError(
            f"|helix_angle_deg| must be in 1.0..{MAX_PRINTABLE_HELIX_ANGLE_DEG} deg, "
            f"got {helix_angle_deg}"
        )

    cal = profile or load_calibration_profile()
    pair_backlash = (
        float(backlash_mm)
        if backlash_mm is not None
        else default_gear_backlash_mm(material, profile=cal)
    )
    beta_rad = math.radians(float(helix_angle_deg))
    transverse_module = float(module_mm) / math.cos(abs(beta_rad))
    per_gear_backlash_coeff = (0.5 * pair_backlash) / transverse_module
    undercut = (teeth < 17) if enable_undercut is None else bool(enable_undercut)

    gear = pgw.HelicalGear(
        number_of_teeth=int(teeth),
        helix_angle=beta_rad,
        herringbone=True,
        height=float(face_width_mm),
        module=float(module_mm),
        angle=math.radians(float(angle_deg)),
        pressure_angle=math.radians(float(pressure_angle_deg)),
        backlash=per_gear_backlash_coeff,
        profile_shift=float(profile_shift),
        enable_undercut=undercut,
        root_fillet=0.0 if undercut else float(root_fillet_coeff),
        z_anchor=0.0,
    )
    raw = gear.build_part()
    root_r = 0.5 * float(teeth) * transverse_module - (1.2 - float(profile_shift)) * float(
        module_mm
    )
    return _finalize_gear_part(
        raw,
        face_width_mm=float(face_width_mm),
        root_radius_mm=root_r,
        bore_diameter_mm=bore_diameter_mm,
        hub_diameter_mm=hub_diameter_mm,
        hub_height_mm=float(hub_height_mm),
        material=material,
        bore_fit=bore_fit,
        profile=cal,
    )


__all__ = [
    "MAX_PRINTABLE_HELIX_ANGLE_DEG",
    "MIN_GEAR_MODULE_MM",
    "MIN_GEAR_TEETH",
    "default_gear_backlash_mm",
    "gear_center_distance",
    "gear_mesh_phase_deg",
    "gear_pitch_diameter",
    "printable_helical_gear",
    "printable_herringbone_gear",
    "printable_spur_gear",
]

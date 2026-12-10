"""Pure-Python orthotropic FDM structural mechanics calculators (zero OCCT imports).

Provides conservative Bambu Lab P2S material allowables and deterministic engineering
calculators for cantilevers/ears, snap-fits, heat-set insert bosses, bolted joint
bearing/tear-out, magnetic retention, and living hinges. Safe to import inside the
sandboxed CAD subprocess worker.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

from harness.contracts import CalibrationProfile, MaterialId, normalize_material_id

CheckStatus = Literal["pass", "warn", "fail"]
LayerOrientation = Literal["z_interlayer", "xy_inplane"]
InsertSizeAll = Literal["M2", "M2.5", "M3", "M4", "M5"]

SHARP_ROOT_KT: float = 2.2
DEFAULT_TARGET_FOS: float = 2.0


@dataclass(frozen=True)
class MaterialMechanics:
    """Orthotropic conservative FDM mechanical allowables (MPa and % strain)."""

    material_id: str
    e_xy_mpa: float
    e_z_mpa: float
    sigma_xy_allow_mpa: float
    sigma_z_allow_mpa: float
    tau_xz_allow_mpa: float
    max_strain_pct: float


DEFAULT_MATERIAL_MECHANICS: dict[str, MaterialMechanics] = {
    str(MaterialId.PLA_BASIC): MaterialMechanics(
        material_id=str(MaterialId.PLA_BASIC),
        e_xy_mpa=3200.0,
        e_z_mpa=2200.0,
        sigma_xy_allow_mpa=35.0,
        sigma_z_allow_mpa=14.0,
        tau_xz_allow_mpa=11.0,
        max_strain_pct=2.0,
    ),
    str(MaterialId.PLA_PLUS): MaterialMechanics(
        material_id=str(MaterialId.PLA_PLUS),
        e_xy_mpa=3200.0,
        e_z_mpa=2200.0,
        sigma_xy_allow_mpa=35.0,
        sigma_z_allow_mpa=14.0,
        tau_xz_allow_mpa=11.0,
        max_strain_pct=2.0,
    ),
    str(MaterialId.PETG_CF): MaterialMechanics(
        material_id=str(MaterialId.PETG_CF),
        e_xy_mpa=4200.0,
        e_z_mpa=2000.0,
        sigma_xy_allow_mpa=40.0,
        sigma_z_allow_mpa=11.0,
        tau_xz_allow_mpa=9.0,
        max_strain_pct=1.2,
    ),
    "petg": MaterialMechanics(
        material_id="petg",
        e_xy_mpa=2100.0,
        e_z_mpa=1500.0,
        sigma_xy_allow_mpa=32.0,
        sigma_z_allow_mpa=13.0,
        tau_xz_allow_mpa=10.0,
        max_strain_pct=2.5,
    ),
    str(MaterialId.TPU): MaterialMechanics(
        material_id=str(MaterialId.TPU),
        e_xy_mpa=45.0,
        e_z_mpa=35.0,
        sigma_xy_allow_mpa=12.0,
        sigma_z_allow_mpa=9.0,
        tau_xz_allow_mpa=6.0,
        max_strain_pct=50.0,
    ),
    "pp": MaterialMechanics(
        material_id="pp",
        e_xy_mpa=1100.0,
        e_z_mpa=700.0,
        sigma_xy_allow_mpa=22.0,
        sigma_z_allow_mpa=12.0,
        tau_xz_allow_mpa=9.0,
        max_strain_pct=15.0,
    ),
}

# M2..M5 CNC Kitchen / Ruthex standard heat-set insert geometry (mm):
# size -> (nominal_od, pla_hole, petg_cf_hole, insert_length, min_depth, pla_wall, petg_cf_wall)
_INSERT_MECHANICS_TABLE: dict[
    InsertSizeAll, tuple[float, float, float, float, float, float, float]
] = {
    "M2": (3.2, 3.38, 3.42, 4.0, 4.6, 1.5, 1.6),
    "M2.5": (3.6, 3.80, 3.85, 4.5, 5.1, 1.6, 1.8),
    "M3": (4.0, 4.22, 4.28, 5.7, 6.3, 1.8, 2.0),
    "M4": (5.6, 5.82, 5.88, 8.1, 8.7, 2.0, 2.2),
    "M5": (6.4, 6.62, 6.68, 9.5, 10.2, 2.2, 2.4),
}


@dataclass(frozen=True)
class MechanicsCheckResult:
    """Structured engineering outcome returned by all ``cad_lib.mechanics`` calculators."""

    check_name: str
    status: CheckStatus
    ok: bool
    material_id: str
    fos: float
    target_fos: float
    stress_mpa: float
    allowable_mpa: float
    strain_pct: float | None = None
    max_strain_pct: float | None = None
    kt_factor: float = 1.0
    required_dimension_mm: float | None = None
    required_dimension_label: str = ""
    summary: str = ""
    recommendation: str = ""
    warnings: tuple[str, ...] = ()
    metrics: dict[str, float | str | bool] = field(default_factory=dict)


def _normalize_mech_material(raw: str | MaterialId) -> str:
    norm = normalize_material_id(raw)
    if norm in {"polypropylene", "pp_cf"}:
        return "pp"
    if norm in {"tpu_95a", "tpu_hf"}:
        return str(MaterialId.TPU)
    return norm


def _read_field(obj: Any, name: str, default: float) -> float:
    raw = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
    if (
        isinstance(raw, (int, float))
        and not isinstance(raw, bool)
        and math.isfinite(raw)
        and raw > 0
    ):
        return float(raw)
    return default


def get_material_mechanics(
    material: str | MaterialId = MaterialId.PLA_BASIC,
    *,
    profile: CalibrationProfile | None = None,
) -> MaterialMechanics:
    """Resolve orthotropic :class:`MaterialMechanics` from ``profile`` (if present) or defaults."""
    mat_id = _normalize_mech_material(material)
    base = DEFAULT_MATERIAL_MECHANICS.get(mat_id)
    if base is None:
        raise KeyError(
            f"Unknown material {material!r} (normalized {mat_id!r}); "
            f"supported: {sorted(DEFAULT_MATERIAL_MECHANICS)}"
        )

    if profile is not None:
        mat_cal = profile.materials.get(mat_id)
        if mat_cal is None and mat_id == str(MaterialId.PLA_PLUS):
            mat_cal = profile.materials.get(str(MaterialId.PLA_BASIC))
        if mat_cal is not None:
            mech_attr = getattr(mat_cal, "mechanics", None)
            if mech_attr is not None:
                return MaterialMechanics(
                    material_id=mat_id,
                    e_xy_mpa=_read_field(mech_attr, "e_xy_mpa", base.e_xy_mpa),
                    e_z_mpa=_read_field(mech_attr, "e_z_mpa", base.e_z_mpa),
                    sigma_xy_allow_mpa=_read_field(
                        mech_attr, "sigma_xy_allow_mpa", base.sigma_xy_allow_mpa
                    ),
                    sigma_z_allow_mpa=_read_field(
                        mech_attr, "sigma_z_allow_mpa", base.sigma_z_allow_mpa
                    ),
                    tau_xz_allow_mpa=_read_field(
                        mech_attr, "tau_xz_allow_mpa", base.tau_xz_allow_mpa
                    ),
                    max_strain_pct=_read_field(mech_attr, "max_strain_pct", base.max_strain_pct),
                )
    return base


def compute_root_fillet_kt(fillet_radius_mm: float, thickness_mm: float) -> float:
    """Compute stepped-shoulder bending stress concentration factor ``K_t`` from ``r / t``.

    Sharp 90-degree FDM roots (``r <= 0.05 mm``) incur ``K_t = 2.2``; generous fillets
    monotonically reduce ``K_t`` toward ``1.05``.
    """
    if thickness_mm <= 0.0 or not math.isfinite(thickness_mm):
        raise ValueError(f"thickness_mm must be positive and finite, got {thickness_mm}")
    if fillet_radius_mm < 0.0 or not math.isfinite(fillet_radius_mm):
        raise ValueError(
            f"fillet_radius_mm must be non-negative and finite, got {fillet_radius_mm}"
        )
    if fillet_radius_mm <= 0.05:
        return SHARP_ROOT_KT
    r_over_t = fillet_radius_mm / thickness_mm
    kt = 1.0 + 0.34 / math.sqrt(max(r_over_t, 0.02))
    return round(max(1.05, min(SHARP_ROOT_KT, kt)), 3)


def _validate_positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be strictly positive and finite, got {value}")


def _resolve_status_from_fos(
    fos: float,
    target_fos: float,
    *,
    hard_fail: bool = False,
    force_warn: bool = False,
) -> tuple[CheckStatus, bool]:
    if hard_fail or fos < 1.0:
        return ("fail", False)
    if force_warn or fos < target_fos:
        return ("warn", True)
    return ("pass", True)


def check_cantilever_ear(
    length_mm: float,
    thickness_mm: float,
    width_mm: float,
    load_n: float = 15.0,
    *,
    fillet_radius_mm: float = 0.0,
    layer_orientation: LayerOrientation = "z_interlayer",
    material: str | MaterialId = MaterialId.PLA_BASIC,
    target_fos: float = DEFAULT_TARGET_FOS,
    profile: CalibrationProfile | None = None,
) -> MechanicsCheckResult:
    """Check a protruding cantilever ear/tab for bending, transverse shear, and root ``K_t``."""
    _validate_positive("length_mm", length_mm)
    _validate_positive("thickness_mm", thickness_mm)
    _validate_positive("width_mm", width_mm)
    _validate_positive("load_n", load_n)
    _validate_positive("target_fos", target_fos)
    if not math.isfinite(fillet_radius_mm) or fillet_radius_mm < 0.0:
        raise ValueError(f"fillet_radius_mm must be >= 0, got {fillet_radius_mm}")

    mech = get_material_mechanics(material, profile=profile)
    kt = compute_root_fillet_kt(fillet_radius_mm, thickness_mm)

    moment_n_mm = load_n * length_mm
    section_mod_mm3 = (width_mm * (thickness_mm**2)) / 6.0
    sigma_nom_mpa = moment_n_mm / section_mod_mm3
    sigma_peak_mpa = kt * sigma_nom_mpa
    tau_max_mpa = (1.5 * load_n) / (width_mm * thickness_mm)

    if layer_orientation == "z_interlayer":
        sigma_allow = mech.sigma_z_allow_mpa
        tau_allow = mech.tau_xz_allow_mpa
        e_mod = mech.e_z_mpa
    else:
        sigma_allow = mech.sigma_xy_allow_mpa
        tau_allow = 0.577 * mech.sigma_xy_allow_mpa
        e_mod = mech.e_xy_mpa

    fos_bending = sigma_allow / max(sigma_peak_mpa, 1e-9)
    fos_shear = tau_allow / max(tau_max_mpa, 1e-9)
    fos = min(fos_bending, fos_shear)
    governing_stress = sigma_peak_mpa if fos_bending <= fos_shear else tau_max_mpa
    governing_allow = sigma_allow if fos_bending <= fos_shear else tau_allow
    governing_mode = "bending" if fos_bending <= fos_shear else "shear"

    inertia_mm4 = (width_mm * (thickness_mm**3)) / 12.0
    tip_deflection_mm = (load_n * (length_mm**3)) / (3.0 * e_mod * inertia_mm4)

    t_req_bend = math.sqrt((6.0 * kt * target_fos * moment_n_mm) / (width_mm * sigma_allow))
    t_req_shear = (1.5 * target_fos * load_n) / (width_mm * tau_allow)
    t_req_mm = max(t_req_bend, t_req_shear)

    kt_filleted = compute_root_fillet_kt(max(2.0, 0.5 * t_req_mm), max(thickness_mm, t_req_mm))
    t_req_filleted_mm = max(
        math.sqrt((6.0 * kt_filleted * target_fos * moment_n_mm) / (width_mm * sigma_allow)),
        t_req_shear,
    )

    warnings: list[str] = []
    if fillet_radius_mm < 0.5:
        warnings.append(
            f"Sharp root corner (r={fillet_radius_mm:.2f} mm) incurs K_t={kt:.2f} stress "
            "concentration; add >= 1.5 mm root fillet or triangular gusset."
        )
    if layer_orientation == "z_interlayer":
        warnings.append(
            f"Bending tension crosses weak Z layer lines (sigma_z_allow={sigma_allow:.1f} MPa "
            f"vs XY {mech.sigma_xy_allow_mpa:.1f} MPa)."
        )

    status, ok = _resolve_status_from_fos(fos, target_fos)
    rec_parts: list[str] = []
    if status != "pass":
        rec_parts.append(
            f"Increase root thickness to >= {t_req_mm:.2f} mm (or >= {t_req_filleted_mm:.2f} mm "
            "with R >= 2.0 mm root fillet / 45-deg gusset)"
        )
        if layer_orientation == "z_interlayer":
            rec_parts.append("or reorient part so ear loads stay in-plane (XY)")
    else:
        rec_parts.append(
            f"Root sizing adequate (FoS={fos:.2f} >= {target_fos:.2f} under {load_n:g} N)."
        )

    return MechanicsCheckResult(
        check_name="cantilever_ear",
        status=status,
        ok=ok,
        material_id=mech.material_id,
        fos=round(fos, 3),
        target_fos=target_fos,
        stress_mpa=round(governing_stress, 3),
        allowable_mpa=round(governing_allow, 3),
        kt_factor=kt,
        required_dimension_mm=round(t_req_mm, 2),
        required_dimension_label="min_root_thickness_mm",
        summary=(
            f"Cantilever ear ({length_mm:.1f}x{thickness_mm:.1f}x{width_mm:.1f} mm, "
            f"{layer_orientation}, K_t={kt:.2f}): peak={sigma_peak_mpa:.1f} MPa vs "
            f"{sigma_allow:.1f} MPa allow -> FoS={fos:.2f} [{status.upper()}]."
        ),
        recommendation="; ".join(rec_parts) + ".",
        warnings=tuple(warnings),
        metrics={
            "sigma_nom_mpa": round(sigma_nom_mpa, 3),
            "sigma_peak_mpa": round(sigma_peak_mpa, 3),
            "tau_max_mpa": round(tau_max_mpa, 3),
            "fos_bending": round(fos_bending, 3),
            "fos_shear": round(fos_shear, 3),
            "tip_deflection_mm": round(tip_deflection_mm, 3),
            "t_req_filleted_mm": round(t_req_filleted_mm, 2),
            "aspect_ratio_l_over_t": round(length_mm / thickness_mm, 2),
            "governing_mode": governing_mode,
        },
    )


def check_snap_fit(
    length_mm: float,
    base_thickness_mm: float,
    width_mm: float,
    deflection_mm: float,
    *,
    tip_thickness_mm: float | None = None,
    fillet_radius_mm: float = 0.5,
    lead_angle_deg: float = 30.0,
    retention_angle_deg: float = 45.0,
    friction_coeff: float = 0.20,
    orientation: Literal["xy", "z"] = "xy",
    material: str | MaterialId = MaterialId.PLA_BASIC,
    target_fos: float = 1.5,
    profile: CalibrationProfile | None = None,
) -> MechanicsCheckResult:
    """Check tapered cantilever snap-fit root bending strain and insertion/retention forces."""
    _validate_positive("length_mm", length_mm)
    _validate_positive("base_thickness_mm", base_thickness_mm)
    _validate_positive("width_mm", width_mm)
    _validate_positive("deflection_mm", deflection_mm)
    _validate_positive("target_fos", target_fos)
    _validate_positive("friction_coeff", friction_coeff)
    if not (1.0 <= lead_angle_deg < 85.0):
        raise ValueError(f"lead_angle_deg must be in [1, 85), got {lead_angle_deg}")
    if not (1.0 <= retention_angle_deg <= 90.0):
        raise ValueError(f"retention_angle_deg must be in [1, 90], got {retention_angle_deg}")
    if not math.isfinite(fillet_radius_mm) or fillet_radius_mm < 0.0:
        raise ValueError(f"fillet_radius_mm must be >= 0, got {fillet_radius_mm}")

    tip_t = base_thickness_mm if tip_thickness_mm is None else tip_thickness_mm
    _validate_positive("tip_thickness_mm", tip_t)
    if tip_t > base_thickness_mm + 1e-6:
        raise ValueError("tip_thickness_mm must be <= base_thickness_mm")

    mech = get_material_mechanics(material, profile=profile)
    taper_ratio = tip_t / base_thickness_mm
    k_taper = 1.0 + 0.18 * (1.0 - taper_ratio)

    # Bayer snap-fit guidance: R >= 0.5 * h0 keeps root strain concentration near 1.0
    r_ratio = fillet_radius_mm / base_thickness_mm
    kt = 1.0 if r_ratio >= 0.5 else round(min(1.8, 1.0 + 0.45 * (0.5 - r_ratio) / 0.5), 3)

    strain_nom_pct = (1.5 * base_thickness_mm * deflection_mm / (k_taper * (length_mm**2))) * 100.0
    strain_peak_pct = strain_nom_pct * kt

    warnings: list[str] = []
    if orientation == "z":
        e_mod = mech.e_z_mpa
        max_strain = mech.max_strain_pct * 0.5
        sigma_allow = mech.sigma_z_allow_mpa
        warnings.append(
            "Snap-fit cantilever oriented along Z crosses weak layer lines; "
            "lay flat in XY plane."
        )
    else:
        e_mod = mech.e_xy_mpa
        max_strain = mech.max_strain_pct
        sigma_allow = mech.sigma_xy_allow_mpa

    if mech.material_id == str(MaterialId.PETG_CF):
        warnings.append(
            "PETG-CF has low elongation (1.2%) and fractures abruptly in repeated snap cycles; "
            "prefer PLA Basic or fastener/dovetail joints."
        )
    if r_ratio < 0.5:
        warnings.append(
            f"Root fillet R={fillet_radius_mm:.2f} mm < 0.5*h0 ({0.5 * base_thickness_mm:.2f} mm) "
            f"raises local strain by K_t={kt:.2f}."
        )

    sigma_mpa = e_mod * (strain_peak_pct / 100.0)
    inertia_eff = (width_mm * (base_thickness_mm**3) / 12.0) * (0.5 + 0.5 * taper_ratio)
    deflection_force_n = (3.0 * e_mod * inertia_eff * deflection_mm) / (length_mm**3)

    tan_lead = math.tan(math.radians(lead_angle_deg))
    insertion_force_n = (
        deflection_force_n
        * (friction_coeff + tan_lead)
        / max(0.08, 1.0 - friction_coeff * tan_lead)
    )
    if retention_angle_deg >= 85.0:
        retention_force_n = deflection_force_n * 12.0
    else:
        tan_ret = math.tan(math.radians(retention_angle_deg))
        retention_force_n = (
            deflection_force_n
            * (friction_coeff + tan_ret)
            / max(0.08, 1.0 - friction_coeff * tan_ret)
        )

    # Displacement-controlled cantilever snap-fits are governed by allowable strain
    # (secant polymer softening makes linear E*eps overly conservative above ~1% strain).
    fos_strain = max_strain / max(strain_peak_pct, 1e-9)
    fos_stress = sigma_allow / max(sigma_mpa, 1e-9)
    fos = fos_strain

    req_length_mm = math.sqrt(
        (1.5 * kt * base_thickness_mm * deflection_mm * 100.0 * target_fos) / (k_taper * max_strain)
    )

    hard_fail = strain_peak_pct > max_strain
    force_warn = orientation == "z" or mech.material_id == str(MaterialId.PETG_CF)
    status, ok = _resolve_status_from_fos(
        fos, target_fos, hard_fail=hard_fail, force_warn=force_warn
    )

    rec = (
        f"Increase cantilever length to >= {req_length_mm:.1f} mm, reduce deflection/base "
        f"thickness, or add root fillet R >= {0.5 * base_thickness_mm:.2f} mm."
        if status != "pass"
        else (
            f"Snap-fit strain {strain_peak_pct:.2f}% <= {max_strain:.2f}% limit "
            f"(retention ~{retention_force_n:.1f} N)."
        )
    )

    return MechanicsCheckResult(
        check_name="snap_fit",
        status=status,
        ok=ok,
        material_id=mech.material_id,
        fos=round(fos, 3),
        target_fos=target_fos,
        stress_mpa=round(sigma_mpa, 3),
        allowable_mpa=round(sigma_allow, 3),
        strain_pct=round(strain_peak_pct, 3),
        max_strain_pct=round(max_strain, 3),
        kt_factor=kt,
        required_dimension_mm=round(req_length_mm, 2),
        required_dimension_label="min_cantilever_length_mm",
        summary=(
            f"Snap-fit (L={length_mm:.1f}, h0={base_thickness_mm:.1f}, y={deflection_mm:.1f} mm, "
            f"{orientation}): strain={strain_peak_pct:.2f}% / {max_strain:.2f}%, "
            f"retention={retention_force_n:.1f} N -> FoS={fos:.2f} [{status.upper()}]."
        ),
        recommendation=rec,
        warnings=tuple(warnings),
        metrics={
            "strain_nom_pct": round(strain_nom_pct, 3),
            "deflection_force_n": round(deflection_force_n, 2),
            "insertion_force_n": round(insertion_force_n, 2),
            "retention_force_n": round(retention_force_n, 2),
            "fos_strain": round(fos_strain, 3),
            "fos_stress": round(fos_stress, 3),
        },
    )


def check_insert_boss(
    size: InsertSizeAll,
    boss_od_mm: float,
    *,
    boss_depth_mm: float | None = None,
    pullout_load_n: float = 50.0,
    hole_diameter_mm: float | None = None,
    insert_length_mm: float | None = None,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    target_fos: float = DEFAULT_TARGET_FOS,
    profile: CalibrationProfile | None = None,
) -> MechanicsCheckResult:
    """Check M2/M2.5/M3/M4/M5 heat-set insert boss radial wall, depth, and pull-out shear."""
    key_raw = str(size).upper().strip()
    if key_raw not in _INSERT_MECHANICS_TABLE:
        raise ValueError(
            f"Unsupported insert size {size!r}; expected one of {sorted(_INSERT_MECHANICS_TABLE)}"
        )
    typed_key: InsertSizeAll = key_raw
    _validate_positive("boss_od_mm", boss_od_mm)
    _validate_positive("pullout_load_n", pullout_load_n)
    _validate_positive("target_fos", target_fos)

    mech = get_material_mechanics(material, profile=profile)
    is_cf = mech.material_id == str(MaterialId.PETG_CF)
    _, pla_hole, cf_hole, def_len, def_min_depth, pla_wall, cf_wall = _INSERT_MECHANICS_TABLE[
        typed_key
    ]

    hole_d = (cf_hole if is_cf else pla_hole) if hole_diameter_mm is None else hole_diameter_mm
    ins_len = def_len if insert_length_mm is None else insert_length_mm
    min_wall = cf_wall if is_cf else pla_wall
    min_depth = max(def_min_depth, ins_len + 0.6)
    _validate_positive("hole_diameter_mm", hole_d)
    _validate_positive("insert_length_mm", ins_len)

    radial_wall_mm = 0.5 * (boss_od_mm - hole_d)
    warnings: list[str] = []
    wall_ok = radial_wall_mm + 1e-6 >= min_wall
    if not wall_ok:
        warnings.append(
            f"Radial wall {radial_wall_mm:.2f} mm around {typed_key} bore ({hole_d:.2f} mm) "
            f"is below {min_wall:.2f} mm minimum for {mech.material_id} (hoop-cracking risk)."
        )

    depth_ok = True
    if boss_depth_mm is not None:
        _validate_positive("boss_depth_mm", boss_depth_mm)
        if boss_depth_mm + 1e-6 < min_depth:
            depth_ok = False
            warnings.append(
                f"Boss bore depth {boss_depth_mm:.2f} mm < required {min_depth:.2f} mm "
                f"(insert length {ins_len:.1f} mm + 0.6 mm melt clearance)."
            )

    # Conservative 65% effective knurl shear engagement around heat-set perimeter
    eff_shear_area_mm2 = math.pi * hole_d * ins_len * 0.65
    tau_pullout_mpa = pullout_load_n / eff_shear_area_mm2
    fos_shear = mech.tau_xz_allow_mpa / max(tau_pullout_mpa, 1e-9)

    if radial_wall_mm > 0.0:
        annulus_area_mm2 = 0.25 * math.pi * ((boss_od_mm**2) - (hole_d**2))
        sigma_boss_z_mpa = pullout_load_n / max(annulus_area_mm2, 1e-9)
        fos_boss_z = mech.sigma_z_allow_mpa / max(sigma_boss_z_mpa, 1e-9)
    else:
        annulus_area_mm2 = 0.0
        sigma_boss_z_mpa = 999.0
        fos_boss_z = 0.0

    fos_wall = max(0.0, radial_wall_mm / min_wall)
    fos = min(fos_shear, fos_boss_z, fos_wall if not wall_ok else min(fos_shear, fos_boss_z))

    min_od_wall = hole_d + 2.0 * min_wall
    min_od_z_load = math.sqrt(
        (hole_d**2) + (4.0 * target_fos * pullout_load_n) / (math.pi * mech.sigma_z_allow_mpa)
    )
    req_od_mm = max(min_od_wall, min_od_z_load)

    hard_fail = (not wall_ok) or (not depth_ok) or (fos < 1.0)
    status, ok = _resolve_status_from_fos(fos, target_fos, hard_fail=hard_fail)

    governing_stress = tau_pullout_mpa if fos_shear <= fos_boss_z else sigma_boss_z_mpa
    governing_allow = mech.tau_xz_allow_mpa if fos_shear <= fos_boss_z else mech.sigma_z_allow_mpa

    rec = (
        f"Increase {typed_key} boss OD to >= {req_od_mm:.2f} mm (radial wall >= {min_wall:.2f} mm)"
        + (f" and depth >= {min_depth:.1f} mm" if not depth_ok else "")
        + "."
        if status != "pass"
        else f"{typed_key} insert boss passes (wall={radial_wall_mm:.2f} mm, FoS={fos:.2f})."
    )

    return MechanicsCheckResult(
        check_name="insert_boss",
        status=status,
        ok=ok,
        material_id=mech.material_id,
        fos=round(fos, 3),
        target_fos=target_fos,
        stress_mpa=round(governing_stress, 3),
        allowable_mpa=round(governing_allow, 3),
        required_dimension_mm=round(req_od_mm, 2),
        required_dimension_label="min_boss_od_mm",
        summary=(
            f"{typed_key} insert boss (OD={boss_od_mm:.1f}, wall={radial_wall_mm:.2f} mm, "
            f"pullout={pullout_load_n:g} N): tau={tau_pullout_mpa:.1f} MPa -> "
            f"FoS={fos:.2f} [{status.upper()}]."
        ),
        recommendation=rec,
        warnings=tuple(warnings),
        metrics={
            "hole_diameter_mm": round(hole_d, 2),
            "radial_wall_mm": round(radial_wall_mm, 3),
            "min_radial_wall_mm": round(min_wall, 2),
            "shear_area_mm2": round(eff_shear_area_mm2, 2),
            "annulus_area_mm2": round(annulus_area_mm2, 2),
            "tau_pullout_mpa": round(tau_pullout_mpa, 3),
            "sigma_boss_z_mpa": round(sigma_boss_z_mpa, 3),
            "fos_shear": round(fos_shear, 3),
            "fos_boss_z": round(fos_boss_z, 3),
        },
    )


def check_bolt_bearing_and_tearout(
    bolt_diameter_mm: float,
    plate_thickness_mm: float,
    edge_distance_mm: float,
    shear_load_n: float,
    *,
    hole_diameter_mm: float | None = None,
    layer_orientation: LayerOrientation = "xy_inplane",
    material: str | MaterialId = MaterialId.PLA_BASIC,
    target_fos: float = DEFAULT_TARGET_FOS,
    profile: CalibrationProfile | None = None,
) -> MechanicsCheckResult:
    """Check bolted lug/flange bearing stress and dual-plane edge-distance shear tear-out."""
    _validate_positive("bolt_diameter_mm", bolt_diameter_mm)
    _validate_positive("plate_thickness_mm", plate_thickness_mm)
    _validate_positive("edge_distance_mm", edge_distance_mm)
    _validate_positive("shear_load_n", shear_load_n)
    _validate_positive("target_fos", target_fos)

    mech = get_material_mechanics(material, profile=profile)
    hole_d = bolt_diameter_mm + 0.3 if hole_diameter_mm is None else hole_diameter_mm
    _validate_positive("hole_diameter_mm", hole_d)

    sigma_br_allow = (
        mech.sigma_z_allow_mpa if layer_orientation == "z_interlayer" else mech.sigma_xy_allow_mpa
    )
    tau_allow = (
        mech.tau_xz_allow_mpa
        if layer_orientation == "z_interlayer"
        else min(0.5 * mech.sigma_xy_allow_mpa, 1.3 * mech.tau_xz_allow_mpa)
    )

    e_net = edge_distance_mm - 0.5 * hole_d
    min_rule_edge = 1.5 * bolt_diameter_mm
    req_edge_tearout = 0.5 * hole_d + (target_fos * shear_load_n) / (
        2.0 * plate_thickness_mm * tau_allow
    )
    req_edge_mm = max(min_rule_edge, req_edge_tearout)

    if e_net <= 0.05:
        return MechanicsCheckResult(
            check_name="bolt_bearing_and_tearout",
            status="fail",
            ok=False,
            material_id=mech.material_id,
            fos=0.0,
            target_fos=target_fos,
            stress_mpa=999.0,
            allowable_mpa=round(tau_allow, 3),
            required_dimension_mm=round(req_edge_mm, 2),
            required_dimension_label="min_edge_distance_mm",
            summary=(
                f"Bolt hole Ø{hole_d:.1f} mm breaks through free edge "
                f"(edge_distance={edge_distance_mm:.2f} mm)."
            ),
            recommendation=f"Increase edge distance to >= {req_edge_mm:.2f} mm.",
            warnings=("Zero net ligament between bolt bore and part edge.",),
            metrics={"e_net_mm": round(e_net, 3), "governing_mode": "tearout"},
        )

    bearing_area_mm2 = bolt_diameter_mm * plate_thickness_mm
    sigma_bearing_mpa = shear_load_n / bearing_area_mm2
    fos_bearing = sigma_br_allow / max(sigma_bearing_mpa, 1e-9)

    tearout_area_mm2 = 2.0 * e_net * plate_thickness_mm
    tau_tearout_mpa = shear_load_n / tearout_area_mm2
    fos_tearout = tau_allow / max(tau_tearout_mpa, 1e-9)

    fos = min(fos_bearing, fos_tearout)
    bearing_governs = fos_bearing <= fos_tearout
    governing_mode = "bearing" if bearing_governs else "tearout"
    governing_stress = sigma_bearing_mpa if bearing_governs else tau_tearout_mpa
    governing_allow = sigma_br_allow if bearing_governs else tau_allow

    req_thickness_mm = max(
        (target_fos * shear_load_n) / (bolt_diameter_mm * sigma_br_allow),
        (target_fos * shear_load_n) / (2.0 * e_net * tau_allow),
    )

    warnings: list[str] = []
    edge_short = edge_distance_mm + 1e-6 < min_rule_edge
    if edge_short:
        warnings.append(
            f"Edge distance {edge_distance_mm:.2f} mm < 1.5*d ({min_rule_edge:.2f} mm) "
            "recommended minimum for FDM bolt bosses."
        )

    status, ok = _resolve_status_from_fos(fos, target_fos, force_warn=edge_short)
    if bearing_governs:
        req_dim = round(req_thickness_mm, 2)
        req_lbl = "min_plate_thickness_mm"
    else:
        req_dim = round(req_edge_mm, 2)
        req_lbl = "min_edge_distance_mm"

    rec = (
        f"Increase plate thickness to >= {req_thickness_mm:.2f} mm and edge distance to "
        f">= {req_edge_mm:.2f} mm (governing: {governing_mode})."
        if status != "pass"
        else f"Bolted joint bearing & tear-out adequate (FoS={fos:.2f} >= {target_fos:.2f})."
    )

    return MechanicsCheckResult(
        check_name="bolt_bearing_and_tearout",
        status=status,
        ok=ok,
        material_id=mech.material_id,
        fos=round(fos, 3),
        target_fos=target_fos,
        stress_mpa=round(governing_stress, 3),
        allowable_mpa=round(governing_allow, 3),
        required_dimension_mm=req_dim,
        required_dimension_label=req_lbl,
        summary=(
            f"Bolt M{bolt_diameter_mm:g} (t={plate_thickness_mm:.1f}, e={edge_distance_mm:.1f} mm, "
            f"F={shear_load_n:g} N): bearing={sigma_bearing_mpa:.1f} MPa, "
            f"tearout={tau_tearout_mpa:.1f} MPa -> FoS={fos:.2f} [{status.upper()}]."
        ),
        recommendation=rec,
        warnings=tuple(warnings),
        metrics={
            "sigma_bearing_mpa": round(sigma_bearing_mpa, 3),
            "tau_tearout_mpa": round(tau_tearout_mpa, 3),
            "fos_bearing": round(fos_bearing, 3),
            "fos_tearout": round(fos_tearout, 3),
            "e_net_mm": round(e_net, 3),
            "required_thickness_mm": round(req_thickness_mm, 2),
            "required_edge_distance_mm": round(req_edge_mm, 2),
            "governing_mode": governing_mode,
        },
    )


def check_magnet_hold(
    magnet_pull_n: float,
    *,
    num_magnets: int = 1,
    normal_load_n: float = 0.0,
    shear_load_n: float = 0.0,
    friction_coeff: float = 0.25,
    air_gap_mm: float = 0.0,
    magnet_diameter_mm: float = 6.0,
    target_fos: float = DEFAULT_TARGET_FOS,
    material: str | MaterialId = MaterialId.PLA_BASIC,
) -> MechanicsCheckResult:
    """Check neodymium magnet retention against normal pull-off, shear friction, and plastic gap."""
    _validate_positive("magnet_pull_n", magnet_pull_n)
    _validate_positive("friction_coeff", friction_coeff)
    _validate_positive("magnet_diameter_mm", magnet_diameter_mm)
    _validate_positive("target_fos", target_fos)
    if num_magnets < 1:
        raise ValueError(f"num_magnets must be >= 1, got {num_magnets}")
    if not math.isfinite(normal_load_n) or normal_load_n < 0.0:
        raise ValueError(f"normal_load_n must be >= 0, got {normal_load_n}")
    if not math.isfinite(shear_load_n) or shear_load_n < 0.0:
        raise ValueError(f"shear_load_n must be >= 0, got {shear_load_n}")
    if not math.isfinite(air_gap_mm) or air_gap_mm < 0.0:
        raise ValueError(f"air_gap_mm must be >= 0, got {air_gap_mm}")

    mat_id = _normalize_mech_material(material)
    gap_derating = 1.0 / ((1.0 + 2.2 * (air_gap_mm / magnet_diameter_mm)) ** 2)
    effective_pull_per_magnet_n = magnet_pull_n * gap_derating
    total_pull_n = num_magnets * effective_pull_per_magnet_n

    equiv_load_n = normal_load_n + (shear_load_n / friction_coeff)
    net_clamp_n = max(0.0, total_pull_n - normal_load_n)
    shear_capacity_n = friction_coeff * net_clamp_n

    if equiv_load_n <= 1e-9:
        fos = 999.0
        req_magnets = 1
    else:
        fos = total_pull_n / equiv_load_n
        req_magnets = max(
            1, math.ceil((target_fos * equiv_load_n) / max(effective_pull_per_magnet_n, 1e-9))
        )

    warnings: list[str] = []
    if air_gap_mm > 0.0:
        warnings.append(
            f"Captive skin / air gap ({air_gap_mm:.2f} mm) reduces effective magnet pull "
            f"to {gap_derating * 100.0:.0f}% ({effective_pull_per_magnet_n:.2f} N/magnet)."
        )
    if shear_load_n > 0.0 and fos < target_fos:
        warnings.append(
            "Magnets have low shear friction; add mechanical alignment pins or a perimeter lip "
            "to carry shear loads."
        )

    status, ok = _resolve_status_from_fos(fos, target_fos)
    rec = (
        f"Use >= {req_magnets} magnet(s), increase magnet size/grade, reduce plastic skin gap, "
        "or add a mechanical shear-stop lip."
        if status != "pass"
        else (
            f"Magnetic hold passes (effective pull {total_pull_n:.1f} N, "
            f"shear capacity {shear_capacity_n:.1f} N, FoS={fos:.2f})."
        )
    )

    return MechanicsCheckResult(
        check_name="magnet_hold",
        status=status,
        ok=ok,
        material_id=mat_id,
        fos=round(fos, 3),
        target_fos=target_fos,
        stress_mpa=round(equiv_load_n, 3),
        allowable_mpa=round(total_pull_n, 3),
        required_dimension_mm=float(req_magnets),
        required_dimension_label="min_magnet_count",
        summary=(
            f"Magnet hold ({num_magnets}x {magnet_pull_n:g} N, gap={air_gap_mm:.2f} mm): "
            f"eff_pull={total_pull_n:.1f} N vs equiv_load={equiv_load_n:.1f} N -> "
            f"FoS={fos:.2f} [{status.upper()}]."
        ),
        recommendation=rec,
        warnings=tuple(warnings),
        metrics={
            "gap_derating": round(gap_derating, 3),
            "effective_pull_total_n": round(total_pull_n, 2),
            "shear_capacity_n": round(shear_capacity_n, 2),
            "equiv_load_n": round(equiv_load_n, 2),
            "required_magnets": float(req_magnets),
        },
    )


def check_living_hinge(
    thickness_mm: float,
    hinge_length_mm: float,
    bend_angle_deg: float = 180.0,
    *,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    target_fos: float = 1.5,
    profile: CalibrationProfile | None = None,
) -> MechanicsCheckResult:
    """Check living-hinge outer-fiber bend strain and flag PLA/PETG-CF brittleness vs TPU/PP."""
    _validate_positive("thickness_mm", thickness_mm)
    _validate_positive("hinge_length_mm", hinge_length_mm)
    _validate_positive("target_fos", target_fos)
    if not (0.0 < bend_angle_deg <= 360.0):
        raise ValueError(f"bend_angle_deg must be in (0, 360], got {bend_angle_deg}")

    mech = get_material_mechanics(material, profile=profile)
    theta_rad = math.radians(bend_angle_deg)
    bend_radius_mm = hinge_length_mm / theta_rad
    strain_pct = ((thickness_mm * theta_rad) / (2.0 * hinge_length_mm)) * 100.0
    sigma_mpa = mech.e_xy_mpa * (strain_pct / 100.0)
    fos_strain = mech.max_strain_pct / max(strain_pct, 1e-9)

    req_length_mm = (thickness_mm * theta_rad * 100.0 * target_fos) / (2.0 * mech.max_strain_pct)

    warnings: list[str] = []
    is_pla = mech.material_id in {str(MaterialId.PLA_BASIC), str(MaterialId.PLA_PLUS)}
    is_petg_cf = mech.material_id == str(MaterialId.PETG_CF)

    if is_petg_cf:
        warnings.append(
            "PETG-CF is brittle (carbon-fiber filled, 1.2% max strain) and will snap in a "
            "living hinge; use a mechanical pin/knuckle hinge or switch to TPU/PP."
        )
    elif is_pla:
        warnings.append(
            "PLA is brittle under cyclic bending (creeping/cracking within a few cycles) "
            "compared to TPU or PP; prefer a knuckle/pin hinge or print the hinge in TPU/PP."
        )

    if thickness_mm < 0.4:
        warnings.append(
            f"Hinge thickness {thickness_mm:.2f} mm is below a single 0.4 mm nozzle / 2 layers."
        )
    elif thickness_mm > 1.2 and mech.material_id in {str(MaterialId.TPU), "pp"}:
        warnings.append(
            f"Hinge web {thickness_mm:.2f} mm is thick for a flexible living hinge "
            "(typical 0.4-0.8 mm for PP/TPU)."
        )

    hard_fail = is_petg_cf or (strain_pct > mech.max_strain_pct) or (thickness_mm < 0.35)
    force_warn = is_pla
    status, ok = _resolve_status_from_fos(
        fos_strain, target_fos, hard_fail=hard_fail, force_warn=force_warn
    )

    if is_petg_cf or is_pla:
        rec = (
            "Replace living hinge with a mechanical knuckle/pin hinge for PLA/PETG-CF, "
            "or switch material to TPU/PP"
            + (f" (for elastic bend in {mech.material_id}, L >= {req_length_mm:.1f} mm)."
               if strain_pct > mech.max_strain_pct
               else ".")
        )
    elif status != "pass":
        rec = (
            f"Increase hinge web length to >= {req_length_mm:.1f} mm or reduce thickness "
            f"(>= 0.4 mm) to keep bend strain <= {mech.max_strain_pct:.1f}%."
        )
    else:
        rec = (
            f"Living hinge in {mech.material_id} passes (strain={strain_pct:.2f}% <= "
            f"{mech.max_strain_pct:.1f}%, R={bend_radius_mm:.2f} mm)."
        )

    return MechanicsCheckResult(
        check_name="living_hinge",
        status=status,
        ok=ok,
        material_id=mech.material_id,
        fos=round(fos_strain, 3),
        target_fos=target_fos,
        stress_mpa=round(sigma_mpa, 3),
        allowable_mpa=round(mech.sigma_xy_allow_mpa, 3),
        strain_pct=round(strain_pct, 3),
        max_strain_pct=round(mech.max_strain_pct, 3),
        required_dimension_mm=round(req_length_mm, 2),
        required_dimension_label="min_hinge_length_mm",
        summary=(
            f"Living hinge ({mech.material_id}, t={thickness_mm:.2f}, L={hinge_length_mm:.1f} mm, "
            f"{bend_angle_deg:g} deg): strain={strain_pct:.2f}% / {mech.max_strain_pct:.1f}% -> "
            f"FoS={fos_strain:.2f} [{status.upper()}]."
        ),
        recommendation=rec,
        warnings=tuple(warnings),
        metrics={
            "bend_radius_mm": round(bend_radius_mm, 3),
            "brittle_polymer": is_pla or is_petg_cf,
        },
    )


__all__ = [
    "DEFAULT_MATERIAL_MECHANICS",
    "DEFAULT_TARGET_FOS",
    "SHARP_ROOT_KT",
    "CheckStatus",
    "InsertSizeAll",
    "LayerOrientation",
    "MaterialMechanics",
    "MechanicsCheckResult",
    "check_bolt_bearing_and_tearout",
    "check_cantilever_ear",
    "check_insert_boss",
    "check_living_hinge",
    "check_magnet_hold",
    "check_snap_fit",
    "compute_root_fillet_kt",
    "get_material_mechanics",
]

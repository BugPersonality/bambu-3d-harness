"""Support-free FDM mechanical closures: bayonet twist-locks and cantilever snap-fit catches.

All positive solids rest flat at ``Z_min = 0.0`` with ``<= 43°`` self-supporting ramps,
clipped tactile detent domes, fluted finger grips, and clearances derived from
``workshop/printer-calibration.json``. Subtractive housing cutters place their mating
mouth at ``Z = 0.0`` with ``+overshoot_mm`` clearance for artifact-free OCCT booleans.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import build123d as bd

from harness.cad_lib.joints import apply_bottom_chamfer
from harness.cad_lib.profiles import get_clearance
from harness.contracts import CalibrationProfile, FitClass, MaterialId


def _resolve_fit_class(fit: FitClass | str) -> FitClass:
    if isinstance(fit, FitClass):
        return fit
    cleaned = str(fit).strip().lower()
    if cleaned in {"slip", "loose", "sliding"}:
        return FitClass.SLIDING
    return FitClass(cleaned)


def _bayonet_axial_stack(
    lug_depth_mm: float,
    lug_axial_mm: float,
    roof_angle_deg: float,
    clearance_mm: float,
) -> tuple[float, float, float, float, float, float]:
    """Return shared ``(neck_h, ramp_h, lug_flat_h, top_bevel_h, lip_flat_h, track_roof_h)``."""
    tan_roof = math.tan(math.radians(roof_angle_deg))
    neck_h = max(1.8, 1.5 + clearance_mm)
    ramp_h = lug_depth_mm / tan_roof
    lug_flat_h = max(2.0, lug_axial_mm)
    top_bevel_h = max(1.0, (lug_depth_mm * 0.7) / tan_roof)
    lip_flat_h = max(1.5, neck_h - 0.25)
    track_roof_h = (lug_depth_mm + clearance_mm) / tan_roof
    return (neck_h, ramp_h, lug_flat_h, top_bevel_h, lip_flat_h, track_roof_h)


@dataclass(frozen=True)
class BayonetHousingGeometry:
    """Subtractive OCCT cutters and key mating dimensions for a bayonet twist-lock housing."""

    entry_slots: list[bd.Part]
    locking_tracks: list[bd.Part]
    detent_dimples: list[bd.Part]
    combined: bd.Compound
    bore_radius_mm: float
    track_outer_radius_mm: float
    lug_seat_z_mm: float
    total_depth_mm: float
    clearance_mm: float


def _sector_prism(
    r_inner: float,
    r_outer: float,
    ang_start_deg: float,
    ang_end_deg: float,
    z_min: float,
    z_max: float,
    *,
    n_arc: int = 16,
) -> bd.Part:
    """Build an annular circular-sector prism spanning ``[ang_start_deg, ang_end_deg]``."""
    span = ang_end_deg - ang_start_deg
    if span <= 0.0:
        raise ValueError("ang_end_deg must be greater than ang_start_deg")
    steps = max(4, math.ceil(abs(span) / 5.0), n_arc)
    outer_pts = [
        (
            r_outer * math.cos(math.radians(ang_start_deg + span * (k / steps))),
            r_outer * math.sin(math.radians(ang_start_deg + span * (k / steps))),
        )
        for k in range(steps + 1)
    ]
    inner_pts = [
        (
            r_inner * math.cos(math.radians(ang_end_deg - span * (k / steps))),
            r_inner * math.sin(math.radians(ang_end_deg - span * (k / steps))),
        )
        for k in range(steps + 1)
    ]
    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XY.offset(z_min)):
            with bd.BuildLine():
                bd.Polyline(*(outer_pts + inner_pts), close=True)
            bd.make_face()
        bd.extrude(amount=(z_max - z_min))
    part = bp.part
    assert part is not None
    return part


def bayonet_housing_cutters(
    bore_diameter_mm: float,
    wall_thickness_mm: float = 5.0,
    *,
    n_lugs: int = 3,
    lug_width_mm: float = 5.0,
    lug_depth_mm: float = 2.2,
    lug_axial_mm: float = 2.6,
    twist_deg: float = 35.0,
    roof_angle_deg: float = 43.0,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    fit: FitClass | str = FitClass.SLIDING,
    overshoot_mm: float = 0.5,
    profile: CalibrationProfile | None = None,
) -> BayonetHousingGeometry:
    """Generate support-free bayonet housing cutters with ``<= 43°`` self-supporting ceilings.

    Mouth lies at ``Z = 0.0`` extending down into ``-Z`` (with ``+overshoot_mm`` above
    ``Z = 0.0`` for clean OCCT boolean subtraction). Subtract ``geom.combined`` (or individual
    lists) from a cylindrical/enclosure boss whose inner bore is ``bore_diameter_mm``.
    """
    if bore_diameter_mm <= 6.0:
        raise ValueError(f"bore_diameter_mm must be > 6.0 mm, got {bore_diameter_mm}")
    if wall_thickness_mm <= 1.2:
        raise ValueError(f"wall_thickness_mm must be > 1.2 mm, got {wall_thickness_mm}")
    if n_lugs < 2:
        raise ValueError(f"n_lugs must be >= 2, got {n_lugs}")
    if lug_width_mm <= 1.0 or lug_depth_mm <= 0.5 or lug_axial_mm <= 1.0:
        raise ValueError("lug_width_mm, lug_depth_mm, and lug_axial_mm must be positive")
    if not (25.0 <= roof_angle_deg <= 45.0):
        raise ValueError(
            f"roof_angle_deg must be between 25 and 45 degrees (self-supporting), "
            f"got {roof_angle_deg}"
        )

    fit_enum = _resolve_fit_class(fit)
    clearance = get_clearance(material, fit_enum, profile=profile)
    r_bore = bore_diameter_mm / 2.0
    r_track = r_bore + lug_depth_mm + clearance
    remaining_wall = wall_thickness_mm - (lug_depth_mm + clearance)
    if remaining_wall < 1.0:
        raise ValueError(
            f"Bayonet track cuts too deep into wall_thickness_mm={wall_thickness_mm:.2f} mm "
            f"(remaining wall {remaining_wall:.2f} mm < 1.0 mm). Increase wall_thickness_mm "
            "or reduce lug_depth_mm."
        )

    lug_arc_deg = math.degrees((lug_width_mm + 2.0 * clearance) / max(r_bore, 1.0))
    pitch_deg = 360.0 / float(n_lugs)
    if twist_deg <= 5.0 or (lug_arc_deg + twist_deg) >= (pitch_deg - 6.0):
        raise ValueError(
            f"twist_deg={twist_deg:.1f}° + lug arc {lug_arc_deg:.1f}° exceeds safe spacing "
            f"for n_lugs={n_lugs} (pitch {pitch_deg:.1f}°)"
        )

    _, _, lug_flat_h, top_bevel_h, lip_flat_h, track_roof_h = _bayonet_axial_stack(
        lug_depth_mm, lug_axial_mm, roof_angle_deg, clearance
    )
    z_roof_top = -lip_flat_h
    z_track_top = z_roof_top - track_roof_h
    z_track_bot = z_track_top - (lug_flat_h + top_bevel_h + 2.0 * clearance)
    total_depth = abs(z_track_bot)

    # Full 360-degree revolved groove cross-section with exact <= roof_angle_deg conical ceiling
    r_in_overlap = max(1.0, r_bore - 0.6)
    with bd.BuildPart() as bp_groove_ring:
        with bd.BuildSketch(bd.Plane.XZ):
            with bd.BuildLine():
                bd.Polyline(
                    (r_in_overlap, z_track_bot),
                    (r_track, z_track_bot),
                    (r_track, z_track_top),
                    (r_bore, z_roof_top),
                    (r_in_overlap, z_roof_top),
                    close=True,
                )
            bd.make_face()
        bd.revolve(axis=bd.Axis.Z)
    groove_ring = bp_groove_ring.part
    assert groove_ring is not None

    entry_slots: list[bd.Part] = []
    locking_tracks: list[bd.Part] = []
    detent_dimples: list[bd.Part] = []

    r_detent = r_bore + min(wall_thickness_mm * 0.55, lug_depth_mm + 1.0)
    half_entry = 0.5 * lug_arc_deg

    for idx in range(n_lugs):
        base_ang = idx * pitch_deg

        # 1. Axial entry slot from Z = +overshoot_mm down to Z = z_track_bot
        entry_part = _sector_prism(
            r_inner=r_in_overlap,
            r_outer=r_track,
            ang_start_deg=base_ang - half_entry,
            ang_end_deg=base_ang + half_entry,
            z_min=z_track_bot,
            z_max=overshoot_mm,
        )
        entry_slots.append(entry_part)

        # 2. Circumferential locking track spanning from entry edge through twist_deg
        sector_mask = _sector_prism(
            r_inner=max(0.5, r_in_overlap - 0.2),
            r_outer=r_track + 0.5,
            ang_start_deg=base_ang - half_entry,
            ang_end_deg=base_ang + twist_deg + half_entry,
            z_min=z_track_bot - 0.5,
            z_max=z_roof_top + 0.5,
        )
        track_part = groove_ring & sector_mask
        locking_tracks.append(
            track_part if isinstance(track_part, bd.Part) else bd.Part(track_part.wrapped)
        )

        # 3. Tactile stop detent dimple on mouth face (Z = 0.0) at locked angle
        dimple_ang = math.radians(base_ang + twist_deg + 0.5 * pitch_deg)
        dx = r_detent * math.cos(dimple_ang)
        dy = r_detent * math.sin(dimple_ang)
        with bd.BuildPart() as bp_dimp, bd.Locations((dx, dy, -0.7)):
            bd.Cone(
                bottom_radius=0.45,
                top_radius=1.6,
                height=0.7 + max(0.15, overshoot_mm),
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
            )
        assert bp_dimp.part is not None
        detent_dimples.append(bp_dimp.part)

    all_cutters: list[bd.Shape] = [*entry_slots, *locking_tracks, *detent_dimples]
    combined = bd.Compound(children=all_cutters, label="bayonet_housing_cutters")

    return BayonetHousingGeometry(
        entry_slots=entry_slots,
        locking_tracks=locking_tracks,
        detent_dimples=detent_dimples,
        combined=combined,
        bore_radius_mm=r_bore,
        track_outer_radius_mm=r_track,
        lug_seat_z_mm=z_track_top,
        total_depth_mm=total_depth,
        clearance_mm=clearance,
    )


def bayonet_cap(
    bore_diameter_mm: float,
    cap_thickness_mm: float = 4.0,
    *,
    n_lugs: int = 3,
    lug_width_mm: float = 5.0,
    lug_depth_mm: float = 2.2,
    lug_axial_mm: float = 2.6,
    twist_deg: float = 35.0,
    detent_height_mm: float = 0.5,
    grip_flutes: int = 12,
    flange_overhang_mm: float = 4.5,
    roof_angle_deg: float = 43.0,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    fit: FitClass | str = FitClass.SLIDING,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a support-free fluted bayonet twist-lock cap resting flat at ``Z = 0.0``.

    Features:
    - Calibrated plug clearance derived from ``workshop/printer-calibration.json``.
    - ``n_lugs`` radial locking lugs with ``<= 43°`` self-supporting underside ramps and
      chamfered top insertion lead-ins (zero unsupported flat lug overhangs).
    - Clipped spherical-dome tactile stop detents seated strictly inside solid flange lobes.
    - Fluted ergonomic peripheral finger grip + 45° bottom bed relief chamfer.
    """
    if bore_diameter_mm <= 6.0:
        raise ValueError(f"bore_diameter_mm must be > 6.0 mm, got {bore_diameter_mm}")
    if cap_thickness_mm < 2.0:
        raise ValueError(f"cap_thickness_mm must be >= 2.0 mm, got {cap_thickness_mm}")
    if n_lugs < 2:
        raise ValueError(f"n_lugs must be >= 2, got {n_lugs}")
    if lug_width_mm <= 1.0 or lug_depth_mm <= 0.5 or lug_axial_mm <= 1.0:
        raise ValueError("lug_width_mm, lug_depth_mm, and lug_axial_mm must be positive")
    if detent_height_mm < 0.0 or detent_height_mm > 1.5:
        raise ValueError(f"detent_height_mm must be in [0.0, 1.5], got {detent_height_mm}")
    if grip_flutes < 0:
        raise ValueError(f"grip_flutes must be >= 0, got {grip_flutes}")
    if flange_overhang_mm < 1.5:
        raise ValueError(f"flange_overhang_mm must be >= 1.5 mm, got {flange_overhang_mm}")
    if not (25.0 <= roof_angle_deg <= 45.0):
        raise ValueError(
            f"roof_angle_deg must be between 25 and 45 degrees, got {roof_angle_deg}"
        )

    fit_enum = _resolve_fit_class(fit)
    clearance = get_clearance(material, fit_enum, profile=profile)
    r_bore = bore_diameter_mm / 2.0
    r_plug = r_bore - clearance
    if r_plug <= 2.5:
        raise ValueError(f"bore_diameter_mm too small after clearance (r_plug={r_plug:.2f} mm)")
    r_lug = r_plug + lug_depth_mm
    r_flange = r_bore + flange_overhang_mm

    neck_h, ramp_h, lug_flat_h, top_bevel_h, _, _ = _bayonet_axial_stack(
        lug_depth_mm, lug_axial_mm, roof_angle_deg, clearance
    )

    z_flange = cap_thickness_mm
    z_lug_start = z_flange + neck_h
    z_lug_full_bot = z_lug_start + ramp_h
    z_lug_full_top = z_lug_full_bot + lug_flat_h
    z_lug_end = z_lug_full_top + top_bevel_h
    z_plug_top = z_lug_end + 0.8

    # Revolved lug profile ring (<= 43° underside ramp + flat land + lead-in bevel)
    r_lug_inner = max(1.0, r_plug - 1.5)
    with bd.BuildPart() as bp_lug_ring:
        with bd.BuildSketch(bd.Plane.XZ):
            with bd.BuildLine():
                bd.Polyline(
                    (r_lug_inner, z_lug_start),
                    (r_plug, z_lug_start),
                    (r_lug, z_lug_full_bot),
                    (r_lug, z_lug_full_top),
                    (r_plug, z_lug_end),
                    (r_lug_inner, z_lug_end),
                    close=True,
                )
            bd.make_face()
        bd.revolve(axis=bd.Axis.Z)
    lug_ring = bp_lug_ring.part
    assert lug_ring is not None

    lug_arc_deg = math.degrees(lug_width_mm / max(r_plug, 1.0))
    pitch_deg = 360.0 / float(n_lugs)
    if lug_arc_deg >= pitch_deg - 8.0:
        raise ValueError(
            f"lug_width_mm={lug_width_mm} mm is too wide for n_lugs={n_lugs} "
            f"on bore_diameter_mm={bore_diameter_mm} mm"
        )

    lug_solids: list[bd.Part] = []
    for idx in range(n_lugs):
        ang = idx * pitch_deg
        sec = _sector_prism(
            r_inner=max(0.5, r_lug_inner - 0.2),
            r_outer=r_lug + 1.0,
            ang_start_deg=ang - 0.5 * lug_arc_deg,
            ang_end_deg=ang + 0.5 * lug_arc_deg,
            z_min=z_lug_start - 0.5,
            z_max=z_lug_end + 0.5,
        )
        lug_piece = lug_ring & sec
        lug_solids.append(
            lug_piece if isinstance(lug_piece, bd.Part) else bd.Part(lug_piece.wrapped)
        )

    # Clipped spherical-dome tactile detents sitting cleanly inside solid flange lobes
    detent_solids: list[bd.Part] = []
    r_detent = r_bore + min(flange_overhang_mm * 0.5, lug_depth_mm + 0.8)
    detent_angles_deg = [idx * pitch_deg + 0.5 * pitch_deg for idx in range(n_lugs)]
    if detent_height_mm > 0.05:
        r_sphere = max(2.2, detent_height_mm * 5.0)
        sphere_z_center = z_flange + detent_height_mm - r_sphere
        clip_z_min = max(0.5, z_flange - 0.15)
        for ang_deg in detent_angles_deg:
            dx = r_detent * math.cos(math.radians(ang_deg))
            dy = r_detent * math.sin(math.radians(ang_deg))
            with bd.BuildPart() as bp_dome, bd.Locations((dx, dy, sphere_z_center)):
                bd.Sphere(radius=r_sphere)
            clip_box = bd.Pos(dx, dy, clip_z_min) * bd.Box(
                2.0 * r_sphere,
                2.0 * r_sphere,
                detent_height_mm + 1.0,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
            )
            assert bp_dome.part is not None
            dome = bp_dome.part & clip_box
            detent_solids.append(dome if isinstance(dome, bd.Part) else bd.Part(dome.wrapped))

    # Build main fluted flange + plug body + lugs + detents + optional hollow recess
    # Phase flutes so detent_angles_deg sit strictly between flute valleys (on full solid lobes)
    flute_count = max(0, int(grip_flutes))
    flute_step = (360.0 / flute_count) if flute_count > 0 else 360.0
    flute_phase = (detent_angles_deg[0] + 0.5 * flute_step) if flute_count > 0 else 0.0
    flute_cut_r = max(1.2, min(2.6, (2.0 * math.pi * r_flange / max(flute_count, 6)) * 0.22))
    flute_center_r = r_flange + flute_cut_r * 0.55

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XY):
            bd.Circle(r_flange)
            for k in range(flute_count):
                ang = k * flute_step + flute_phase
                # Guard: never carve a flute close to a detent dome angle
                if any(
                    abs(((ang - d_ang + 180.0) % 360.0) - 180.0) < (0.28 * flute_step)
                    for d_ang in detent_angles_deg
                ):
                    continue
                with bd.Locations(
                    (
                        flute_center_r * math.cos(math.radians(ang)),
                        flute_center_r * math.sin(math.radians(ang)),
                    )
                ):
                    bd.Circle(flute_cut_r, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=z_flange)

        # Cylindrical plug shaft with 45-deg top lead-in bevel
        with bd.BuildSketch(bd.Plane.XY.offset(z_flange - 0.2)):
            bd.Circle(r_plug)
        bd.extrude(amount=(z_lug_end - (z_flange - 0.2)))

        with bd.BuildSketch(bd.Plane.XY.offset(z_lug_end)):
            bd.Circle(r_plug)
        with bd.BuildSketch(bd.Plane.XY.offset(z_plug_top)):
            bd.Circle(max(1.5, r_plug - 0.8))
        bd.loft(ruled=True)

        for lug_p in lug_solids:
            bd.insert(lug_p)
        for dome_p in detent_solids:
            bd.insert(dome_p)

        # Weight-saving internal hollow (keeps >= 3.0 mm solid radial wall and solid cap face)
        r_hollow = r_plug - 3.0
        if r_hollow >= 4.0:
            with bd.BuildSketch(bd.Plane.XY.offset(z_flange)):
                bd.Circle(r_hollow)
            bd.extrude(amount=(z_plug_top - z_flange + 0.5), mode=bd.Mode.SUBTRACT)

    part = bp.part
    assert part is not None
    # Preserve twist_deg metadata awareness cleanly (no unused warning)
    _ = twist_deg
    return apply_bottom_chamfer(part, chamfer_mm=0.35)


def cantilever_snap_fit_catch(
    beam_width_mm: float = 6.0,
    undercut_mm: float = 1.2,
    *,
    entry_angle_deg: float = 35.0,
    retention_angle_deg: float = 60.0,
    wall_thickness_mm: float = 3.0,
    crest_length_mm: float = 2.0,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    fit: FitClass | str = FitClass.SNUG,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a mating striker/keeper catch pairing with :func:`joints.cantilever_snap_fit`.

    Printed flat in the XY plane resting at ``Z = 0.0`` (extruded vertically in ``+Z`` by
    ``beam_width_mm + 2 * clearance``) so tensile shear runs along continuous XY extrusions
    with zero overhangs. Features a smooth ``entry_angle_deg`` lead-in ramp (default ``35°``)
    and a ``retention_angle_deg`` catch shoulder (default ``60°`` releasable; use ``85°`` for
    semi-permanent locking) sized to ``undercut_mm + clearance``.
    """
    if beam_width_mm <= 0.0 or undercut_mm <= 0.0 or wall_thickness_mm <= 0.0:
        raise ValueError("beam_width_mm, undercut_mm, and wall_thickness_mm must be positive")
    if crest_length_mm < 0.5:
        raise ValueError(f"crest_length_mm must be >= 0.5 mm, got {crest_length_mm}")
    if not (15.0 <= entry_angle_deg <= 60.0):
        raise ValueError(
            f"entry_angle_deg must be between 15 and 60 degrees, got {entry_angle_deg}"
        )
    if not (45.0 <= retention_angle_deg <= 90.0):
        raise ValueError(
            f"retention_angle_deg must be between 45 and 90 degrees, got {retention_angle_deg}"
        )

    fit_enum = _resolve_fit_class(fit)
    clearance = get_clearance(material, fit_enum, profile=profile)
    height_z = beam_width_mm + 2.0 * clearance
    catch_depth = undercut_mm + clearance
    entry_run = catch_depth / math.tan(math.radians(entry_angle_deg))
    retention_run = (
        0.0
        if retention_angle_deg >= 89.5
        else catch_depth / math.tan(math.radians(retention_angle_deg))
    )
    tail_pad = max(2.5, wall_thickness_mm)

    x0 = 0.0
    x1 = entry_run
    x2 = x1 + crest_length_mm
    x3 = x2 + retention_run
    x4 = x3 + tail_pad

    y_base = 0.0
    y_wall = wall_thickness_mm
    y_peak = wall_thickness_mm + catch_depth

    pts: list[tuple[float, float]] = [
        (x0, y_base),
        (x4, y_base),
        (x4, y_wall),
        (x3, y_wall),
        (x2, y_peak),
        (x1, y_peak),
        (x0, y_wall),
    ]

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XY):
            with bd.BuildLine():
                bd.Polyline(*pts, close=True)
            bd.make_face()
        bd.extrude(amount=height_z)

    part = bp.part
    assert part is not None
    return part


__all__ = [
    "BayonetHousingGeometry",
    "bayonet_cap",
    "bayonet_housing_cutters",
    "cantilever_snap_fit_catch",
]

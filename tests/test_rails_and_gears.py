"""Tests for P2S-calibrated cad_lib rails/clamps/clips and py_gearworks meshing gears."""

from __future__ import annotations

import math

import build123d as bd
import pytest
from OCP.BRepCheck import BRepCheck_Analyzer

from harness.cad_lib.gears import (
    default_gear_backlash_mm,
    gear_center_distance,
    gear_mesh_phase_deg,
    gear_pitch_diameter,
    printable_helical_gear,
    printable_herringbone_gear,
    printable_spur_gear,
)
from harness.cad_lib.rails import (
    ARCA_SWISS_WIDTH_MM,
    PICATINNY_WIDTH_MM,
    arca_swiss_clamp,
    arca_swiss_plate,
    din_rail_clip,
    picatinny_clamp,
    picatinny_rail,
    vslot_2020_bracket,
    vslot_2020_t_nut,
)


def _assert_valid_grounded_solid(part: bd.Part, *, min_volume_mm3: float = 10.0) -> None:
    assert isinstance(part, bd.Part)
    solids = list(part.solids())
    assert len(solids) == 1
    assert BRepCheck_Analyzer(part.wrapped).IsValid()
    assert float(part.volume) > min_volume_mm3
    bb = part.bounding_box()
    assert float(bb.min.Z) == pytest.approx(0.0, abs=1e-3)


def _intersection_volume(a: bd.Shape, b: bd.Shape) -> float:
    inter = a & b
    solids = list(inter.solids())
    if not solids:
        return 0.0
    return float(inter.volume)


# ---------------------------------------------------------------------------
# 1. Rails, Clamps, DIN Rail Clip, and 2020 V-Slot Hardware
# ---------------------------------------------------------------------------
def test_picatinny_rail_and_clamp_valid_and_zero_interference() -> None:
    rail = picatinny_rail(slots=5, base_height_mm=3.4, mounting_hole_diameter_mm=4.0)
    _assert_valid_grounded_solid(rail, min_volume_mm3=1000.0)
    rbb = rail.bounding_box()
    assert float(rbb.size.X) == pytest.approx(PICATINNY_WIDTH_MM, abs=1e-2)
    assert float(rbb.size.Y) == pytest.approx(50.0, abs=1e-2)

    jaw_lip = 1.8
    clamp = picatinny_clamp(length_mm=24.0, jaw_lip_mm=jaw_lip, recoil_lug=True, split_pinch=True)
    _assert_valid_grounded_solid(clamp, min_volume_mm3=1000.0)

    # Position rail inside clamp channel so dovetail & center Y=0 recoil slot align
    rail_in_clamp = bd.Pos(0.0, 0.0, jaw_lip - 3.4) * rail
    assert _intersection_volume(rail_in_clamp, clamp) == pytest.approx(0.0, abs=1e-4)

    # PETG-CF calibrated clearance produces wider clamp outer envelope than PLA Basic
    clamp_pla = picatinny_clamp(material="pla_basic", split_pinch=False)
    clamp_cf = picatinny_clamp(material="petg_cf", split_pinch=False)
    assert float(clamp_cf.bounding_box().size.X) > float(clamp_pla.bounding_box().size.X)


def test_arca_swiss_plate_and_clamp_valid_and_zero_interference() -> None:
    plate = arca_swiss_plate(length_mm=50.0, include_quarter_inch_slot=True)
    _assert_valid_grounded_solid(plate, min_volume_mm3=2000.0)
    pbb = plate.bounding_box()
    assert float(pbb.size.X) == pytest.approx(ARCA_SWISS_WIDTH_MM, abs=1e-2)
    assert float(pbb.size.Y) == pytest.approx(50.0, abs=1e-2)

    base_t = 5.0
    clamp = arca_swiss_clamp(length_mm=42.0, base_thickness_mm=base_t)
    _assert_valid_grounded_solid(clamp, min_volume_mm3=2000.0)

    # Seated inside clamp bed (+0.05 mm lift for floating tolerance): zero boolean intersection!
    plate_in_clamp = bd.Pos(0.0, 0.0, base_t + 0.05) * plate
    assert _intersection_volume(plate_in_clamp, clamp) == pytest.approx(0.0, abs=1e-4)


def test_din_rail_clip_and_vslot_2020_hardware() -> None:
    clip = din_rail_clip(width_mm=15.0, release_tab_length_mm=10.0)
    _assert_valid_grounded_solid(clip, min_volume_mm3=500.0)
    cbb = clip.bounding_box()
    assert float(cbb.size.Z) == pytest.approx(15.0, abs=1e-2)
    # Must span full 35 mm TS35 DIN rail plus top hook and lower release tab (> 48 mm in Y)
    assert float(cbb.size.Y) > 48.0
    # Verify a nominal 35 mm x 1.5 mm EN 60715 TS35 flange bar fits cleanly inside the clip pocket
    mock_ts35_flange = bd.Pos(0.1, 0.0, 0.0) * bd.Box(
        1.5, 35.0, 15.0, align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.MIN)
    )
    assert _intersection_volume(clip, mock_ts35_flange) == pytest.approx(0.0, abs=1e-4)
    # Verify >= 2.0 mm open deflection pocket behind the compliant flex arm (Y=-12)
    flex_pocket_probe = bd.Pos(-3.6, -12.0, 7.5) * bd.Box(2.0, 8.0, 14.0)
    assert _intersection_volume(clip, flex_pocket_probe) == pytest.approx(0.0, abs=1e-4)

    t_nut = vslot_2020_t_nut(length_mm=12.0, bolt_diameter_mm=4.0)
    _assert_valid_grounded_solid(t_nut, min_volume_mm3=100.0)
    nbb = t_nut.bounding_box()
    # Flange must fit inside 11 mm cavity, length == 12 mm
    assert float(nbb.size.X) < 10.5
    assert float(nbb.size.Y) == pytest.approx(12.0, abs=1e-2)

    bracket = vslot_2020_bracket(leg_length_mm=28.0, width_mm=20.0, include_slot_keys=True)
    _assert_valid_grounded_solid(bracket, min_volume_mm3=1500.0)
    bbb = bracket.bounding_box()
    assert float(bbb.size.Z) == pytest.approx(20.0, abs=1e-2)

    bracket_nokey = vslot_2020_bracket(leg_length_mm=28.0, width_mm=20.0, include_slot_keys=False)
    _assert_valid_grounded_solid(bracket_nokey, min_volume_mm3=1500.0)
    assert float(bracket.volume) > float(bracket_nokey.volume)


# ---------------------------------------------------------------------------
# 2. py_gearworks Gears: Center Distance, P2S Backlash, & Zero Meshing Interference
# ---------------------------------------------------------------------------
def test_gear_center_distance_and_calibrated_backlash() -> None:
    assert default_gear_backlash_mm("pla_basic") == pytest.approx(0.28, abs=1e-4)
    assert default_gear_backlash_mm("petg_cf") == pytest.approx(0.30, abs=1e-4)

    assert gear_pitch_diameter(20, 2.0) == pytest.approx(40.0)
    assert gear_center_distance(16, 24, 2.0) == pytest.approx(40.0)
    expected_helical_cd = 2.0 * (16 + 24) / (2.0 * math.cos(math.radians(20.0)))
    assert gear_center_distance(16, 24, 2.0, helix_angle_deg=20.0) == pytest.approx(
        expected_helical_cd, abs=1e-6
    )

    with pytest.raises(ValueError, match="helix_angle_deg"):
        printable_helical_gear(20, 2.0, helix_angle_deg=50.0)
    with pytest.raises(ValueError, match="teeth"):
        printable_spur_gear(4, 2.0)
    with pytest.raises(ValueError, match="radial wall"):
        printable_spur_gear(12, 1.5, bore_diameter_mm=16.0)


def test_printable_spur_gear_pair_positive_backlash_and_zero_interference() -> None:
    z1, z2, mod = 16, 24, 2.0
    cd = gear_center_distance(z1, z2, mod)
    phase2 = gear_mesh_phase_deg(z1, z2)

    g1 = printable_spur_gear(z1, mod, face_width_mm=8.0, bore_diameter_mm=5.0, material="pla_basic")
    g2 = printable_spur_gear(
        z2,
        mod,
        face_width_mm=8.0,
        bore_diameter_mm=6.0,
        hub_diameter_mm=14.0,
        hub_height_mm=4.0,
        angle_deg=phase2,
        material="pla_basic",
    )
    _assert_valid_grounded_solid(g1, min_volume_mm3=1000.0)
    _assert_valid_grounded_solid(g2, min_volume_mm3=2000.0)
    assert float(g2.bounding_box().max.Z) == pytest.approx(12.0, abs=1e-2)

    # Positive backlash: P2S-compensated gear has strictly less tooth volume than zero-backlash
    g1_zero = printable_spur_gear(
        z1, mod, face_width_mm=8.0, bore_diameter_mm=5.0, backlash_mm=0.0
    )
    assert float(g1.volume) < float(g1_zero.volume)

    # Positioned at exact gear_center_distance: ZERO solid interference!
    g2_placed = bd.Pos(cd, 0.0, 0.0) * g2
    assert _intersection_volume(g1, g2_placed) == pytest.approx(0.0, abs=1e-4)


def test_printable_helical_and_herringbone_gear_pairs_zero_interference() -> None:
    z1, z2, mod, beta = 16, 24, 2.0, 20.0
    cd = gear_center_distance(z1, z2, mod, helix_angle_deg=beta)
    phase2 = gear_mesh_phase_deg(z1, z2)

    # 1. Helical pair (+20 deg meshes with -20 deg)
    h1 = printable_helical_gear(z1, mod, face_width_mm=10.0, helix_angle_deg=beta)
    h2 = printable_helical_gear(
        z2, mod, face_width_mm=10.0, helix_angle_deg=-beta, angle_deg=phase2
    )
    _assert_valid_grounded_solid(h1, min_volume_mm3=1000.0)
    _assert_valid_grounded_solid(h2, min_volume_mm3=2000.0)
    assert _intersection_volume(h1, bd.Pos(cd, 0.0, 0.0) * h2) == pytest.approx(0.0, abs=1e-4)

    # 2. Herringbone pair (+20 deg meshes with -20 deg, zero axial thrust)
    hb1 = printable_herringbone_gear(z1, mod, face_width_mm=12.0, helix_angle_deg=beta)
    hb2 = printable_herringbone_gear(
        z2, mod, face_width_mm=12.0, helix_angle_deg=-beta, angle_deg=phase2
    )
    _assert_valid_grounded_solid(hb1, min_volume_mm3=1000.0)
    _assert_valid_grounded_solid(hb2, min_volume_mm3=2000.0)
    assert _intersection_volume(hb1, bd.Pos(cd, 0.0, 0.0) * hb2) == pytest.approx(0.0, abs=1e-4)


def test_gears_do_not_leak_phantom_solids_into_active_buildpart_context() -> None:
    """Regression: calling gear builders inside ``with bd.BuildPart()`` must never leak solids."""
    cases = [
        (
            "spur_with_hub_and_bore",
            lambda: printable_spur_gear(
                20, 2.0, 8.0, bore_diameter_mm=5.0, hub_diameter_mm=12.0, hub_height_mm=4.0
            ),
        ),
        (
            "helical_with_bore",
            lambda: printable_helical_gear(
                16, 2.0, 10.0, helix_angle_deg=20.0, bore_diameter_mm=5.0
            ),
        ),
        (
            "herringbone_with_bore",
            lambda: printable_herringbone_gear(
                16, 2.0, 12.0, helix_angle_deg=20.0, bore_diameter_mm=5.0
            ),
        ),
    ]
    for label, builder in cases:
        standalone = builder()
        with bd.BuildPart() as bp:
            g = builder()
            bd.insert(bd.Pos(60.0, 0.0, 0.0) * g)
        assert bp.part is not None, label
        solids = list(bp.part.solids())
        assert len(solids) == 1, f"{label}: expected 1 solid, got {len(solids)}"
        assert float(bp.part.bounding_box().min.X) > 30.0, f"{label}: phantom solid near origin"
        assert float(bp.part.volume) == pytest.approx(float(standalone.volume), rel=1e-4)

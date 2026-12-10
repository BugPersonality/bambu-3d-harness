"""Unit tests for pure-Python orthotropic FDM structural mechanics calculators."""

from __future__ import annotations

import ast
import inspect
from types import SimpleNamespace

import pytest

from harness.cad_lib import mechanics
from harness.cad_lib.mechanics import (
    SHARP_ROOT_KT,
    MaterialMechanics,
    check_bolt_bearing_and_tearout,
    check_cantilever_ear,
    check_insert_boss,
    check_living_hinge,
    check_magnet_hold,
    check_snap_fit,
    compute_root_fillet_kt,
    get_material_mechanics,
)
from harness.cad_sandbox import validate_cad_script_ast


def test_mechanics_module_has_zero_occt_imports_and_is_sandbox_safe() -> None:
    """mechanics.py must remain pure Python with zero build123d/OCP imports and pass AST sandbox."""
    source = inspect.getsource(mechanics)
    tree = ast.parse(source)
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    assert "build123d" not in imported_roots
    assert "OCP" not in imported_roots
    assert "os" not in imported_roots
    assert "subprocess" not in imported_roots

    # Verify a CAD script importing and calling mechanics passes static AST sandbox validation
    cad_snippet = (
        "from harness.cad_lib.mechanics import check_cantilever_ear\n"
        "res = check_cantilever_ear(18.0, 4.0, 12.0, 15.0, fillet_radius_mm=2.0)\n"
        "assert res.fos > 0\n"
    )
    assert validate_cad_script_ast(cad_snippet) is None


def test_material_mechanics_defaults_and_calibration_profile_override() -> None:
    """Conservative P2S allowables match spec and honor optional CalibrationProfile.mechanics."""
    pla = get_material_mechanics("PLA Basic")
    assert pla == MaterialMechanics(
        material_id="pla_basic",
        e_xy_mpa=3200.0,
        e_z_mpa=2200.0,
        sigma_xy_allow_mpa=35.0,
        sigma_z_allow_mpa=14.0,
        tau_xz_allow_mpa=11.0,
        max_strain_pct=2.0,
    )

    cf = get_material_mechanics("petg-cf")
    assert cf == MaterialMechanics(
        material_id="petg_cf",
        e_xy_mpa=4200.0,
        e_z_mpa=2000.0,
        sigma_xy_allow_mpa=40.0,
        sigma_z_allow_mpa=11.0,
        tau_xz_allow_mpa=9.0,
        max_strain_pct=1.2,
    )

    # Custom profile with .mechanics attr (dict or object) overrides defaults seamlessly
    fake_profile = SimpleNamespace(
        materials={
            "pla_basic": SimpleNamespace(
                mechanics={
                    "sigma_z_allow_mpa": 16.5,
                    "e_xy_mpa": 3500.0,
                }
            )
        }
    )
    custom = get_material_mechanics("pla_basic", profile=fake_profile)  # type: ignore[arg-type]
    assert custom.sigma_z_allow_mpa == pytest.approx(16.5)
    assert custom.e_xy_mpa == pytest.approx(3500.0)
    assert custom.tau_xz_allow_mpa == pytest.approx(11.0)

    with pytest.raises(KeyError):
        get_material_mechanics("unobtainium_xyz")


def test_root_fillet_kt_monotonic_and_sharp_corner_penalty() -> None:
    """Sharp 90-deg root yields K_t=2.2 and larger fillets monotonically reduce K_t."""
    assert compute_root_fillet_kt(0.0, 3.0) == pytest.approx(SHARP_ROOT_KT)
    assert compute_root_fillet_kt(0.04, 3.0) == pytest.approx(SHARP_ROOT_KT)

    kt_r05 = compute_root_fillet_kt(0.5, 3.0)
    kt_r15 = compute_root_fillet_kt(1.5, 3.0)
    kt_r30 = compute_root_fillet_kt(3.0, 3.0)
    assert SHARP_ROOT_KT > kt_r05 > kt_r15 > kt_r30 >= 1.05

    with pytest.raises(ValueError):
        compute_root_fillet_kt(-1.0, 3.0)
    with pytest.raises(ValueError):
        compute_root_fillet_kt(1.0, 0.0)


def test_check_cantilever_ear_fragile_vs_reinforced_and_anisotropy() -> None:
    """Sharp thin Z-layer ear fails; thickened filleted ear passes; XY stronger than Z."""
    fragile = check_cantilever_ear(
        length_mm=18.0,
        thickness_mm=2.0,
        width_mm=10.0,
        load_n=15.0,
        fillet_radius_mm=0.0,
        layer_orientation="z_interlayer",
        material="pla_basic",
    )
    assert fragile.ok is False
    assert fragile.status == "fail"
    assert fragile.kt_factor == pytest.approx(2.2)
    assert fragile.fos < 0.25
    assert fragile.required_dimension_mm is not None and fragile.required_dimension_mm > 6.0
    assert any("K_t=2.20" in w for w in fragile.warnings)

    strong = check_cantilever_ear(
        length_mm=18.0,
        thickness_mm=6.5,
        width_mm=14.0,
        load_n=15.0,
        fillet_radius_mm=3.0,
        layer_orientation="z_interlayer",
        material="pla_basic",
    )
    assert strong.ok is True
    assert strong.status == "pass"
    assert strong.fos >= 2.0
    assert strong.kt_factor < 1.6

    # Same ear oriented in-plane XY carries higher bending load than Z-interlayer
    xy_ear = check_cantilever_ear(
        length_mm=18.0,
        thickness_mm=4.5,
        width_mm=12.0,
        load_n=15.0,
        fillet_radius_mm=2.0,
        layer_orientation="xy_inplane",
        material="petg_cf",
    )
    z_ear = check_cantilever_ear(
        length_mm=18.0,
        thickness_mm=4.5,
        width_mm=12.0,
        load_n=15.0,
        fillet_radius_mm=2.0,
        layer_orientation="z_interlayer",
        material="petg_cf",
    )
    assert xy_ear.fos > z_ear.fos * 3.0
    assert xy_ear.status == "pass"
    assert z_ear.status != "pass"


def test_check_snap_fit_strain_retention_and_orientation_warnings() -> None:
    """Snap-fit calculator flags over-strain, Z-orientation, and PETG-CF brittleness."""
    good = check_snap_fit(
        length_mm=20.0,
        base_thickness_mm=2.0,
        tip_thickness_mm=1.0,
        width_mm=6.0,
        deflection_mm=1.2,
        fillet_radius_mm=1.2,
        orientation="xy",
        material="pla_basic",
    )
    assert good.ok is True
    assert good.status == "pass"
    assert good.strain_pct is not None and good.strain_pct < 2.0
    assert float(good.metrics["retention_force_n"]) > float(good.metrics["insertion_force_n"])

    overstrained = check_snap_fit(
        length_mm=8.0,
        base_thickness_mm=2.5,
        width_mm=6.0,
        deflection_mm=2.0,
        fillet_radius_mm=0.0,
        orientation="xy",
        material="pla_basic",
    )
    assert overstrained.ok is False
    assert overstrained.status == "fail"
    assert overstrained.strain_pct is not None and overstrained.strain_pct > 2.0
    assert overstrained.required_dimension_mm is not None
    assert overstrained.required_dimension_mm > 8.0

    z_snap = check_snap_fit(
        length_mm=20.0,
        base_thickness_mm=2.0,
        width_mm=6.0,
        deflection_mm=1.0,
        fillet_radius_mm=1.0,
        orientation="z",
        material="pla_basic",
    )
    assert any("Z" in w for w in z_snap.warnings)
    assert z_snap.status in {"warn", "fail"}

    cf_snap = check_snap_fit(
        length_mm=24.0,
        base_thickness_mm=1.8,
        width_mm=6.0,
        deflection_mm=0.8,
        fillet_radius_mm=1.0,
        orientation="xy",
        material="petg_cf",
    )
    assert any("PETG-CF" in w for w in cf_snap.warnings)
    assert cf_snap.status == "warn"


@pytest.mark.parametrize("size", ["M2", "M2.5", "M3", "M4", "M5"])
def test_check_insert_boss_all_metric_sizes(size: str) -> None:
    """All M2/M2.5/M3/M4/M5 insert bosses pass with generous OD and fail when wall is too thin."""
    good = check_insert_boss(
        size,  # type: ignore[arg-type]
        boss_od_mm=14.0,
        boss_depth_mm=12.0,
        pullout_load_n=60.0,
        material="pla_basic",
    )
    assert good.ok is True
    assert good.status == "pass"
    assert good.fos >= 2.0

    thin = check_insert_boss(
        size,  # type: ignore[arg-type]
        boss_od_mm=5.0,
        pullout_load_n=60.0,
        material="petg_cf",
    )
    assert thin.ok is False
    assert thin.status == "fail"
    assert thin.required_dimension_mm is not None and thin.required_dimension_mm > 5.0


def test_check_insert_boss_shallow_depth_fails() -> None:
    """Insufficient bore depth below insert length + 0.6 mm fails even with wide OD."""
    shallow = check_insert_boss(
        "M3", boss_od_mm=10.0, boss_depth_mm=4.5, pullout_load_n=30.0, material="pla_basic"
    )
    assert shallow.ok is False
    assert shallow.status == "fail"
    assert any("depth" in w.lower() for w in shallow.warnings)


def test_check_bolt_bearing_and_tearout() -> None:
    """Detects edge breakthrough, tear-out, bearing failure, and clean passing bolted lugs."""
    # Hole breaks through edge
    broken = check_bolt_bearing_and_tearout(4.0, 4.0, 2.0, 80.0)
    assert broken.ok is False
    assert broken.status == "fail"
    assert broken.fos == 0.0

    # Short edge distance fails tear-out
    tearout = check_bolt_bearing_and_tearout(4.0, 3.0, 3.2, 180.0, material="pla_basic")
    assert tearout.ok is False
    assert tearout.status == "fail"
    assert tearout.metrics["governing_mode"] == "tearout"

    # Adequate lug passes cleanly
    passing = check_bolt_bearing_and_tearout(4.0, 5.0, 9.0, 80.0, material="pla_basic")
    assert passing.ok is True
    assert passing.status == "pass"
    assert passing.fos >= 2.0


def test_check_magnet_hold_gap_derating_and_shear_friction() -> None:
    """Magnet hold accounts for captive skin air-gap decay and low shear friction."""
    bare = check_magnet_hold(
        magnet_pull_n=8.0,
        num_magnets=2,
        normal_load_n=4.0,
        air_gap_mm=0.0,
        magnet_diameter_mm=6.0,
    )
    captive = check_magnet_hold(
        magnet_pull_n=8.0,
        num_magnets=2,
        normal_load_n=4.0,
        air_gap_mm=1.2,
        magnet_diameter_mm=6.0,
    )
    assert bare.ok is True
    assert bare.status == "pass"
    assert captive.fos < bare.fos * 0.6
    assert any("gap" in w.lower() for w in captive.warnings)

    shear_fail = check_magnet_hold(
        magnet_pull_n=6.0,
        num_magnets=1,
        shear_load_n=4.0,
        friction_coeff=0.25,
    )
    assert shear_fail.ok is False
    assert shear_fail.status == "fail"
    assert any("shear" in w.lower() for w in shear_fail.warnings)
    assert shear_fail.required_dimension_mm is not None and shear_fail.required_dimension_mm >= 6.0

    # Zero load stays finite (never inf/nan)
    zero_load = check_magnet_hold(magnet_pull_n=5.0, normal_load_n=0.0, shear_load_n=0.0)
    assert zero_load.ok is True
    assert zero_load.fos == 999.0


def test_check_living_hinge_flags_pla_petgcf_brittleness_vs_tpu_pp() -> None:
    """PLA/PETG-CF living hinges are explicitly flagged brittle, while TPU/PP pass."""
    petg_cf = check_living_hinge(0.6, 5.0, 180.0, material="petg_cf")
    assert petg_cf.ok is False
    assert petg_cf.status == "fail"
    assert petg_cf.metrics["brittle_polymer"] is True
    assert any("brittle" in w.lower() and "tpu" in w.lower() for w in petg_cf.warnings)

    pla_tight = check_living_hinge(0.6, 5.0, 180.0, material="pla_basic")
    assert pla_tight.ok is False
    assert pla_tight.status == "fail"
    assert any("tpu" in w.lower() or "pp" in w.lower() for w in pla_tight.warnings)

    # Even a very gentle flex in PLA still warns about PLA brittleness/creep vs TPU/PP
    pla_gentle = check_living_hinge(0.4, 30.0, 45.0, material="pla_basic")
    assert pla_gentle.status == "warn"
    assert any("brittle" in w.lower() for w in pla_gentle.warnings)

    tpu_hinge = check_living_hinge(0.6, 4.0, 180.0, material="tpu")
    assert tpu_hinge.ok is True
    assert tpu_hinge.status == "pass"
    assert tpu_hinge.metrics["brittle_polymer"] is False

    pp_hinge = check_living_hinge(0.5, 10.0, 180.0, material="pp")
    assert pp_hinge.ok is True
    assert pp_hinge.status == "pass"
    assert pp_hinge.metrics["brittle_polymer"] is False

"""Tests for deterministic 6-axis and twist_then_pull kinematic escape-sweep QA."""

from __future__ import annotations

import math
from pathlib import Path

import build123d as bd
import manifold3d
import numpy as np
import pytest
import trimesh

from harness.contracts import Severity
from harness.validators.kinematic_checks import (
    ALL_SIX_AXES,
    TwistThenPullSpec,
    check_escape_sweep,
)


def _sector_annulus_manifold(
    r_inner: float,
    r_outer: float,
    z_min: float,
    z_max: float,
    angle_start_deg: float,
    angle_end_deg: float,
    segments: int = 16,
) -> manifold3d.Manifold:
    """Build a watertight annular arc prism in ``manifold3d`` spanning Z in ``[z_min, z_max]``."""
    angles = np.linspace(math.radians(angle_start_deg), math.radians(angle_end_deg), segments + 1)
    outer_pts = [(r_outer * math.cos(a), r_outer * math.sin(a)) for a in angles]
    inner_pts = [(r_inner * math.cos(a), r_inner * math.sin(a)) for a in reversed(angles)]
    poly = outer_pts + inner_pts
    cs = manifold3d.CrossSection([poly])
    return manifold3d.Manifold.extrude(cs, z_max - z_min).translate((0.0, 0.0, z_min))


def _build_bayonet_assembly(
    *,
    add_ccw_stop_lug: bool = False,
) -> tuple[manifold3d.Manifold, manifold3d.Manifold]:
    """Build a bayonet cap (moving) seated inside a twist-lock housing (obstacle).

    - Housing: floor Z=0..2, outer cylindrical wall R=10..14 Z=0..16, and two diametrically
      opposed overhanging retention lugs at Z=10..16 spanning [-20, +20] and [160, 200] deg
      projecting inward to R=7.0.
    - Moving cap: central shaft R=6.5 Z=2.5..20 with two radial locking tabs at Z=4..8
      projecting outward to R=9.5 spanning [-12, +12] and [168, 192] deg, seated directly
      beneath the overhanging lugs.
    - Pure linear pull along all 6 axes collides; twisting +45 deg around +Z aligns the tabs
      with the open [20, 160] / [200, 340] channels so +Z pull escapes cleanly!
    """
    floor = manifold3d.Manifold.cylinder(2.0, 14.0, 14.0, circular_segments=64)
    wall = manifold3d.Manifold.cylinder(
        16.0, 14.0, 14.0, circular_segments=64
    ) - manifold3d.Manifold.cylinder(17.0, 10.0, 10.0, circular_segments=64).translate(
        (0.0, 0.0, -0.5)
    )
    lug_a = _sector_annulus_manifold(7.0, 13.5, 10.0, 16.0, -20.0, 20.0)
    lug_b = _sector_annulus_manifold(7.0, 13.5, 10.0, 16.0, 160.0, 200.0)
    housing = floor + wall + lug_a + lug_b
    if add_ccw_stop_lug:
        # Rotational hard stop at [+18, +32] deg in the lower tab zone Z=3..9 blocks +45 deg CCW
        stop_lug = _sector_annulus_manifold(7.0, 13.5, 3.0, 9.0, 18.0, 32.0)
        housing = housing + stop_lug

    shaft = manifold3d.Manifold.cylinder(17.5, 6.5, 6.5, circular_segments=48).translate(
        (0.0, 0.0, 2.5)
    )
    tab_a = _sector_annulus_manifold(6.0, 9.5, 4.0, 8.0, -12.0, 12.0)
    tab_b = _sector_annulus_manifold(6.0, 9.5, 4.0, 8.0, 168.0, 192.0)
    cap = shaft + tab_a + tab_b
    return (cap, housing)


def test_trapped_cube_inside_closed_hollow_box_fails_all_six_axes() -> None:
    """A cube fully enclosed inside a hollow shell cannot escape along any of the 6 axes."""
    outer = manifold3d.Manifold.cube((30.0, 30.0, 30.0), center=True)
    cavity = manifold3d.Manifold.cube((20.0, 20.0, 20.0), center=True)
    enclosure = outer - cavity
    trapped_cube = manifold3d.Manifold.cube((10.0, 10.0, 10.0), center=True)

    report = check_escape_sweep(trapped_cube, enclosure, step_mm=1.0)

    assert report.escaped is False
    assert report.clear_axes == []
    assert set(report.blocked_axes) == set(ALL_SIX_AXES)
    assert report.twist_then_pull_clear is None
    assert report.initial_collision_volume_mm3 == pytest.approx(0.0)
    assert any(
        f.code == "KINEMATIC_PART_TRAPPED" and f.severity is Severity.FAIL for f in report.findings
    )
    for ax in ALL_SIX_AXES:
        res = report.axis_results[ax]
        assert res.clear is False
        assert res.first_collision_mm is not None
        assert res.first_collision_mm == pytest.approx(6.0, abs=1.0)
        assert res.max_collision_volume_mm3 > 0.0
        assert res.collision_position_mm is not None


def test_six_axis_linear_escape_single_open_pocket_and_u_channel() -> None:
    """Open-top pocket escapes strictly along +Z; U-channel escapes along +Y, -Y, and +Z."""
    # Open-top pocket (floor + 4 walls, open on +Z)
    outer = manifold3d.Manifold.cube((30.0, 30.0, 24.0), center=True)
    pocket = manifold3d.Manifold.cube((20.0, 20.0, 22.0), center=True).translate((0.0, 0.0, 4.0))
    cup = outer - pocket
    plug = manifold3d.Manifold.cube((12.0, 12.0, 12.0), center=True).translate((0.0, 0.0, 2.0))

    rep_cup = check_escape_sweep(plug, cup, step_mm=1.5)
    assert rep_cup.escaped is True
    assert rep_cup.clear_axes == ["+Z"]
    assert set(rep_cup.blocked_axes) == {"+X", "-X", "+Y", "-Y", "-Z"}
    assert rep_cup.axis_results["+Z"].bbox_escaped is True
    assert rep_cup.axis_results["+Z"].collisions == []
    assert rep_cup.findings == []

    # Open U-channel running along Y (floor at -Z, walls at +/-X, open on +Y, -Y, +Z)
    slot = manifold3d.Manifold.cube((16.0, 36.0, 22.0), center=True).translate((0.0, 0.0, 4.0))
    u_channel = outer - slot
    slider = manifold3d.Manifold.cube((10.0, 10.0, 10.0), center=True).translate((0.0, 0.0, 2.0))

    rep_u = check_escape_sweep(slider, u_channel, step_mm=2.0)
    assert rep_u.escaped is True
    assert set(rep_u.clear_axes) == {"+Y", "-Y", "+Z"}
    assert set(rep_u.blocked_axes) == {"+X", "-X", "-Z"}


def test_bayonet_twist_then_pull_passes_where_pure_linear_pull_fails() -> None:
    """Bayonet cap fails all 6 linear pulls but escapes cleanly via 45-deg twist_then_pull."""
    cap, housing = _build_bayonet_assembly(add_ccw_stop_lug=False)

    # 1. Pure 6-axis linear check fails completely (locked under bayonet overhangs)
    rep_linear = check_escape_sweep(cap, housing, step_mm=1.0)
    assert rep_linear.escaped is False
    assert rep_linear.clear_axes == []
    assert rep_linear.initial_collision_volume_mm3 == pytest.approx(0.0)
    assert rep_linear.axis_results["+Z"].first_collision_mm is not None

    # 2. twist_then_pull (+45 deg about +Z, then pull +Z) escapes cleanly!
    rep_bayonet = check_escape_sweep(
        cap,
        housing,
        step_mm=1.0,
        twist_angle_deg=45.0,
        twist_axis="+Z",
        pull_axis="+Z",
        pivot_cad_mm=(0.0, 0.0, 0.0),
        twist_step_deg=5.0,
    )
    assert rep_bayonet.escaped is True
    assert rep_bayonet.clear_axes == []
    assert rep_bayonet.twist_then_pull_clear is True
    assert rep_bayonet.twist_then_pull_result is not None
    assert rep_bayonet.twist_then_pull_result.twist_clear is True
    assert rep_bayonet.twist_then_pull_result.pull_clear is True
    assert rep_bayonet.twist_then_pull_result.bbox_escaped is True
    assert rep_bayonet.twist_then_pull_result.collisions == []
    assert any(
        f.code == "KINEMATIC_ESCAPE_TWIST_ONLY" and f.severity is Severity.INFO
        for f in rep_bayonet.findings
    )

    # 3. Insufficient twist angle (+5 deg: still trapped under the [-20, +20] lug!) -> pull fails
    rep_under_twist = check_escape_sweep(
        cap,
        housing,
        step_mm=1.0,
        twist_then_pull=TwistThenPullSpec(
            twist_angle_deg=5.0,
            twist_axis="+Z",
            pull_axis="+Z",
            pivot_cad_mm=(0.0, 0.0, 0.0),
            twist_step_deg=2.5,
        ),
    )
    assert rep_under_twist.escaped is False
    assert rep_under_twist.twist_then_pull_clear is False
    assert rep_under_twist.twist_then_pull_result is not None
    assert rep_under_twist.twist_then_pull_result.twist_clear is True
    assert rep_under_twist.twist_then_pull_result.pull_clear is False
    assert rep_under_twist.twist_then_pull_result.first_collision_phase == "pull"

    # 4. Rotational stop lug blocks +45 deg CCW during twist phase, while -45 deg CW escapes!
    cap2, housing_with_stop = _build_bayonet_assembly(add_ccw_stop_lug=True)
    rep_ccw_blocked = check_escape_sweep(
        cap2,
        housing_with_stop,
        step_mm=1.0,
        twist_angle_deg=45.0,
        twist_axis="+Z",
        pull_axis="+Z",
        pivot_cad_mm=(0.0, 0.0, 0.0),
        twist_step_deg=5.0,
    )
    assert rep_ccw_blocked.escaped is False
    assert rep_ccw_blocked.twist_then_pull_clear is False
    assert rep_ccw_blocked.twist_then_pull_result is not None
    assert rep_ccw_blocked.twist_then_pull_result.twist_clear is False
    assert rep_ccw_blocked.twist_then_pull_result.first_collision_phase == "twist"
    assert rep_ccw_blocked.twist_then_pull_result.first_collision_value is not None
    assert 5.0 <= rep_ccw_blocked.twist_then_pull_result.first_collision_value <= 25.0

    rep_cw_clear = check_escape_sweep(
        cap2,
        housing_with_stop,
        step_mm=1.0,
        twist_angle_deg=-45.0,
        twist_axis="+Z",
        pull_axis="+Z",
        pivot_cad_mm=(0.0, 0.0, 0.0),
        twist_step_deg=5.0,
    )
    assert rep_cw_clear.escaped is True
    assert rep_cw_clear.twist_then_pull_clear is True


def test_initial_interference_insufficient_travel_and_input_formats(tmp_path: Path) -> None:
    """Verifies initial overlap hard-fail, travel-limit AABB check, and CAD/mesh inputs."""
    # 1. Initial overlap at t = 0 fails with KINEMATIC_INITIAL_INTERFERENCE
    block_a = manifold3d.Manifold.cube((10.0, 10.0, 10.0), center=True)
    block_b = manifold3d.Manifold.cube((10.0, 10.0, 10.0), center=True).translate((5.0, 0.0, 0.0))
    rep_overlap = check_escape_sweep(block_a, block_b, step_mm=1.0)
    assert rep_overlap.escaped is False
    assert rep_overlap.initial_collision_volume_mm3 == pytest.approx(500.0, abs=1.0)
    assert any(
        f.code == "KINEMATIC_INITIAL_INTERFERENCE" and f.severity is Severity.FAIL
        for f in rep_overlap.findings
    )

    # 2. Travel distance too short to clear obstacle AABB -> bbox_escaped=False, clear=False
    outer = manifold3d.Manifold.cube((30.0, 30.0, 30.0), center=True)
    pocket = manifold3d.Manifold.cube((20.0, 20.0, 28.0), center=True).translate((0.0, 0.0, 4.0))
    cup = outer - pocket
    plug = manifold3d.Manifold.cube((12.0, 12.0, 12.0), center=True).translate((0.0, 0.0, 2.0))
    rep_short = check_escape_sweep(plug, cup, axes=("+Z",), step_mm=1.0, travel_distance_mm=3.0)
    assert rep_short.escaped is False
    assert rep_short.axis_results["+Z"].collisions == []
    assert rep_short.axis_results["+Z"].bbox_escaped is False
    assert rep_short.axis_results["+Z"].clear is False

    # 3. Interop: build123d.Part, trimesh.Trimesh, and STL Path inputs
    bd_moving = bd.Pos(0.0, 0.0, 5.0) * bd.Box(
        8.0, 8.0, 8.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    with bd.BuildPart() as bp_obs:
        bd.Box(24.0, 24.0, 16.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((0.0, 0.0, 3.0)):
            bd.Box(
                14.0,
                14.0,
                14.0,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                mode=bd.Mode.SUBTRACT,
            )
    assert bp_obs.part is not None
    obs_stl = tmp_path / "obs_cup.stl"
    bd.export_stl(bp_obs.part, str(obs_stl), tolerance=0.02, angular_tolerance=0.08)

    rep_bd = check_escape_sweep(bd_moving, obs_stl, step_mm=2.0)
    assert rep_bd.escaped is True
    assert rep_bd.clear_axes == ["+Z"]

    tm_moving = trimesh.creation.box(extents=(8.0, 8.0, 8.0))
    tm_moving.apply_translation((0.0, 0.0, 9.0))
    rep_tm = check_escape_sweep(tm_moving, obs_stl, step_mm=2.0)
    assert rep_tm.escaped is True
    assert rep_tm.clear_axes == ["+Z"]

    # 4. Invalid argument guards
    with pytest.raises(ValueError, match="step_mm"):
        check_escape_sweep(plug, cup, step_mm=0.0)
    with pytest.raises(ValueError, match="not both"):
        check_escape_sweep(
            plug,
            cup,
            twist_then_pull=TwistThenPullSpec(twist_angle_deg=45.0),
            twist_angle_deg=45.0,
        )

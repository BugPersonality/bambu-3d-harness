"""Tests for Track A CAD primitives (cad_lib + library) and deterministic OCCT->GLB export."""

from __future__ import annotations

import importlib
import json
import struct
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import build123d as bd
import numpy as np
import pytest
import trimesh
from OCP.BRepCheck import BRepCheck_Analyzer
from PIL import Image

from harness.cad_lib import (
    alignment_pin,
    alignment_socket,
    alignment_socket_diameter,
    apply_bottom_chamfer,
    build_fit_test_coupon,
    build_p2s_calibration_coupon,
    cad_to_gltf_normals,
    cad_to_gltf_points,
    cantilever_snap_fit,
    dovetail_slot,
    dovetail_tenon,
    export_iteration_artifacts,
    get_clearance,
    get_insert_spec,
    gltf_to_cad_points,
    has_incompatible_monolithic_materials,
    heat_set_insert_boss,
    heat_set_insert_pocket,
    load_calibration_profile,
    load_mesh_file,
    magnet_bar_pocket,
    magnet_pocket_captive,
    magnet_pocket_press_fit,
    normalize_glb,
    normalize_material_id,
    read_glb_extras,
    read_glb_json,
)
from harness.config import resolve_repo_root
from harness.contracts import BRepFaceMeta, FitClass, MaterialId
from harness.validators import run_geometry_qa


def test_library_reexports_match_cad_lib(monkeypatch: pytest.MonkeyPatch) -> None:
    """Thin ``library/__init__.py`` re-exports match ``harness.cad_lib`` functions."""
    monkeypatch.syspath_prepend(str(resolve_repo_root()))
    library = importlib.import_module("library")
    assert library.build_p2s_calibration_coupon is build_p2s_calibration_coupon
    assert library.export_iteration_artifacts is export_iteration_artifacts
    assert library.normalize_glb is normalize_glb
    assert library.get_clearance is get_clearance
    assert library.heat_set_insert_boss is heat_set_insert_boss


def test_profiles_load_and_clearances() -> None:
    """Calibration profile loads from ``workshop/`` with frozen P2S tolerances."""
    profile = load_calibration_profile()
    assert profile.xy_hole_compensation_mm == 0.0
    assert get_clearance("pla_basic", FitClass.PRESS, profile=profile) == pytest.approx(0.12)
    assert get_clearance("pla_basic", FitClass.SNUG, profile=profile) == pytest.approx(0.18)
    assert get_clearance("pla_basic", FitClass.SLIDING, profile=profile) == pytest.approx(0.28)
    assert get_clearance("petg_cf", FitClass.PRESS, profile=profile) == pytest.approx(0.15)
    assert get_clearance("petg_cf", FitClass.SNUG, profile=profile) == pytest.approx(0.20)
    assert get_clearance("petg_cf", FitClass.SLIDING, profile=profile) == pytest.approx(0.30)

    assert has_incompatible_monolithic_materials(["pla_basic", "petg_cf"]) is True
    assert has_incompatible_monolithic_materials(["pla_basic", "pla_basic"]) is False
    assert has_incompatible_monolithic_materials(["petg_cf"]) is False


def test_joints_inserts_and_magnets_primitives() -> None:
    """All mechanical CAD primitives generate valid OCCT B-Rep solids and enforce guardrails."""
    pin = alignment_pin(diameter_mm=6.0, length_mm=8.0, lead_in_chamfer_mm=0.5)
    assert BRepCheck_Analyzer(pin.wrapped).IsValid()
    assert float(pin.bounding_box().min.Z) == pytest.approx(0.0, abs=1e-4)

    socket = alignment_socket(pin_diameter_mm=6.0, depth_mm=8.5, material="pla_basic", fit="snug")
    assert BRepCheck_Analyzer(socket.wrapped).IsValid()
    assert alignment_socket_diameter(6.0, "pla_basic", "snug") == pytest.approx(6.36)

    tenon = dovetail_tenon(base_width_mm=10.0, height_mm=5.0, length_mm=15.0, angle_deg=60.0)
    slot = dovetail_slot(
        base_width_mm=10.0, height_mm=5.0, length_mm=15.0, angle_deg=60.0, material="petg_cf"
    )
    assert BRepCheck_Analyzer(tenon.wrapped).IsValid()
    assert BRepCheck_Analyzer(slot.wrapped).IsValid()
    # Verify exact parallel flank clearance at top_z = height_mm + clearance (Warning 6 regression)
    cf_clearance = get_clearance("petg_cf", FitClass.SNUG)
    expected_slot_top_w = 10.0 + 2.0 * (
        (5.0 + cf_clearance) / np.tan(np.radians(60.0))
        + cf_clearance / np.sin(np.radians(60.0))
    )
    assert float(slot.bounding_box().size.X) == pytest.approx(expected_slot_top_w, abs=1e-3)

    # Short-beam snap-fit & PLA+ alias (Nit 12 regression)
    assert normalize_material_id("PLA+") == "pla_plus"
    short_snap = cantilever_snap_fit(
        length_mm=4.0, base_thickness_mm=1.6, tip_thickness_mm=1.0, hook_overhang_mm=1.2
    )
    assert BRepCheck_Analyzer(short_snap.part.wrapped).IsValid()

    # Cantilever snap-fit: PLA in XY has zero orientation/material warnings; PETG-CF in Z warns
    snap_pla = cantilever_snap_fit(material=MaterialId.PLA_BASIC, orientation="xy")
    assert BRepCheck_Analyzer(snap_pla.part.wrapped).IsValid()
    assert snap_pla.xy_oriented is True
    assert not any("PETG-CF" in w for w in snap_pla.warnings)

    snap_cf_z = cantilever_snap_fit(material=MaterialId.PETG_CF, orientation="z")
    assert BRepCheck_Analyzer(snap_cf_z.part.wrapped).IsValid()
    assert snap_cf_z.xy_oriented is False
    assert any("Z layer" in w for w in snap_cf_z.warnings)
    assert any("PETG-CF" in w for w in snap_cf_z.warnings)

    # Bottom 45-deg chamfer
    raw_box = bd.Box(20.0, 20.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    chamfered = apply_bottom_chamfer(raw_box, chamfer_mm=0.5)
    assert BRepCheck_Analyzer(chamfered.wrapped).IsValid()
    assert len(chamfered.faces()) > len(raw_box.faces())

    # CNC Kitchen M2..M5 heat-set inserts + minimum radial wall check
    for size in ("M2", "M3", "M4", "M5"):
        spec = get_insert_spec(size, "pla_basic")
        assert spec.lead_in_chamfer_mm == pytest.approx(0.4)
        boss = heat_set_insert_boss(size, "pla_basic")
        assert BRepCheck_Analyzer(boss.wrapped).IsValid()
        pocket = heat_set_insert_pocket(size, "petg_cf")
        assert BRepCheck_Analyzer(pocket.wrapped).IsValid()

    with pytest.raises(ValueError, match="radial wall"):
        heat_set_insert_boss("M3", "petg_cf", outer_diameter_mm=6.0)

    # Neodymium magnets: press-fit, captive, bar
    press_mag = magnet_pocket_press_fit(6.0, 3.0, "pla_basic")
    assert BRepCheck_Analyzer(press_mag.wrapped).IsValid()
    captive = magnet_pocket_captive(6.0, 3.0, "pla_basic", top_skin_mm=0.6)
    assert BRepCheck_Analyzer(captive.cutter.wrapped).IsValid()
    assert captive.pause_z_offset_from_top_mm == pytest.approx(-0.6)
    with pytest.raises(ValueError, match="top_skin_mm"):
        magnet_pocket_captive(6.0, 3.0, top_skin_mm=0.2)
    bar_mag = magnet_bar_pocket(10.0, 5.0, 2.0)
    assert BRepCheck_Analyzer(bar_mag.wrapped).IsValid()


def test_p2s_calibration_coupon_export_and_green_geometry_qa(tmp_path: Path) -> None:
    """Suite 1: Real P2S calibration coupon -> STEP/3MF/STL/GLB + brep_faces + green QA."""
    coupon = build_p2s_calibration_coupon("pla_basic")
    assert BRepCheck_Analyzer(coupon.wrapped).IsValid()
    assert len(coupon.solids()) == 2

    res = export_iteration_artifacts(coupon, tmp_path, material="pla_basic")
    assert res.step_path.is_file()
    assert res.stl_path.is_file()
    assert res.threemf_path.is_file()
    assert res.glb_path.is_file()
    assert len(res.step_sha256) == 64
    assert len(res.glb_sha256) == 64

    # Validate binary GLB header, 4-byte chunk alignment, padding bytes, and asset.extras
    raw_glb = res.glb_path.read_bytes()
    magic, version, total_len = struct.unpack_from("<4sII", raw_glb, 0)
    assert magic == b"glTF"
    assert version == 2
    assert total_len == len(raw_glb)

    json_len, json_type = struct.unpack_from("<I4s", raw_glb, 12)
    assert json_type == b"JSON"
    assert json_len % 4 == 0
    bin_offset = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<I4s", raw_glb, bin_offset)
    assert bin_type == b"BIN\x00"
    assert bin_len % 4 == 0
    assert bin_offset + 8 + bin_len == len(raw_glb)

    doc = read_glb_json(res.glb_path)
    assert doc["asset"]["version"] == "2.0"
    extras = read_glb_extras(res.glb_path)
    assert extras.harness_up_axis == "Y"
    assert extras.harness_units == "m"
    assert extras.triangle_count == res.triangle_count
    assert len(extras.brep_faces) > 20

    # Verify inclusive 0-based [first_tri, last_tri] contiguously covers [0, triangle_count - 1]
    expected_start = 0
    for idx, face_meta in enumerate(extras.brep_faces):
        assert face_meta.face_id == idx
        assert face_meta.first_tri == expected_start
        assert face_meta.last_tri >= face_meta.first_tri
        assert face_meta.area_mm2 >= 0.0
        n_norm = float(np.linalg.norm(face_meta.normal_cad))
        assert n_norm == pytest.approx(1.0, abs=1e-3)
        expected_start = face_meta.last_tri + 1
    assert expected_start == res.triangle_count

    # Round-trip GLB in trimesh and confirm Y-up meters bbox matches CAD mm bbox within +-0.1 mm
    glb_scene = trimesh.load(str(res.glb_path), file_type="glb")
    glb_bounds_m = np.asarray(glb_scene.bounds, dtype=np.float64)
    glb_extents_m = glb_bounds_m[1] - glb_bounds_m[0]
    # glTF X = CAD X, glTF Y = CAD Z, glTF Z = CAD Y
    cad_from_glb_mm = (
        float(glb_extents_m[0] * 1000.0),
        float(glb_extents_m[2] * 1000.0),
        float(glb_extents_m[1] * 1000.0),
    )
    for got, expected in zip(cad_from_glb_mm, res.bbox_mm, strict=True):
        assert got == pytest.approx(expected, abs=0.1)
    assert glb_bounds_m[0][1] == pytest.approx(0.0, abs=1e-4)  # Y_min == 0.0 m (CAD Z_min == 0 mm)

    # Verify Bambu 3MF metadata entries & lib3mf loading
    with zipfile.ZipFile(res.threemf_path, "r") as zf:
        names = set(zf.namelist())
        assert "Metadata/model_settings.config" in names
        assert "Metadata/project_settings.config" in names
        proj_cfg = json.loads(zf.read("Metadata/project_settings.config").decode("utf-8"))
        assert float(proj_cfg["xy_hole_compensation"]) == 0.0
    loaded_3mf = load_mesh_file(res.threemf_path)
    assert loaded_3mf.is_watertight

    # Run Tier 1 Geometry QA on exported coupon: must be green (ok=True, zero hard fails)
    t0 = time.perf_counter()
    qa = run_geometry_qa(res.threemf_path, step_path=res.step_path, material="pla_basic")
    qa_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert qa.ok is True
    assert qa.brep_valid is True
    assert qa.solid_count == 2
    assert qa.is_manifold is True
    assert qa.is_watertight is True
    assert qa.walls is not None
    assert qa.walls.hard_fail_count == 0
    assert qa.floating_islands == []
    assert qa.stability is not None
    assert qa.stability.com_inside_support_hull is True
    assert qa.footprint_image_path is not None
    img = Image.open(qa.footprint_image_path)
    assert img.size == (900, 900)
    assert qa_elapsed_ms < 5000.0


def test_multibody_export_slot_mapping_and_fit_test_coupon(tmp_path: Path) -> None:
    """Multi-body AMS slot assignment and Risk-First fit-test crop coupon."""
    body_a = bd.Box(30.0, 20.0, 8.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    body_a.label = "housing_yellow"
    body_b = bd.Pos(25.0, 0.0, 0.0) * bd.Box(
        14.0, 14.0, 8.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    body_b.label = "accent_red"

    res = export_iteration_artifacts(
        [body_a, body_b],
        tmp_path,
        material="pla_basic",
        part_slots=[1, 3],
    )
    with zipfile.ZipFile(res.threemf_path, "r") as zf:
        ms_root = ET.fromstring(zf.read("Metadata/model_settings.config"))
    extruders = [
        meta.attrib["value"]
        for obj in ms_root.findall("object")
        for meta in obj.findall("metadata")
        if meta.attrib.get("key") == "extruder"
    ]
    assert extruders == ["1", "3"]
    assert {f.part_index for f in res.glb_extras.brep_faces} == {0, 1}

    # Risk-First fit-test coupon crop from a larger part
    big_part = build_p2s_calibration_coupon("petg_cf", include_pin=False, engrave_labels=False)
    cropped = build_fit_test_coupon(big_part, (-34.0, -18.0, 0.0, -10.0, 0.0, 10.0))
    assert BRepCheck_Analyzer(cropped.wrapped).IsValid()
    bb = cropped.bounding_box()
    assert float(bb.min.Z) == pytest.approx(0.0, abs=1e-4)
    assert float(bb.size.X) == pytest.approx(24.0, abs=0.1)
    assert float(bb.size.Y) == pytest.approx(18.0, abs=0.1)

    with pytest.raises(ValueError, match="does not intersect"):
        build_fit_test_coupon(big_part, (200.0, 200.0, 0.0, 210.0, 210.0, 10.0))


def test_coordinate_transforms_and_normalize_glb_track_b_roundtrip(tmp_path: Path) -> None:
    """Coordinate transform determinant is +1 and ``normalize_glb`` normalizes Y-up Track B GLBs."""
    pts_cad = np.array([[10.0, 20.0, 30.0], [-5.0, 12.0, 0.0]], dtype=np.float64)
    pts_gltf = cad_to_gltf_points(pts_cad)
    assert np.allclose(pts_gltf[0], [0.010, 0.030, -0.020])
    assert np.allclose(gltf_to_cad_points(pts_gltf), pts_cad)

    norms_cad = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    norms_gltf = cad_to_gltf_normals(norms_cad)
    assert np.allclose(norms_gltf[0], [0.0, 1.0, 0.0])  # CAD +Z -> glTF +Y
    assert np.allclose(norms_gltf[1], [0.0, 0.0, -1.0])  # CAD +Y -> glTF -Z
    assert np.allclose(norms_gltf[2], [1.0, 0.0, 0.0])  # CAD +X -> glTF +X

    # Simulate an unscaled floating Track B Y-up GLB (unit cube in Y-up meters, Y in [-0.5, 0.5])
    raw_box = trimesh.creation.box(extents=(0.5, 1.0, 0.5))
    raw_glb_path = tmp_path / "track_b_raw.glb"
    raw_glb_path.write_bytes(trimesh.Scene(raw_box).export(file_type="glb"))

    norm_path = tmp_path / "preview.glb"
    extras = normalize_glb(
        raw_glb_path,
        norm_path,
        source_coords="gltf_y_up_m",
        target_height_mm=80.0,
        seat_on_bed=True,
        source_format="glb",
    )
    assert extras.harness_up_axis == "Y"
    assert extras.harness_units == "m"
    assert extras.source_bbox_mm == pytest.approx((40.0, 40.0, 80.0), abs=0.1)
    assert extras.source_min_cad_mm[2] == pytest.approx(0.0, abs=1e-4)

    reloaded = trimesh.load(str(norm_path), file_type="glb")
    ext_m = reloaded.bounds[1] - reloaded.bounds[0]
    assert ext_m == pytest.approx([0.040, 0.080, 0.040], abs=1e-4)

    # Verify normalize_glb scales/shifts brep_faces metadata consistently (Nit 9 regression)
    raw_face = BRepFaceMeta(
        face_id=0,
        first_tri=0,
        last_tri=11,
        geom_type="PLANE",
        area_mm2=100.0,
        center_cad_mm=(0.0, 0.0, 5.0),
        normal_cad=(0.0, 0.0, 1.0),
    )
    shifted_box = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
    shifted_box.apply_translation([0.0, 0.0, 10.0])  # Z in [5, 15]
    extras_scaled = normalize_glb(
        shifted_box,
        tmp_path / "scaled_with_faces.glb",
        source_coords="cad_z_up_mm",
        target_height_mm=20.0,
        seat_on_bed=True,
        brep_faces=[raw_face],
    )
    assert len(extras_scaled.brep_faces) == 1
    assert extras_scaled.brep_faces[0].area_mm2 == pytest.approx(400.0, abs=1e-3)
    # scale=2 -> z_min moves 5->10, seat shifts -10, center_z 5*2 - 10 = 0.0
    assert extras_scaled.brep_faces[0].center_cad_mm == pytest.approx((0.0, 0.0, 0.0), abs=1e-3)

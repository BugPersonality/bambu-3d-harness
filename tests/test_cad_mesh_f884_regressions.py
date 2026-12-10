"""Regression tests for f8847261 CAD, Mesh, 3MF, Centering, Bundle, Sandbox, and Primitives."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import build123d as bd
import manifold3d
import numpy as np
import pytest
import trimesh
from OCP.BRepCheck import BRepCheck_Analyzer

from harness.cad_lib import (
    BayonetHousingGeometry,
    PlacedPart,
    PlatePartInput,
    bayonet_cap,
    bayonet_housing_cutters,
    brep_to_manifold,
    cantilever_snap_fit,
    cantilever_snap_fit_catch,
    export_iteration_artifacts,
    gothic_vault_profile,
    keyhole_mount_cutter,
    load_mesh_file,
    pack_plate_2d,
    read_glb_extras,
    read_glb_json,
    safe_edge_radius,
    teardrop_bore,
    validate_print_by_object_clearance,
)
from harness.cad_sandbox import (
    is_allowed_cad_module,
    run_cad_subprocess,
    validate_cad_script_ast,
    validate_project_shared_dir,
)
from harness.config import IterationFiles, get_bambu_studio_cli_path
from harness.io_atomic import sha256_file
from harness.mesh import (
    AmsSlotOverride,
    ThreeMFObjectSpec,
    ThreeMFPartSpec,
    ZColorBand,
    compute_creased_vertices_and_normals,
    export_mesh_iteration_artifacts,
    inject_model_into_template,
    translate_3mf_to_plate_frame,
    write_bambu_3mf,
)
from harness.validators import run_geometry_qa

FIXTURES_SLICER_DIR = Path(__file__).resolve().parent / "fixtures" / "slicer"


# ---------------------------------------------------------------------------
# 1. P0 Canonical XY Centering & Automatic Centered -> Bambu Bed Translation
# ---------------------------------------------------------------------------
class TestCanonicalXYCenteringAndPlateFrame:
    """Verify default center_xy=True across exporters and (+128, +128, 0) plate translation."""

    def test_track_a_and_mesh_exporters_default_center_xy_true(self, tmp_path: Path) -> None:
        # Off-center B-Rep box in [20..120] x [10..90] x [5..25] (center = (70, 50))
        off_box = bd.Pos(70.0, 50.0, 5.0) * bd.Box(
            100.0, 80.0, 20.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
        )
        res_cad = export_iteration_artifacts(off_box, tmp_path / "cad_centered")
        assert res_cad.export_xy_shift_mm == pytest.approx((-70.0, -50.0), abs=1e-4)

        # Verify STEP, STL, 3MF, and GLB are all centered at (0, 0) with Z_min == 0.0
        for mesh_p in (res_cad.stl_path, res_cad.threemf_path):
            tm = load_mesh_file(mesh_p)
            center_xy = 0.5 * (tm.bounds[0][:2] + tm.bounds[1][:2])
            assert center_xy == pytest.approx([0.0, 0.0], abs=1e-3)
            assert float(tm.bounds[0][2]) == pytest.approx(0.0, abs=1e-3)

        step_loaded = bd.import_step(str(res_cad.step_path))
        sbb = step_loaded.bounding_box()
        assert pytest.approx(0.0, abs=1e-3) == 0.5 * (sbb.min.X + sbb.max.X)
        assert pytest.approx(0.0, abs=1e-3) == 0.5 * (sbb.min.Y + sbb.max.Y)
        assert float(sbb.min.Z) == pytest.approx(0.0, abs=1e-3)

        extras = read_glb_extras(res_cad.glb_path)
        assert extras.source_min_cad_mm == pytest.approx((-50.0, -40.0, 0.0), abs=1e-2)
        assert extras.source_max_cad_mm == pytest.approx((50.0, 40.0, 20.0), abs=1e-2)

        # Opt-out center_xy=False preserves exact original XY coordinates
        res_uncentered = export_iteration_artifacts(
            off_box, tmp_path / "cad_uncentered", center_xy=False
        )
        assert res_uncentered.export_xy_shift_mm == pytest.approx((0.0, 0.0), abs=1e-6)
        tm_unc = load_mesh_file(res_uncentered.stl_path)
        assert 0.5 * (tm_unc.bounds[0][:2] + tm_unc.bounds[1][:2]) == pytest.approx(
            [70.0, 50.0], abs=1e-3
        )

        # Off-center Trimesh exported via export_mesh_iteration_artifacts defaults center_xy=True
        off_tm = trimesh.creation.box(extents=(60.0, 40.0, 12.0))
        off_tm.apply_translation([80.0, 60.0, 10.0])
        res_mesh = export_mesh_iteration_artifacts(off_tm, tmp_path / "mesh_centered")
        assert res_mesh.export_xy_shift_mm == pytest.approx((-80.0, -60.0), abs=1e-3)
        tm_m3mf = load_mesh_file(res_mesh.threemf_path)
        assert 0.5 * (tm_m3mf.bounds[0][:2] + tm_m3mf.bounds[1][:2]) == pytest.approx(
            [0.0, 0.0], abs=1e-3
        )
        assert float(tm_m3mf.bounds[0][2]) == pytest.approx(0.0, abs=1e-3)

    def test_translate_3mf_and_inject_model_into_template_shifts_centered_to_bambu_bed(
        self, tmp_path: Path
    ) -> None:
        box = bd.Box(40.0, 30.0, 12.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        res = export_iteration_artifacts(box, tmp_path / "iter")
        orig_sha = sha256_file(res.threemf_path)

        # Standalone translate_3mf_to_plate_frame translates [-20..20] -> [108..148]
        shifted_out = tmp_path / "shifted.3mf"
        applied = translate_3mf_to_plate_frame(
            res.threemf_path, shifted_out, plate_center_xy_mm=(128.0, 128.0)
        )
        assert applied == pytest.approx((128.0, 128.0, 0.0), abs=1e-4)
        assert sha256_file(res.threemf_path) == orig_sha  # Never mutates source model.3mf!

        tm_shifted = load_mesh_file(shifted_out)
        assert tm_shifted.bounds[0] == pytest.approx([108.0, 113.0, 0.0], abs=1e-2)
        assert tm_shifted.bounds[1] == pytest.approx([148.0, 143.0, 12.0], abs=1e-2)

        # Translating an already-positive [108..148] 3MF is a no-op (0, 0, 0)
        re_shifted = tmp_path / "re_shifted.3mf"
        applied2 = translate_3mf_to_plate_frame(shifted_out, re_shifted)
        assert applied2 == (0.0, 0.0, 0.0)

        # inject_model_into_template translates centered 3MF into Bambu [0..256] bed by default
        tpl = tmp_path / "tpl.3mf"
        shutil.copy2(FIXTURES_SLICER_DIR / "normal_pla_p2s.gcode.3mf", tpl)
        work_3mf = inject_model_into_template(res.threemf_path, tpl, tmp_path / "working.3mf")
        assert sha256_file(res.threemf_path) == orig_sha  # Source stays immutable
        tm_work = load_mesh_file(work_3mf)
        assert tm_work.bounds[0] == pytest.approx([108.0, 113.0, 0.0], abs=1e-2)
        assert tm_work.bounds[1] == pytest.approx([148.0, 143.0, 12.0], abs=1e-2)

        # Opt-out translate_centered_to_plate=False leaves centered coordinates unchanged
        work_no_shift = inject_model_into_template(
            res.threemf_path,
            tpl,
            tmp_path / "working_no_shift.3mf",
            translate_centered_to_plate=False,
        )
        tm_ns = load_mesh_file(work_no_shift)
        assert tm_ns.bounds[0] == pytest.approx([-20.0, -15.0, 0.0], abs=1e-2)


# ---------------------------------------------------------------------------
# 2. P1 Multi-Part Composite OPC 3MF, Z-Band Swaps, Overrides & Safety Guard
# ---------------------------------------------------------------------------
class TestWriteBambu3MFAndCreasedNormals:
    """Verify composite multi-extruder 3MF, Z-band coloring, safety guard, and creased normals."""

    def test_write_bambu_3mf_composite_object_overrides_and_monolithic_interlock(
        self, tmp_path: Path
    ) -> None:
        base_box = trimesh.creation.box((30.0, 20.0, 4.0))
        base_box.apply_translation([0.0, 0.0, 2.0])
        top_box = trimesh.creation.box((16.0, 10.0, 2.0))
        top_box.apply_translation([0.0, 0.0, 5.0])

        # 1. Fail-closed: mixing PLA + PETG-CF inside a single monolithic ThreeMFObjectSpec raises
        mixed_obj = ThreeMFObjectSpec(
            name="illegal_monolithic_mix",
            parts=[
                ThreeMFPartSpec(
                    name="pla_base", mesh=base_box, extruder=1, material_id="pla_basic"
                ),
                ThreeMFPartSpec(name="cf_top", mesh=top_box, extruder=4, material_id="petg_cf"),
            ],
        )
        with pytest.raises(ValueError, match="incompatible materials"):
            write_bambu_3mf([mixed_obj], tmp_path / "illegal.3mf")

        # 2. Valid 2-extruder White PLA + Black PLA composite object + separate PbO group
        acc1 = trimesh.creation.box((12.0, 12.0, 6.0))
        acc1.apply_translation([-15.0, 60.0, 3.0])
        acc2 = trimesh.creation.box((12.0, 12.0, 6.0))
        acc2.apply_translation([15.0, 60.0, 3.0])

        overrides = {
            1: AmsSlotOverride(material_id="pla_basic", color_hex="#F8F9FA", color_name="White"),
            2: AmsSlotOverride(material_id="pla_basic", color_hex="#1F2937", color_name="Black"),
        }
        nameplate_obj = ThreeMFObjectSpec(
            name="nameplate_composite",
            parts=[
                ThreeMFPartSpec(name="base_white", mesh=base_box, extruder=1, color_hex="#F8F9FA"),
                ThreeMFPartSpec(name="relief_black", mesh=top_box, extruder=2, color_hex="#1F2937"),
            ],
            transform_mm=(0.0, -40.0, 0.0),
        )
        rear_group = ThreeMFObjectSpec(
            name="rear_black_accessories_group",
            parts=[
                ThreeMFPartSpec(name="hook_1", mesh=acc1, extruder=2, color_hex="#1F2937"),
                ThreeMFPartSpec(name="hook_2", mesh=acc2, extruder=2, color_hex="#1F2937"),
            ],
        )

        out_3mf = write_bambu_3mf(
            [nameplate_obj, rear_group],
            tmp_path / "composite.3mf",
            ams_overrides=overrides,
        )
        assert out_3mf.is_file()

        with zipfile.ZipFile(out_3mf, "r") as zf:
            names = set(zf.namelist())
            assert "3D/3dmodel.model" in names
            assert "3D/_rels/3dmodel.model.rels" in names
            assert "3D/Objects/object_1.model" in names
            assert "3D/Objects/object_2.model" in names
            assert "Metadata/model_settings.config" in names
            assert "Metadata/project_settings.config" in names

            ms_root = ET.fromstring(zf.read("Metadata/model_settings.config"))
            objs = ms_root.findall("object")
            assert len(objs) == 2
            np_parts = objs[0].findall("part")
            assert len(np_parts) == 2
            np_extruders = [
                m.attrib["value"]
                for p in np_parts
                for m in p.findall("metadata")
                if m.attrib.get("key") == "extruder"
            ]
            assert np_extruders == ["1", "2"]

            proj = json.loads(zf.read("Metadata/project_settings.config").decode("utf-8"))
            assert proj["filament_type"][:2] == ["PLA", "PLA"]
            assert proj["filament_colour"][:2] == ["#F8F9FA", "#1F2937"]

        # Loads cleanly via lib3mf with exact combined bounds
        loaded = load_mesh_file(out_3mf)
        assert loaded.bounds[0][1] == pytest.approx(-50.0, abs=1e-2)
        assert loaded.bounds[1][1] == pytest.approx(66.0, abs=1e-2)

        # Inject into template -> shifts centered OPC 3MF by (+128, +128, 0) & patches overrides
        tpl = tmp_path / "tpl.3mf"
        shutil.copy2(FIXTURES_SLICER_DIR / "normal_pla_p2s.gcode.3mf", tpl)
        work = inject_model_into_template(out_3mf, tpl, tmp_path / "work_comp.3mf")
        loaded_work = load_mesh_file(work)
        assert loaded_work.bounds[0][1] == pytest.approx(78.0, abs=1e-2)
        assert loaded_work.bounds[1][1] == pytest.approx(194.0, abs=1e-2)
        with zipfile.ZipFile(work, "r") as zw:
            wproj = json.loads(zw.read("Metadata/project_settings.config").decode("utf-8"))
            assert wproj["filament_type"][:2] == ["PLA", "PLA"]
            assert wproj["filament_colour"][:2] == ["#F8F9FA", "#1F2937"]

    def test_z_color_bands_split_3mf_and_paint_glb_vertex_colors(self, tmp_path: Path) -> None:
        tall_box = trimesh.creation.box((24.0, 24.0, 8.0))
        tall_box.apply_translation([0.0, 0.0, 4.0])
        bands = [
            ZColorBand(0.0, 4.0, slot=1, color_hex="#F8F9FA", material_id="pla_basic"),
            ZColorBand(4.0, 8.0, slot=2, color_hex="#1F2937", material_id="pla_basic"),
        ]
        overrides = {
            1: AmsSlotOverride(material_id="pla_basic", color_hex="#F8F9FA"),
            2: AmsSlotOverride(material_id="pla_basic", color_hex="#1F2937"),
        }
        res = export_mesh_iteration_artifacts(
            tall_box,
            tmp_path / "zband",
            material="pla_basic",
            z_color_swaps=bands,
            ams_overrides=overrides,
        )
        # 3MF has 1 composite object split into 2 Z-band sub-parts with extruders 1 & 2
        with zipfile.ZipFile(res.threemf_path, "r") as zf:
            ms = ET.fromstring(zf.read("Metadata/model_settings.config"))
            objs = ms.findall("object")
            assert len(objs) == 1
            parts = objs[0].findall("part")
            assert len(parts) == 2
            extruders = [
                m.attrib["value"]
                for p in parts
                for m in p.findall("metadata")
                if m.attrib.get("key") == "extruder"
            ]
            assert extruders == ["1", "2"]

        # GLB has COLOR_0 attribute populated
        glb_doc = read_glb_json(res.glb_path)
        prim_attrs = glb_doc["meshes"][0]["primitives"][0]["attributes"]
        assert "COLOR_0" in prim_attrs

    def test_creased_normals_preserve_sharp_cube_and_smooth_cylinder_wall(self) -> None:
        # 1. Cube: all 90-deg edges split -> every vertex normal is axis-aligned (|max comp| == 1)
        cube = trimesh.creation.box((20.0, 20.0, 20.0))
        cv, cn, cf = compute_creased_vertices_and_normals(
            cube.vertices, cube.faces, crease_angle_deg=35.0
        )
        assert len(cf) == len(cube.faces)
        assert len(cv) == 24  # 6 faces * 4 corners (exact sharp cube!)
        max_axis_alignment = np.max(np.abs(cn), axis=1)
        assert np.all(max_axis_alignment > 0.999)

        # 2. Cylinder: 64 radial segments (5.6 deg wall dihedral <= 35 deg, 90 deg cap edge > 35)
        cyl = trimesh.creation.cylinder(radius=10.0, height=20.0, sections=64)
        _yv, yn, yf = compute_creased_vertices_and_normals(
            cyl.vertices, cyl.faces, crease_angle_deg=35.0
        )
        assert len(yf) == len(cyl.faces)
        # Cap normals are strictly (0, 0, +-1); curved wall normals are horizontal (|nz| < 0.05)
        abs_nz = np.abs(yn[:, 2])
        is_cap = abs_nz > 0.999
        is_wall = abs_nz < 0.05
        assert np.all(is_cap | is_wall)
        assert np.any(is_cap) and np.any(is_wall)

    def test_brep_to_manifold_and_safe_edge_radius(self) -> None:
        cyl = bd.Cylinder(radius=12.5, height=10.0)
        mf = brep_to_manifold(cyl, linear_deflection=0.05, angular_deflection=0.1)
        assert isinstance(mf, manifold3d.Manifold)
        assert mf.status() == manifold3d.Error.NoError
        assert not mf.is_empty()
        expected_vol = math.pi * (12.5**2) * 10.0
        assert float(mf.volume()) == pytest.approx(expected_vol, rel=0.01)

        # safe_edge_radius returns radius on circular edges and None on linear edges without raising
        box = bd.Box(20.0, 20.0, 10.0)
        assert all(safe_edge_radius(e) is None for e in box.edges())
        circle_radii = [r for e in cyl.edges() if (r := safe_edge_radius(e)) is not None]
        assert len(circle_radii) >= 2
        assert all(r == pytest.approx(12.5, abs=1e-4) for r in circle_radii)

    @pytest.mark.live_bambu
    def test_live_bambu_studio_slices_composite_2color_opc_3mf(self, tmp_path: Path) -> None:
        """Live end-to-end verification with real BambuStudio CLI (no rc=250 / rc=156)."""
        bambu_cli = get_bambu_studio_cli_path()
        if not bambu_cli.is_file():
            pytest.skip("BambuStudio CLI unavailable (or disabled via HARNESS_BAMBU_STUDIO_CLI)")
        # Build a 2-extruder composite object centered at (0, 0)
        base = trimesh.creation.box((20.0, 20.0, 4.0))
        base.apply_translation([0.0, 0.0, 2.0])
        top = trimesh.creation.box((12.0, 12.0, 4.0))
        top.apply_translation([0.0, 0.0, 6.0])

        comp_3mf = write_bambu_3mf(
            [
                ThreeMFObjectSpec(
                    name="live_composite",
                    parts=[
                        ThreeMFPartSpec(name="base_white", mesh=base, extruder=1),
                        ThreeMFPartSpec(name="top_black", mesh=top, extruder=2),
                    ],
                )
            ],
            tmp_path / "model.3mf",
            ams_overrides={
                1: AmsSlotOverride(material_id="pla_basic", color_hex="#F8F9FA"),
                2: AmsSlotOverride(material_id="pla_basic", color_hex="#1F2937"),
            },
        )
        # Translate to Bambu [0, 256] plate frame without mutating source
        plate_3mf = tmp_path / "plate_input.3mf"
        shift = translate_3mf_to_plate_frame(comp_3mf, plate_3mf)
        assert shift == pytest.approx((128.0, 128.0, 0.0))

        # Locate bundled BBL P2S profiles and flatten minimally for live CLI test
        bbl_dir = bambu_cli.parent.parent / "Resources" / "profiles" / "BBL"
        if not bbl_dir.is_dir():
            pytest.skip("Bundled BBL profiles directory not found")

        def _flatten(path: Path) -> dict[str, object]:
            data: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
            inh = data.pop("inherits", None)
            if isinstance(inh, str) and inh:
                parent_p = path.parent / f"{inh}.json"
                if parent_p.is_file():
                    base_d = _flatten(parent_p)
                    base_d.update(data)
                    data = base_d
            data["from"] = "system"
            return data

        mach = _flatten(bbl_dir / "machine" / "Bambu Lab P2S 0.4 nozzle.json")
        proc = _flatten(bbl_dir / "process" / "0.20mm Standard @BBL P2S.json")
        fil1 = _flatten(bbl_dir / "filament" / "Bambu PLA Basic @BBL P2S.json")
        fil1["name"] = "Harness PLA White"
        fil1["filament_colour"] = ["#F8F9FA"]
        fil2 = _flatten(bbl_dir / "filament" / "Bambu PLA Basic @BBL P2S.json")
        fil2["name"] = "Harness PLA Black"
        fil2["filament_colour"] = ["#1F2937"]

        m_json = tmp_path / "mach.json"
        p_json = tmp_path / "proc.json"
        f1_json = tmp_path / "fil1.json"
        f2_json = tmp_path / "fil2.json"
        m_json.write_text(json.dumps(mach), encoding="utf-8")
        p_json.write_text(json.dumps(proc), encoding="utf-8")
        f1_json.write_text(json.dumps(fil1), encoding="utf-8")
        f2_json.write_text(json.dumps(fil2), encoding="utf-8")

        res = subprocess.run(
            [
                str(bambu_cli),
                "--slice",
                "0",
                "--arrange",
                "0",
                "--outputdir",
                str(tmp_path),
                "--load-settings",
                f"{m_json};{p_json}",
                "--load-filaments",
                f"{f1_json};{f2_json}",
                "--export-3mf",
                "live_sliced.gcode.3mf",
                str(plate_3mf),
            ],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
        sliced_path = tmp_path / "live_sliced.gcode.3mf"
        assert sliced_path.is_file()
        with zipfile.ZipFile(sliced_path, "r") as zs:
            si_xml = zs.read("Metadata/slice_info.config").decode("utf-8")
        si_root = ET.fromstring(si_xml)
        fil_ids = [el.attrib["id"] for el in si_root.findall(".//filament")]
        assert "1" in fil_ids and "2" in fil_ids


# ---------------------------------------------------------------------------
# 3. P1 build_bundle(), Custom GLB Preservation & cad_sandbox shared/ Helpers
# ---------------------------------------------------------------------------
class TestBundleWorkerAndSharedSandbox:
    """Verify build_bundle(), custom GLB non-clobber, center_xy kwargs, and shared/ AST guard."""

    def test_build_bundle_exports_primary_assembly_and_plates_with_custom_colors(
        self, tmp_path: Path
    ) -> None:
        proj_dir = tmp_path / "projects" / "2026-12-10-bundle-demo"
        v1 = proj_dir / "iterations" / "v001"
        v1.mkdir(parents=True)

        script = v1 / IterationFiles.MODEL_PY
        script.write_text(
            "import build123d as bd\n"
            "import trimesh\n"
            "from harness.cad_lib import IterationExportBundle, PlateSpec\n"
            "from harness.mesh import AmsSlotOverride, ThreeMFPartSpec\n\n"
            "def build_bundle(material='pla_basic'):\n"
            "    body = bd.Pos(40.0, 20.0, 0.0) * bd.Box(30.0, 20.0, 10.0,\n"
            "        align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))\n"
            "    body.label = 'white_body'\n"
            "    cap = trimesh.creation.box((16.0, 16.0, 6.0))\n"
            "    cap.apply_translation([0.0, 0.0, 3.0])\n"
            "    return IterationExportBundle(\n"
            "        primary_plate=PlateSpec(\n"
            "            name='plate_01_white_body',\n"
            "            objects=[body],\n"
            "            part_colors_hex=['#F8F9FA'],\n"
            "        ),\n"
            "        assembly=[\n"
            "            ThreeMFPartSpec(\n"
            "                name='body', mesh=body, extruder=1, color_hex='#F8F9FA'\n"
            "            ),\n"
            "            ThreeMFPartSpec(\n"
            "                name='cap', mesh=cap, extruder=2, color_hex='#1F2937'\n"
            "            ),\n"
            "        ],\n"
            "        plates=[\n"
            "            PlateSpec(\n"
            "                name='plate_01_white_body',\n"
            "                objects=[body],\n"
            "                part_colors_hex=['#F8F9FA'],\n"
            "            ),\n"
            "            PlateSpec(\n"
            "                name='plate_02_black_cap',\n"
            "                objects=[cap],\n"
            "                part_colors_hex=['#1F2937'],\n"
            "            ),\n"
            "        ],\n"
            "        ams_overrides={\n"
            "            1: AmsSlotOverride(material_id='pla_basic', color_hex='#F8F9FA'),\n"
            "            2: AmsSlotOverride(material_id='pla_basic', color_hex='#1F2937'),\n"
            "        },\n"
            "    )\n",
            encoding="utf-8",
        )
        assert validate_cad_script_ast(script.read_text(encoding="utf-8")) is None

        res = run_cad_subprocess(
            repo_root=tmp_path,
            proj_dir=proj_dir,
            iter_dir=v1,
            model_py=script,
            material="pla_basic",
            timeout_s=90,
        )
        assert res.ok is True, res.stderr
        assert res.runner_meta["has_assembly"] is True
        assert res.runner_meta["plates"] == ["plate_01_white_body", "plate_02_black_cap"]
        assert res.runner_meta["export_xy_shift_mm"] == pytest.approx([-40.0, -20.0], abs=1e-3)

        # Primary, assembly, and sub-plates all exist and primary is centered at (0, 0)
        assert (v1 / IterationFiles.MODEL_STEP).is_file()
        assert (v1 / IterationFiles.MODEL_3MF).is_file()
        assert (v1 / IterationFiles.PREVIEW_GLB).is_file()
        assert (v1 / "assembly.glb").is_file()
        assert (v1 / "assembly.stl").is_file()
        assert (v1 / "assembly.3mf").is_file()
        assert (v1 / "plates" / "plate_01_white_body" / "model.step").is_file()
        assert (v1 / "plates" / "plate_01_white_body" / "preview.glb").is_file()
        assert (v1 / "plates" / "plate_02_black_cap" / "model.3mf").is_file()
        assert (v1 / "plates" / "plate_02_black_cap" / "preview.glb").is_file()

        extras = read_glb_extras(v1 / IterationFiles.PREVIEW_GLB)
        assert extras.source_min_cad_mm == pytest.approx((-15.0, -10.0, 0.0), abs=1e-2)
        assert extras.source_max_cad_mm == pytest.approx((15.0, 10.0, 10.0), abs=1e-2)

    def test_worker_never_clobbers_custom_glb_and_honors_center_xy_and_colors(
        self, tmp_path: Path
    ) -> None:
        proj_dir = tmp_path / "projects" / "2026-12-10-custom-glb"
        v1 = proj_dir / "iterations" / "v001"
        v2 = proj_dir / "iterations" / "v002"
        v1.mkdir(parents=True)
        v2.mkdir(parents=True)

        # 1. Script writes custom preview.glb in __main__ AND defines build_part() -> GLB preserved!
        script1 = v1 / IterationFiles.MODEL_PY
        script1.write_text(
            "from pathlib import Path\n"
            "import build123d as bd\n"
            "from harness.cad_lib.export import normalize_glb, tessellate_brep_shape\n\n"
            "def build_part(material='pla_basic'):\n"
            "    return bd.Pos(30.0, 0.0, 0.0) * bd.Box(20.0, 20.0, 10.0)\n\n"
            "if __name__ == '__main__':\n"
            "    tess = tessellate_brep_shape(\n"
            "        bd.Box(20.0, 20.0, 10.0), part_colors_hex=['#112233']\n"
            "    )\n"
            "    normalize_glb((tess.vertices_cad_mm, tess.triangles), Path('preview.glb'),\n"
            "        normals_cad=tess.normals_cad, vertex_colors=tess.vertex_colors,\n"
            "        brep_faces=tess.brep_faces, generator='custom-2color-sentinel')\n",
            encoding="utf-8",
        )
        res1 = run_cad_subprocess(
            repo_root=tmp_path,
            proj_dir=proj_dir,
            iter_dir=v1,
            model_py=script1,
            material="pla_basic",
            timeout_s=90,
        )
        assert res1.ok is True, res1.stderr
        assert res1.runner_meta.get("preserved_custom_glb") is True
        glb_doc = read_glb_json(v1 / IterationFiles.PREVIEW_GLB)
        assert glb_doc["asset"]["generator"] == "custom-2color-sentinel"

        # 2. run_cad_subprocess center_xy=False + part_colors_hex forwarded via env
        script2 = v2 / IterationFiles.MODEL_PY
        script2.write_text(
            "import build123d as bd\n"
            "def build_part():\n"
            "    return bd.Pos(35.0, 15.0, 0.0) * bd.Box(10.0, 10.0, 8.0,\n"
            "        align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))\n",
            encoding="utf-8",
        )
        res2 = run_cad_subprocess(
            repo_root=tmp_path,
            proj_dir=proj_dir,
            iter_dir=v2,
            model_py=script2,
            material="pla_basic",
            center_xy=False,
            part_colors_hex=["#282D35"],
            timeout_s=90,
        )
        assert res2.ok is True, res2.stderr
        assert res2.runner_meta["export_xy_shift_mm"] == pytest.approx([0.0, 0.0], abs=1e-6)
        extras2 = read_glb_extras(v2 / IterationFiles.PREVIEW_GLB)
        assert extras2.source_min_cad_mm == pytest.approx((30.0, 10.0, 0.0), abs=1e-2)
        assert (
            "COLOR_0"
            in read_glb_json(v2 / IterationFiles.PREVIEW_GLB)["meshes"][0]["primitives"][0][
                "attributes"
            ]
        )

    def test_project_shared_helpers_pythonpath_and_strict_ast_rejection(
        self, tmp_path: Path
    ) -> None:
        assert is_allowed_cad_module("shared.parts") is True

        proj_dir = tmp_path / "projects" / "2026-12-10-shared"
        shared_dir = proj_dir / "shared"
        v1 = proj_dir / "iterations" / "v001"
        shared_dir.mkdir(parents=True)
        v1.mkdir(parents=True)

        # Safe shared helper module
        (shared_dir / "common_shapes.py").write_text(
            "import build123d as bd\n"
            "def make_block(w=18.0):\n"
            "    return bd.Box(\n"
            "        w, 12.0, 8.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)\n"
            "    )\n",
            encoding="utf-8",
        )
        ok_dir, ok_err = validate_project_shared_dir(proj_dir)
        assert ok_err is None and ok_dir == shared_dir.resolve()

        script = v1 / IterationFiles.MODEL_PY
        script.write_text(
            "from shared.common_shapes import make_block\n"
            "def build_part():\n"
            "    return make_block(22.0)\n",
            encoding="utf-8",
        )
        assert validate_cad_script_ast(script.read_text(encoding="utf-8")) is None

        res_ok = run_cad_subprocess(
            repo_root=tmp_path,
            proj_dir=proj_dir,
            iter_dir=v1,
            model_py=script,
            material="pla_basic",
            timeout_s=90,
        )
        assert res_ok.ok is True, res_ok.stderr
        assert res_ok.runner_meta["bbox_mm"] == pytest.approx([22.0, 12.0, 8.0], abs=0.1)

        # Adding an unsafe shared helper fails closed BEFORE worker runs!
        (shared_dir / "evil_helper.py").write_text("import os\nX = os.name\n", encoding="utf-8")
        _, bad_err = validate_project_shared_dir(proj_dir)
        assert bad_err is not None and "Forbidden import 'os'" in bad_err

        res_blocked = run_cad_subprocess(
            repo_root=tmp_path,
            proj_dir=proj_dir,
            iter_dir=v1,
            model_py=script,
            material="pla_basic",
            timeout_s=30,
        )
        assert res_blocked.ok is False
        assert "evil_helper.py" in res_blocked.stderr


# ---------------------------------------------------------------------------
# 4. P1/P2 cad_lib Mechanical & Plate Primitives (closures, mounts, plate)
# ---------------------------------------------------------------------------
class TestCadLibClosuresMountsAndPlate:
    """Verify B-Rep validity, support-free QA pass, and real P2S 72 mm PbO clearance."""

    def test_bayonet_cap_and_housing_cutters_valid_and_support_free_qa(
        self, tmp_path: Path
    ) -> None:
        # 1. Bayonet cap
        cap = bayonet_cap(
            bore_diameter_mm=40.0,
            cap_thickness_mm=4.0,
            n_lugs=3,
            lug_width_mm=5.0,
            lug_depth_mm=2.2,
            twist_deg=35.0,
            detent_height_mm=0.5,
            grip_flutes=12,
            material="pla_basic",
            fit="slip",
        )
        assert BRepCheck_Analyzer(cap.wrapped).IsValid()
        assert float(cap.bounding_box().min.Z) == pytest.approx(0.0, abs=1e-4)

        cap_exp = export_iteration_artifacts(cap, tmp_path / "bayonet_cap")
        qa_cap = run_geometry_qa(
            cap_exp.threemf_path,
            step_path=cap_exp.step_path,
            material="pla_basic",
            render_footprint=False,
        )
        assert qa_cap.ok is True, qa_cap.findings
        assert qa_cap.walls is not None and qa_cap.walls.hard_fail_count == 0
        assert qa_cap.overhangs is not None and qa_cap.overhangs.high_risk_area_mm2 < 2.0

        # 2. Bayonet housing cutters subtracted from a solid cylindrical boss (mouth at Z=20)
        housing_cut = bayonet_housing_cutters(
            bore_diameter_mm=40.0,
            wall_thickness_mm=5.5,
            n_lugs=3,
            lug_width_mm=5.0,
            lug_depth_mm=2.2,
            twist_deg=35.0,
            roof_angle_deg=43.0,
            material="pla_basic",
            fit="slip",
        )
        assert isinstance(housing_cut, BayonetHousingGeometry)
        assert len(housing_cut.entry_slots) == 3
        assert len(housing_cut.locking_tracks) == 3
        assert len(housing_cut.detent_dimples) == 3

        boss_h = 20.0
        with bd.BuildPart() as bp_housing:
            bd.Cylinder(
                radius=25.5,
                height=boss_h,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
            )
            bd.Cylinder(
                radius=20.0,
                height=boss_h + 1.0,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                mode=bd.Mode.SUBTRACT,
            )
            bd.insert(bd.Pos(0.0, 0.0, boss_h) * housing_cut.combined, mode=bd.Mode.SUBTRACT)
        housing_part = bp_housing.part
        assert housing_part is not None
        assert BRepCheck_Analyzer(housing_part.wrapped).IsValid()

        h_exp = export_iteration_artifacts(housing_part, tmp_path / "bayonet_housing")
        qa_h = run_geometry_qa(
            h_exp.threemf_path,
            step_path=h_exp.step_path,
            material="pla_basic",
            render_footprint=False,
        )
        assert qa_h.ok is True, qa_h.findings
        assert qa_h.walls is not None and qa_h.walls.hard_fail_count == 0
        assert qa_h.overhangs is not None and qa_h.overhangs.high_risk_area_mm2 < 2.0

        # Guardrail: rejects wall too thin for lug_depth_mm
        with pytest.raises(ValueError, match="remaining wall"):
            bayonet_housing_cutters(bore_diameter_mm=40.0, wall_thickness_mm=2.5, lug_depth_mm=2.2)

    def test_cantilever_snap_fit_catch_pairs_with_beam(self, tmp_path: Path) -> None:
        beam = cantilever_snap_fit(
            length_mm=14.0,
            base_thickness_mm=2.0,
            tip_thickness_mm=1.0,
            width_mm=6.0,
            hook_overhang_mm=1.2,
            material="pla_basic",
        )
        catch = cantilever_snap_fit_catch(
            beam_width_mm=6.0,
            undercut_mm=1.2,
            entry_angle_deg=35.0,
            retention_angle_deg=60.0,
            material="pla_basic",
        )
        assert BRepCheck_Analyzer(catch.wrapped).IsValid()
        bb_c = catch.bounding_box()
        assert float(bb_c.min.Z) == pytest.approx(0.0, abs=1e-4)
        assert float(bb_c.size.Z) > float(beam.part.bounding_box().size.Z)

        exp = export_iteration_artifacts(catch, tmp_path / "snap_catch")
        qa = run_geometry_qa(exp.threemf_path, step_path=exp.step_path, render_footprint=False)
        assert qa.ok is True
        assert qa.overhangs is not None and qa.overhangs.max_overhang_angle_deg < 1.0

    def test_keyhole_mount_teardrop_bore_and_gothic_vault_support_free(
        self, tmp_path: Path
    ) -> None:
        # 1. Blind keyhole mount cutter subtracted from a solid mounting block -> 0 overhang fails
        kh = keyhole_mount_cutter(
            head_diameter_mm=8.5,
            shaft_diameter_mm=4.5,
            head_thickness_mm=3.5,
            slot_travel_mm=8.0,
            back_wall_mm=2.4,
            blind=True,
            roof_angle_deg=43.0,
        )
        assert BRepCheck_Analyzer(kh.wrapped).IsValid()
        with bd.BuildPart() as bp_block:
            with bd.Locations((0.0, 4.0, 0.0)):
                bd.Box(24.0, 30.0, 18.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
            bd.insert(kh, mode=bd.Mode.SUBTRACT)
        kh_block = bp_block.part
        assert kh_block is not None and BRepCheck_Analyzer(kh_block.wrapped).IsValid()
        kh_exp = export_iteration_artifacts(kh_block, tmp_path / "keyhole_block")
        qa_kh = run_geometry_qa(
            kh_exp.threemf_path, step_path=kh_exp.step_path, render_footprint=False
        )
        assert qa_kh.ok is True, qa_kh.findings
        assert qa_kh.status == "pass"
        assert qa_kh.findings == []
        assert qa_kh.max_bridge_span_mm == pytest.approx(0.0, abs=1e-3)
        assert qa_kh.overhangs is not None and qa_kh.overhangs.high_risk_area_mm2 < 1.0

        # 2. Teardrop bore along X and Y: apex strictly in +Z, support-free when cut through block
        for axis in ("X", "Y"):
            td_cut = teardrop_bore(diameter_mm=10.0, length_mm=22.0, apex_angle_deg=43.0, axis=axis)
            assert BRepCheck_Analyzer(td_cut.wrapped).IsValid()
            bb = td_cut.bounding_box()
            expected_apex_z = 5.0 / math.sin(math.radians(43.0))
            assert float(bb.max.Z) == pytest.approx(expected_apex_z, abs=0.05)

        with bd.BuildPart() as bp_td:
            bd.Box(20.0, 20.0, 20.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
            bd.insert(
                bd.Pos(0.0, 0.0, 9.0) * teardrop_bore(8.0, 24.0, apex_angle_deg=43.0, axis="X"),
                mode=bd.Mode.SUBTRACT,
            )
        td_exp = export_iteration_artifacts(bp_td.part, tmp_path / "teardrop_block")
        qa_td = run_geometry_qa(
            td_exp.threemf_path, step_path=td_exp.step_path, render_footprint=False
        )
        assert qa_td.ok is True, qa_td.findings
        assert qa_td.overhangs is not None and qa_td.overhangs.high_risk_area_mm2 == pytest.approx(
            0.0, abs=1e-3
        )

        # 3. Gothic vault profile face
        vault_face = gothic_vault_profile(width_mm=40.0, straight_height_mm=12.0, overhang_deg=43.0)
        assert BRepCheck_Analyzer(vault_face.wrapped).IsValid()
        vbb = vault_face.bounding_box()
        assert float(vbb.size.X) == pytest.approx(40.0, abs=1e-3)
        assert float(vbb.min.Y) == pytest.approx(0.0, abs=1e-3)
        assert float(vbb.max.Y) == pytest.approx(
            12.0 + 20.0 / math.sin(math.radians(43.0)), abs=0.05
        )

    def test_validate_print_by_object_clearance_and_pack_plate_2d(self) -> None:
        # 1. 50 mm gap rejected (< P2S 72 mm extruder radius), 75 mm gap accepted!
        pair_50 = [
            PlatePartInput(
                name="obj_a", size_xy_mm=(30.0, 30.0), height_mm=20.0, center_xy_mm=(-40.0, 0.0)
            ),
            PlatePartInput(
                name="obj_b", size_xy_mm=(30.0, 30.0), height_mm=20.0, center_xy_mm=(40.0, 0.0)
            ),
        ]
        # Gap = (40 - 15) - (-40 + 15) = 25 - (-25) = 50 mm
        chk_50 = validate_print_by_object_clearance(pair_50)
        assert chk_50.ok is False
        assert len(chk_50.collisions) == 1
        assert chk_50.collisions[0].actual_gap_mm == pytest.approx(50.0, abs=0.1)
        assert chk_50.collisions[0].required_clearance_mm == pytest.approx(72.0)

        pair_75 = [
            PlatePartInput(
                name="obj_a", size_xy_mm=(30.0, 30.0), height_mm=20.0, center_xy_mm=(-52.5, 0.0)
            ),
            PlatePartInput(
                name="obj_b", size_xy_mm=(30.0, 30.0), height_mm=20.0, center_xy_mm=(52.5, 0.0)
            ),
        ]
        # Gap = 75.0 mm >= 72.0 mm
        chk_75 = validate_print_by_object_clearance(pair_75)
        assert chk_75.ok is True
        assert chk_75.collisions == []

        # 2. Gantry rod check: two tall objects (> 32.5 mm) sharing Y fail even with 80 mm X gap!
        tall_side_by_side = [
            PlatePartInput(
                name="tall_1", size_xy_mm=(25.0, 25.0), height_mm=45.0, center_xy_mm=(-55.0, 0.0)
            ),
            PlatePartInput(
                name="tall_2", size_xy_mm=(25.0, 25.0), height_mm=50.0, center_xy_mm=(55.0, 0.0)
            ),
        ]
        chk_rod = validate_print_by_object_clearance(tall_side_by_side)
        assert chk_rod.ok is False
        assert any("height_to_rod_mm" in c.reason for c in chk_rod.collisions)

        # 3. Cutter exclusion zone detection at front-left [-128..-110] x [-128..-100]
        cutter_hit = [
            PlatePartInput(
                name="corner_part",
                size_xy_mm=(20.0, 20.0),
                height_mm=10.0,
                center_xy_mm=(-115.0, -110.0),
            ),
        ]
        chk_cut = validate_print_by_object_clearance(cutter_hit)
        assert chk_cut.ok is False
        assert chk_cut.intersects_cutter_zone == ["corner_part"]

        # 4. pack_plate_2d: centers layout on (0,0), avoids cutter zone, zero overlaps
        parts = [
            PlatePartInput(
                name="plate_body", size_xy_mm=(160.0, 40.0), height_mm=12.0, color_key="white"
            ),
            PlatePartInput(
                name="hook_1", size_xy_mm=(50.0, 24.0), height_mm=16.0, color_key="black"
            ),
            PlatePartInput(
                name="hook_2", size_xy_mm=(50.0, 24.0), height_mm=16.0, color_key="black"
            ),
            PlatePartInput(name="cap", size_xy_mm=(48.0, 48.0), height_mm=14.0, color_key="black"),
        ]
        placed_layer = pack_plate_2d(parts, margin_mm=6.0, mode="by_layer")
        assert len(placed_layer) == 4
        assert all(isinstance(p, PlacedPart) for p in placed_layer)
        all_min_x = min(p.bbox_xy_mm[0] for p in placed_layer)
        all_max_x = max(p.bbox_xy_mm[2] for p in placed_layer)
        all_min_y = min(p.bbox_xy_mm[1] for p in placed_layer)
        all_max_y = max(p.bbox_xy_mm[3] for p in placed_layer)
        assert 0.5 * (all_min_x + all_max_x) == pytest.approx(0.0, abs=1.0)
        assert 0.5 * (all_min_y + all_max_y) == pytest.approx(0.0, abs=1.0)
        assert all_min_x >= -122.6 and all_max_x <= 122.6
        assert all_min_y >= -122.6 and all_max_y <= 122.6

        # 5. pack_plate_2d mode="by_object": auto-groups black accessories & enforces >= 72 mm gap!
        placed_pbo = pack_plate_2d(parts, margin_mm=6.0, mode="by_object")
        assert len(placed_pbo) == 4
        white_parts = [p for p in placed_pbo if p.color_key == "white"]
        black_parts = [p for p in placed_pbo if p.color_key == "black"]
        assert len({p.group_id for p in black_parts}) == 1
        # Compute group envelope gap between white group and black group -> must be >= 72.0 mm!
        w_env = PlatePartInput(
            name="white_group",
            size_xy_mm=(
                max(p.bbox_xy_mm[2] for p in white_parts)
                - min(p.bbox_xy_mm[0] for p in white_parts),
                max(p.bbox_xy_mm[3] for p in white_parts)
                - min(p.bbox_xy_mm[1] for p in white_parts),
            ),
            center_xy_mm=(
                0.5
                * (
                    min(p.bbox_xy_mm[0] for p in white_parts)
                    + max(p.bbox_xy_mm[2] for p in white_parts)
                ),
                0.5
                * (
                    min(p.bbox_xy_mm[1] for p in white_parts)
                    + max(p.bbox_xy_mm[3] for p in white_parts)
                ),
            ),
            height_mm=max(p.height_mm for p in white_parts),
        )
        b_env = PlatePartInput(
            name="black_group",
            size_xy_mm=(
                max(p.bbox_xy_mm[2] for p in black_parts)
                - min(p.bbox_xy_mm[0] for p in black_parts),
                max(p.bbox_xy_mm[3] for p in black_parts)
                - min(p.bbox_xy_mm[1] for p in black_parts),
            ),
            center_xy_mm=(
                0.5
                * (
                    min(p.bbox_xy_mm[0] for p in black_parts)
                    + max(p.bbox_xy_mm[2] for p in black_parts)
                ),
                0.5
                * (
                    min(p.bbox_xy_mm[1] for p in black_parts)
                    + max(p.bbox_xy_mm[3] for p in black_parts)
                ),
            ),
            height_mm=max(p.height_mm for p in black_parts),
        )
        pbo_verify = validate_print_by_object_clearance([w_env, b_env])
        assert pbo_verify.ok is True, pbo_verify.collisions

"""Regression tests for MCP/CAD staging, boolean_merge, evidence tool, schemas, and breaker."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import manifold3d
import pytest
import trimesh

from harness.cad_sandbox import run_cad_subprocess, validate_cad_script_ast
from harness.cad_subprocess_worker import _invoke_builder_fn
from harness.config import IterationFiles, ProjectFiles
from harness.contracts import IterationParams, ProjectPhase
from harness.mcp import tools_cad_qa, tools_project
from harness.mcp.runtime import (
    APP_ONLY_TOOL_NAMES,
    MODEL_VISIBLE_TOOL_NAMES,
    check_server_staleness,
)
from harness.mcp_server import create_mcp_server
from harness.mesh import boolean_merge_with_interfaces, manifold_to_trimesh
from harness.printer.p2s_adapter import MockP2SAdapter
from harness.project import (
    create_project,
    load_project_state,
    lock_iteration,
    read_ledger,
    sha256_file,
)
from harness.render.render_pack import RENDER_SHEET_NAMES, SHEET5_TARGETED_SLICES
from tests.factories import mcp_session, setup_isolated_workspace, write_dummy_studio_html


def _make_server(tmp_path: Path) -> tuple[Path, Any]:
    repo = setup_isolated_workspace(tmp_path)
    html = write_dummy_studio_html(repo / "studio" / "dist" / "index.html")
    srv = create_mcp_server(
        repo_root=repo,
        adapter=MockP2SAdapter(),
        studio_html_path=html,
    )
    return repo, srv


# ---------------------------------------------------------------------------
# Task 1: build_cad_iteration staging, rebuild invalidation, inspect.signature
# ---------------------------------------------------------------------------
def test_invoke_builder_fn_uses_inspect_signature_and_propagates_type_error() -> None:
    seen: list[str] = []

    def with_material(material: str = "pla_basic") -> str:
        seen.append(material)
        return f"ok:{material}"

    def no_args() -> str:
        seen.append("none")
        return "ok:none"

    def kw_only(*, material: str) -> str:
        return f"kw:{material}"

    def var_kwargs(**kwargs: Any) -> str:
        return f"var:{kwargs['material']}"

    def broken_type_error(material: str = "pla_basic") -> Any:
        _ = material
        return 1 + "boom"  # type: ignore[operator]

    assert _invoke_builder_fn(with_material, material="petg_cf") == "ok:petg_cf"
    assert _invoke_builder_fn(no_args, material="petg_cf") == "ok:none"
    assert _invoke_builder_fn(kw_only, material="pla_basic") == "kw:pla_basic"
    assert _invoke_builder_fn(var_kwargs, material="tpu") == "var:tpu"
    assert seen == ["petg_cf", "none"]

    # Genuine TypeError inside user CAD code MUST propagate directly (never swallowed)
    with pytest.raises(TypeError, match="unsupported operand"):
        _invoke_builder_fn(broken_type_error, material="pla_basic")


def test_build_cad_iteration_staged_rebuild_preserves_on_failure_and_invalidates_on_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_CLI", str(tmp_path / "NoBambuStudio"))
    repo, srv = _make_server(tmp_path)
    with srv:
        proj_dir = create_project(
            slug="staged-rebuild",
            goal="Verify staged CAD rebuilds and invalidation",
            repo_root=repo,
            date_str="2026-12-09",
        )
        pid = proj_dir.name

        # 1. Initial build (v001): 20x20x10 PLA Basic box with params
        script_v1 = (
            "import build123d as bd\n"
            "def build_part(material='pla_basic'):\n"
            "    return bd.Box(20.0, 20.0, 10.0)\n"
        )
        r_v1 = tools_cad_qa.handle_build_cad_iteration(
            srv,
            pid,
            script_code=script_v1,
            material="pla_basic",
            summary="Initial 20mm cube",
            parameters={"width_mm": 20.0, "height_mm": 10.0},
        )
        assert not r_v1.isError and r_v1.structuredContent is not None
        assert r_v1.structuredContent["iteration"] == "v001"
        v1_dir = proj_dir / ProjectFiles.ITERATIONS_DIR / "v001"
        assert (v1_dir / IterationFiles.MODEL_STEP).is_file()

        # Run Tier 1 QA, Tier 2 slicer QA (slicer_unavailable), Render Pack, and fake review.json
        r_qa = tools_cad_qa.handle_run_geometry_qa(srv, pid, "v001")
        assert not r_qa.isError and r_qa.structuredContent is not None
        assert r_qa.structuredContent["ok"] is True

        r_slice = tools_cad_qa.handle_run_slicer_qa(srv, pid, "v001")
        assert not r_slice.isError

        r_rp = tools_cad_qa.handle_generate_render_pack(srv, pid, "v001", backend="python")
        assert not r_rp.isError

        (v1_dir / IterationFiles.PLATE_GCODE_3MF).write_bytes(b"stale-plate")
        (v1_dir / IterationFiles.REVIEW_JSON).write_text('{"stale": true}\n', encoding="utf-8")

        orig_model_py = (v1_dir / IterationFiles.MODEL_PY).read_text(encoding="utf-8")
        orig_3mf_sha = sha256_file(v1_dir / IterationFiles.MODEL_3MF)
        orig_glb_sha = sha256_file(v1_dir / IterationFiles.PREVIEW_GLB)
        orig_qa_sha = sha256_file(v1_dir / IterationFiles.QA_GEOMETRY)
        orig_params_text = (v1_dir / IterationFiles.PARAMS_JSON).read_text(encoding="utf-8")

        # 2. Failed rebuild with genuine TypeError inside build_part() MUST NOT corrupt v001!
        broken_script = (
            "import build123d as bd\n"
            "def build_part(material='pla_basic'):\n"
            "    bad = 1 + 'not-a-number'\n"
            "    return bd.Box(bad, 20.0, 10.0)\n"
        )
        r_broken = tools_cad_qa.handle_build_cad_iteration(
            srv,
            pid,
            iteration="v001",
            script_code=broken_script,
            material="petg_cf",
            summary="Should not commit",
            parameters={"width_mm": 99.0},
        )
        assert r_broken.isError and r_broken.structuredContent is not None
        assert r_broken.structuredContent["error"] == "cad_build_failed"
        assert "TypeError" in r_broken.structuredContent["stderr_tail"]
        assert "unsupported operand" in r_broken.structuredContent["stderr_tail"]

        # Existing v001 model.py, artifacts, params.json, QA, renders, and state.json untouched!
        assert (v1_dir / IterationFiles.MODEL_PY).read_text(encoding="utf-8") == orig_model_py
        assert sha256_file(v1_dir / IterationFiles.MODEL_3MF) == orig_3mf_sha
        assert sha256_file(v1_dir / IterationFiles.PREVIEW_GLB) == orig_glb_sha
        assert sha256_file(v1_dir / IterationFiles.QA_GEOMETRY) == orig_qa_sha
        assert (v1_dir / IterationFiles.PARAMS_JSON).read_text(encoding="utf-8") == orig_params_text
        assert (v1_dir / IterationFiles.REVIEW_JSON).is_file()
        assert (v1_dir / IterationFiles.RENDERS_DIR / IterationFiles.SHEET1_ISO).is_file()
        ref_before = load_project_state(proj_dir).iterations[0]
        assert ref_before.qa_geometry_ok is True
        assert ref_before.material == "pla_basic"

        # 3. Successful rebuild of v001 with NEW dimensions & manifold mesh (no STEP):
        #    MUST run build_part() (no stale bypass), update artifacts + params.json,
        #    delete stale model.step + QA + renders + review, and reset state.json flags!
        # Also place a read-only sibling file (simulating topopt_organic.stl) to verify read access.
        (v1_dir / "topopt_organic.stl").write_bytes(
            bytes(trimesh.creation.box((10.0, 10.0, 10.0)).export(file_type="stl"))
        )
        script_v1_rebuilt = (
            "from pathlib import Path\n"
            "import manifold3d\n"
            "def build_part(material='petg_cf'):\n"
            "    assert Path('topopt_organic.stl').is_file()\n"
            "    return manifold3d.Manifold.cube((40.0, 24.0, 15.0))\n"
        )
        r_rebuilt = tools_cad_qa.handle_build_cad_iteration(
            srv,
            pid,
            iteration="v001",
            script_code=script_v1_rebuilt,
            material="petg_cf",
            part_materials=["petg_cf"],
            summary="Rebuilt 40x24x15 PETG-CF manifold",
            parameters={"width_mm": 40.0, "depth_mm": 24.0, "height_mm": 15.0},
        )
        assert not r_rebuilt.isError and r_rebuilt.structuredContent is not None
        sc = r_rebuilt.structuredContent
        assert sc["rebuild"] is True
        assert sc["bbox_mm"] == pytest.approx([40.0, 24.0, 15.0], abs=0.1)
        assert sha256_file(v1_dir / IterationFiles.MODEL_3MF) != orig_3mf_sha
        assert sha256_file(v1_dir / IterationFiles.PREVIEW_GLB) != orig_glb_sha
        assert (v1_dir / IterationFiles.MODEL_PY).read_text(encoding="utf-8") == script_v1_rebuilt
        # Stale STEP from previous B-Rep build is removed cleanly
        assert not (v1_dir / IterationFiles.MODEL_STEP).exists()
        # Sibling topopt input stays intact
        assert (v1_dir / "topopt_organic.stl").is_file()

        # Refreshed params.json reflects rebuilt parameters, material, summary, part_materials
        params_after = IterationParams.model_validate_json(
            (v1_dir / IterationFiles.PARAMS_JSON).read_text(encoding="utf-8")
        )
        assert params_after.material == "petg_cf"
        assert params_after.part_materials == ["petg_cf"]
        assert params_after.notes == "Rebuilt 40x24x15 PETG-CF manifold"
        assert params_after.parameters == {
            "width_mm": 40.0,
            "depth_mm": 24.0,
            "height_mm": 15.0,
        }

        # Stale QA, slice, plate, renders/*, and review.json are ALL invalidated
        assert not (v1_dir / IterationFiles.QA_GEOMETRY).exists()
        assert not (v1_dir / IterationFiles.QA_SLICE).exists()
        assert not (v1_dir / IterationFiles.PLATE_GCODE_3MF).exists()
        assert not (v1_dir / IterationFiles.REVIEW_JSON).exists()
        renders_dir = v1_dir / IterationFiles.RENDERS_DIR
        assert renders_dir.is_dir()
        assert list(renders_dir.iterdir()) == []

        # state.json flags reset cleanly
        ref_after = load_project_state(proj_dir).iterations[0]
        assert ref_after.qa_geometry_ok is None
        assert ref_after.qa_slice_ok is None
        assert ref_after.review_verdict is None
        assert ref_after.material == "petg_cf"
        assert ref_after.summary == "Rebuilt 40x24x15 PETG-CF manifold"
        assert ref_after.model_sha256 == sha256_file(v1_dir / IterationFiles.MODEL_3MF)


def test_direct_cad_subprocess_worker_rebuilds_even_when_old_artifacts_exist(
    tmp_path: Path,
) -> None:
    proj_dir = tmp_path / "projects" / "2026-12-09-direct-rebuild"
    v1_dir = proj_dir / "iterations" / "v001"
    v1_dir.mkdir(parents=True)
    model_py = v1_dir / IterationFiles.MODEL_PY

    # First build: 12x12x12 cube
    model_py.write_text(
        "import manifold3d\ndef build_part():\n    return manifold3d.Manifold.cube((12, 12, 12))\n",
        encoding="utf-8",
    )
    res1 = run_cad_subprocess(
        repo_root=tmp_path,
        proj_dir=proj_dir,
        iter_dir=v1_dir,
        model_py=model_py,
        material="pla_basic",
        timeout_s=60,
    )
    assert res1.ok is True, res1.stderr
    assert res1.runner_meta["bbox_mm"] == pytest.approx([12.0, 12.0, 12.0], abs=0.1)
    sha1 = sha256_file(v1_dir / IterationFiles.MODEL_3MF)

    # Second build directly in same v1_dir with updated dimensions: MUST NOT skip build_part()!
    model_py.write_text(
        "import manifold3d\ndef build_part():\n    return manifold3d.Manifold.cube((30, 18, 8))\n",
        encoding="utf-8",
    )
    res2 = run_cad_subprocess(
        repo_root=tmp_path,
        proj_dir=proj_dir,
        iter_dir=v1_dir,
        model_py=model_py,
        material="pla_basic",
        timeout_s=60,
    )
    assert res2.ok is True, res2.stderr
    assert res2.runner_meta["bbox_mm"] == pytest.approx([30.0, 18.0, 8.0], abs=0.1)
    assert sha256_file(v1_dir / IterationFiles.MODEL_3MF) != sha1


# ---------------------------------------------------------------------------
# Task 2: harness.mesh.boolean_merge_with_interfaces purity & CAD sandbox
# ---------------------------------------------------------------------------
def test_harness_mesh_boolean_merge_has_zero_heavy_imports_and_exact_behavior() -> None:
    # 1. Fresh subprocess check: zero scipy/pyamg/mcubes/trimesh/PIL/OCP/build123d loaded
    probe = (
        "import json, sys\n"
        "import manifold3d\n"
        "from harness.mesh import boolean_merge_with_interfaces\n"
        "base = manifold3d.Manifold.cube((20.0, 20.0, 12.0), center=False)\n"
        "boss = manifold3d.Manifold.cube((6.0, 6.0, 8.0), center=False)"
        ".translate((7.0, 7.0, -2.0))\n"
        "hole = manifold3d.Manifold.cylinder(height=20.0, radius_low=2.0, circular_segments=24)"
        ".translate((10.0, 10.0, -4.0))\n"
        "res = boolean_merge_with_interfaces(base, keep_in_meshes=[boss], keep_out_meshes=[hole])\n"
        "heavy = [m for m in ('scipy','pyamg','mcubes','trimesh','PIL','OCP','build123d') "
        "if m in sys.modules]\n"
        "print(json.dumps({'heavy': heavy, 'bb': list(res.bounding_box()), 'vol': res.volume()}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    data = json.loads(proc.stdout.strip())
    assert data["heavy"] == []
    assert data["bb"][2] == pytest.approx(0.0, abs=1e-4)
    assert data["bb"][5] == pytest.approx(12.0, abs=1e-4)
    assert data["vol"] > 4500.0

    # 2. Also handles Trimesh inputs transparently
    base_tm = trimesh.creation.box(extents=(20.0, 20.0, 10.0))
    cut_cyl = manifold3d.Manifold.cylinder(height=20.0, radius_low=3.0, circular_segments=24)
    cut_cyl = cut_cyl.translate((0.0, 0.0, -10.0))
    merged = boolean_merge_with_interfaces(
        base_tm,
        keep_out_meshes=[cut_cyl],
        seat_on_bed=True,
        trim_sub_zero=False,
    )
    assert merged.status() == manifold3d.Error.NoError
    assert merged.bounding_box()[2] == pytest.approx(0.0, abs=1e-4)
    assert manifold_to_trimesh(merged).is_watertight


def test_cad_sandbox_allows_from_harness_mesh_import_boolean_merge(tmp_path: Path) -> None:
    script = (
        "import manifold3d\n"
        "from harness.mesh import boolean_merge_with_interfaces\n"
        "def build_part(material='pla_basic'):\n"
        "    body = manifold3d.Manifold.cube((24.0, 24.0, 10.0), center=False)\n"
        "    hole = manifold3d.Manifold.cylinder(height=16.0, radius_low=3.0, circular_segments=24)"
        ".translate((12.0, 12.0, -2.0))\n"
        "    return boolean_merge_with_interfaces(body, keep_out_meshes=[hole])\n"
    )
    assert validate_cad_script_ast(script) is None

    repo, srv = _make_server(tmp_path)
    with srv:
        proj_dir = create_project(
            slug="hybrid-bool",
            goal="Hybrid manifold boolean merge inside CAD sandbox",
            repo_root=repo,
            date_str="2026-12-09",
        )
        res = tools_cad_qa.handle_build_cad_iteration(
            srv, proj_dir.name, script_code=script, material="pla_basic"
        )
        assert not res.isError and res.structuredContent is not None
        assert res.structuredContent["bbox_mm"] == pytest.approx([24.0, 24.0, 10.0], abs=0.1)


# ---------------------------------------------------------------------------
# Task 3 & 4: get_iteration_evidence, wire schemas, extra_slices, brief.md
# ---------------------------------------------------------------------------
async def test_mcp_wire_schemas_evidence_tool_extra_slices_and_original_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_CLI", str(tmp_path / "NoBambuStudio"))
    repo, srv = _make_server(tmp_path)

    assert len(MODEL_VISIBLE_TOOL_NAMES) == 21
    assert len(APP_ONLY_TOOL_NAMES) == 15
    assert "get_iteration_evidence" in MODEL_VISIBLE_TOOL_NAMES
    assert "run_structural_fea" in MODEL_VISIBLE_TOOL_NAMES
    assert "search_cad_library" in MODEL_VISIBLE_TOOL_NAMES
    assert "get_cad_component" in MODEL_VISIBLE_TOOL_NAMES
    assert "search_workshop_memory" in MODEL_VISIBLE_TOOL_NAMES
    assert "app_pause_print" in APP_ONLY_TOOL_NAMES
    assert "app_waive_tier3_review" in APP_ONLY_TOOL_NAMES

    with srv:
        async with mcp_session(srv) as session:
            await session.initialize()
            tools_res = await session.list_tools()
            dumped = tools_res.model_dump(mode="json", by_alias=True, exclude_none=True)
            by_name: dict[str, dict[str, Any]] = {t["name"]: t for t in dumped["tools"]}
            assert len(by_name) == 36

            # Wire schema checks: enums & compact nested models visible to LLM
            cp_props = by_name["create_project"]["inputSchema"]["properties"]
            assert cp_props["track"]["enum"] == [
                "parametric_cad",
                "organic_sculpt",
                "hybrid_assembly",
            ]
            assert cp_props["tier"]["enum"] == ["T1_express", "T2_studio"]
            assert "original_request" in cp_props

            ld_schema = by_name["log_decision"]["inputSchema"]
            assert "dfam" in ld_schema["properties"]["category"]["enum"]
            assert "CameraFocusTarget" in ld_schema.get("$defs", {})

            bc_tool = by_name["build_cad_iteration"]
            bc_props = bc_tool["inputSchema"]["properties"]
            material = bc_props["material"]
            assert material["default"] is None
            assert material["anyOf"][0]["enum"] == ["pla_basic", "petg_cf", "pla_plus", "tpu"]
            assert {"type": "null"} in material["anyOf"]
            assert "params.json" in bc_props["parameters"]["description"]
            assert "manifold3d.Manifold" in bc_props["script_code"]["description"]
            assert bc_props["run_qa"]["type"] == "boolean"
            for name in ("run_geometry_qa", "run_slicer_qa"):
                qa_props = by_name[name]["inputSchema"]["properties"]
                assert qa_props["view_id"]["default"] == "default"
                assert "expected_revision" in qa_props
            assert bc_props["render_on_pass"]["enum"] == ["never", "python", "auto"]
            assert "run_qa=True" in bc_tool["description"]
            assert "render_on_pass='python'" in bc_tool["description"]

            rp_schema = by_name["generate_render_pack"]["inputSchema"]
            assert "ExtraSliceSpec" in rp_schema.get("$defs", {})
            assert "extra_slices" in rp_schema["properties"]
            assert rp_schema["properties"]["backend"]["enum"] == ["auto", "playwright", "python"]
            assert rp_schema["properties"]["slices_only"]["type"] == "boolean"

            lcr_schema = by_name["log_critic_review"]["inputSchema"]
            assert lcr_schema["properties"]["verdict"]["enum"] == ["PASS", "CONCERNS", "FAIL"]
            assert "ReviewEvidenceInput" in lcr_schema.get("$defs", {})
            assert "VqaCheckItem" in lcr_schema.get("$defs", {})

            pp_props = by_name["pause_print"]["inputSchema"]["properties"]
            assert "human_requested" not in pp_props
            ek_anyof = pp_props["evidence_kind"]["anyOf"]
            assert any(
                item.get("enum") == ["visual", "hms_critical", "thermal"] for item in ek_anyof
            )

            # Task 4: create_project populates immutable ## Original User Request + provenance tags
            raw_req = "Make a 30x20x12 mm desk cable block with a 6 mm center slot."
            cr = await session.call_tool(
                "create_project",
                {
                    "slug": "evidence-demo",
                    "goal": "Compact desk cable block",
                    "track": "parametric_cad",
                    "tier": "T1_express",
                    "date_str": "2026-12-09",
                    "original_request": raw_req,
                },
            )
            assert not cr.isError and cr.structuredContent is not None
            pid = cr.structuredContent["project_id"]
            brief_text = (repo / "projects" / pid / ProjectFiles.BRIEF).read_text(encoding="utf-8")
            assert "## Original User Request" in brief_text
            assert raw_req in brief_text
            assert "[user-stated]" in brief_text
            assert "[measured]" in brief_text
            assert "[assumed]" in brief_text

            # Build + Tier 1 QA + Tier 2 Slicer (unavailable) + Render Pack with extra_slices
            b_res = await session.call_tool(
                "build_cad_iteration",
                {
                    "project_id": pid,
                    "script_code": (
                        "import build123d as bd\n"
                        "def build_part(material='pla_basic'):\n"
                        "    return bd.Box(30.0, 20.0, 12.0)\n"
                    ),
                    "material": "pla_basic",
                    "parameters": {"x_mm": 30.0, "y_mm": 20.0, "z_mm": 12.0},
                },
            )
            assert not b_res.isError

            qa_res = await session.call_tool(
                "run_geometry_qa", {"project_id": pid, "iteration": "v001"}
            )
            assert not qa_res.isError and qa_res.structuredContent is not None
            assert qa_res.structuredContent["ok"] is True

            sl_res = await session.call_tool(
                "run_slicer_qa", {"project_id": pid, "iteration": "v001"}
            )
            assert not sl_res.isError and sl_res.structuredContent is not None
            assert sl_res.structuredContent["status"] == "slicer_unavailable"

            rp_res = await session.call_tool(
                "generate_render_pack",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "backend": "python",
                    "extra_slices": [
                        {"axis": "z", "pos_mm": 6.0, "label": "Mid-height check"},
                    ],
                },
            )
            assert not rp_res.isError and rp_res.structuredContent is not None
            assert SHEET5_TARGETED_SLICES in rp_res.structuredContent["render_sha256"]

            # Call read-only get_iteration_evidence and pass evidence straight to log_critic_review!
            ev_res = await session.call_tool(
                "get_iteration_evidence", {"project_id": pid, "iteration": "v001"}
            )
            assert not ev_res.isError and ev_res.structuredContent is not None
            ev_sc = ev_res.structuredContent
            assert ev_sc["slicer_available"] is False
            assert ev_sc["slicer_status"] == "slicer_unavailable"
            assert ev_sc["plate_sha256"] is None
            assert ev_sc["qa_slice_sha256"] is not None
            assert ev_sc["missing_required_renders"] == []
            for req_sheet in (*RENDER_SHEET_NAMES, SHEET5_TARGETED_SLICES):
                assert req_sheet in ev_sc["render_sha256"]

            rev_res = await session.call_tool(
                "log_critic_review",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "verdict": "PASS",
                    "summary": "All geometry and targeted slice checks verified clean.",
                    "blind_read_description": (
                        "Solid 30x20x12 mm rectangular PLA block resting flat on the P2S build "
                        "plate with clean vertical side walls and full first-layer contact."
                    ),
                    "vqa_checks": [
                        {
                            "question": "Does block match 30x20x12 mm dimensions?",
                            "expected": "30x20x12 mm on Sheet 2",
                            "observed": "Confirmed 30.00x20.00x12.00 mm on Sheet 2.",
                            "status": "PASS",
                            "evidence_sheet": "sheet2_ortho_dims.png",
                        }
                    ],
                    "evidence": ev_sc["evidence"],
                    "slicer_unavailable_acknowledged": True,
                },
            )
            assert not rev_res.isError and rev_res.structuredContent is not None
            assert rev_res.structuredContent["review"]["verdict"] == "PASS"
            assert rev_res.structuredContent["circuit_breaker"]["tripped"] is False

            # get_iteration_evidence remains strictly read-only and works on LOCKED iterations too!
            proj_dir = repo / "projects" / pid
            lock_iteration(proj_dir, "v001", reason="Approved")
            ev_locked = await session.call_tool(
                "get_iteration_evidence", {"project_id": pid, "iteration": "v001"}
            )
            assert not ev_locked.isError and ev_locked.structuredContent is not None
            assert ev_locked.structuredContent["model_sha256"] == ev_sc["model_sha256"]


def test_create_project_original_request_falls_back_to_goal(tmp_path: Path) -> None:
    repo = setup_isolated_workspace(tmp_path)
    proj_dir = create_project(
        slug="fallback-brief",
        goal="Hold two AA batteries upright",
        repo_root=repo,
        date_str="2026-12-09",
    )
    brief = (proj_dir / ProjectFiles.BRIEF).read_text(encoding="utf-8")
    assert "## Original User Request" in brief
    assert brief.count("Hold two AA batteries upright") == 2


# ---------------------------------------------------------------------------
# Task 5: slicer_available, server staleness detection, and CircuitBreaker
# ---------------------------------------------------------------------------
def test_slicer_available_and_mcp_server_staleness_detection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = setup_isolated_workspace(tmp_path)
    (repo / "src" / "harness").mkdir(parents=True)
    src_file = repo / "src" / "harness" / "sample.py"
    src_file.write_text("X = 1\n", encoding="utf-8")
    dot_git = repo / ".git"
    dot_git.mkdir()
    (dot_git / "HEAD").write_text("1111111111111111111111111111111111111111\n", encoding="utf-8")

    html = write_dummy_studio_html(repo / "studio" / "dist" / "index.html")
    proj_dir = create_project(
        slug="stale-check",
        goal="Test staleness and slicer flag",
        repo_root=repo,
        date_str="2026-12-09",
    )
    pid = proj_dir.name

    # Fake executable binary that MUST NOT be executed (just stat/access checked)
    fake_cli = tmp_path / "FakeBambuStudio"
    fake_cli.write_text("#!/bin/sh\nexit 99\n", encoding="utf-8")
    fake_cli.chmod(0o755)
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_CLI", str(fake_cli))

    with create_mcp_server(repo_root=repo, adapter=MockP2SAdapter(), studio_html_path=html) as srv:
        # Fresh server -> server_stale=False across list_projects, get_project_state, open_studio
        assert check_server_staleness(srv) == {"server_stale": False}

        lp1 = tools_project.handle_list_projects(srv)
        assert lp1.structuredContent is not None
        assert lp1.structuredContent["server_stale"] is False
        assert "server_stale_hint" not in lp1.structuredContent

        ps1 = tools_project.handle_get_project_state(srv, pid)
        assert ps1.structuredContent is not None
        assert ps1.structuredContent["slicer_available"] is True
        assert ps1.structuredContent["server_stale"] is False

        os1 = tools_project.handle_open_studio(srv, pid)
        assert os1.structuredContent is not None
        assert os1.structuredContent["server_stale"] is False

        # Missing CLI -> slicer_available=False
        monkeypatch.setenv("HARNESS_BAMBU_STUDIO_CLI", str(tmp_path / "MissingBambu"))
        ps_missing = tools_project.handle_get_project_state(srv, pid)
        assert ps_missing.structuredContent is not None
        assert ps_missing.structuredContent["slicer_available"] is False

        # Modifying src/harness/*.py bumps mtime -> server_stale=True on all 3 tools
        future_ts = time.time() + 10.0
        src_file.write_text("X = 2\n", encoding="utf-8")
        os.utime(src_file, (future_ts, future_ts))

        for res in (
            tools_project.handle_list_projects(srv),
            tools_project.handle_get_project_state(srv, pid),
            tools_project.handle_open_studio(srv, pid),
        ):
            assert res.structuredContent is not None
            assert res.structuredContent["server_stale"] is True
            assert "restart-mcp" in res.structuredContent["server_stale_hint"]

    # Also verify git HEAD change alone triggers server_stale=True
    with create_mcp_server(repo_root=repo, adapter=MockP2SAdapter(), studio_html_path=html) as srv2:
        assert srv2.check_server_staleness()["server_stale"] is False
        (dot_git / "HEAD").write_text(
            "2222222222222222222222222222222222222222\n", encoding="utf-8"
        )
        stale_git = srv2.check_server_staleness()
        assert stale_git["server_stale"] is True
        assert "git HEAD changed" in stale_git["server_stale_hint"]


def test_circuit_breaker_persists_and_trips_across_geometry_qa_and_critic_review(
    tmp_path: Path,
) -> None:
    repo, srv = _make_server(tmp_path)
    with srv:
        proj_dir = create_project(
            slug="breaker-demo",
            goal="Verify persistent circuit breaker wiring",
            repo_root=repo,
            date_str="2026-12-09",
        )
        pid = proj_dir.name

        # Build a part exceeding 256 mm build volume so Tier 1 Geometry QA fails deterministically
        oversized_script = (
            "import manifold3d\n"
            "def build_part():\n"
            "    return manifold3d.Manifold.cube((280.0, 20.0, 10.0))\n"
        )
        r_b = tools_cad_qa.handle_build_cad_iteration(
            srv,
            pid,
            script_code=oversized_script,
            parameters={"length_mm": 280.0},
        )
        assert not r_b.isError

        # Attempt 1 FAIL -> not yet tripped, persisted to circuit-breaker.json
        qa1 = tools_cad_qa.handle_run_geometry_qa(srv, pid, "v001")
        assert not qa1.isError and qa1.structuredContent is not None
        assert qa1.structuredContent["ok"] is False
        assert qa1.structuredContent["circuit_breaker"]["tripped"] is False
        assert qa1.structuredContent["circuit_breaker"]["attempt_number"] == 1
        cb_path = proj_dir / tools_cad_qa.CIRCUIT_BREAKER_FILENAME
        assert cb_path.is_file()

        # Attempt 2 identical FAIL -> oscillation_detected trips breaker + logs ledger event!
        qa2 = tools_cad_qa.handle_run_geometry_qa(srv, pid, "v001")
        assert not qa2.isError and qa2.structuredContent is not None
        cb2 = qa2.structuredContent["circuit_breaker"]
        assert cb2["tripped"] is True
        assert cb2["reason"] == "oscillation_detected"
        assert cb2["escalation"] is not None
        assert len(cb2["escalation"]["options"]) >= 2
        assert any(e.event_type == "circuit_breaker" for e in read_ledger(proj_dir))

        # Critic review milestone tracked independently in same circuit-breaker.json
        rev1 = tools_cad_qa.handle_log_critic_review(
            srv,
            pid,
            "v001",
            verdict="FAIL",
            summary="Missing cable cutout",
            evidence={},
            defect_classes=["missing_feature"],
        )
        assert not rev1.isError and rev1.structuredContent is not None
        assert rev1.structuredContent["circuit_breaker"]["tripped"] is False
        assert rev1.structuredContent["circuit_breaker"]["attempt_number"] == 1

        # Distinct defect #2 -> attempt 2
        rev2 = tools_cad_qa.handle_log_critic_review(
            srv,
            pid,
            "v001",
            verdict="CONCERNS",
            summary="Wall still thin",
            evidence={},
            defect_classes=["thin_wall"],
        )
        assert not rev2.isError and rev2.structuredContent is not None
        assert rev2.structuredContent["circuit_breaker"]["tripped"] is False
        assert rev2.structuredContent["circuit_breaker"]["attempt_number"] == 2

        # Distinct defect #3 -> hits max_attempts=3 ceiling!
        rev3 = tools_cad_qa.handle_log_critic_review(
            srv,
            pid,
            "v001",
            verdict="FAIL",
            summary="Overhang still failing",
            evidence={},
            defect_classes=["overhang_droop"],
        )
        assert not rev3.isError and rev3.structuredContent is not None
        cb_rev3 = rev3.structuredContent["circuit_breaker"]
        assert cb_rev3["tripped"] is True
        assert cb_rev3["reason"] == "max_attempts_exceeded"
        assert cb_rev3["escalation"] is not None

        # Verify both milestones coexist cleanly in circuit-breaker.json
        saved_cb = json.loads(cb_path.read_text(encoding="utf-8"))
        assert set(saved_cb["milestones"].keys()) == {"geometry_qa", "critic_review"}
        assert len(saved_cb["milestones"]["geometry_qa"]["history"]) == 2
        assert len(saved_cb["milestones"]["critic_review"]["history"]) == 3
        assert load_project_state(proj_dir).phase is ProjectPhase.REVIEW


# ---------------------------------------------------------------------------
# Wave 2: single-call build+QA+render pipeline & slices_only forwarding
# ---------------------------------------------------------------------------
def test_build_cad_iteration_single_call_qa_and_render_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_CLI", str(tmp_path / "NoBambuStudio"))
    repo, srv = _make_server(tmp_path)
    with srv:
        proj_dir = create_project(
            slug="single-call-qa",
            goal="Verify build_cad_iteration run_qa and render_on_pass pipeline",
            repo_root=repo,
            date_str="2026-12-09",
        )
        pid = proj_dir.name

        # 1. Invalid render_on_pass fails cleanly BEFORE allocating any iteration
        r_bad = tools_cad_qa.handle_build_cad_iteration(
            srv,
            pid,
            script_code=(
                "import manifold3d\n"
                "def build_part(): return manifold3d.Manifold.cube((20,20,10))\n"
            ),
            run_qa=True,
            render_on_pass="blender",
        )
        assert r_bad.isError and r_bad.structuredContent is not None
        assert r_bad.structuredContent["error"] == "invalid_render_on_pass"
        assert load_project_state(proj_dir).iterations == []

        # 2. Passing geometry with run_qa=True, render_on_pass="python" runs QA + slicer + renders
        #    and returns live evidence digests ready for fail-closed log_critic_review!
        r_pass = tools_cad_qa.handle_build_cad_iteration(
            srv,
            pid,
            script_code=(
                "import build123d as bd\n"
                "def build_part(material='pla_basic'):\n"
                "    return bd.Box(24.0, 20.0, 12.0)\n"
            ),
            material="pla_basic",
            summary="Clean 24x20x12 draft",
            parameters={"x_mm": 24.0, "y_mm": 20.0, "z_mm": 12.0},
            run_qa=True,
            render_on_pass="python",
        )
        assert not r_pass.isError and r_pass.structuredContent is not None
        sc_pass = r_pass.structuredContent
        assert sc_pass["iteration"] == "v001"
        assert sc_pass["qa_geometry"]["ok"] is True
        assert sc_pass["qa_slice"]["status"] == "slicer_unavailable"
        assert sc_pass["render_pack"] is not None
        assert len(sc_pass["render_pack"]["sheets"]) == 4
        assert set(sc_pass["render_pack"]["render_sha256"].keys()) == set(RENDER_SHEET_NAMES)
        assert "evidence" in sc_pass
        assert sc_pass["evidence"]["model_sha256"] is not None
        assert sc_pass["evidence"]["qa_geometry_sha256"] is not None
        assert len(sc_pass["evidence"]["view_revision"]) == 64
        assert sc_pass["evidence"]["qa_slice_sha256"] is not None
        assert sc_pass["evidence"]["plate_sha256"] is None

        # Evidence returned directly from build_cad_iteration passes fail-closed review_guard!
        r_rev = tools_cad_qa.handle_log_critic_review(
            srv,
            pid,
            "v001",
            verdict="PASS",
            summary="Verified from single-call pipeline evidence.",
            blind_read_description=(
                "Solid 24x20x12 mm PLA rectangular block resting flat on the P2S build plate "
                "with clean vertical walls and full first-layer adhesion."
            ),
            vqa_checks=[
                {
                    "question": "Is the block 24x20x12 mm with flat bed contact?",
                    "expected": "24x20x12 mm and Z_min=0",
                    "observed": "Confirmed on Sheets 2 and 4.",
                    "status": "PASS",
                }
            ],
            evidence=sc_pass["evidence"],
            slicer_unavailable_acknowledged=True,
        )
        assert not r_rev.isError and r_rev.structuredContent is not None
        assert r_rev.structuredContent["review"]["verdict"] == "PASS"

        # 3. Failing geometry (thin 0.25 mm wall + cantilevered overhang) with run_qa=True,
        #    render_on_pass="python" MUST skip rendering and return findings + spatial coordinates!
        failing_script = (
            "import manifold3d\n"
            "def build_part():\n"
            "    base = manifold3d.Manifold.cube((20.0, 20.0, 4.0))\n"
            "    thin_fin = manifold3d.Manifold.cube((0.25, 16.0, 12.0))"
            ".translate((2.0, 2.0, 4.0))\n"
            "    shelf = manifold3d.Manifold.cube((16.0, 16.0, 3.0)).translate((20.0, 2.0, 12.0))\n"
            "    post = manifold3d.Manifold.cube((4.0, 16.0, 12.0)).translate((16.0, 2.0, 4.0))\n"
            "    return base + thin_fin + post + shelf\n"
        )
        r_fail = tools_cad_qa.handle_build_cad_iteration(
            srv,
            pid,
            script_code=failing_script,
            material="pla_basic",
            summary="Intentionally failing thin wall + overhang",
            run_qa=True,
            render_on_pass="python",
        )
        assert not r_fail.isError and r_fail.structuredContent is not None
        sc_fail = r_fail.structuredContent
        assert sc_fail["iteration"] == "v002"
        assert sc_fail["qa_geometry"]["ok"] is False
        assert sc_fail["qa_geometry"]["status"] == "fail"
        assert sc_fail["render_pack"] is None
        assert sc_fail["render_skipped"] is True
        assert sc_fail["render_skip_reason"] == "geometry_qa_failed"
        assert len(sc_fail["findings"]) >= 1
        assert isinstance(sc_fail["high_risk_regions_cad_mm"], list)
        assert isinstance(sc_fail["thin_regions_cad_mm"], list)
        assert len(sc_fail["high_risk_regions_cad_mm"]) >= 1
        assert len(sc_fail["thin_regions_cad_mm"]) >= 1
        # Confirm sheets 1-4 were NOT rendered for the failing iteration
        v2_renders = proj_dir / ProjectFiles.ITERATIONS_DIR / "v002" / IterationFiles.RENDERS_DIR
        for sheet_name in RENDER_SHEET_NAMES:
            assert not (v2_renders / sheet_name).exists()

        # 4. Default run_qa=False leaves QA/render unexecuted (keeps isolated builds fast)
        r_plain = tools_cad_qa.handle_build_cad_iteration(
            srv,
            pid,
            script_code=(
                "import manifold3d\n"
                "def build_part(): return manifold3d.Manifold.cube((14,14,8))\n"
            ),
        )
        assert not r_plain.isError and r_plain.structuredContent is not None
        assert "qa_geometry" not in r_plain.structuredContent
        assert "render_pack" not in r_plain.structuredContent
        v3_dir = proj_dir / ProjectFiles.ITERATIONS_DIR / "v003"
        assert not (v3_dir / IterationFiles.QA_GEOMETRY).exists()


def test_generate_render_pack_slices_only_validation_and_forwarding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, srv = _make_server(tmp_path)
    with srv:
        proj_dir = create_project(
            slug="slices-only-demo",
            goal="Verify slices_only validation and forwarding",
            repo_root=repo,
            date_str="2026-12-09",
        )
        pid = proj_dir.name
        r_b = tools_cad_qa.handle_build_cad_iteration(
            srv,
            pid,
            script_code=(
                "import manifold3d\n"
                "def build_part():\n"
                "    return manifold3d.Manifold.cube((24.0, 20.0, 12.0))\n"
            ),
        )
        assert not r_b.isError

        # 1. slices_only=True without extra_slices fails closed cleanly
        r_missing = tools_cad_qa.handle_generate_render_pack(
            srv, pid, "v001", backend="python", slices_only=True
        )
        assert r_missing.isError and r_missing.structuredContent is not None
        assert r_missing.structuredContent["error"] == "invalid_extra_slices"

        # 2. Verify slices_only=True + extra_slices forwarding into run_render_pack
        captured_kwargs: dict[str, Any] = {}
        orig_run = tools_cad_qa.run_render_pack

        # First generate base 4 sheets so incremental path has base manifest & PNGs on disk
        r_base = tools_cad_qa.handle_generate_render_pack(srv, pid, "v001", backend="python")
        assert not r_base.isError and r_base.structuredContent is not None
        base_hashes = dict(r_base.structuredContent["render_sha256"])

        import inspect

        supports_slices_only = "slices_only" in inspect.signature(orig_run).parameters
        if supports_slices_only:
            def _spy_run(*args: Any, **kwargs: Any) -> Any:
                captured_kwargs.update(kwargs)
                return orig_run(*args, **kwargs)
        else:
            def _spy_run(*args: Any, **kwargs: Any) -> Any:
                captured_kwargs.update(kwargs)
                fwd = {k: v for k, v in kwargs.items() if k != "slices_only"}
                return orig_run(*args, **fwd)

        monkeypatch.setattr(tools_cad_qa, "run_render_pack", _spy_run)
        r_inc = tools_cad_qa.handle_generate_render_pack(
            srv,
            pid,
            "v001",
            backend="python",
            extra_slices=[{"axis": "z", "pos_mm": 6.0, "label": "Mid check"}],
            slices_only=True,
        )
        assert not r_inc.isError and r_inc.structuredContent is not None
        assert captured_kwargs.get("slices_only") is True
        assert captured_kwargs.get("extra_slices") == [
            {"axis": "z", "pos_mm": 6.0, "label": "Mid check"}
        ]
        sc_inc = r_inc.structuredContent
        assert sc_inc["slices_only"] is True
        assert SHEET5_TARGETED_SLICES in sc_inc["render_sha256"]
        for req_sheet in RENDER_SHEET_NAMES:
            assert sc_inc["render_sha256"][req_sheet] == base_hashes[req_sheet]

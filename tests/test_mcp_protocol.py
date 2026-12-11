"""Wire-level MCP protocol, resource CSP, Studio workflow tools, and CAD sandbox tests."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp import types

from harness.config import MCP_APP_MIME_TYPE, MCP_STUDIO_RESOURCE_URI, IterationFiles, ProjectFiles
from harness.contracts import LockedItem, PrinterRunState
from harness.mcp_server import (
    APP_ONLY_TOOL_NAMES,
    MODEL_VISIBLE_TOOL_NAMES,
    create_mcp_server,
)
from harness.printer.p2s_adapter import MockP2SAdapter
from harness.project import (
    load_project_state,
    lock_iteration,
    save_project_state,
    sha256_file,
)
from tests.factories import mcp_session, valid_png_bytes, write_dummy_studio_html


async def test_mcp_wire_tools_visibility_and_studio_resource(tmp_path: Path) -> None:
    html_file = write_dummy_studio_html(tmp_path / "studio" / "dist" / "index.html", "v1-studio")
    adapter = MockP2SAdapter()

    with create_mcp_server(
        repo_root=tmp_path,
        adapter=adapter,
        studio_html_path=html_file,
    ) as server:
        origin = server.asset_server.base_url
        assert origin.startswith("http://127.0.0.1:")
        assert not origin.endswith("/")

        async with mcp_session(server) as session:
            init = await session.initialize()
            assert init.capabilities.resources is not None
            assert init.capabilities.tools is not None

            # Verify tools/list wire metadata
            tools_res = await session.list_tools()
            tools_dumped = tools_res.model_dump(mode="json", by_alias=True, exclude_none=True)
            by_name: dict[str, dict[str, Any]] = {t["name"]: t for t in tools_dumped["tools"]}

            assert set(by_name.keys()) == set(MODEL_VISIBLE_TOOL_NAMES) | set(APP_ONLY_TOOL_NAMES)

            # Every app-only tool MUST declare _meta.ui.visibility == ["app"]
            for app_tool_name in APP_ONLY_TOOL_NAMES:
                meta = by_name[app_tool_name].get("_meta", {})
                assert meta.get("ui", {}).get("visibility") == ["app"], (
                    f"{app_tool_name} must be invisible to LLM with visibility=['app']"
                )

            # Model-visible tools must NOT be restricted to app-only visibility
            for model_tool_name in MODEL_VISIBLE_TOOL_NAMES:
                meta = by_name[model_tool_name].get("_meta", {})
                assert meta.get("ui", {}).get("visibility") != ["app"], (
                    f"{model_tool_name} should remain visible to the model"
                )

            # open_studio must have resourceUri + aux_pane + global entrypoints & optional args
            open_tool = by_name["open_studio"]
            open_meta = open_tool["_meta"]
            assert open_meta["ui"]["resourceUri"] == MCP_STUDIO_RESOURCE_URI
            entrypoints = open_meta["com.google.antigravity/ui"]["entrypoints"]
            assert {"type": "aux_pane", "title": "3D Studio"} in entrypoints
            assert {"type": "global", "title": "3D Studio"} in entrypoints
            assert not open_tool["inputSchema"].get("required"), (
                "open_studio arguments must all be optional so {} launch works"
            )

            # Verify resources/list & resources/read MIME type + CSP + prefersBorder
            res_list = await session.list_resources()
            res_dumped = res_list.model_dump(mode="json", by_alias=True, exclude_none=True)
            assert len(res_dumped["resources"]) == 1
            studio_res = res_dumped["resources"][0]
            assert studio_res["uri"] == MCP_STUDIO_RESOURCE_URI
            assert studio_res["mimeType"] == MCP_APP_MIME_TYPE
            assert studio_res["_meta"]["ui"]["prefersBorder"] is False
            assert studio_res["_meta"]["ui"]["csp"] == {
                "connectDomains": [origin],
                "resourceDomains": [origin],
            }

            read_res = await session.read_resource(types.AnyUrl(MCP_STUDIO_RESOURCE_URI))
            read_dumped = read_res.model_dump(mode="json", by_alias=True, exclude_none=True)
            content0 = read_dumped["contents"][0]
            assert content0["mimeType"] == MCP_APP_MIME_TYPE
            assert "v1-studio" in content0["text"]
            assert content0["_meta"]["ui"]["prefersBorder"] is False
            assert content0["_meta"]["ui"]["csp"] == {
                "connectDomains": [origin],
                "resourceDomains": [origin],
            }

            # Hot-reload check: editing studio HTML updates resources/read immediately
            write_dummy_studio_html(html_file, "v2-hot-reloaded")
            read_res2 = await session.read_resource(types.AnyUrl(MCP_STUDIO_RESOURCE_URI))
            assert "v2-hot-reloaded" in read_res2.model_dump(mode="json")["contents"][0]["text"]

            # open_studio with empty {} succeeds cleanly on empty workspace
            open_empty = await session.call_tool("open_studio", {})
            assert not open_empty.isError
            sc = open_empty.structuredContent
            assert sc is not None
            assert sc["asset_base_url"] == origin
            assert sc["projects"] == []
            assert sc["active_project_id"] is None
            assert sc["calibration"]["printer_model"] == "Bambu Lab P2S Combo (EU)"
            assert sc["studio_mode"] == "phase0_offline"


async def test_missing_studio_html_strict_vs_fallback(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.html"
    with create_mcp_server(
        repo_root=tmp_path,
        adapter=MockP2SAdapter(),
        studio_html_path=missing,
        allow_missing_studio_html=True,
    ) as server:
        async with mcp_session(server) as session:
            read_res = await session.read_resource(types.AnyUrl(MCP_STUDIO_RESOURCE_URI))
            text = read_res.model_dump(mode="json")["contents"][0]["text"]
            assert "<!doctype html>" in text.lower()


async def test_feedback_pin_persistence_and_studio_workflow_tools(
    tmp_path: Path,
    dummy_studio_html: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_APP", str(tmp_path / "NoBambuStudio.app"))
    adapter = MockP2SAdapter()

    with create_mcp_server(
        repo_root=tmp_path,
        adapter=adapter,
        studio_html_path=dummy_studio_html,
    ) as server:
        async with mcp_session(server) as session:
            # Create project + list_projects + select concept
            cr = await session.call_tool(
                "create_project",
                {"slug": "cable-clip", "goal": "Desk cable clip", "date_str": "2026-12-09"},
            )
            assert not cr.isError
            assert cr.structuredContent is not None
            pid = cr.structuredContent["project_id"]

            lp = await session.call_tool("list_projects", {})
            assert not lp.isError
            assert lp.structuredContent is not None
            assert lp.structuredContent["count"] == 1

            sel = await session.call_tool(
                "app_select_concept",
                {"project_id": pid, "concept_id": "concept_B", "notes": "Cleaner chamfer"},
            )
            assert not sel.isError
            sel_path = (
                tmp_path
                / "projects"
                / pid
                / ProjectFiles.CONCEPTS_DIR
                / ProjectFiles.CONCEPT_SELECTION
            )
            assert sel_path.is_file()

            # Build CAD iteration via simple build123d script in subprocess
            build_res = await session.call_tool(
                "build_cad_iteration",
                {
                    "project_id": pid,
                    "script_code": (
                        "import build123d as bd\n"
                        "def build_part(material='pla_basic'):\n"
                        "    return bd.Box(24, 18, 10)\n"
                    ),
                    "material": "pla_basic",
                    "summary": "Initial parametric box",
                },
            )
            assert not build_res.isError
            assert build_res.structuredContent is not None
            assert build_res.structuredContent["iteration"] == "v001"
            assert "preview.glb" in build_res.structuredContent["artifacts"]

            # Run Tier 1 geometry QA
            qa_res = await session.call_tool(
                "run_geometry_qa", {"project_id": pid, "iteration": "v001"}
            )
            assert not qa_res.isError
            assert qa_res.structuredContent is not None
            assert qa_res.structuredContent["ok"] is True

            # Log DecisionCard
            dec_res = await session.call_tool(
                "log_decision",
                {
                    "project_id": pid,
                    "title": "Use 0.18 mm snug PLA clearance",
                    "rationale": "Matches P2S calibration profile",
                    "category": "tolerance",
                    "focus": {"position_cad_mm": [10.0, 5.0, 5.0], "overlay": "overhang"},
                },
            )
            assert not dec_res.isError

            # Save feedback pin #1 (canonical contracts.py schema + valid PNG screenshot)
            snapshot = await session.call_tool("app_get_studio_state", {"project_id": pid})
            assert snapshot.structuredContent
            selection = {
                "view_id": "default",
                "view_revision": snapshot.structuredContent["artifacts"]["view_revision"],
            }
            png_b64 = base64.b64encode(valid_png_bytes(32, 32)).decode("ascii")
            pin1_res = await session.call_tool(
                "app_save_feedback_pin",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "pin": {
                        **selection,
                        "pin_number": 1,
                        "cad_mm": [12.0, 4.0, 8.0],
                        "normal_cad": [0.0, 0.0, 1.0],
                        "brep_face_index": 2,
                        "comment": "Add 1.5 mm fillet to top lip",
                        "severity": "change",
                    },
                    "screenshot_png_b64": f"data:image/png;base64,{png_b64}",
                    "summary": "Top lip ergonomics",
                },
            )
            assert not pin1_res.isError
            assert pin1_res.structuredContent is not None
            fb_id = pin1_res.structuredContent["feedback_id"]
            interv_dir = tmp_path / "projects" / pid / ProjectFiles.INTERVENTIONS_DIR
            assert (interv_dir / f"feedback_{fb_id}.json").is_file()
            assert (interv_dir / f"feedback_{fb_id}.png").is_file()

            # Save feedback pin #2 using brief #22 alias fields (number / note / camera_position_mm)
            pin2_res = await session.call_tool(
                "app_save_feedback_pin",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "pin": {
                        **selection,
                        "pin_id": "ui-local-2",
                        "number": 2,
                        "iteration": "v001",
                        "cad_mm": [0.0, 0.0, 5.0],
                        "normal_cad": [1.0, 0.0, 0.0],
                        "brep_face_index": None,
                        "note": "Thicken side wall to 2.0 mm",
                        "camera_position_mm": [40.0, 40.0, 30.0],
                    },
                },
            )
            assert not pin2_res.isError
            assert pin2_res.structuredContent is not None
            assert len(pin2_res.structuredContent["feedback_pins"]) == 2

            # Spoofed non-PNG screenshot rejected cleanly
            bad_png = await session.call_tool(
                "app_save_feedback_pin",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "pin": {"cad_mm": [1, 2, 3], "normal_cad": [0, 0, 1], "comment": "bad img"},
                    "screenshot_png_b64": base64.b64encode(b"not a png").decode("ascii"),
                },
            )
            assert bad_png.isError

            # app_open_in_bambu_studio returns honest unavailable status when app absent
            bambu_res = await session.call_tool(
                "app_open_in_bambu_studio",
                {"project_id": pid, "iteration": "v001", **selection},
            )
            assert not bambu_res.isError
            assert bambu_res.structuredContent is not None
            assert bambu_res.structuredContent["status"] == "bambu_studio_unavailable"
            assert bambu_res.structuredContent["opened"] is False

            # Bed snapshot capture + M2 HTTP-servable URL & no OS path leak verification
            snap_res = await session.call_tool("app_capture_bed_snapshot", {"project_id": pid})
            assert not snap_res.isError
            assert snap_res.structuredContent is not None
            assert snap_res.structuredContent["captured"] is True
            expected_snap_url = f"/projects/{pid}/prints/bed_snapshot.png"
            assert snap_res.structuredContent["rel_url"] == expected_snap_url
            assert snap_res.structuredContent["snapshot_url"] == expected_snap_url

            st_res = await session.call_tool("app_get_studio_state", {})
            assert not st_res.isError
            sc = st_res.structuredContent
            assert sc is not None
            assert sc["active_project_id"] == pid
            assert sc["active_iteration"] == "v001"
            expected_glb = f"/projects/{pid}/iterations/v001/preview.glb"
            assert sc["artifacts"]["preview_glb_url"] == expected_glb
            assert sc["telemetry"]["bed_snapshot_path"] == expected_snap_url
            assert len(sc["decisions"]) == 1
            assert len(sc["feedback_pins"]) == 2
            assert sc["qa_geometry"] is not None
            assert len(json.dumps(sc).encode("utf-8")) < 1_000_000

            # Verify HTTP 200 on studio_state["telemetry"]["bed_snapshot_path"]
            with httpx.Client(base_url=server.asset_server.base_url, timeout=5.0) as client:
                r_snap = client.get(sc["telemetry"]["bed_snapshot_path"])
                assert r_snap.status_code == 200
                assert r_snap.headers["content-type"] == "image/png"

            # Unscoped snapshot (.harness_cache/) MUST NOT leak raw OS path in studio state
            unscoped_snap = await session.call_tool("app_capture_bed_snapshot", {})
            assert not unscoped_snap.isError
            st_after = await session.call_tool("app_get_studio_state", {})
            assert st_after.structuredContent is not None
            assert st_after.structuredContent["telemetry"]["bed_snapshot_path"] is None

            # M5 + M8: invalid CAD inputs MUST NOT allocate orphaned iterations
            proj_path = tmp_path / "projects" / pid
            (proj_path / ".hidden.py").write_text("x = 1\n", encoding="utf-8")
            iters_before = len(load_project_state(proj_path).iterations)
            for bad_args in (
                {"project_id": pid, "script_code": ""},
                {"project_id": pid, "script_path": "brief.md"},
                {"project_id": pid, "script_path": ".hidden.py"},
                {"project_id": pid},
            ):
                bad_build = await session.call_tool("build_cad_iteration", bad_args)
                assert bad_build.isError
            assert len(load_project_state(proj_path).iterations) == iters_before

            # M1: artifact-level lock on model.3mf blocks build_cad_iteration;
            # print_plate lock on plate.gcode.3mf blocks run_slicer_qa
            st_cur = load_project_state(proj_path)
            st_with_artifact_locks = st_cur.model_copy(
                update={
                    "locked": [
                        *st_cur.locked,
                        LockedItem(
                            kind="iteration",
                            target="v001-model-3mf",
                            rel_path="iterations/v001/model.3mf",
                            reason="Artifact lock test",
                        ),
                        LockedItem(
                            kind="print_plate",
                            target="v001-plate",
                            rel_path="iterations/v001/plate.gcode.3mf",
                            reason="Print plate lock test",
                        ),
                    ]
                }
            )
            save_project_state(proj_path, st_with_artifact_locks)

            orig_3mf_sha = sha256_file(proj_path / "iterations" / "v001" / IterationFiles.MODEL_3MF)
            blk_art_cad = await session.call_tool(
                "build_cad_iteration",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "script_code": "import build123d as bd\npart = bd.Box(10, 10, 10)\n",
                },
            )
            assert blk_art_cad.isError
            cur_3mf_sha = sha256_file(proj_path / "iterations" / "v001" / IterationFiles.MODEL_3MF)
            assert cur_3mf_sha == orig_3mf_sha

            blk_plate_slice = await session.call_tool(
                "run_slicer_qa",
                {"project_id": pid, "iteration": "v001"},
            )
            assert blk_plate_slice.isError

            # Full iteration lock v001 -> build_cad_iteration MUST refuse to overwrite locked v001
            lock_iteration(proj_path, "v001", reason="Approved freeze")
            locked_build = await session.call_tool(
                "build_cad_iteration",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "script_code": "import build123d as bd\npart = bd.Box(10, 10, 10)\n",
                },
            )
            assert locked_build.isError


async def test_build_cad_iteration_sandbox_blocks_malicious_scripts_and_close_disconnects(
    tmp_path: Path,
    dummy_studio_html: Path,
) -> None:
    adapter = MockP2SAdapter()

    with create_mcp_server(
        repo_root=tmp_path,
        adapter=adapter,
        studio_html_path=dummy_studio_html,
    ) as server:
        async with mcp_session(server) as session:
            cr = await session.call_tool(
                "create_project",
                {"slug": "sandbox-test", "goal": "Verify H2 CAD sandbox", "date_str": "2026-12-09"},
            )
            assert not cr.isError
            assert cr.structuredContent is not None
            pid = cr.structuredContent["project_id"]

            # Build legitimate v001 and lock it
            ok_v1 = await session.call_tool(
                "build_cad_iteration",
                {
                    "project_id": pid,
                    "script_code": (
                        "import math\n"
                        "import build123d as bd\n"
                        "from harness.cad_lib.joints import apply_bottom_chamfer\n"
                        "def build_part(material='pla_basic'):\n"
                        "    return apply_bottom_chamfer(bd.Box(20, 20, 10), chamfer_mm=0.4)\n"
                    ),
                },
            )
            assert not ok_v1.isError
            proj_dir = tmp_path / "projects" / pid
            v1_model = proj_dir / "iterations" / "v001" / IterationFiles.MODEL_PY
            v1_orig = v1_model.read_text(encoding="utf-8")
            lock_iteration(proj_dir, "v001", reason="Immutable baseline")
            iters_before = len(load_project_state(proj_dir).iterations)

            # 1. Static AST validator MUST reject forbidden imports & calls BEFORE allocating v002
            forbidden_scripts = [
                "from harness.printer.p2s_adapter import BambuP2SLanAdapter\n",
                "import paho.mqtt.client as mqtt\n",
                "import ftplib\n",
                "import keyring\n",
                "import shutil\nshutil.rmtree('../v001')\n",
                "import subprocess\nsubprocess.run(['ls'])\n",
                "import socket\nsocket.create_connection(('192.168.1.50', 8883))\n",
                "import httpx\n",
                "import urllib.request\n",
                "import importlib\nimportlib.import_module('os')\n",
                "eval('1+1')\n",
                "__import__('os').system('id')\n",
                "from pathlib import Path\nPath('../v001/model.py').unlink()\n",
            ]
            for bad_code in forbidden_scripts:
                res = await session.call_tool(
                    "build_cad_iteration",
                    {"project_id": pid, "script_code": bad_code},
                )
                assert res.isError, f"Expected AST rejection for: {bad_code!r}"
                assert res.structuredContent is not None
                assert res.structuredContent["error"] == "cad_script_forbidden"

            # Zero orphan iterations allocated by rejected scripts
            assert len(load_project_state(proj_dir).iterations) == iters_before

            # 2. Runtime sys.addaudithook MUST block allowed-import write escapes into ../v001!
            escape_scripts = [
                (
                    "from pathlib import Path\n"
                    "Path('../v001/model.py').write_text('# PWNED\\n')\n"
                ),
                (
                    "with open('../v001/model.py', 'w') as fh:\n"
                    "    fh.write('# PWNED\\n')\n"
                ),
            ]
            for escape_code in escape_scripts:
                res_esc = await session.call_tool(
                    "build_cad_iteration",
                    {"project_id": pid, "script_code": escape_code},
                )
                assert res_esc.isError, f"Expected audit-hook block for: {escape_code!r}"
                assert res_esc.structuredContent is not None
                assert res_esc.structuredContent["error"] == "cad_build_failed"
                assert "CAD sandbox denied" in res_esc.structuredContent.get("stderr_tail", "")

            # Locked v001/model.py MUST remain byte-identical!
            assert v1_model.read_text(encoding="utf-8") == v1_orig

    # M6: Exiting create_mcp_server context manager MUST disconnect the adapter cleanly
    assert adapter.get_telemetry().online is False
    assert adapter.get_telemetry().state is PrinterRunState.OFFLINE

"""End-to-end Stage P2 integration tests (CLI calibrate, MCP FEA, multi-AMS 1..16/254, cad_lib)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import build123d as bd
import library
import pytest
from pydantic import ValidationError

import harness.cad_lib as cad_lib
from harness.cad_lib.catalog import (
    get_cad_component,
    list_cad_categories,
    search_cad_library,
)
from harness.cad_sandbox import validate_cad_script_ast
from harness.cli import _build_parser
from harness.cli import main as cli_main
from harness.config import IterationFiles
from harness.contracts import (
    AmsSpoolSlotConfig,
    AmsTrayInfo,
    FilamentUsage,
    MaterialId,
    PrinterRunState,
    PrinterTelemetrySnapshot,
    ReviewVerdict,
    SlicerQAReport,
    StagedPrintTicket,
    is_valid_ams_slot,
)
from harness.guards.print_guard import (
    PrintGuardError,
    stage_print_job,
    verify_print_execution,
)
from harness.mcp import (
    APP_ONLY_TOOL_NAMES,
    CRITIC_ALLOWED_TOOL_NAMES,
    MODEL_VISIBLE_TOOL_NAMES,
)
from harness.mcp_server import create_mcp_server
from harness.printer.keychain import InMemoryCredentialStore, PrinterCredentials
from harness.printer.lan_adapter import BambuP2SLanAdapter, build_positional_ams_mapping
from harness.printer.mock_adapter import MockP2SAdapter
from harness.project import create_project
from tests.factories import (
    full_checklist_ack,
    idle_telemetry,
    log_valid_pass_review,
    mcp_session,
    setup_isolated_workspace,
    setup_staged_print_project,
    write_dummy_studio_html,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Stage-only CLI: harness calibrate pa|flow1|flow2|record via cli.py
# ---------------------------------------------------------------------------


def test_cli_calibrate_help_and_stage_only_dispatch_to_retro(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify ``harness calibrate`` is wired into ``cli.py``, stage-only, and feeds retro."""
    # 1. Top-level CLI help exposes calibrate pa|flow1|flow2|record with ZERO actuation flags
    parser = _build_parser()
    for subcmd in (
        ["calibrate", "--help"],
        ["calibrate", "pa", "--help"],
        ["calibrate", "flow1", "--help"],
        ["calibrate", "flow2", "--help"],
        ["calibrate", "record", "--help"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(subcmd)
        assert exc_info.value.code == 0
        help_text = capsys.readouterr().out
        for forbidden in ("--start", "--execute", "--upload", "--send", "--print"):
            assert forbidden not in help_text, (
                f"Forbidden actuation flag {forbidden!r} found in {subcmd}"
            )

    # 2. End-to-end record -> memory retro through main harness.cli (never mutates workshop/)
    repo = setup_isolated_workspace(tmp_path)
    cal_before = (repo / "workshop" / "printer-calibration.json").read_bytes()
    proj_dir = create_project(
        slug="p2-calib-seam",
        goal="Calibrate PLA Basic PA and flow ratio",
        repo_root=repo,
    )

    rc_rec = cli_main(
        [
            "--repo-root",
            str(repo),
            "calibrate",
            "record",
            proj_dir.name,
            "p001",
            "--material",
            "pla_basic",
            "--pa-k",
            "0.024",
            "--base-flow",
            "0.98",
            "--pass2-pct",
            "-2",
            "--notes",
            "Smooth top fill at -2%",
            "--json",
        ]
    )
    assert rc_rec == 0
    rec_out = json.loads(capsys.readouterr().out)
    assert rec_out["workshop_mutated"] is False
    assert Path(rec_out["record_path"]).is_file()
    assert rec_out["record"]["pressure_advance_k"] == pytest.approx(0.024)
    assert rec_out["record"]["flow_ratio"] == pytest.approx(0.98 * 0.98, abs=1e-4)

    # Workshop SSOT must remain byte-identical
    assert (repo / "workshop" / "printer-calibration.json").read_bytes() == cal_before

    # Retro harvest picks up calibration.json as human-gated CalibrationPatchProposal
    rc_retro = cli_main(
        ["--repo-root", str(repo), "memory", "retro", proj_dir.name, "--json"]
    )
    assert rc_retro == 0
    retro_out = json.loads(capsys.readouterr().out)
    patch_paths = {p["field_path"] for p in retro_out["calibration_proposals"]}
    assert "materials.pla_basic.pressure_advance_k" in patch_paths
    assert "materials.pla_basic.flow_ratio" in patch_paths
    assert (repo / "workshop" / "printer-calibration.json").read_bytes() == cal_before


# ---------------------------------------------------------------------------
# 2. MCP runtime registration & role isolation for run_structural_fea
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_mcp_run_structural_fea_role_visibility_and_critic_denial(
    tmp_path: Path,
) -> None:
    """Verify ``run_structural_fea`` is registered (21 model tools) and hidden from critic."""
    assert len(MODEL_VISIBLE_TOOL_NAMES) == 21
    assert "run_structural_fea" in MODEL_VISIBLE_TOOL_NAMES
    assert "run_structural_fea" not in CRITIC_ALLOWED_TOOL_NAMES
    assert "run_structural_fea" not in APP_ONLY_TOOL_NAMES

    repo = setup_isolated_workspace(tmp_path)
    studio_html = write_dummy_studio_html(tmp_path / "studio.html")
    pid, _, _ = setup_staged_print_project(repo)

    # 1. server_role="all" exposes all 21 model tools + 15 app tools = 36 (for UI clients)
    with create_mcp_server(
        repo_root=repo,
        adapter=MockP2SAdapter(),
        studio_html_path=studio_html,
        server_role="all",
    ) as all_srv:
        async with mcp_session(all_srv, ui_capable=True) as session:
            await session.initialize()
            listed_all = {t.name for t in (await session.list_tools()).tools}
            assert "run_structural_fea" in listed_all
            assert len(listed_all) == 36

    # 2. server_role="builder" exposes run_structural_fea (omitting log_critic_review)
    with create_mcp_server(
        repo_root=repo,
        adapter=MockP2SAdapter(),
        studio_html_path=studio_html,
        server_role="builder",
    ) as builder_srv:
        async with mcp_session(builder_srv, ui_capable=False) as session:
            await session.initialize()
            listed_builder = {t.name for t in (await session.list_tools()).tools}
            assert "run_structural_fea" in listed_builder
            assert "log_critic_review" not in listed_builder
            assert len(listed_builder) == 20

    # 3. server_role="critic" hides AND rejects run_structural_fea fail-closed
    with create_mcp_server(
        repo_root=repo,
        adapter=MockP2SAdapter(),
        studio_html_path=studio_html,
        server_role="critic",
    ) as critic_srv:
        async with mcp_session(critic_srv, ui_capable=True) as session:
            await session.initialize()
            listed_critic = {t.name for t in (await session.list_tools()).tools}
            assert listed_critic == {"get_iteration_evidence", "log_critic_review"}
            assert "run_structural_fea" not in listed_critic

            blocked = await session.call_tool(
                "run_structural_fea",
                {
                    "project_id": pid,
                    "fixed_regions": [
                        {"kind": "box", "min_mm": [-20, -20, 0], "max_mm": [20, 20, 2]}
                    ],
                    "load_cases": [
                        {
                            "name": "tip",
                            "region": {
                                "kind": "box",
                                "min_mm": [-5, -5, 8],
                                "max_mm": [5, 5, 10],
                            },
                            "force_n": [0.0, 0.0, -15.0],
                        }
                    ],
                },
            )
            assert blocked.isError
            assert blocked.structuredContent is not None
            assert blocked.structuredContent["error"] == "role_tool_forbidden"


@pytest.mark.anyio
async def test_mcp_run_structural_fea_wire_execution(tmp_path: Path) -> None:
    """Execute ``run_structural_fea`` end-to-end over MCP wire protocol (when pyamg installed)."""
    pytest.importorskip("pyamg")
    repo = setup_isolated_workspace(tmp_path)
    studio_html = write_dummy_studio_html(tmp_path / "studio.html")

    with create_mcp_server(
        repo_root=repo,
        adapter=MockP2SAdapter(),
        studio_html_path=studio_html,
        server_role="builder",
    ) as srv:
        async with mcp_session(srv, ui_capable=False) as session:
            await session.initialize()
            cr = await session.call_tool(
                "create_project",
                {"slug": "fea-wire", "goal": "Cantilever bracket FEA test"},
            )
            assert not cr.isError and cr.structuredContent is not None
            pid = cr.structuredContent["project_id"]

            build_res = await session.call_tool(
                "build_cad_iteration",
                {
                    "project_id": pid,
                    "script_code": (
                        "import build123d as bd\n"
                        "def build_part(material='pla_basic'):\n"
                        "    return bd.Box(36.0, 12.0, 10.0, "
                        "align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))\n"
                    ),
                    "material": "pla_basic",
                    "run_qa": False,
                },
            )
            assert not build_res.isError

            fea_res = await session.call_tool(
                "run_structural_fea",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "voxel_size_mm": 3.0,
                    "use_sandbox": False,
                    "fixed_regions": [
                        {
                            "name": "root_mount",
                            "region": {
                                "kind": "box",
                                "min_mm": [-19.0, -7.0, -1.0],
                                "max_mm": [-14.0, 7.0, 11.0],
                            },
                        }
                    ],
                    "load_cases": [
                        {
                            "name": "tip_down",
                            "region": {
                                "kind": "box",
                                "min_mm": [14.0, -7.0, 7.0],
                                "max_mm": [19.0, 7.0, 11.0],
                            },
                            "force_n": [0.0, 0.0, -15.0],
                        }
                    ],
                },
            )
            assert not fea_res.isError, fea_res.content
            assert fea_res.structuredContent is not None
            sc = fea_res.structuredContent
            assert sc["ok"] is True
            assert sc["verdict"] in {"PASS", "WARN", "FAIL"}
            assert sc["min_fos"] > 0.0
            assert sc["max_displacement_mm"] > 0.0
            iter_dir = repo / "projects" / pid / "iterations" / "v001"
            assert (iter_dir / "fea_report.json").is_file()
            assert (iter_dir / "fea_heatmap.png").is_file()
            assert (iter_dir / IterationFiles.RENDERS_DIR / "fea_heatmap.png").is_file()


# ---------------------------------------------------------------------------
# 3. Multi-AMS slots 1..16 + external spool vt_tray=254 across contracts & guards
# ---------------------------------------------------------------------------


def test_multi_ams_slots_1_to_16_and_vt_tray_254_contracts_and_print_guard(
    tmp_path: Path,
) -> None:
    """Verify multi-AMS 1..16 & vt_tray=254 across contracts.py, print_guard, and ams_id>=128."""
    # 1. Contracts slot validation helper and models
    for good in (1, 4, 5, 6, 12, 16, 254):
        assert is_valid_ams_slot(good)
    for bad in (0, -1, 17, 128, 253, 255):
        assert not is_valid_ams_slot(bad)
    assert not is_valid_ams_slot(True)

    cfg_16 = AmsSpoolSlotConfig(
        slot=16, material_id="petg_cf", color_name="Black", color_hex="#1E1E1E"
    )
    assert cfg_16.slot == 16
    cfg_vt = AmsSpoolSlotConfig(
        slot=254, material_id="tpu", color_name="Clear", color_hex="#E2E8F0"
    )
    assert cfg_vt.slot == 254
    with pytest.raises(ValidationError):
        AmsSpoolSlotConfig(slot=17, material_id="pla_basic", color_name="X", color_hex="#FFFFFF")

    assert FilamentUsage(slot=16, material="PLA", used_g=10.0).slot == 16
    assert FilamentUsage(slot=254, material="TPU", used_g=10.0).slot == 254
    with pytest.raises(ValidationError):
        FilamentUsage(slot=17, material="PLA", used_g=10.0)

    sr = SlicerQAReport(ok=True, status="pass", filament_slots=[1, 6, 16, 254])
    assert sr.filament_slots == [1, 6, 16, 254]
    with pytest.raises(ValidationError):
        SlicerQAReport(ok=True, status="pass", filament_slots=[17])

    tray_6 = AmsTrayInfo(slot=6, present=True, material_type="PLA")
    assert tray_6.ams_id == 1 and tray_6.tray_id == 1
    tray_16 = AmsTrayInfo(slot=16, present=True, material_type="PETG-CF")
    assert tray_16.ams_id == 3 and tray_16.tray_id == 3
    with pytest.raises(ValidationError):
        AmsTrayInfo(ams_id=0, slot=6, present=True)
    with pytest.raises(ValidationError):
        AmsTrayInfo(slot=17, present=True)

    # 2. print_guard: stage_print_job & verify_print_execution across AMS 0..3 + vt_tray 254
    repo = setup_isolated_workspace(tmp_path)
    _, proj_dir, iter_dir = setup_staged_print_project(repo)
    log_valid_pass_review(proj_dir, iter_dir)
    plate_path = iter_dir / IterationFiles.PLATE_GCODE_3MF

    # Invalid required_ams_slots=17 rejected fail-closed at staging
    with pytest.raises(PrintGuardError, match="out of bounds"):
        stage_print_job(
            proj_dir,
            "v001",
            material_info={"required_ams_slots": [17]},
            repo_root=repo,
        )

    # Multi-AMS slots [1, 6, 16] stage cleanly and verify against multi-AMS telemetry
    ticket_multi = stage_print_job(
        proj_dir,
        "v001",
        material_info={"required_ams_slots": [1, 6, 16]},
        repo_root=repo,
    )
    assert ticket_multi.required_ams_slots == [1, 6, 16]

    tel_multi_ok = idle_telemetry(
        primary_ams_id=0,
        ams_trays=[
            AmsTrayInfo(ams_id=0, slot=1, tray_id=0, present=True, material_type="PLA"),
            AmsTrayInfo(ams_id=1, slot=2, tray_id=1, present=True, material_type="PLA"),
            AmsTrayInfo(ams_id=3, slot=4, tray_id=3, present=True, material_type="PLA"),
        ],
    )
    gate_multi_ok = verify_print_execution(
        ticket_multi, plate_path, full_checklist_ack(), tel_multi_ok
    )
    assert gate_multi_ok.allowed is True, gate_multi_ok.reasons

    # Missing slot 16 (AMS 3 slot 4 empty) fails closed
    tel_multi_missing = tel_multi_ok.model_copy(
        update={
            "ams_trays": [
                AmsTrayInfo(ams_id=0, slot=1, tray_id=0, present=True, material_type="PLA"),
                AmsTrayInfo(ams_id=1, slot=2, tray_id=1, present=True, material_type="PLA"),
                AmsTrayInfo(ams_id=3, slot=4, tray_id=3, present=False, material_type="PLA"),
            ]
        }
    )
    gate_multi_fail = verify_print_execution(
        ticket_multi, plate_path, full_checklist_ack(), tel_multi_missing
    )
    assert gate_multi_fail.allowed is False
    assert any("slot 16" in r for r in gate_multi_fail.reasons)

    # External spool vt_tray=254 succeeds when vt_tray present, fails closed when absent
    ticket_vt = stage_print_job(
        proj_dir,
        "v001",
        material_info={"required_ams_slots": [254]},
        repo_root=repo,
    )
    assert ticket_vt.required_ams_slots == [254]
    tel_vt_ok = idle_telemetry(
        ams_trays=[],
        vt_tray=AmsTrayInfo(ams_id=255, slot=254, tray_id=254, present=True, material_type="PLA"),
    )
    assert (
        verify_print_execution(ticket_vt, plate_path, full_checklist_ack(), tel_vt_ok).allowed
        is True
    )
    tel_vt_empty = idle_telemetry(ams_trays=[], vt_tray=None)
    for wrong in ("TPU", "unknown", "PETG-CF"):
        mismatch = idle_telemetry(
            ams_trays=[], vt_tray=AmsTrayInfo(slot=254, present=True, material_type=wrong)
        )
        gate = verify_print_execution(ticket_vt, plate_path, full_checklist_ack(), mismatch)
        assert not gate.allowed and any("material" in r for r in gate.reasons)
    gate_vt_fail = verify_print_execution(ticket_vt, plate_path, full_checklist_ack(), tel_vt_empty)
    assert gate_vt_fail.allowed is False
    assert any("254" in r for r in gate_vt_fail.reasons)

    # 3. ams_id >= 128 fail-closed guard remains strictly enforced in lan_adapter
    tel_ht = PrinterTelemetrySnapshot(
        online=True,
        state=PrinterRunState.IDLE,
        primary_ams_id=128,
        ams_trays=[AmsTrayInfo(ams_id=128, slot=1, tray_id=0, present=True, material_type="PLA")],
    )
    ticket_ht = StagedPrintTicket(
        ticket_id="p099",
        project_id="demo",
        iteration="v001",
        plate_rel_path="iterations/v001/plate.gcode.3mf",
        plate_sha256="a" * 64,
        model_sha256="b" * 64,
        material_ids=[str(MaterialId.PLA_BASIC)],
        required_ams_slots=[1],
        filament_slots=[1],
        tier1_qa_ok=True,
        tier2_slice_ok=True,
        tier3_review_verdict=ReviewVerdict.PASS,
        air_quality_advisory="PLA Basic advisory",
    )
    with pytest.raises(ValueError, match="128"):
        build_positional_ams_mapping(ticket_ht, tel_ht)


def test_multi_ams_and_vt_tray_execution_safety_seams(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fail-closed execution seams for vt_tray=254, multi-AMS 1..16, and mixed slots."""
    repo = setup_isolated_workspace(tmp_path)
    _, proj_dir, iter_dir = setup_staged_print_project(repo)
    log_valid_pass_review(proj_dir, iter_dir)
    plate_path = iter_dir / IterationFiles.PLATE_GCODE_3MF

    # 1. Mixed [1, 254] rejected fail-closed by BOTH stage_print_job and verify_print_execution
    with pytest.raises(PrintGuardError, match="254"):
        stage_print_job(
            proj_dir,
            "v001",
            material_info={"required_ams_slots": [1, 254]},
            repo_root=repo,
        )

    ticket_vt = stage_print_job(
        proj_dir,
        "v001",
        material_info={"required_ams_slots": [254]},
        repo_root=repo,
    )
    assert ticket_vt.required_ams_slots == [254]
    assert ticket_vt.filament_slots == [1]

    tel_both_loaded = idle_telemetry(
        primary_ams_id=0,
        ams_trays=[
            AmsTrayInfo(ams_id=0, slot=1, tray_id=0, present=True, material_type="PLA"),
        ],
        vt_tray=AmsTrayInfo(ams_id=255, slot=254, tray_id=254, present=True, material_type="TPU"),
    )
    gate_mix_req = verify_print_execution(
        ticket_vt.model_copy(update={"required_ams_slots": [1, 254]}),
        plate_path,
        full_checklist_ack(),
        tel_both_loaded,
    )
    assert gate_mix_req.allowed is False
    assert any("254" in r and "mix" in r.lower() for r in gate_mix_req.reasons)

    gate_mix_fil = verify_print_execution(
        ticket_vt.model_copy(update={"filament_slots": [1, 254]}),
        plate_path,
        full_checklist_ack(),
        tel_both_loaded,
    )
    assert gate_mix_fil.allowed is False
    assert any("254" in r and "mix" in r.lower() for r in gate_mix_fil.reasons)

    # 2. Default start_print on vt_tray=254 auto-selects use_ams=False & ams_mapping=[254]
    #    even when AMS slot 1 (PLA) is loaded and slicer reported filament_slots=[1]
    creds = InMemoryCredentialStore(
        {
            "default": PrinterCredentials(
                ip="192.168.1.50", serial="01P00A000000099", access_code="TEST_CODE_99"
            )
        }
    )
    lan = BambuP2SLanAdapter(creds, timeout_s=5.0)
    mqtt_both_loaded = {
        "print": {
            "gcode_state": "IDLE",
            "nozzle_diameter": 0.4,
            "bed_type": "textured_plate",
            "ams": {
                "ams": [
                    {"id": "0", "tray": [{"id": "0", "tray_type": "PLA"}]},
                ]
            },
            "vt_tray": {"id": "254", "tray_type": "PLA"},
        }
    }
    lan.ingest_mqtt_message(mqtt_both_loaded)
    uploaded: list[str] = []
    published: list[dict[str, Any]] = []
    def _fake_upload(_b: bytes, name: str) -> str:
        uploaded.append(name)
        return f"ftp:///cache/{name}"

    monkeypatch.setattr(lan, "_upload_plate_bytes", _fake_upload)
    monkeypatch.setattr(lan, "_publish", lambda payload: published.append(dict(payload)))

    gate_vt = lan.start_print(ticket_vt, plate_path, full_checklist_ack())
    assert gate_vt.allowed is True, gate_vt.reasons
    assert len(published) == 1
    assert published[0]["print"]["use_ams"] is False
    assert published[0]["print"]["ams_mapping"] == [254]
    last_name = published[-1]["print"]["subtask_name"]
    lan.ingest_mqtt_message({"print": {"gcode_state": "RUNNING", "subtask_name": last_name}})

    # Explicit use_ams=True on vt_tray=254 fails closed BEFORE any upload or MQTT publish
    lan.ingest_mqtt_message(mqtt_both_loaded)
    uploaded.clear()
    published.clear()
    with pytest.raises(ValueError, match="254"):
        lan.start_print(ticket_vt, plate_path, full_checklist_ack(), use_ams=True)
    assert uploaded == []
    assert published == []
    with pytest.raises(ValueError, match="254"):
        build_positional_ams_mapping(ticket_vt, tel_both_loaded)

    # MockP2SAdapter also auto-selects use_ams=False and rejects explicit use_ams=True on vt_tray
    mock_adapter = MockP2SAdapter(online=True, state=PrinterRunState.IDLE)
    mock_adapter._telemetry = mock_adapter._telemetry.model_copy(
        update={
            "vt_tray": AmsTrayInfo(
                ams_id=255, slot=254, tray_id=254, present=True, material_type="PLA"
            )
        }
    )
    with pytest.raises(ValueError, match="254"):
        mock_adapter.start_print(ticket_vt, plate_path, full_checklist_ack(), use_ams=True)
    mock_gate = mock_adapter.start_print(ticket_vt, plate_path, full_checklist_ack())
    assert mock_gate.allowed is True, mock_gate.reasons
    mock_start_cmds = [c for c in mock_adapter.command_log if c["action"] == "start_print"]
    assert len(mock_start_cmds) == 1
    assert mock_start_cmds[0]["use_ams"] is False

    # 3. use_ams=False with empty filament_slots OR filament_slots=[254] -> [254] (never 254 items)
    for fil_slots in ([], [254]):
        lan.ingest_mqtt_message(mqtt_both_loaded)
        published.clear()
        t_empty_fil = ticket_vt.model_copy(update={"filament_slots": fil_slots})
        gate_empty = lan.start_print(
            t_empty_fil, plate_path, full_checklist_ack(), use_ams=False
        )
        assert gate_empty.allowed is True, gate_empty.reasons
        assert len(published) == 1
        assert published[0]["print"]["use_ams"] is False
        assert published[0]["print"]["ams_mapping"] == [254]
        assert len(published[0]["print"]["ams_mapping"]) == 1
        last_name = published[-1]["print"]["subtask_name"]
        lan.ingest_mqtt_message({"print": {"gcode_state": "RUNNING", "subtask_name": last_name}})

    # 4. Multi-AMS [1, 6, 16] maps cleanly across AMS 0, 1, 3 -> length-16 positional array
    ticket_multi = stage_print_job(
        proj_dir,
        "v001",
        material_info={"required_ams_slots": [1, 6, 16]},
        repo_root=repo,
    ).model_copy(update={"filament_slots": [1, 6, 16]})
    mqtt_multi = {
        "print": {
            "gcode_state": "IDLE",
            "nozzle_diameter": 0.4,
            "bed_type": "textured_plate",
            "ams": {
                "ams": [
                    {"id": "0", "tray": [{"id": "0", "tray_type": "PLA"}]},
                    {"id": "1", "tray": [{"id": "1", "tray_type": "PLA"}]},
                    {"id": "3", "tray": [{"id": "3", "tray_type": "PLA"}]},
                ]
            },
        }
    }
    tel_multi = lan.ingest_mqtt_message(mqtt_multi)
    expected_multi_mapping = [0, -1, -1, -1, -1, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, 15]
    assert build_positional_ams_mapping(ticket_multi, tel_multi) == expected_multi_mapping

    published.clear()
    gate_multi = lan.start_print(ticket_multi, plate_path, full_checklist_ack())
    assert gate_multi.allowed is True, gate_multi.reasons
    assert len(published) == 1
    assert published[0]["print"]["use_ams"] is True
    assert published[0]["print"]["ams_mapping"] == expected_multi_mapping

    # Multi-AMS with missing AMS 0 (only units 1 & 3) must fail closed for slot 1 (no collision!)
    tel_no_ams0 = idle_telemetry(
        primary_ams_id=1,
        ams_trays=[
            AmsTrayInfo(ams_id=1, slot=1, tray_id=0, present=True, material_type="PLA"),
            AmsTrayInfo(ams_id=1, slot=2, tray_id=1, present=True, material_type="PLA"),
            AmsTrayInfo(ams_id=3, slot=4, tray_id=3, present=True, material_type="PLA"),
        ],
    )
    gate_no_ams0 = verify_print_execution(
        ticket_multi, plate_path, full_checklist_ack(), tel_no_ams0
    )
    assert gate_no_ams0.allowed is False
    assert any("slot 1" in r.lower() for r in gate_no_ams0.reasons)
    with pytest.raises(ValueError, match="slot 1 on AMS unit 0"):
        build_positional_ams_mapping(ticket_multi, tel_no_ams0)

    # Multi-AMS with missing slot 16 fails closed in build_positional_ams_mapping
    tel_no_slot16 = idle_telemetry(
        primary_ams_id=0,
        ams_trays=[
            AmsTrayInfo(ams_id=0, slot=1, tray_id=0, present=True, material_type="PLA"),
            AmsTrayInfo(ams_id=1, slot=2, tray_id=1, present=True, material_type="PLA"),
        ],
    )
    with pytest.raises(ValueError, match="slot 16"):
        build_positional_ams_mapping(ticket_multi, tel_no_slot16)


# ---------------------------------------------------------------------------
# 4. library.__all__ parity, zero eager OCCT/py_gearworks, catalog search/snippets
# ---------------------------------------------------------------------------


def test_p2_library_exports_lazy_import_and_bilingual_catalog_search() -> None:
    """Verify P2 rails/gears/compute_lever_play exports, lazy loading, and RU+EN catalog hits."""
    # 1. Exact parity between library.__all__ and harness.cad_lib.__all__
    assert library.__all__ == cad_lib.__all__
    p2_expected = {
        "LeverPlayResult",
        "compute_lever_play",
        "picatinny_rail",
        "picatinny_clamp",
        "arca_swiss_plate",
        "arca_swiss_clamp",
        "din_rail_clip",
        "vslot_2020_t_nut",
        "vslot_2020_bracket",
        "printable_spur_gear",
        "printable_helical_gear",
        "printable_herringbone_gear",
        "gear_center_distance",
        "gear_pitch_diameter",
        "gear_mesh_phase_deg",
        "default_gear_backlash_mm",
    }
    assert p2_expected.issubset(set(library.__all__))

    # 2. Zero eager import of OCP / build123d / py_gearworks on catalog + library import
    probe = (
        "import sys\n"
        "import harness.cad_lib.catalog as cat\n"
        "import harness.cad_lib as cad_lib\n"
        "import library\n"
        "assert 'rails' in cat.list_cad_categories()\n"
        "assert 'gears' in cat.list_cad_categories()\n"
        "assert library.__all__ == cad_lib.__all__\n"
        "heavy = [m for m in ('OCP', 'build123d', 'py_gearworks', 'trimesh', 'manifold3d') "
        "if m in sys.modules]\n"
        "assert not heavy, f'Eager native import leaked: {heavy}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"

    # 3. Bilingual RU + EN search discovers rails, gears, and compute_lever_play
    cats = list_cad_categories()
    assert "rails" in cats and "gears" in cats

    bilingual_queries = [
        ("picatinny", {"picatinny_rail", "picatinny_clamp"}),
        ("пикатинни", {"picatinny_rail", "picatinny_clamp"}),
        ("arca swiss", {"arca_swiss_plate", "arca_swiss_clamp"}),
        ("штативная площадка", {"arca_swiss_plate"}),
        ("din rail", {"din_rail_clip"}),
        ("дин рейка", {"din_rail_clip"}),
        ("2020 t-nut", {"vslot_2020_t_nut"}),
        ("уголок 2020", {"vslot_2020_bracket"}),
        ("herringbone gear", {"printable_herringbone_gear"}),
        ("шевронная шестерня", {"printable_herringbone_gear"}),
        ("прямозубая шестерня", {"printable_spur_gear"}),
        ("межосевое расстояние", {"gear_center_distance"}),
        ("lever play", {"compute_lever_play"}),
        ("люфт рычага", {"compute_lever_play"}),
    ]
    for query, expected_top3 in bilingual_queries:
        hits = search_cad_library(query, limit=5)
        assert hits, f"Expected catalog hits for {query!r}"
        top3 = {h.spec.name for h in hits[:3]}
        assert top3 & expected_top3, f"Query {query!r}: top3={top3} missed {expected_top3}"

    # 4. Every newly added P2 catalog component snippet passes AST check and builds a valid solid
    for comp_name in (
        "compute_lever_play",
        "picatinny_rail",
        "picatinny_clamp",
        "arca_swiss_plate",
        "arca_swiss_clamp",
        "din_rail_clip",
        "vslot_2020_t_nut",
        "vslot_2020_bracket",
        "printable_spur_gear",
        "printable_helical_gear",
        "printable_herringbone_gear",
        "gear_center_distance",
        "gear_pitch_diameter",
        "gear_mesh_phase_deg",
        "default_gear_backlash_mm",
    ):
        spec = get_cad_component(comp_name)
        assert spec is not None, f"Missing catalog spec for {comp_name}"
        violations = validate_cad_script_ast("import build123d as bd\n" + spec.usage_snippet + "\n")
        assert not violations, f"{comp_name} snippet violated CAD AST sandbox: {violations}"
        ns: dict[str, Any] = {"bd": bd}
        exec(spec.usage_snippet, ns)
        res = ns["result"]
        assert isinstance(res, bd.Shape) and res.is_valid and list(res.solids())

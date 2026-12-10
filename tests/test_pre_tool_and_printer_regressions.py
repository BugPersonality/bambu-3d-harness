"""Wave 2 regression tests for PreToolUse fail-closed fixes, _artifact_proofs, and printer split."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from harness.cad_lib.profiles import default_calibration_profile
from harness.config import IterationFiles, resolve_repo_root
from harness.contracts import (
    CriticReviewRecord,
    FilamentUsage,
    GeometryQAReport,
    MaterialId,
    PrintChecklistAck,
    PrinterConnectionMode,
    PrinterRunState,
    PrinterTelemetrySnapshot,
    ReviewEvidenceHashes,
    ReviewVerdict,
    SlicerQAReport,
    StagedPrintTicket,
)
from harness.guards._artifact_proofs import (
    resolve_contained,
    verify_geometry_qa_artifact,
    verify_slicer_qa_artifact,
)
from harness.guards.lock_guard import evaluate_pre_tool_lock
from harness.guards.pre_tool import evaluate_hook_payload
from harness.guards.print_guard import PrintGuardError, stage_print_job
from harness.guards.review_guard import verify_review_evidence
from harness.io_atomic import sha256_file
from harness.printer.base import PrinterAdapter
from harness.printer.mock_adapter import default_p2s_ams_trays
from harness.project import create_project, lock_iteration, next_iteration

REPO_ROOT = resolve_repo_root()
HOOK_SCRIPT = REPO_ROOT / "plugin" / "hooks" / "pre_tool_guard.py"


def _run_hook_subprocess(payload: dict[str, Any]) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, str(HOOK_SCRIPT)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT / "plugin"),
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"Hook failed: {proc.stderr!r}"
    data = json.loads(proc.stdout)
    assert isinstance(data, dict)
    return data


# ---------------------------------------------------------------------------
# 1. Phase 0 Fail-Closed Shell Recursion & Printer Adapter Bypass Hardening
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "nested_cmd",
    [
        "(((((((mosquitto_pub -h 192.168.1.50 -p 8883 -t x -m y)))))))",
        "{ { { { { { { mosquitto_pub -h 192.168.1.50 -p 8883 -t x -m y; }; }; }; }; }; }; }",
        "echo $(echo $(echo $(echo $(echo $(echo $(echo $(mosquitto_pub -p 8883)))))))",
        "(((((((echo benign)))))))",
    ],
)
def test_pre_tool_guard_fails_closed_on_deep_shell_nesting(nested_cmd: str) -> None:
    """Nesting deeper than _MAX_SHELL_RECURSION (6) MUST fail closed (deny), never allow."""
    payload = {
        "hookEventName": "PreToolUse",
        "cwd": str(REPO_ROOT),
        "toolCall": {
            "id": "call_nest",
            "name": "run_command",
            "args": {"CommandLine": nested_cmd},
        },
    }
    direct = evaluate_hook_payload(payload)
    assert direct["decision"] == "deny"
    assert "recursion depth" in direct["reason"].lower()

    via_shim = _run_hook_subprocess(payload)
    assert via_shim["decision"] == "deny"
    assert "recursion depth" in via_shim["reason"].lower()


def test_pre_tool_guard_allows_empty_or_whitespace_shell_command() -> None:
    """Whitespace-only shell strings still return allow (not tripped by recursion guard)."""
    res = evaluate_hook_payload(
        {
            "hookEventName": "PreToolUse",
            "cwd": str(REPO_ROOT),
            "toolCall": {
                "id": "call_ws",
                "name": "run_command",
                "args": {"CommandLine": "   "},
            },
        }
    )
    assert res["decision"] == "allow"


@pytest.mark.parametrize(
    "bypass_cmd",
    [
        'python3 -c "adapter.upload_plate(p)"',
        'uv run python -c "x.upload_plate(\'plate.gcode.3mf\')"',
        "python3 -c 'from harness.printer.lan_adapter import BambuP2SLanAdapter'",
        "python3 -c 'from harness.printer.ftps import ImplicitFTP_TLS'",
        "python3 <<'EOF'\nadapter.upload_plate('plate.gcode.3mf')\nEOF",
    ],
)
def test_pre_tool_guard_blocks_upload_plate_and_split_printer_submodules(
    bypass_cmd: str,
) -> None:
    """Inline scripts calling upload_plate or importing split printer modules are denied."""
    payload = {
        "hookEventName": "PreToolUse",
        "cwd": str(REPO_ROOT),
        "toolCall": {
            "id": "call_upload_plate",
            "name": "run_command",
            "args": {"CommandLine": bypass_cmd},
        },
    }
    res = evaluate_hook_payload(payload)
    assert res["decision"] == "deny", f"Expected deny for {bypass_cmd!r}"


def test_evaluate_pre_tool_lock_delegates_to_unified_path_policy(tmp_path: Path) -> None:
    """lock_guard.evaluate_pre_tool_lock enforces config.json, file:// URIs, cwd, and patches."""
    proj_dir = create_project(
        slug="unified-lock-policy",
        goal="Verify lock_guard delegates cleanly to pre_tool.path_policy",
        repo_root=tmp_path,
        date_str="2026-12-09",
    )
    v1 = next_iteration(proj_dir, summary="locked", repo_root=tmp_path)
    (v1 / "model.py").write_text("# v1\n", encoding="utf-8")
    lock_iteration(proj_dir, "v001", reason="Freeze baseline")

    # 1. ~/.gemini/config/config.json blocked via evaluate_pre_tool_lock too
    res_cfg = evaluate_pre_tool_lock({"Path": "~/.gemini/config/config.json"})
    assert res_cfg["decision"] == "deny"

    # 2. Relative path resolved with explicit agent_cwd
    res_rel = evaluate_pre_tool_lock({"Path": "iterations/v001/model.py"}, agent_cwd=str(proj_dir))
    assert res_rel["decision"] == "deny"

    # 3. file:// URI targeting locked file
    res_uri = evaluate_pre_tool_lock({"Path": (v1 / "model.py").as_uri()})
    assert res_uri["decision"] == "deny"

    # 4. apply_patch payload targeting locked file
    patch_body = "*** Begin Patch\n*** Update File: iterations/v001/model.py\n@@\n*** End Patch"
    res_patch = evaluate_pre_tool_lock({"patch": patch_body}, agent_cwd=str(proj_dir))
    assert res_patch["decision"] == "deny"


# ---------------------------------------------------------------------------
# 2. PrinterAdapter Template Method Enforcement & Lazy Import Isolation
# ---------------------------------------------------------------------------
class _MinimalRecordingAdapter(PrinterAdapter):
    """Minimal concrete PrinterAdapter subclass testing Template Method enforcement."""

    def __init__(self, telemetry: PrinterTelemetrySnapshot) -> None:
        self._telemetry = telemetry
        self.executed_prints: list[dict[str, Any]] = []
        self.executed_dries: list[dict[str, Any]] = []

    def connect(self) -> None:
        return None

    def disconnect(self) -> None:
        return None

    def get_telemetry(self) -> PrinterTelemetrySnapshot:
        return self._telemetry

    def list_files(self, remote_dir: str | None = None) -> list[str]:
        _ = remote_dir
        return []

    def upload_plate(self, local_plate_path: Path, remote_filename: str | None = None) -> str:
        name = remote_filename or local_plate_path.name
        return f"ftp:///cache/{name}"

    def _execute_start_print(
        self,
        *,
        staged_ticket: StagedPrintTicket,
        plate_path: Path,
        plate_bytes: bytes,
        remote_name: str,
        use_ams: bool,
        ams_mapping: list[int] | None,
    ) -> None:
        self.executed_prints.append(
            {
                "ticket_id": staged_ticket.ticket_id,
                "plate_path": plate_path,
                "plate_bytes": plate_bytes,
                "remote_name": remote_name,
                "use_ams": use_ams,
                "ams_mapping": ams_mapping,
            }
        )

    def pause_print(self) -> bool:
        return True

    def _execute_start_ams_drying(
        self,
        *,
        temp_c: float,
        duration_h: float,
        rotate_tray: bool,
        ams_id: int,
    ) -> None:
        self.executed_dries.append(
            {
                "temp_c": temp_c,
                "duration_h": duration_h,
                "rotate_tray": rotate_tray,
                "ams_id": ams_id,
            }
        )

    def stop_ams_drying(self, ams_id: int = 0) -> bool:
        _ = ams_id
        return True

    def set_chamber_light(self, on: bool) -> bool:
        _ = on
        return True

    def capture_bed_snapshot(self, output_path: Path) -> Path:
        return output_path


def test_printer_adapter_template_method_enforces_print_and_ams_gates(tmp_path: Path) -> None:
    """Minimal PrinterAdapter subclass inherits fail-closed print & AMS drying gates."""
    telemetry = PrinterTelemetrySnapshot(
        mode=PrinterConnectionMode.MOCK,
        online=True,
        state=PrinterRunState.IDLE,
        nozzle_diameter_mm=0.4,
        plate_type="textured_pei",
        ams_trays=default_p2s_ams_trays(),
        has_external_24v_adapter=False,
    )
    adapter = _MinimalRecordingAdapter(telemetry)

    plate = tmp_path / "plate.gcode.3mf"
    plate_raw = b"PK\x03\x04verified-template-method-plate"
    plate.write_bytes(plate_raw)
    plate_sha = sha256_file(plate)

    ticket = StagedPrintTicket(
        ticket_id="p001",
        project_id="2026-12-09-template",
        iteration="v001",
        plate_rel_path="iterations/v001/plate.gcode.3mf",
        plate_sha256=plate_sha,
        model_sha256=plate_sha,
        material_ids=[str(MaterialId.PLA_BASIC)],
        required_ams_slots=[1],
        expected_nozzle_mm=0.4,
        expected_plate_type="textured_pei",
        estimated_time_s=600,
        total_weight_g=10.0,
        tier1_qa_ok=True,
        tier2_slice_ok=True,
        tier3_review_verdict=ReviewVerdict.PASS,
        air_quality_advisory="PLA Basic in 15 m² study.",
    )
    full_ack = PrintChecklistAck(
        bed_clear_confirmed=True,
        plate_clean_and_correct=True,
        material_and_ventilation_ok=True,
        nozzle_and_preview_verified=True,
    )

    # 1. Incomplete checklist -> blocked BEFORE _execute_start_print!
    partial_ack = full_ack.model_copy(update={"bed_clear_confirmed": False})
    blocked_ack = adapter.start_print(ticket, plate, partial_ack)
    assert blocked_ack.allowed is False
    assert adapter.executed_prints == []

    # 2. Tampered plate -> blocked with raise_on_block=True BEFORE _execute_start_print!
    plate.write_bytes(b"PK\x03\x04TAMPERED")
    with pytest.raises(PrintGuardError, match="SHA-256 mismatch"):
        adapter.start_print(ticket, plate, full_ack, raise_on_block=True)
    assert adapter.executed_prints == []

    # 3. Valid plate + full ack -> _execute_start_print receives exact verified bytes!
    plate.write_bytes(plate_raw)
    ok_print = adapter.start_print(ticket, plate, full_ack)
    assert ok_print.allowed is True
    assert len(adapter.executed_prints) == 1
    assert adapter.executed_prints[0]["plate_bytes"] == plate_raw

    # 4. Unsafe >48 C AMS dry with PLA trays loaded -> blocked BEFORE _execute_start_ams_drying!
    blocked_dry = adapter.start_ams_drying(
        temp_c=65.0, duration_h=8.0, human_pla_removed_confirmed=True
    )
    assert blocked_dry.allowed is False
    assert adapter.executed_dries == []

    # 5. Safe 45 C AMS dry while IDLE -> _execute_start_ams_drying runs!
    ok_dry = adapter.start_ams_drying(temp_c=45.0, duration_h=6.0)
    assert ok_dry.allowed is True
    assert len(adapter.executed_dries) == 1
    assert adapter.executed_dries[0]["temp_c"] == 45.0


def test_printer_lazy_imports_and_default_trays_calibration_parity() -> None:
    """telemetry.py pulls zero PIL/paho/httpx; p2s_adapter/mock_adapter avoid eager PIL."""
    checks = [
        (
            "harness.printer.telemetry",
            ("PIL", "paho", "httpx", "keyring", "OCP", "build123d", "trimesh"),
        ),
        (
            "harness.printer.mock_adapter",
            ("PIL", "paho", "httpx", "OCP", "build123d", "trimesh"),
        ),
        (
            "harness.printer.p2s_adapter",
            ("PIL", "OCP", "build123d", "trimesh"),
        ),
    ]
    for mod_name, forbidden in checks:
        code = (
            f"import {mod_name}, sys; "
            f"bad = [m for m in {forbidden!r} if m in sys.modules]; "
            "assert not bad, f'Unexpected eager imports in " + mod_name + ": {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    # Verify default_p2s_ams_trays stays synced with default_calibration_profile().ams_slots
    cal = default_calibration_profile()
    trays = default_p2s_ams_trays()
    assert len(trays) == len(cal.ams_slots)
    for tray, slot_cfg in zip(trays, cal.ams_slots, strict=True):
        assert tray.slot == slot_cfg.slot
        assert tray.color_hex == slot_cfg.color_hex


# ---------------------------------------------------------------------------
# 3. Shared _artifact_proofs Parity Across review_guard & print_guard
# ---------------------------------------------------------------------------
def test_artifact_proofs_shared_containment_and_sha_parity(tmp_path: Path) -> None:
    """Both review_guard and print_guard enforce identical containment & SHA-256 bindings."""
    proj_dir = create_project(
        slug="artifact-proof-parity",
        goal="Verify shared _artifact_proofs module",
        repo_root=tmp_path,
        date_str="2026-12-09",
    )
    iter_dir = next_iteration(proj_dir, summary="v001", repo_root=tmp_path)

    # 1. Containment rejects traversal & NUL bytes
    assert resolve_contained(iter_dir, "../v001/model.3mf") is not None
    assert resolve_contained(iter_dir, "../../outside.3mf") is None
    assert resolve_contained(iter_dir, "model.3mf\x00.txt") is None

    # 2. Populate valid model, qa-geometry, plate, qa-slice
    model_path = iter_dir / IterationFiles.MODEL_3MF
    model_path.write_bytes(b"PK\x03\x04valid-model")
    model_sha = sha256_file(model_path)

    geom = GeometryQAReport(
        ok=True,
        status="pass",
        material=str(MaterialId.PLA_BASIC),
        part_materials=[str(MaterialId.PLA_BASIC)],
        model_path=f"iterations/v001/{IterationFiles.MODEL_3MF}",
        model_sha256=model_sha,
        bbox_mm=(40.0, 30.0, 20.0),
    )
    geom_path = iter_dir / IterationFiles.QA_GEOMETRY
    geom_path.write_text(geom.model_dump_json(indent=2), encoding="utf-8")
    geom_sha = sha256_file(geom_path)

    plate_path = iter_dir / IterationFiles.PLATE_GCODE_3MF
    plate_path.write_bytes(b"PK\x03\x04valid-plate")
    plate_sha = sha256_file(plate_path)

    slice_rep = SlicerQAReport(
        ok=True,
        status="pass",
        plate_path=f"iterations/v001/{IterationFiles.PLATE_GCODE_3MF}",
        plate_sha256=plate_sha,
        model_sha256=model_sha,
        estimated_time_s=900,
        layer_count=50,
        total_weight_g=12.0,
        filament_usage=[FilamentUsage(slot=1, material="PLA", used_g=12.0)],
    )
    slice_path = iter_dir / IterationFiles.QA_SLICE
    slice_path.write_text(slice_rep.model_dump_json(indent=2), encoding="utf-8")
    slice_sha = sha256_file(slice_path)

    gp = verify_geometry_qa_artifact(proj_dir, iter_dir, "v001")
    assert gp.reasons == []
    assert gp.model_sha256 == model_sha
    assert gp.qa_sha256 == geom_sha

    sp = verify_slicer_qa_artifact(
        proj_dir,
        iter_dir,
        "v001",
        actual_model_sha=model_sha,
        actual_plate_sha=plate_sha,
    )
    assert sp.reasons == []
    assert sp.qa_sha256 == slice_sha

    # 3. Tamper model by 1 byte -> BOTH review_guard and stage_print_job fail closed identically!
    model_path.write_bytes(b"PK\x03\x04TAMPERED-model")
    fake_review = CriticReviewRecord(
        iteration="v001",
        verdict=ReviewVerdict.PASS,
        summary="Attempt pass on tampered model",
        evidence=ReviewEvidenceHashes(
            model_sha256=model_sha,
            qa_geometry_sha256=geom_sha,
            qa_slice_sha256=slice_sha,
            plate_sha256=plate_sha,
            render_sha256={"sheet1_iso.png": "0" * 64},
        ),
    )
    rev_gate = verify_review_evidence(proj_dir, fake_review, slicer_available=True)
    assert rev_gate.allowed is False
    assert any("tampered" in r for r in rev_gate.reasons)

    with pytest.raises(PrintGuardError, match="tampered"):
        stage_print_job(proj_dir, "v001", require_tier3_pass=False)

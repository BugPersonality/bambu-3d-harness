"""Tests for printer onboarding, read-only smoke-test, Touch-ID execute, and studio serve CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from harness.cli import _build_parser
from harness.cli import main as cli_main
from harness.cli_printer import (
    run_printer_execute,
    run_printer_forget,
    run_printer_setup,
    run_printer_smoke_test,
    run_printer_status,
    run_studio_serve,
)
from harness.config import IterationFiles, PrintFiles, ProjectFiles
from harness.contracts import (
    PrinterConnectionMode,
    PrinterRunState,
    PrinterTelemetrySnapshot,
    ProjectPhase,
    StagedPrintTicket,
)
from harness.guards.print_guard import stage_print_job
from harness.printer.keychain import InMemoryCredentialStore, PrinterCredentials
from harness.printer.local_auth import CallbackLocalAuthVerifier, LocalAuthResult
from harness.printer.mock_adapter import MockP2SAdapter
from harness.printer.watchdog import PrintWatchdog
from harness.project import load_project_state, read_ledger, set_project_phase, sha256_file
from tests.factories import (
    log_valid_pass_review,
    setup_staged_print_project,
    valid_png_bytes,
)


def test_printer_setup_forbids_access_code_cli_flag_and_redacts_secrets(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = _build_parser()
    # Passing --access-code MUST be rejected by argparse (zero secret in shell history/argv!)
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(
            ["printer", "setup", "--ip", "192.168.1.50", "--serial", "SER1", "--access-code", "BAD"]
        )
    assert exc_info.value.code == 2

    store = InMemoryCredentialStore()
    args = parser.parse_args(["printer", "setup", "--json"])
    prompts = iter(["192.168.1.50", "01P00A_SERIAL_77"])
    rc = run_printer_setup(
        args,
        store=store,
        input_fn=lambda _p: next(prompts),
        getpass_fn=lambda _p: "TOP_SECRET_LAN_CODE",
    )
    assert rc == 0
    out = capsys.readouterr().out
    for secret in ("192.168.1.50", "01P00A_SERIAL_77", "TOP_SECRET_LAN_CODE"):
        assert secret not in out
    data = json.loads(out)
    assert data["ok"] is True
    assert data["stored"] is True
    assert data["credentials"]["access_code"] == "***"

    loaded = store.get_credentials()
    assert loaded is not None
    assert loaded.ip == "192.168.1.50"
    assert loaded.serial == "01P00A_SERIAL_77"
    assert loaded.access_code == "TOP_SECRET_LAN_CODE"

    # Status shows configured=True with fully redacted values
    status_args = parser.parse_args(["printer", "status", "--mock", "--json"])
    rc_st = run_printer_status(status_args, store=store)
    assert rc_st == 0
    st_out = capsys.readouterr().out
    for secret in ("192.168.1.50", "01P00A_SERIAL_77", "TOP_SECRET_LAN_CODE"):
        assert secret not in st_out
    st_data = json.loads(st_out)
    assert st_data["configured"] is True
    assert st_data["telemetry"]["state"] == "IDLE"

    # Forget removes credentials cleanly
    forget_args = parser.parse_args(["printer", "forget", "--json"])
    assert run_printer_forget(forget_args, store=store) == 0
    fg_data = json.loads(capsys.readouterr().out)
    assert fg_data["removed"] is True
    assert store.has_credentials() is False

    # Second forget is idempotent (removed=False)
    assert run_printer_forget(forget_args, store=store) == 0
    assert json.loads(capsys.readouterr().out)["removed"] is False


def test_printer_smoke_test_mock_and_lan_read_only_zero_actuation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = _build_parser()
    dump_dir = tmp_path / "smoke_dump"

    # Track that ZERO actuation methods are ever invoked by smoke-test
    actuation_calls: list[str] = []

    class _ReadOnlyAuditMockAdapter(MockP2SAdapter):
        def _execute_start_print(self, **kwargs: Any) -> None:
            actuation_calls.append("start_print")
            super()._execute_start_print(**kwargs)

        def _execute_start_ams_drying(self, **kwargs: Any) -> None:
            actuation_calls.append("start_ams_drying")
            super()._execute_start_ams_drying(**kwargs)

        def pause_print(self) -> bool:
            actuation_calls.append("pause_print")
            return super().pause_print()

        def resume_print(self, *, expected_job_name: str | None = None) -> bool:
            actuation_calls.append("resume_print")
            return super().resume_print()

        def stop_print(self, *, expected_job_name: str | None = None) -> bool:
            actuation_calls.append("stop_print")
            return super().stop_print()

        def skip_objects(self, obj_ids: Any, *, expected_job_name: str | None = None) -> bool:
            actuation_calls.append("skip_objects")
            return super().skip_objects(obj_ids)

        def set_chamber_light(self, on: bool) -> bool:
            actuation_calls.append("set_chamber_light")
            return super().set_chamber_light(on)

    # 1. Mock mode with dump-dir -> MQTT + FTPS + camera all pass, zero actuation
    smoke_args = parser.parse_args(
        ["printer", "smoke-test", "--mock", "--dump-dir", str(dump_dir), "--json"]
    )
    rc = run_printer_smoke_test(smoke_args, adapter_factory=_ReadOnlyAuditMockAdapter)
    assert rc == 0
    assert actuation_calls == []
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["steps"]["mqtt_telemetry"]["status"] == "pass"
    assert report["steps"]["ftps_probe"]["status"] == "pass"
    assert report["steps"]["camera"]["status"] == "pass"
    assert (dump_dir / "smoke_report.json").is_file()
    assert (dump_dir / "bed_snapshot.png").is_file()

    # 2. LAN mode with fake FTPS + fake adapter: --skip-ftps-write, --skip-camera, & redaction
    creds = PrinterCredentials(
        ip="10.0.0.42",
        serial="01P00A_SMOKE_99",
        access_code="SMOKE_SECRET_88",
    )
    store = InMemoryCredentialStore({"default": creds})
    ftps_ops: list[str] = []

    class _FakeFTP:
        def connect(self, host: str, port: int, timeout: float) -> str:
            ftps_ops.append(f"connect:{port}")
            return "220 ok"

        def login(self, user: str, passwd: str) -> str:
            assert user == "bblp" and passwd == "SMOKE_SECRET_88"
            ftps_ops.append("login")
            return "230 ok"

        def prot_p(self) -> str:
            ftps_ops.append("prot_p")
            return "200 ok"

        def cwd(self, d: str) -> str:
            ftps_ops.append(f"cwd:{d}")
            return "250 ok"

        def nlst(self) -> list[str]:
            ftps_ops.append("nlst")
            return ["test.gcode.3mf"]

        def storbinary(self, cmd: str, fp: Any) -> str:
            ftps_ops.append(f"stor:{cmd}")
            return "226 ok"

        def delete(self, name: str) -> str:
            ftps_ops.append(f"delete:{name}")
            return "250 ok"

        def quit(self) -> str:
            ftps_ops.append("quit")
            return "221 bye"

    lan_dump = tmp_path / "lan_dump"
    lan_args = parser.parse_args(
        ["printer", "smoke-test", "--dump-dir", str(lan_dump), "--json"]
    )
    rc_lan = run_printer_smoke_test(
        lan_args,
        store=store,
        adapter_factory=_ReadOnlyAuditMockAdapter,
        ftps_factory=lambda _t: _FakeFTP(),  # type: ignore[arg-type,return-value]
    )
    assert rc_lan == 0
    assert any(op.startswith("stor:") for op in ftps_ops)
    assert any(op.startswith("delete:") for op in ftps_ops)
    assert actuation_calls == []
    lan_out = capsys.readouterr().out
    for secret in ("10.0.0.42", "01P00A_SMOKE_99", "SMOKE_SECRET_88"):
        assert secret not in lan_out
        assert secret not in (lan_dump / "smoke_report.json").read_text(encoding="utf-8")

    # Now with --skip-ftps-write and --skip-camera
    ftps_ops.clear()
    skip_args = parser.parse_args(
        ["printer", "smoke-test", "--skip-ftps-write", "--skip-camera", "--json"]
    )
    rc_skip = run_printer_smoke_test(
        skip_args,
        store=store,
        adapter_factory=_ReadOnlyAuditMockAdapter,
        ftps_factory=lambda _t: _FakeFTP(),  # type: ignore[arg-type,return-value]
    )
    assert rc_skip == 0
    assert not any(op.startswith("stor:") for op in ftps_ops)
    skip_rep = json.loads(capsys.readouterr().out)
    assert skip_rep["steps"]["camera"]["status"] == "skipped"


def test_printer_execute_requires_checklist_touch_id_and_sha256_integrity(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = _build_parser()
    pid, proj_dir, iter_dir = setup_staged_print_project(tmp_path)
    log_valid_pass_review(proj_dir, iter_dir)
    ticket = stage_print_job(proj_dir, "v001", repo_root=tmp_path)
    plate_path = iter_dir / IterationFiles.PLATE_GCODE_3MF
    orig_plate_bytes = plate_path.read_bytes()
    expected_sha = sha256_file(plate_path)
    adapter = MockP2SAdapter()

    # 1. Incomplete checklist fails closed BEFORE Touch ID is even invoked
    touch_verifier = CallbackLocalAuthVerifier(lambda _ctx: True)
    args_incomplete = parser.parse_args(
        ["printer", "execute", pid, ticket.ticket_id, "--mock", "--bed-clear", "--json"]
    )
    rc_inc = run_printer_execute(
        args_incomplete,
        tmp_path,
        auth_verifier=touch_verifier,
        adapter_factory=lambda: adapter,
        input_fn=lambda _p: "n",
    )
    assert rc_inc == 2
    assert len(touch_verifier.calls) == 0
    assert adapter.get_telemetry().state is PrinterRunState.IDLE
    assert json.loads(capsys.readouterr().out)["error"] == "checklist_incomplete"

    # 2. Denied Touch ID blocks execution BEFORE touching printer
    deny_verifier = CallbackLocalAuthVerifier(
        lambda _ctx: LocalAuthResult(False, "denied", "Touch ID rejected")
    )
    args_full = parser.parse_args(
        [
            "printer",
            "execute",
            pid,
            ticket.ticket_id,
            "--mock",
            "--bed-clear",
            "--plate-verified",
            "--ventilation-ok",
            "--nozzle-verified",
            "--json",
        ]
    )
    rc_deny = run_printer_execute(
        args_full,
        tmp_path,
        auth_verifier=deny_verifier,
        adapter_factory=lambda: adapter,
    )
    assert rc_deny == 2
    assert len(deny_verifier.calls) == 1
    assert deny_verifier.calls[0].ticket_id == ticket.ticket_id
    assert deny_verifier.calls[0].iteration == ticket.iteration
    assert deny_verifier.calls[0].view_id == ticket.view_id
    assert deny_verifier.calls[0].view_revision == ticket.view_revision
    assert deny_verifier.calls[0].plate_sha256 == expected_sha
    assert adapter.get_telemetry().state is PrinterRunState.IDLE
    assert json.loads(capsys.readouterr().out)["error"] == "local_auth_denied"

    # 3. Tampered plate.gcode.3mf AFTER staging still fails closed even after Touch ID approval
    tampered = bytearray(orig_plate_bytes)
    tampered[-1] ^= 0x01
    plate_path.chmod(0o644)
    plate_path.write_bytes(bytes(tampered))
    ok_verifier = CallbackLocalAuthVerifier(lambda _ctx: True)
    tamper_adapter = MockP2SAdapter()
    rc_tamper = run_printer_execute(
        args_full,
        tmp_path,
        auth_verifier=ok_verifier,
        adapter_factory=lambda: tamper_adapter,
    )
    assert rc_tamper == 2
    tamper_out = json.loads(capsys.readouterr().out)
    assert tamper_out["error"] == "safety_gate_blocked"
    assert any("SHA-256" in r for r in tamper_out["reasons"])
    # The entire adapter lifetime is skipped for a mismatched plate.
    assert tamper_adapter.get_telemetry().state is PrinterRunState.IDLE
    assert tamper_adapter.command_log == []

    # 4. Touch ID covers the whole ticket, even if an attacker changes only the estimate.
    plate_path.write_bytes(orig_plate_bytes)
    plate_path.chmod(0o444)
    staged_path = proj_dir / ProjectFiles.PRINTS_DIR / ticket.ticket_id / PrintFiles.STAGED_JSON
    original_ticket = staged_path.read_bytes()

    def replace_before_approval(_ctx: Any) -> bool:
        updated = ticket.model_copy(update={"total_weight_g": ticket.total_weight_g + 1})
        staged_path.write_text(updated.model_dump_json(), encoding="utf-8")
        return True

    altered_adapter = MockP2SAdapter()
    assert run_printer_execute(
        args_full,
        tmp_path,
        auth_verifier=CallbackLocalAuthVerifier(replace_before_approval),
        adapter_factory=lambda: altered_adapter,
    ) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "ticket_mismatch"
    assert not any(c["action"].startswith("start_print") for c in altered_adapter.command_log)
    staged_path.write_bytes(original_ticket)

    # 5. Restore the exact ticket -> mock start is recorded as simulation only.
    live_adapter = MockP2SAdapter()
    rc_ok = run_printer_execute(
        args_full,
        tmp_path,
        auth_verifier=ok_verifier,
        adapter_factory=lambda: live_adapter,
    )
    assert rc_ok == 0
    ok_data = json.loads(capsys.readouterr().out)
    assert ok_data["ok"] is True
    assert ok_data["started"] is False
    assert ok_data["submission_status"] == "simulated"
    assert ok_data["telemetry"]["state"] == "RUNNING"

    staged_after = StagedPrintTicket.model_validate_json(
        (proj_dir / ProjectFiles.PRINTS_DIR / ticket.ticket_id / PrintFiles.STAGED_JSON).read_text(
            encoding="utf-8"
        )
    )
    assert staged_after.status == "simulated"
    events = [e.event_type for e in read_ledger(proj_dir)]
    assert "print_blocked" in events
    assert "print_submission" in events and "print_started" not in events


def test_studio_serve_prints_loopback_url_without_leaking_secrets(
    tmp_path: Path,
    dummy_studio_html: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = cli_main(
        [
            "--repo-root",
            str(tmp_path),
            "studio",
            "serve",
            "--mock",
            "--studio-html",
            str(dummy_studio_html),
            "--project",
            "2026-12-10-demo",
            "--iteration",
            "v001",
            "--duration",
            "0.05",
            "--json",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["ok"] is True
    assert data["host"] == "127.0.0.1"
    assert data["studio_url"].startswith("http://127.0.0.1:")
    assert "/studio?project=2026-12-10-demo&iteration=v001" in data["studio_url"]
    assert data["auth_mode"] == "macos_local_authentication"
    assert "harness-ui-token" not in out
    assert "harness_ui_session" not in out

    # Also exercise run_studio_serve directly (sanity check unused import helper)
    _ = (run_studio_serve, valid_png_bytes, sys.platform)


def test_printer_execute_live_lan_requires_credentials_and_waits_for_pushall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import threading
    import time

    from harness.printer.lan_adapter import BambuP2SLanAdapter

    # Ensure default HARNESS_PRINTER_MODE ("mock" / unset) NEVER silently falls back to Mock
    monkeypatch.delenv("HARNESS_PRINTER_MODE", raising=False)

    pid, proj_dir, iter_dir = setup_staged_print_project(tmp_path)
    log_valid_pass_review(proj_dir, iter_dir)
    ticket = stage_print_job(proj_dir, "v001", repo_root=tmp_path)
    staged_path = proj_dir / ProjectFiles.PRINTS_DIR / ticket.ticket_id / PrintFiles.STAGED_JSON
    parser = _build_parser()

    args_live = parser.parse_args(
        [
            "printer",
            "execute",
            pid,
            ticket.ticket_id,
            "--profile",
            "lab-p2s",
            "--timeout",
            "2.0",
            "--bed-clear",
            "--plate-verified",
            "--ventilation-ok",
            "--nozzle-verified",
            "--json",
        ]
    )

    # 1. Missing Keychain credentials without --mock fails closed (no mock fallback, no mutation)
    empty_store = InMemoryCredentialStore()
    auth_calls = CallbackLocalAuthVerifier(lambda _ctx: True)
    rc_missing = run_printer_execute(
        args_live,
        tmp_path,
        store=empty_store,
        auth_verifier=auth_calls,
    )
    assert rc_missing == 2
    assert len(auth_calls.calls) == 0
    missing_out = json.loads(capsys.readouterr().out)
    assert missing_out["ok"] is False
    assert missing_out["started"] is False
    assert missing_out["error"] == "credentials_not_configured"
    still_staged = StagedPrintTicket.model_validate_json(staged_path.read_text(encoding="utf-8"))
    assert still_staged.status == "staged"

    # 2. Live LAN execution connects, waits for async pushall online=True, then executes start_print
    cred_store = InMemoryCredentialStore(
        {
            "lab-p2s": PrinterCredentials(
                ip="192.168.1.123",
                serial="01P00A000000123",
                access_code="87654321",
            )
        }
    )
    published: list[dict[str, Any]] = []
    uploaded: list[str] = []
    connect_calls: list[str] = []
    disconnect_calls: list[bool] = []
    pushall_thread: list[threading.Thread] = []

    def _fake_connect(self: BambuP2SLanAdapter) -> None:
        connect_calls.append(self._profile)

        def _deliver_pushall() -> None:
            time.sleep(0.08)
            self.ingest_mqtt_message(
                {
                    "print": {
                        "gcode_state": "IDLE",
                        "nozzle_diameter": 0.4,
                        "plate_type": "",
                        "ams": {
                            "ams": [
                                {
                                    "id": "0",
                                    "tray": [{"id": "0", "tray_type": "PLA"}],
                                }
                            ]
                        },
                    }
                }
            )

        t = threading.Thread(target=_deliver_pushall, daemon=True)
        pushall_thread.append(t)
        t.start()

    def _fake_disconnect(self: BambuP2SLanAdapter) -> None:
        disconnect_calls.append(True)
        with self._state_lock:
            self._online = False

    def _fake_upload(_self: BambuP2SLanAdapter, _data: bytes, name: str) -> str:
        uploaded.append(name)
        return f"ftp:///cache/{name}"

    def _fake_publish(_self: BambuP2SLanAdapter, payload: dict[str, Any]) -> None:
        published.append(dict(payload))

    monkeypatch.setattr(BambuP2SLanAdapter, "connect", _fake_connect)
    monkeypatch.setattr(BambuP2SLanAdapter, "disconnect", _fake_disconnect)
    monkeypatch.setattr(BambuP2SLanAdapter, "_upload_plate_bytes", _fake_upload)
    monkeypatch.setattr(BambuP2SLanAdapter, "_publish", _fake_publish)

    ok_verifier = CallbackLocalAuthVerifier(lambda _ctx: True)
    rc_live = run_printer_execute(
        args_live,
        tmp_path,
        store=cred_store,
        auth_verifier=ok_verifier,
    )
    for t in pushall_thread:
        t.join(timeout=2.0)

    assert rc_live == 0
    assert connect_calls == ["lab-p2s"]
    assert disconnect_calls == [True]
    assert len(ok_verifier.calls) == 1
    assert len(uploaded) == 1
    assert len(published) == 1
    assert published[0]["print"]["command"] == "project_file"
    assert published[0]["print"]["ams_mapping"] == [0]
    live_out = json.loads(capsys.readouterr().out)
    assert live_out["ok"] is True
    assert live_out["started"] is False
    assert live_out["submission_status"] == "submitted"
    assert live_out["telemetry"]["state"] == "IDLE"
    after_live = StagedPrintTicket.model_validate_json(staged_path.read_text(encoding="utf-8"))
    assert after_live.status == "submitted"
    assert "print_started" not in {e.event_type for e in read_ledger(proj_dir)}

    # Watchdog must wait for this specific attempt, never an old p001 or PREPARE.
    set_project_phase(proj_dir, ProjectPhase.PREFLIGHT)
    monitor = PrintWatchdog(MockP2SAdapter(), proj_dir, after_live)
    running = PrinterTelemetrySnapshot(
        online=True,
        mode=PrinterConnectionMode.PHASE1_LAN_DEV,
        state=PrinterRunState.RUNNING,
        active_job_name=published[0]["print"]["subtask_name"],
    )
    for change in (
        {"active_job_name": "p001"},
        {"state": PrinterRunState.PREPARE},
        {"state": PrinterRunState.FINISH},
        {"mode": PrinterConnectionMode.MOCK},
    ):
        monitor.handle_telemetry(running.model_copy(update=change))
        assert StagedPrintTicket.model_validate_json(staged_path.read_bytes()) == after_live
        assert load_project_state(proj_dir).phase is ProjectPhase.PREFLIGHT
    monitor.handle_telemetry(running)
    monitor.handle_telemetry(running)
    assert StagedPrintTicket.model_validate_json(staged_path.read_bytes()).status == "started"
    assert load_project_state(proj_dir).phase is ProjectPhase.PRINT
    assert sum(e.event_type == "print_started" for e in read_ledger(proj_dir)) == 1


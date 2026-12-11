"""Tests for Bambu Lab P2S + AMS 2 Pro hardware adapter, FTPS TLS reuse, and MockP2SAdapter.

100% offline — NEVER opens any real network connection to a physical printer.
"""

from __future__ import annotations

import ftplib
import io
import re
import shutil
import socket
import ssl
import subprocess
import traceback
import zipfile
from pathlib import Path
from typing import Any

import paho.mqtt.client as mqtt
import pytest
from PIL import Image

from harness.contracts import (
    AmsTrayInfo,
    PrintChecklistAck,
    PrinterConnectionMode,
    PrinterRunState,
    ReviewVerdict,
    Severity,
    StagedPrintTicket,
)
from harness.printer import (
    BambuP2SLanAdapter,
    ImplicitFTP_TLS,
    InMemoryCredentialStore,
    MockP2SAdapter,
    PrinterCredentials,
    decode_hms_code,
    deep_merge_bambu_state,
    parse_p2s_telemetry_payload,
    probe_emmc_upload_dir,
    redact_secrets,
)
from harness.printer.base import sanitize_remote_plate_name, submitted_job_name
from harness.printer.lan_adapter import build_positional_ams_mapping
from harness.printer.telemetry import normalize_plate_type
from harness.project import sha256_file
from harness.validators.slicer_qa import parse_sliced_3mf


def _make_ticket(plate_path: Path) -> StagedPrintTicket:
    plate_sha = sha256_file(plate_path)
    return StagedPrintTicket(
        ticket_id="p001",
        project_id="2026-12-09-bracket",
        iteration="v001",
        plate_rel_path="iterations/v001/plate.gcode.3mf",
        plate_sha256=plate_sha,
        model_sha256=plate_sha,
        material_ids=["pla_basic"],
        required_ams_slots=[1],
        expected_nozzle_mm=0.4,
        expected_plate_type="textured_pei",
        estimated_time_s=1200,
        total_weight_g=14.2,
        tier1_qa_ok=True,
        tier2_slice_ok=True,
        tier3_review_verdict=ReviewVerdict.PASS,
        air_quality_advisory="PLA Basic in 15 m² study: run HEPA H13 purifier.",
    )


def _full_ack() -> PrintChecklistAck:
    return PrintChecklistAck(
        bed_clear_confirmed=True,
        plate_clean_and_correct=True,
        material_and_ventilation_ok=True,
        nozzle_and_preview_verified=True,
    )


# ---------------------------------------------------------------------------
# 1. MockP2SAdapter full simulation & safety interlock tests
# ---------------------------------------------------------------------------
def test_lan_rechecks_job_identity_before_actuation(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = BambuP2SLanAdapter(InMemoryCredentialStore())
    published: list[Any] = []
    monkeypatch.setattr(adapter, "_publish", published.append)
    adapter.ingest_mqtt_message({"print": {"gcode_state": "RUNNING", "subtask_name": "old"}})
    for fields in ({"subtask_name": "other"}, {}):
        tel = adapter.ingest_mqtt_message({"print": {"gcode_state": "PAUSE", **fields}})
        assert tel.active_job_name == fields.get("subtask_name")
        assert not adapter.resume_print(expected_job_name="old")
        assert not adapter.stop_print(expected_job_name="old")
        assert not adapter.skip_objects([12], expected_job_name="old")
    assert not published
    adapter.ingest_mqtt_message({"print": {"bed_temper": 20}})
    finish = adapter.ingest_mqtt_message({"print": {"gcode_state": "FINISH"}})
    assert finish.bed_temp_c == 0


def test_ams_override_cannot_redirect_multicolor_print(tmp_path: Path) -> None:
    plate = tmp_path / "plate.gcode.3mf"
    plate.write_bytes(b"synthetic plate")
    ticket = _make_ticket(plate).model_copy(
        update={"required_ams_slots": [1, 3], "filament_slots": [1, 3]}
    )
    adapter = MockP2SAdapter()
    with pytest.raises(ValueError, match="use_ams"):
        adapter.start_print(ticket, plate, _full_ack(), use_ams=False)
    unknown = ticket.model_copy(update={"required_ams_slots": [], "filament_slots": []})
    with pytest.raises(ValueError, match="determine"):
        adapter.start_print(unknown, plate, _full_ack())
    for override in ([2, -1, 0], [0], [0, -1, 254], [False, -1, 2]):
        with pytest.raises(ValueError, match="ams_mapping"):
            adapter.start_print(ticket, plate, _full_ack(), ams_mapping=override)
    assert not adapter.command_log
    assert adapter.start_print(ticket, plate, _full_ack(), ams_mapping=[0, -1, 2]).allowed
    assert not adapter.skip_objects([12], expected_job_name="p001")
    assert not adapter.stop_print(expected_job_name="p001")
    assert adapter.pause_print()
    assert not adapter.resume_print(expected_job_name="p001")


def test_mock_p2s_adapter_default_state_print_pause_and_snapshot(tmp_path: Path) -> None:
    adapter = MockP2SAdapter()
    tel = adapter.get_telemetry()

    assert tel.mode is PrinterConnectionMode.MOCK
    assert tel.online is True
    assert tel.state is PrinterRunState.IDLE
    assert tel.nozzle_diameter_mm == 0.4
    assert tel.plate_type == "textured_pei"
    assert tel.has_external_24v_adapter is False
    assert len(tel.ams_trays) == 4
    assert sum(1 for t in tel.ams_trays if t.is_pla_or_tpu()) == 3
    assert tel.ams_trays[3].material_type == "PETG-CF"

    # Chamber light toggle
    assert adapter.set_chamber_light(False) is True
    assert adapter.get_telemetry().chamber_light_on is False
    assert adapter.set_chamber_light(True) is True
    assert adapter.get_telemetry().chamber_light_on is True

    # Camera snapshot generates a valid JPEG on disk
    snap_path = tmp_path / "bed_snap.jpg"
    out = adapter.capture_bed_snapshot(snap_path)
    assert out == snap_path and snap_path.is_file()
    with Image.open(snap_path) as img:
        assert img.size == (640, 360)

    # Start print with tampered plate -> BLOCKED, state stays IDLE
    plate_path = tmp_path / "plate.gcode.3mf"
    plate_path.write_bytes(b"PK\x03\x04mock-plate-bytes")
    ticket = _make_ticket(plate_path)
    plate_path.write_bytes(b"PK\x03\x04mock-plate-TAMPERED")
    blocked = adapter.start_print(ticket, plate_path, _full_ack())
    assert blocked.allowed is False
    assert adapter.get_telemetry().state is PrinterRunState.IDLE

    # Restore exact bytes -> start_print succeeds and transitions to RUNNING
    plate_path.write_bytes(b"PK\x03\x04mock-plate-bytes")
    started = adapter.start_print(ticket, plate_path, _full_ack())
    assert started.allowed is True
    running_tel = adapter.get_telemetry()
    assert running_tel.state is PrinterRunState.RUNNING
    assert running_tel.active_job_name == submitted_job_name(ticket)
    assert len(adapter.list_files()) == 1

    # Safe reversible pause
    assert adapter.pause_print() is True
    assert adapter.get_telemetry().state is PrinterRunState.PAUSE

    # Complete print
    adapter.advance_print_progress(100, 60)
    assert adapter.get_telemetry().state is PrinterRunState.FINISH


def test_mock_p2s_adapter_ams_drying_safety_interlocks() -> None:
    adapter = MockP2SAdapter()

    # 1. 45 C routine drying with 3x PLA + 1x PETG-CF while IDLE -> PASSES
    res_45 = adapter.start_ams_drying(temp_c=45.0, duration_h=8.0)
    assert res_45.allowed is True
    assert adapter.get_telemetry().ams_dry_time_remaining_min == 480
    assert adapter.stop_ams_drying() is True
    assert adapter.get_telemetry().ams_dry_time_remaining_min == 0

    # 2. 65 C PETG-CF drying while PLA still in slots 1..3 -> HARD BLOCK!
    res_65_pla = adapter.start_ams_drying(
        temp_c=65.0, duration_h=8.0, human_pla_removed_confirmed=True
    )
    assert res_65_pla.allowed is False
    assert adapter.get_telemetry().ams_dry_time_remaining_min == 0

    # 3. Physically remove PLA spools, but forget human confirmation -> still HARD BLOCK!
    adapter.remove_pla_spools()
    res_65_unconfirmed = adapter.start_ams_drying(
        temp_c=65.0, duration_h=8.0, human_pla_removed_confirmed=False
    )
    assert res_65_unconfirmed.allowed is False
    assert adapter.get_telemetry().ams_dry_time_remaining_min == 0

    # 4. Physically remove PLA spools + human confirmation -> 65 C PASSES!
    res_65_ok = adapter.start_ams_drying(
        temp_c=65.0, duration_h=10.0, human_pla_removed_confirmed=True, rotate_tray=True
    )
    assert res_65_ok.allowed is True
    assert adapter.get_telemetry().ams_dry_time_remaining_min == 600
    assert adapter.get_telemetry().ams_temp_c == 65.0

    # 5. B3: MockP2SAdapter(online=False) starts OFFLINE and blocks start_ams_drying!
    offline_mock = MockP2SAdapter(online=False)
    assert offline_mock.get_telemetry().state is PrinterRunState.OFFLINE
    res_offline = offline_mock.start_ams_drying(temp_c=45.0, duration_h=6.0)
    assert res_offline.allowed is False
    assert any("OFFLINE" in r for r in res_offline.reasons)


# ---------------------------------------------------------------------------
# 2. Bambu P2S MQTT pushall + delta merge, HMS decoding, and command builders
# ---------------------------------------------------------------------------
def test_p2s_mqtt_pushall_delta_merge_and_hms_decoding() -> None:
    store = InMemoryCredentialStore(
        {
            "default": PrinterCredentials(
                ip="192.168.1.50", serial="01P00A000000001", access_code="12345678"
            )
        }
    )
    adapter = BambuP2SLanAdapter(store, has_external_24v_adapter=False)

    pushall_payload: dict[str, Any] = {
        "print": {
            "gcode_state": "IDLE",
            "nozzle_diameter": "0.4",
            "nozzle_temper": 27.5,
            "bed_temper": 24.0,
            "chamber_temper": 26.0,
            "plate_type": "textured_pei",
            "firmware_version": "01.03.00.00",
            "lights_report": [{"node": "chamber_light", "mode": "on"}],
            "hms": [{"attr": 50336256, "code": 131073}],  # 0300_1200_0002_0001
            "ams": {
                "ams": [
                    {
                        "id": "0",
                        "humidity": "2",
                        "humidity_raw": "23",
                        "temp": "24.2",
                        "dry_time": 0,
                        "tray": [
                            {
                                "id": "0",
                                "tray_type": "PLA",
                                "tray_sub_brands": "PLA Basic",
                                "tray_color": "F4D03FFF",
                                "remain": 85,
                                "tag_uid": "AA11",
                            },
                            {
                                "id": "3",
                                "tray_type": "PETG-CF",
                                "tray_sub_brands": "PETG-CF",
                                "tray_color": "1F2937FF",
                                "remain": 90,
                                "tag_uid": "BB44",
                            },
                        ],
                    }
                ]
            },
        }
    }
    snap1 = adapter.ingest_mqtt_message(pushall_payload)
    assert snap1.online is True
    assert snap1.state is PrinterRunState.IDLE
    assert snap1.chamber_temp_c == 26.0
    assert snap1.chamber_light_on is True
    assert snap1.ams_humidity_pct == 23
    assert snap1.ams_humidity_level == 2
    assert len(snap1.ams_trays) == 2
    assert snap1.ams_trays[0].color_hex == "#F4D03F"
    assert snap1.ams_trays[1].slot == 4
    assert len(snap1.hms_alerts) == 1
    assert snap1.hms_alerts[0].code == "0300_1200_0002_0001"
    assert snap1.hms_alerts[0].module == "mc"
    assert snap1.hms_alerts[0].severity is Severity.WARN

    # Partial delta updates only tray 0 remain + dry_time; tray 3 & chamber_light must survive!
    delta_payload: dict[str, Any] = {
        "print": {
            "nozzle_temper": 220.0,
            "ams": {
                "ams": [
                    {
                        "id": "0",
                        "dry_time": 120,
                        "tray": [{"id": "0", "remain": 80}],
                    }
                ]
            },
        }
    }
    snap2 = adapter.ingest_mqtt_message(delta_payload)
    assert snap2.nozzle_temp_c == 220.0
    assert snap2.chamber_light_on is True
    assert snap2.ams_dry_time_remaining_min == 120
    assert len(snap2.ams_trays) == 2
    assert snap2.ams_trays[0].remain_pct == 80
    assert snap2.ams_trays[0].material_type == "PLA"
    assert snap2.ams_trays[1].material_type == "PETG-CF"

    # Fatal HMS code decoding (0700_8010_0001_0002)
    fatal = decode_hms_code(raw_code="0700-8010-0001-0002")
    assert fatal.code == "0700_8010_0001_0002"
    assert fatal.module == "ams"
    assert fatal.severity is Severity.CRITICAL

    # Command payload structure checks
    dry_cmd = adapter.build_ams_drying_command(temp_c=45.0, duration_h=8.0, rotate_tray=False)
    assert dry_cmd["print"]["command"] == "ams_filament_drying"
    assert dry_cmd["print"]["temp"] == 45
    assert dry_cmd["print"]["duration"] == 8
    assert dry_cmd["print"]["rotate_tray"] is False

    pf_cmd = adapter.build_project_file_command("ftp:///cache/part.gcode.3mf", subtask_name="p001")
    assert pf_cmd["print"]["command"] == "project_file"
    assert pf_cmd["print"]["url"] == "ftp:///cache/part.gcode.3mf"

    # Direct deep_merge + parser check for unknown non-RFID spool loaded in slot 2
    unknown_tray_delta = {
        "print": {
            "ams": {"ams": [{"id": "0", "tray": [{"id": "1", "remain": 50, "tray_type": ""}]}]}
        }
    }
    merged = deep_merge_bambu_state(pushall_payload, unknown_tray_delta)
    parsed = parse_p2s_telemetry_payload(merged)
    slot2 = next(t for t in parsed.ams_trays if t.slot == 2)
    assert slot2.present is True and slot2.is_unknown_material() is True

    # B4: Replacing a prior PETG-CF tray with unknown non-RFID spool clears stale tray_sub_brands!
    swapped_unknown = deep_merge_bambu_state(
        pushall_payload,
        {
            "print": {
                "ams": {"ams": [{"id": "0", "tray": [{"id": "3", "tray_type": "", "remain": 50}]}]}
            }
        },
    )
    parsed_swapped = parse_p2s_telemetry_payload(swapped_unknown)
    slot4_swapped = next(t for t in parsed_swapped.ams_trays if t.slot == 4)
    assert slot4_swapped.present is True
    assert slot4_swapped.tray_sub_brands == ""
    assert slot4_swapped.is_unknown_material() is True

    # B4: Empty-slot delta containing ONLY {"id": "3"} clears the slot completely
    emptied = deep_merge_bambu_state(
        pushall_payload,
        {"print": {"ams": {"ams": [{"id": "0", "tray": [{"id": "3"}]}]}}},
    )
    parsed_emptied = parse_p2s_telemetry_payload(emptied)
    slot4_emptied = next(t for t in parsed_emptied.ams_trays if t.slot == 4)
    assert slot4_emptied.present is False

    # Safety block on LAN adapter BEFORE attempting any MQTT publish
    blocked_dry = adapter.start_ams_drying(
        temp_c=65.0, duration_h=8.0, human_pla_removed_confirmed=True
    )
    assert blocked_dry.allowed is False

    # B3: After disconnect(), LAN adapter reports OFFLINE and blocks even 45 C drying!
    adapter.disconnect()
    assert adapter.get_telemetry().state is PrinterRunState.OFFLINE
    assert adapter.start_ams_drying(temp_c=45.0, duration_h=6.0).allowed is False

    # Secret redaction helper strips RTSPS password cleanly
    redacted = redact_secrets(
        "ffmpeg error on rtsps://bblp:12345678@192.168.1.50:322/streaming/live/1 (code 12345678)",
        secrets=("12345678",),
    )
    assert "12345678" not in redacted
    assert "rtsps://bblp:***@192.168.1.50:322" in redacted


# ---------------------------------------------------------------------------
# 3. ImplicitFTP_TLS session reuse (no double-wrap!) & eMMC directory probe
# ---------------------------------------------------------------------------
class _FakeTlsSocket:
    def __init__(self, session: object) -> None:
        self.session = session
        self.family = socket.AF_INET

    def makefile(self, *_args: Any, **_kwargs: Any) -> io.StringIO:
        return io.StringIO("220 Bambu P2S FTPS ready\r\n")


class _RecordingSslContext:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def wrap_socket(
        self,
        sock: Any,
        *,
        server_hostname: str | None = None,
        session: Any = None,
    ) -> _FakeTlsSocket:
        assert not isinstance(sock, _FakeTlsSocket), "BUG: socket was double-wrapped in TLS!"
        self.calls.append({"sock": sock, "server_hostname": server_hostname, "session": session})
        return _FakeTlsSocket(session=session or "CONTROL_TLS_SESSION_TOKEN")


def test_implicit_ftps_wraps_once_and_reuses_tls_session_on_data_channel(
    monkeypatch: Any,
) -> None:
    fake_ctx = _RecordingSslContext()
    raw_ctrl = object()
    raw_data = object()

    monkeypatch.setattr(
        socket,
        "create_connection",
        lambda *_a, **_kw: _RawFakeSock(raw_ctrl),
    )

    ftp = ImplicitFTP_TLS(context=fake_ctx)  # type: ignore[arg-type]
    welcome = ftp.connect(host="192.168.1.50", port=990)
    assert "220" in welcome
    assert len(fake_ctx.calls) == 1
    assert fake_ctx.calls[0]["server_hostname"] == "192.168.1.50"
    assert fake_ctx.calls[0]["session"] is None

    # Simulate PROT P active and base FTP.ntransfercmd returning raw data socket
    ftp._prot_p = True
    monkeypatch.setattr(
        ftplib.FTP,
        "ntransfercmd",
        lambda _self, _cmd, _rest=None: (raw_data, None),
    )

    conn, _size = ftp.ntransfercmd("STOR test.gcode.3mf")
    assert isinstance(conn, _FakeTlsSocket)
    # Exactly ONE additional wrap_socket call (no double-wrap!) reusing control session!
    assert len(fake_ctx.calls) == 2
    assert fake_ctx.calls[1]["sock"] is raw_data
    assert fake_ctx.calls[1]["session"] == "CONTROL_TLS_SESSION_TOKEN"


class _RawFakeSock:
    def __init__(self, marker: object) -> None:
        self.marker = marker
        self.family = socket.AF_INET


def test_probe_emmc_upload_dir_falls_back_cleanly_on_550() -> None:
    class _StubFtp:
        def __init__(self, allowed_dir: str) -> None:
            self.allowed_dir = allowed_dir
            self.cur = "/"

        def cwd(self, dirname: str) -> str:
            if dirname != self.allowed_dir:
                raise ftplib.error_perm("550 Failed to open directory")
            self.cur = dirname
            return "250 OK"

        def nlst(self) -> list[str]:
            return ["existing.3mf"]

    remote_dir, uri_prefix = probe_emmc_upload_dir(_StubFtp("/model"))  # type: ignore[arg-type]
    assert remote_dir == "/model"
    assert uri_prefix == "ftp:///model/"

    remote_root, uri_root = probe_emmc_upload_dir(_StubFtp("/"))  # type: ignore[arg-type]
    assert remote_root == "/"
    assert uri_root == "ftp:///"


def test_implicit_ftps_default_context_disables_ca_verify_for_lan_self_signed() -> None:
    ftp = ImplicitFTP_TLS()
    assert isinstance(ftp.context, ssl.SSLContext)
    assert ftp.context.check_hostname is False
    assert ftp.context.verify_mode == ssl.CERT_NONE


def test_capture_bed_snapshot_timeout_never_leaks_access_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "MY_SUPER_SECRET_999"
    store = InMemoryCredentialStore(
        {
            "default": PrinterCredentials(
                ip="192.168.1.50", serial="01P00A000000001", access_code=secret
            )
        }
    )
    adapter = BambuP2SLanAdapter(store, timeout_s=2.0)

    def _raise_timeout(cmd: list[str], **_kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=2.0)

    monkeypatch.setattr(subprocess, "run", _raise_timeout)
    with pytest.raises(RuntimeError) as exc_info:
        adapter.capture_bed_snapshot(tmp_path / "snap.jpg")
    # B1: Verify exception chain is severed (__cause__ is None) and full traceback is secret-free!
    assert exc_info.value.__cause__ is None
    formatted_tb = "".join(traceback.format_exception(exc_info.value))
    assert secret not in formatted_tb
    assert "timed out" in str(exc_info.value)

    def _raise_oserror(cmd: list[str], **_kwargs: Any) -> Any:
        raise OSError(f"spawn failed for {cmd}")

    monkeypatch.setattr(subprocess, "run", _raise_oserror)
    with pytest.raises(RuntimeError) as os_exc_info:
        adapter.capture_bed_snapshot(tmp_path / "snap2.jpg")
    assert os_exc_info.value.__cause__ is None
    assert secret not in "".join(traceback.format_exception(os_exc_info.value))


def test_implicit_ftps_retrlines_retrbinary_unwrap_and_publish_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # P0: storbinary, retrlines & retrbinary must NOT call conn.unwrap() (avoids 15s Bambu stall),
    # while closing the data channel context manager and calling voidresp().
    class _FakeDataSSLSocket(ssl.SSLSocket):
        def __init__(self, lines_data: bytes) -> None:
            self._data = lines_data
            self._pos = 0
            self.sent = bytearray()
            self.unwrap_called = False
            self.closed_ctx = False

        def __enter__(self) -> _FakeDataSSLSocket:
            return self

        def __exit__(self, *_a: Any) -> None:
            self.closed_ctx = True
            return None

        def makefile(self, *_a: Any, **_kw: Any) -> io.StringIO:  # type: ignore[override]
            return io.StringIO(self._data.decode("utf-8"))

        def sendall(self, data: Any, flags: int = 0) -> None:
            _ = flags
            self.sent.extend(data)

        def recv(self, buflen: int = 1024, flags: int = 0) -> bytes:
            _ = flags
            chunk = self._data[self._pos : self._pos + buflen]
            self._pos += len(chunk)
            return chunk

        def unwrap(self) -> Any:
            self.unwrap_called = True
            raise AssertionError("BUG: conn.unwrap() causes 15s stall on Bambu embedded FTPS!")

    ftp = ImplicitFTP_TLS()
    voidresp_calls: list[int] = []

    def _fake_voidresp() -> str:
        voidresp_calls.append(1)
        return "226 Transfer complete"

    monkeypatch.setattr(ftp, "sendcmd", lambda _c: "200 TYPE A")
    monkeypatch.setattr(ftp, "voidcmd", lambda _c: "200 TYPE I")
    monkeypatch.setattr(ftp, "voidresp", _fake_voidresp)

    fake_stor_sock = _FakeDataSSLSocket(b"")
    monkeypatch.setattr(ftp, "transfercmd", lambda *_a, **_kw: fake_stor_sock)
    assert ftp.storbinary("STOR part1.gcode.3mf", io.BytesIO(b"PK-3MF-DATA")) == (
        "226 Transfer complete"
    )
    assert bytes(fake_stor_sock.sent) == b"PK-3MF-DATA"
    assert fake_stor_sock.closed_ctx is True
    assert fake_stor_sock.unwrap_called is False

    fake_line_sock = _FakeDataSSLSocket(b"part1.gcode.3mf\r\npart2.gcode.3mf\n")
    monkeypatch.setattr(ftp, "transfercmd", lambda *_a, **_kw: fake_line_sock)

    collected_lines: list[str] = []
    resp = ftp.retrlines("NLST", collected_lines.append)
    assert resp == "226 Transfer complete"
    assert collected_lines == ["part1.gcode.3mf", "part2.gcode.3mf"]
    assert fake_line_sock.closed_ctx is True
    assert fake_line_sock.unwrap_called is False

    fake_bin_sock = _FakeDataSSLSocket(b"RAW-BINARY-3MF")
    monkeypatch.setattr(ftp, "transfercmd", lambda *_a, **_kw: fake_bin_sock)
    chunks: list[bytes] = []
    assert ftp.retrbinary("RETR part1.gcode.3mf", chunks.append) == "226 Transfer complete"
    assert b"".join(chunks) == b"RAW-BINARY-3MF"
    assert fake_bin_sock.closed_ctx is True
    assert fake_bin_sock.unwrap_called is False
    assert len(voidresp_calls) == 3

    # W4: _publish raises on failed rc OR unacknowledged timeout
    store = InMemoryCredentialStore(
        {
            "default": PrinterCredentials(
                ip="192.168.1.50", serial="01P00A000000001", access_code="12345678"
            )
        }
    )
    adapter = BambuP2SLanAdapter(store, timeout_s=0.1)

    class _FakeMsgInfo:
        def __init__(self, rc: int, published: bool) -> None:
            self.rc = rc
            self._published = published

        def wait_for_publish(self, timeout: float | None = None) -> None:
            return None

        def is_published(self) -> bool:
            return self._published

    class _FakeMqttClient:
        def __init__(self, info: _FakeMsgInfo) -> None:
            self._info = info

        def publish(self, _topic: str, _payload: str) -> _FakeMsgInfo:
            return self._info

    adapter._client = _FakeMqttClient(_FakeMsgInfo(mqtt.MQTT_ERR_NO_CONN, False))  # type: ignore[assignment]
    # pause_print enforces online + RUNNING/PREPARE state before publishing
    assert adapter.pause_print() is False
    adapter.ingest_mqtt_message({"print": {"gcode_state": "IDLE"}})
    assert adapter.pause_print() is False

    adapter.ingest_mqtt_message({"print": {"gcode_state": "RUNNING"}})
    with pytest.raises(RuntimeError, match="error code"):
        adapter.pause_print()

    adapter._client = _FakeMqttClient(_FakeMsgInfo(mqtt.MQTT_ERR_SUCCESS, False))  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="timed out"):
        adapter.pause_print()

    # N4: Reject FTP command-injection filenames
    with pytest.raises(ValueError, match="Invalid FTPS remote filename"):
        adapter._upload_plate_bytes(b"data", "bad\r\nDELE foo.3mf")


def test_lan_adapter_disconnect_order_and_ftps_error_redaction() -> None:
    """M6: disconnect() runs before loop_stop(); L5: FTPS errors redact access_code."""
    secret = "TOP_SECRET_ACCESS_42"
    store = InMemoryCredentialStore(
        {
            "default": PrinterCredentials(
                ip="192.168.1.50", serial="01P00A000000001", access_code=secret
            )
        }
    )

    class _OrderRecordingMqtt:
        def __init__(self) -> None:
            self.events: list[str] = []

        def disconnect(self) -> None:
            self.events.append("disconnect")

        def loop_stop(self) -> None:
            self.events.append("loop_stop")

    class _FailingFtp:
        def connect(self, **_kwargs: Any) -> str:
            return "220 ready"

        def login(self, user: str, passwd: str) -> str:
            raise ftplib.error_perm(f"530 Login failed for {user}:{passwd}")

        def close(self) -> None:
            return None

    adapter = BambuP2SLanAdapter(
        store,
        ftp_factory=lambda: _FailingFtp(),  # type: ignore[arg-type,return-value]
    )
    fake_mqtt = _OrderRecordingMqtt()
    adapter._client = fake_mqtt  # type: ignore[assignment]
    adapter.disconnect()
    assert fake_mqtt.events == ["disconnect", "loop_stop"]

    with pytest.raises(RuntimeError) as exc_info:
        adapter.list_files()
    assert exc_info.value.__cause__ is None
    assert secret not in str(exc_info.value)
    assert secret not in "".join(traceback.format_exception(exc_info.value))


# ---------------------------------------------------------------------------
# 4. Stage P0 Live P2S Protocol: FTPS probe/sanitize, Telemetry, MQTT, RTSPS
# ---------------------------------------------------------------------------
def test_probe_emmc_upload_dir_transient_errors_and_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FlakyFtp:
        def __init__(self) -> None:
            self.cwd_calls: list[str] = []

        def cwd(self, dirname: str) -> str:
            self.cwd_calls.append(dirname)
            if dirname == "/cache":
                raise ftplib.error_temp("421 Service busy")
            if dirname == "/model":
                raise OSError("temporary socket reset")
            return "250 OK"

        def nlst(self) -> list[str]:
            return []

    monkeypatch.delenv("HARNESS_FTPS_UPLOAD_DIR", raising=False)
    ftp_flaky = _FlakyFtp()
    assert probe_emmc_upload_dir(ftp_flaky) == ("/", "ftp:///")  # type: ignore[arg-type]
    assert ftp_flaky.cwd_calls == ["/cache", "/model", "/"]

    # Env override honored directly
    monkeypatch.setenv("HARNESS_FTPS_UPLOAD_DIR", "custom/prints")
    ftp_ov = _FlakyFtp()
    assert probe_emmc_upload_dir(ftp_ov) == (  # type: ignore[arg-type]
        "/custom/prints",
        "ftp:///custom/prints/",
    )
    assert ftp_ov.cwd_calls == ["/custom/prints"]

    # Reject control characters in override
    with pytest.raises(ValueError, match="Invalid FTPS upload dir"):
        probe_emmc_upload_dir(ftp_ov, override_dir="/bad\r\nCWD /")  # type: ignore[arg-type]


def test_sanitize_remote_plate_name_enforces_ascii_64_and_gcode_3mf() -> None:
    normal = sanitize_remote_plate_name("2026-12-09-bracket", "v001", "plate.gcode.3mf")
    assert normal == "2026-12-09-bracket_v001_plate.gcode.3mf"
    assert len(normal) <= 64 and normal.endswith(".gcode.3mf")

    long_cyrillic = sanitize_remote_plate_name(
        "2026-12-10-очень-длинное-имя-держатель-кабеля-на-стол-extra-long-project-slug-1234567890",
        "v012",
        "../plate final (v2).gcode.3mf",
    )
    assert len(long_cyrillic) <= 64
    assert long_cyrillic.endswith(".gcode.3mf")
    assert re.fullmatch(r"[A-Za-z0-9._-]+", long_cyrillic)
    assert ".." not in long_cyrillic
    assert not long_cyrillic.startswith(".")

    only_non_ascii = sanitize_remote_plate_name("Привет", "мир", "деталь.3mf")
    assert len(only_non_ascii) <= 64
    assert only_non_ascii.endswith(".gcode.3mf")
    assert re.fullmatch(r"[A-Za-z0-9._-]+", only_non_ascii)


def test_p2s_telemetry_primary_ams_vt_tray_uuid_extruder_nozzle_and_plate_aliases() -> None:
    payload: dict[str, Any] = {
        "print": {
            "gcode_state": "IDLE",
            "bed_type": "textured_plate",
            "device": {
                "extruder": {
                    "info": [
                        {"id": 1, "diameter": 0.6},
                        {"id": 0, "diameter": "0.4"},
                    ]
                }
            },
            "vt_tray": {
                "id": "254",
                "tray_type": "TPU",
                "tray_sub_brands": "TPU 95A HF",
                "tray_color": "00FF00FF",
                "tray_uuid": "VTUUID1234567890",
                "remain": 70,
            },
            "ams": {
                "ams": [
                    {
                        "id": "1",
                        "humidity_raw": "19",
                        "temp": "25.0",
                        "tray": [
                            {
                                "id": "1",
                                "tray_type": "PETG-CF",
                                "tray_sub_brands": "PETG-CF",
                                "tray_color": "1F2937FF",
                                "tray_uuid": "ABCDEF0123456789",
                                "remain": 88,
                            },
                            {
                                "id": "2",
                                "tray_type": "PLA",
                                "tray_uuid": "00000000000000000000000000000000",
                            },
                        ],
                    }
                ]
            },
        }
    }
    snap = parse_p2s_telemetry_payload(payload)
    assert snap.primary_ams_id == 1
    assert snap.nozzle_diameter_mm == pytest.approx(0.4)
    assert snap.plate_type == "textured_pei"
    assert snap.vt_tray is not None
    assert snap.vt_tray.tray_id == 254
    assert snap.vt_tray.slot == 254
    assert snap.vt_tray.ams_id == 255
    assert snap.vt_tray.material_type == "TPU"
    assert snap.vt_tray.tray_uuid == "VTUUID1234567890"
    assert snap.ams_trays[0].ams_id == 1
    assert snap.ams_trays[0].slot == 2
    assert snap.ams_trays[0].tray_uuid == "ABCDEF0123456789"
    assert snap.ams_trays[1].tray_uuid is None  # all-zeros cleared

    # Plate alias normalization including "auto" -> None / ""
    assert normalize_plate_type("textured_plate") == "textured_pei"
    assert normalize_plate_type("hot_plate") == "smooth_pei"
    assert normalize_plate_type("eng_plate") == "engineering_plate"
    assert normalize_plate_type("auto") == ""
    assert (
        parse_p2s_telemetry_payload(
            {"print": {"gcode_state": "IDLE", "bed_type": "auto"}}
        ).plate_type
        is None
    )
    assert (
        parse_p2s_telemetry_payload(
            {"print": {"gcode_state": "IDLE", "bed_type": "hot_plate"}}
        ).plate_type
        == "smooth_pei"
    )
    assert (
        parse_p2s_telemetry_payload(
            {"print": {"gcode_state": "IDLE", "bed_type": "eng_plate"}}
        ).plate_type
        == "engineering_plate"
    )
    # Top-level print.nozzle_diameter takes precedence over device.extruder
    snap_top = parse_p2s_telemetry_payload(
        {
            "print": {
                "gcode_state": "IDLE",
                "nozzle_diameter": "0.6",
                "device": {"extruder": {"nozzle_diameter": "0.4"}},
            }
        }
    )
    assert snap_top.nozzle_diameter_mm == pytest.approx(0.6)


def test_p2s_project_file_command_positional_ams_mapping_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = InMemoryCredentialStore(
        {
            "default": PrinterCredentials(
                ip="192.168.1.50", serial="01P00A000000001", access_code="12345678"
            )
        }
    )
    adapter = BambuP2SLanAdapter(store)

    # 1. project_file command includes all P2S required wire fields and bed_type mapping
    cmd_tex = adapter.build_project_file_command(
        "ftp:///cache/my_part.gcode.3mf",
        subtask_name="p001",
        ams_mapping=[-1, -1, -1, 3],
        md5="A1B2C3D4E5F60718293A4B5C6D7E8F90",
        bed_type="textured_pei",
    )["print"]
    assert cmd_tex["file"] == "my_part.gcode.3mf"
    assert cmd_tex["project_id"] == "0"
    assert cmd_tex["profile_id"] == "0"
    assert cmd_tex["task_id"] == "0"
    assert cmd_tex["subtask_id"] == "0"
    assert cmd_tex["md5"] == "A1B2C3D4E5F60718293A4B5C6D7E8F90"
    assert cmd_tex["bed_type"] == "textured_plate"
    assert cmd_tex["layer_inspect"] is True
    assert cmd_tex["ams_mapping"] == [-1, -1, -1, 3]

    assert (
        adapter.build_project_file_command("ftp:///a.gcode.3mf", "p", bed_type="smooth_pei")[
            "print"
        ]["bed_type"]
        == "hot_plate"
    )
    assert (
        adapter.build_project_file_command("ftp:///a.gcode.3mf", "p", bed_type="engineering_plate")[
            "print"
        ]["bed_type"]
        == "eng_plate"
    )
    assert (
        adapter.build_project_file_command("ftp:///a.gcode.3mf", "p", bed_type="cool_plate")[
            "print"
        ]["bed_type"]
        == "cool_plate"
    )
    assert (
        adapter.build_project_file_command("ftp:///a.gcode.3mf", "p", bed_type=None)["print"][
            "bed_type"
        ]
        == "auto"
    )

    # 2. Positional ams_mapping cases
    plate_path = tmp_path / "plate.gcode.3mf"
    expected_md5 = "0123456789ABCDEF0123456789ABCDEF"
    with zipfile.ZipFile(plate_path, "w") as zf:
        zf.writestr("Metadata/plate_1.gcode", "; total layer number: 10\nM620 S3A\nG28\n")
        zf.writestr("Metadata/plate_1.gcode.md5", expected_md5)
        zf.writestr(
            "Metadata/slice_info.config",
            '<?xml version="1.0"?><config><plate>'
            '<metadata key="prediction" value="600"/>'
            '<metadata key="weight" value="12.0"/>'
            '<filament id="4" type="PETG-CF" used_g="12.0" used_m="4.0"/>'
            "</plate></config>",
        )
    slicer_rep = parse_sliced_3mf(plate_path)
    assert slicer_rep.filament_slots == [4]

    ticket_base = _make_ticket(plate_path)
    tel_ams0 = parse_p2s_telemetry_payload(
        {
            "print": {
                "gcode_state": "IDLE",
                "nozzle_diameter": 0.4,
                "plate_type": "textured_pei",
                "ams": {
                    "ams": [
                        {
                            "id": "0",
                            "tray": [
                                {"id": "0", "tray_type": "PLA"},
                                {"id": "2", "tray_type": "PLA"},
                                {"id": "3", "tray_type": "PETG-CF"},
                            ],
                        }
                    ]
                },
            }
        }
    )

    # Slot 4 only -> [-1, -1, -1, 3]
    assert build_positional_ams_mapping(
        ticket_base.model_copy(update={"filament_slots": [4], "required_ams_slots": [4]}),
        tel_ams0,
    ) == [-1, -1, -1, 3]
    # Slots 1 & 3 -> [0, -1, 2]
    assert build_positional_ams_mapping(
        ticket_base.model_copy(update={"filament_slots": [1, 3], "required_ams_slots": [1, 3]}),
        tel_ams0,
    ) == [0, -1, 2]

    # ams_id=1, Slot 2 -> [-1, 5] (1 * 4 + 1 = 5)
    tel_ams1 = parse_p2s_telemetry_payload(
        {
            "print": {
                "gcode_state": "IDLE",
                "nozzle_diameter": 0.4,
                "plate_type": "textured_pei",
                "ams": {
                    "ams": [
                        {"id": "1", "tray": [{"id": "1", "tray_type": "PLA"}]},
                    ]
                },
            }
        }
    )
    assert build_positional_ams_mapping(
        ticket_base.model_copy(update={"filament_slots": [2], "required_ams_slots": [2]}),
        tel_ams1,
    ) == [-1, 5]

    # Fail-closed on AMS HT (ams_id >= 128)
    tel_ht = parse_p2s_telemetry_payload(
        {
            "print": {
                "gcode_state": "IDLE",
                "nozzle_diameter": 0.4,
                "ams": {"ams": [{"id": "128", "tray": [{"id": "0", "tray_type": "PETG-CF"}]}]},
            }
        }
    )
    assert tel_ht.primary_ams_id == 128
    with pytest.raises(ValueError, match="128"):
        build_positional_ams_mapping(
            ticket_base.model_copy(update={"filament_slots": [1], "required_ams_slots": [1]}),
            tel_ht,
        )

    # Fail-closed on missing/empty required tray
    with pytest.raises(ValueError, match="missing or empty"):
        build_positional_ams_mapping(
            ticket_base.model_copy(update={"filament_slots": [2], "required_ams_slots": [2]}),
            tel_ams0,
        )

    # End-to-end start_print on LAN adapter publishes positional mapping + MD5 + bed_type
    adapter.ingest_mqtt_message(
        {
            "print": {
                "gcode_state": "IDLE",
                "nozzle_diameter": 0.4,
                "bed_type": "textured_plate",
                "ams": {
                    "ams": [
                        {
                            "id": "0",
                            "tray": [{"id": "3", "tray_type": "PETG-CF"}],
                        }
                    ]
                },
            }
        }
    )
    published: list[dict[str, Any]] = []
    monkeypatch.setattr(adapter, "_upload_plate_bytes", lambda _b, name: f"ftp:///cache/{name}")
    monkeypatch.setattr(adapter, "_publish", lambda payload: published.append(dict(payload)))
    t_slot4 = ticket_base.model_copy(update={"filament_slots": [4], "required_ams_slots": [4]})
    gate = adapter.start_print(t_slot4, plate_path, _full_ack())
    assert gate.allowed is True
    assert len(published) == 1
    sent_print = published[0]["print"]
    assert sent_print["ams_mapping"] == [-1, -1, -1, 3]
    assert sent_print["md5"] == expected_md5
    assert sent_print["bed_type"] == "textured_plate"
    assert sent_print["layer_inspect"] is True
    assert sent_print["file"].endswith(".gcode.3mf")


def test_capture_bed_snapshot_ffconcat_option_after_file_and_live_ffmpeg_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "CAMERA_SECRET_88"
    store = InMemoryCredentialStore(
        {
            "default": PrinterCredentials(
                ip="192.168.1.50", serial="01P00A000000001", access_code=secret
            )
        }
    )
    adapter = BambuP2SLanAdapter(store, timeout_s=5.0)

    # Generate valid JPEG bytes in memory
    img_buf = io.BytesIO()
    Image.new("RGB", (32, 24), (10, 40, 120)).save(img_buf, format="JPEG")
    valid_jpeg = img_buf.getvalue()

    captured: dict[str, Any] = {}

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        captured["cmd"] = list(cmd)
        captured["input"] = kwargs.get("input")
        return subprocess.CompletedProcess(cmd, 0, stdout=valid_jpeg, stderr=b"")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    out = adapter.capture_bed_snapshot(tmp_path / "bed.jpg")
    assert out.is_file()
    cmd = captured["cmd"]
    assert "-rtsp_transport" not in cmd
    assert "-protocol_whitelist" in cmd
    wl_idx = cmd.index("-protocol_whitelist")
    assert cmd[wl_idx + 1] == "pipe,rtsps,rtsp,tls,tcp,crypto,rtp"
    assert all(secret not in arg for arg in cmd)

    ffconcat_text = captured["input"].decode("utf-8")
    lines = ffconcat_text.splitlines()
    assert lines[0] == "ffconcat version 1.0"
    assert lines[1] == (
        f"file 'rtsps://bblp:{secret}@192.168.1.50:322/streaming/live/1'"
    )
    assert lines[2] == "option rtsp_transport tcp"

    # Live syntax verification against installed ffmpeg (if available)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        dummy_png = tmp_path / "dummy.png"
        Image.new("RGB", (16, 16), (0, 128, 255)).save(dummy_png, format="PNG")
        live_script = (
            f"ffconcat version 1.0\nfile 'file:{dummy_png}'\noption rtsp_transport tcp\n"
        ).encode()
        live_cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "pipe,file",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            "pipe:0",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-q:v",
            "2",
            "pipe:1",
        ]
        proc = subprocess.run(live_cmd, input=live_script, capture_output=True, timeout=10)
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
        assert len(proc.stdout) > 50


def test_ams_tray_info_vt_tray_validation() -> None:
    vt = AmsTrayInfo(ams_id=255, slot=254, tray_id=254, present=True, material_type="TPU")
    assert vt.tray_id == 254
    assert vt.slot == 254

    vt_auto = AmsTrayInfo(slot=254, present=False)
    assert vt_auto.tray_id == 254

    slot5 = AmsTrayInfo(slot=5, present=True)
    assert slot5.ams_id == 1
    assert slot5.tray_id == 0

    slot16 = AmsTrayInfo(slot=16, present=True)
    assert slot16.ams_id == 3
    assert slot16.tray_id == 3

    with pytest.raises(ValueError, match=r"AMS slot must be in 1\.\.16"):
        AmsTrayInfo(slot=17)

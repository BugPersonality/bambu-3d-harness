"""Security, calibration-consistency, and fail-closed tests for printer & print_guard."""

from __future__ import annotations

import io
import socket
import ssl
import subprocess
import traceback
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image
from pydantic import ValidationError

from harness.cad_lib.profiles import default_calibration_profile
from harness.config import IterationFiles
from harness.contracts import (
    AmsTrayInfo,
    CalibrationProfile,
    FilamentUsage,
    GeometryQAReport,
    MaterialId,
    PrinterRunState,
    PrinterTelemetrySnapshot,
    ReviewVerdict,
    SlicerQAReport,
    StagedPrintTicket,
)
from harness.guards.print_guard import (
    PrintGuardError,
    stage_ams_dry,
    stage_print_job,
    validate_ams_drying,
    verify_print_execution,
)
from harness.printer.ftps import ImplicitFTP_TLS
from harness.printer.keychain import InMemoryCredentialStore, MacOSKeychainStore, PrinterCredentials
from harness.printer.lan_adapter import BambuP2SLanAdapter
from harness.printer.mock_adapter import MockP2SAdapter
from harness.printer.telemetry import (
    deep_merge_bambu_state,
    parse_p2s_telemetry_payload,
    redact_secrets,
)
from harness.project import create_project, next_iteration, sha256_file
from tests.factories import (
    full_checklist_ack,
    idle_telemetry,
    populate_valid_iteration,
    valid_png_bytes,
)


def test_contracts_calibration_dry_cap_optional_nozzle_and_multi_ams_tray() -> None:
    base_cal = default_calibration_profile().model_dump()
    with pytest.raises(ValidationError):
        CalibrationProfile.model_validate({**base_cal, "ams_pla_max_dry_temp_c": 48.1})
    cal_48 = CalibrationProfile.model_validate({**base_cal, "ams_pla_max_dry_temp_c": 48.0})
    assert cal_48.ams_pla_max_dry_temp_c == 48.0

    snap_none = PrinterTelemetrySnapshot(nozzle_diameter_mm=None)
    assert snap_none.nozzle_diameter_mm is None
    with pytest.raises(ValidationError):
        PrinterTelemetrySnapshot(nozzle_diameter_mm=float("nan"))

    tray = AmsTrayInfo(ams_id=2, slot=3, material_type="PETG-CF")
    assert tray.ams_id == 2 and tray.slot == 3
    with pytest.raises(ValidationError):
        AmsTrayInfo(ams_id=-1, slot=1)


def test_telemetry_fail_closed_nozzle_nonfinite_multi_ams_sticky_present_and_redaction() -> None:
    # 1. Missing / <= 0 / NaN / Inf nozzle_diameter MUST return None (never default 0.4!)
    for raw_nozzle in (None, "", 0, -0.4, "nan", "inf", "-inf", "bad"):
        snap = parse_p2s_telemetry_payload(
            {"print": {"gcode_state": "IDLE", "nozzle_diameter": raw_nozzle}}
        )
        assert snap.nozzle_diameter_mm is None, f"Expected None for nozzle_diameter={raw_nozzle!r}"

    # 2. Inf/NaN in numeric fields must not crash parser
    noisy = parse_p2s_telemetry_payload(
        {
            "print": {
                "gcode_state": "IDLE",
                "mc_percent": "inf",
                "layer_num": "nan",
                "nozzle_temper": "inf",
                "chamber_temper": "nan",
                "ams": {
                    "ams": [
                        {
                            "id": "0",
                            "humidity_raw": "inf",
                            "temp": "nan",
                            "tray": [{"id": "0", "tray_type": "PLA", "remain": "inf"}],
                        }
                    ]
                },
            }
        }
    )
    assert noisy.progress_pct == 0
    assert noisy.layer_num == 0
    assert noisy.nozzle_temp_c == 0.0
    assert noisy.chamber_temp_c is None
    assert noisy.ams_humidity_pct is None
    assert noisy.ams_trays[0].remain_pct is None

    # 3. Multi-AMS parsing parses ALL units (even when reordered [id=1, id=0])
    multi_ams = parse_p2s_telemetry_payload(
        {
            "print": {
                "gcode_state": "IDLE",
                "nozzle_diameter": 0.4,
                "ams": {
                    "ams": [
                        {
                            "id": "1",
                            "humidity_raw": "40",
                            "tray": [{"id": "0", "tray_type": "PETG-CF", "remain": 90}],
                        },
                        {
                            "id": "0",
                            "humidity_raw": "20",
                            "tray": [{"id": "0", "tray_type": "PLA", "remain": 80}],
                        },
                    ]
                },
            }
        }
    )
    assert multi_ams.ams_humidity_pct == 20  # Preferred ams_id=0 summary
    assert [(t.ams_id, t.slot, t.material_type) for t in multi_ams.ams_trays] == [
        (0, 1, "PLA"),
        (1, 1, "PETG-CF"),
    ]

    # 4. Sticky present=False cleared when delta updates tray_type OR remain
    base_empty = {"print": {"ams": {"ams": [{"id": "0", "tray": [{"id": "0", "present": False}]}]}}}
    after_pla = deep_merge_bambu_state(
        base_empty,
        {"print": {"ams": {"ams": [{"id": "0", "tray": [{"id": "0", "tray_type": "PLA"}]}]}}},
    )
    parsed_pla = parse_p2s_telemetry_payload(after_pla)
    assert parsed_pla.ams_trays[0].present is True
    assert parsed_pla.ams_trays[0].is_low_temp_meltable() is True

    after_remain = deep_merge_bambu_state(
        base_empty,
        {"print": {"ams": {"ams": [{"id": "0", "tray": [{"id": "0", "remain": 60}]}]}}},
    )
    parsed_remain = parse_p2s_telemetry_payload(after_remain)
    assert parsed_remain.ams_trays[0].present is True
    assert parsed_remain.ams_trays[0].is_unknown_material() is True

    # 5. Extended URL scheme redaction (ftps, ftp, mqtts, mqtt, rtsps, https)
    for scheme in ("ftps", "ftp", "mqtts", "mqtt", "rtsps", "https"):
        redacted = redact_secrets(f"err connecting to {scheme}://bblp:TOPSECRET@10.0.0.5:990/x")
        assert "TOPSECRET" not in redacted
        assert f"{scheme}://bblp:***@10.0.0.5:990/x" in redacted


def test_keychain_credentials_full_redaction_and_validation_error_scrubbing() -> None:
    creds = PrinterCredentials(
        ip="192.168.1.99",
        serial="01P00A987654321",
        access_code="ULTRA_SECRET_CODE",
        go2rtc_frame_url="http://admin:CAM_PASS@192.168.1.99:1984/api/frame.jpeg?token=QUERY_TOK",
    )
    dumped_surfaces = [
        repr(creds),
        str(creds),
        str(creds.redacted_dict()),
        str(creds.model_dump()),
        creds.model_dump_json(),
    ]
    for surface in dumped_surfaces:
        for secret in (
            "ULTRA_SECRET_CODE",
            "192.168.1.99",
            "01P00A987654321",
            "CAM_PASS",
            "QUERY_TOK",
        ):
            assert secret not in surface, f"Leaked {secret!r} in {surface!r}"

    # ValidationError must not leak secrets (hide_input_in_errors=True)
    with pytest.raises(ValidationError) as exc_info:
        PrinterCredentials(ip="", serial="01P00A987654321", access_code="LEAK_CHECK_777")
    err_text = str(exc_info.value) + str(exc_info.value.errors())
    assert "LEAK_CHECK_777" not in err_text
    assert "01P00A987654321" not in err_text

    # Keychain store round-trips raw fields cleanly despite redacted model_dump()
    class _FakeKr:
        def __init__(self) -> None:
            self.box: dict[tuple[str, str], str] = {}

        def get_password(self, svc: str, user: str) -> str | None:
            return self.box.get((svc, user))

        def set_password(self, svc: str, user: str, val: str) -> None:
            self.box[(svc, user)] = val

        def delete_password(self, svc: str, user: str) -> None:
            self.box.pop((svc, user), None)

    store = MacOSKeychainStore(backend=_FakeKr())
    store.set_credentials(creds)
    loaded = store.get_credentials()
    assert loaded is not None
    assert loaded.ip == "192.168.1.99"
    assert loaded.serial == "01P00A987654321"
    assert loaded.access_code == "ULTRA_SECRET_CODE"
    assert loaded.go2rtc_frame_url == creds.go2rtc_frame_url


def test_ftps_closes_raw_socket_when_tls_wrap_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    closed = {"ctrl": False}

    class _TrackRawSock:
        family = socket.AF_INET

        def close(self) -> None:
            closed["ctrl"] = True

    class _FailSslCtx:
        def wrap_socket(self, *_a: Any, **_kw: Any) -> Any:
            raise ssl.SSLError("TLS handshake failed")

    monkeypatch.setattr(socket, "create_connection", lambda *_a, **_kw: _TrackRawSock())
    ftp = ImplicitFTP_TLS(context=_FailSslCtx())  # type: ignore[arg-type]
    with pytest.raises(ssl.SSLError, match="TLS handshake failed"):
        ftp.connect(host="192.168.1.50", port=990)
    assert closed["ctrl"] is True


def test_lan_adapter_reconnect_stale_state_redaction_and_safe_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    creds = PrinterCredentials(
        ip="192.168.1.50",
        serial="01P00A_SERIAL_99",
        access_code="ACCESS_SECRET_42",
    )
    store = InMemoryCredentialStore({"default": creds})
    adapter = BambuP2SLanAdapter(store, timeout_s=2.0)

    # 1. Establish live state via pushall -> disconnect -> reconnect before pushall
    pushall = {
        "print": {
            "gcode_state": "IDLE",
            "nozzle_diameter": 0.4,
            "plate_type": "textured_pei",
            "ams": {"ams": [{"id": "0", "tray": [{"id": "3", "tray_type": "PETG-CF"}]}]},
        }
    }
    snap_live = adapter.ingest_mqtt_message(pushall)
    assert snap_live.online is True and snap_live.state is PrinterRunState.IDLE

    # Disconnect invalidates merged state and requires fresh pushall
    adapter.disconnect()
    snap_off = adapter.get_telemetry()
    assert snap_off.online is False and snap_off.state is PrinterRunState.OFFLINE
    assert snap_off.ams_trays == []

    # Partial delta without gcode_state before pushall MUST remain offline/blocked!
    snap_delta_only = adapter.ingest_mqtt_message({"print": {"nozzle_temper": 28.0}})
    assert snap_delta_only.online is False and snap_delta_only.state is PrinterRunState.OFFLINE
    assert adapter.start_ams_drying(45.0, 4.0).allowed is False

    # Fresh pushall restores online telemetry
    snap_restored = adapter.ingest_mqtt_message(pushall)
    assert snap_restored.online is True and snap_restored.state is PrinterRunState.IDLE

    # 2. RTSPS snapshot never puts access_code or IP in ffmpeg argv; writes valid PNG atomically
    captured_cmd: list[str] = []
    captured_input: bytes = b""
    png_bytes = valid_png_bytes(48, 32)

    def _fake_ffmpeg(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        nonlocal captured_cmd, captured_input
        captured_cmd = list(cmd)
        captured_input = bytes(kwargs.get("input", b""))
        return subprocess.CompletedProcess(cmd, 0, stdout=png_bytes, stderr=b"")

    monkeypatch.setattr(subprocess, "run", _fake_ffmpeg)
    out_png = tmp_path / "bed.png"
    adapter.capture_bed_snapshot(out_png)
    assert out_png.read_bytes() == png_bytes
    assert all("ACCESS_SECRET_42" not in arg for arg in captured_cmd)
    assert all("192.168.1.50" not in arg for arg in captured_cmd)
    assert b"ffconcat version 1.0" in captured_input

    # Corrupt non-image ffmpeg stdout rejected without writing file
    def _bad_ffmpeg(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(cmd, 0, stdout=b"<html>not an image</html>", stderr=b"")

    monkeypatch.setattr(subprocess, "run", _bad_ffmpeg)
    corrupt_out = tmp_path / "bad.png"
    with pytest.raises(RuntimeError, match="RTSPS bed snapshot failed"):
        adapter.capture_bed_snapshot(corrupt_out)
    assert not corrupt_out.exists()

    # 3. go2rtc snapshot bounds download size & rejects non-image content
    store_cam = InMemoryCredentialStore(
        {
            "default": PrinterCredentials(
                ip="192.168.1.50",
                serial="01P00A_SERIAL_99",
                access_code="ACCESS_SECRET_42",
                go2rtc_frame_url="http://u:PASS_CAM@127.0.0.1:1984/frame.jpg?token=T9",
            )
        }
    )
    cam_adapter = BambuP2SLanAdapter(store_cam, timeout_s=2.0)

    class _FakeStreamResp:
        def __init__(self, chunks: list[bytes], headers: dict[str, str] | None = None) -> None:
            self._chunks = chunks
            self.headers = headers or {}

        def __enter__(self) -> _FakeStreamResp:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def raise_for_status(self) -> None:
            return None

        def iter_bytes(self) -> list[bytes]:
            return self._chunks

    # Oversized >10 MiB stream rejected
    monkeypatch.setattr(
        httpx,
        "stream",
        lambda *_a, **_kw: _FakeStreamResp([b"A" * (6 * 1024 * 1024), b"B" * (6 * 1024 * 1024)]),
    )
    with pytest.raises(RuntimeError, match="exceeded"):
        cam_adapter.capture_bed_snapshot(tmp_path / "too_big.jpg")

    # Non-image payload rejected
    monkeypatch.setattr(httpx, "stream", lambda *_a, **_kw: _FakeStreamResp([b"plain text"]))
    with pytest.raises(RuntimeError, match="go2rtc bed snapshot failed"):
        cam_adapter.capture_bed_snapshot(tmp_path / "not_img.jpg")

    # Valid JPEG written atomically
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), color=(10, 20, 30)).save(buf, format="JPEG")
    jpg_bytes = buf.getvalue()
    monkeypatch.setattr(httpx, "stream", lambda *_a, **_kw: _FakeStreamResp([jpg_bytes]))
    ok_jpg = tmp_path / "ok.jpg"
    cam_adapter.capture_bed_snapshot(ok_jpg)
    assert ok_jpg.read_bytes() == jpg_bytes

    # 4. _publish() exception redacts serial & access_code
    class _FailingClient:
        def publish(self, topic: str, _payload: str) -> Any:
            raise OSError(f"publish failed on {topic} with ACCESS_SECRET_42")

    adapter.ingest_mqtt_message({"print": {"gcode_state": "RUNNING"}})
    adapter._client = _FailingClient()  # type: ignore[assignment]
    with pytest.raises(RuntimeError) as pub_exc:
        adapter.pause_print()
    tb_text = "".join(traceback.format_exception(pub_exc.value))
    assert "ACCESS_SECRET_42" not in tb_text
    assert "01P00A_SERIAL_99" not in tb_text


def test_print_guard_calibration_multi_ams_null_nozzle_and_petg_cf_enforcement(
    tmp_path: Path,
) -> None:
    proj_dir = create_project(
        slug="guard-sec",
        goal="Verify print guard calibration & PETG-CF enforcement",
        projects_dir=tmp_path / "projects",
        date_str="2026-12-09",
    )
    v1 = next_iteration(proj_dir, summary="PETG-CF part", repo_root=tmp_path)
    art = populate_valid_iteration(proj_dir, v1, include_slice=True, material=MaterialId.PETG_CF)

    # 1. Caller material_info={"material": "pla_basic"} CANNOT suppress PETG-CF checks!
    with pytest.raises(PrintGuardError, match=r"0\.2 mm"):
        stage_print_job(
            proj_dir,
            "v001",
            {"material": "pla_basic", "expected_nozzle_mm": 0.2},
            require_tier3_pass=False,
        )

    with pytest.raises(PrintGuardError, match="Requested material"):
        stage_print_job(
            proj_dir, "v001", {"material": "pla_basic"}, require_tier3_pass=False
        )
    ticket = stage_print_job(
        proj_dir,
        "v001",
        {"material": "petg_cf", "expected_plate_type": "smooth_pei"},
        require_tier3_pass=False,
    )
    assert "petg_cf" in ticket.material_ids
    assert "wet-sand outdoors" in ticket.air_quality_advisory
    assert any("glue-stick" in w for w in ticket.warnings)

    # Downstream verify_print_execution still emits >25% PETG-CF humidity warning
    pass_ticket = ticket.model_copy(
        update={
            "expected_plate_type": "textured_pei",
            "tier3_review_verdict": ReviewVerdict.PASS,
        }
    )
    hum_gate = verify_print_execution(
        pass_ticket,
        art["plate_path"],
        full_checklist_ack(),
        idle_telemetry(ams_humidity_pct=30),
    )
    assert hum_gate.allowed is True
    assert any("dry PETG-CF" in w for w in hum_gate.warnings)

    # 2. Missing nozzle_diameter_mm (None) FAILS CLOSED in verify_print_execution & MockP2SAdapter
    no_nozzle_gate = verify_print_execution(
        pass_ticket,
        art["plate_path"],
        full_checklist_ack(),
        idle_telemetry(nozzle_diameter_mm=None),
    )
    assert no_nozzle_gate.allowed is False
    assert any("nozzle_diameter_mm" in r for r in no_nozzle_gate.reasons)

    mock_no_nozzle = MockP2SAdapter(nozzle_diameter_mm=None)
    assert (
        mock_no_nozzle.start_print(
            pass_ticket,
            art["plate_path"],
            full_checklist_ack(),
        ).allowed
        is False
    )

    # 3. slice_report.filament_usage mixing PLA + PETG-CF is HARD-BLOCKED
    v2 = next_iteration(proj_dir, summary="Mixed slice", repo_root=tmp_path)
    art2 = populate_valid_iteration(proj_dir, v2, include_slice=True, material=MaterialId.PLA_BASIC)
    mixed_slice = SlicerQAReport(
        ok=True,
        status="pass",
        plate_path=f"iterations/v002/{IterationFiles.PLATE_GCODE_3MF}",
        plate_sha256=art2["plate_sha"],
        model_sha256=art2["model_sha"],
        estimated_time_s=1200,
        layer_count=50,
        total_weight_g=20.0,
        filament_usage=[
            FilamentUsage(slot=1, material="PLA", used_g=10.0),
            FilamentUsage(slot=4, material="PETG-CF", used_g=10.0),
        ],
    )
    (v2 / IterationFiles.QA_SLICE).write_text(
        mixed_slice.model_dump_json(indent=2), encoding="utf-8"
    )
    with pytest.raises(PrintGuardError, match="Incompatible materials"):
        stage_print_job(proj_dir, "v002", require_tier3_pass=False)

    # 4. Custom CalibrationProfile respected (nozzle, plate, flush warn ratio, stricter dry cap)
    custom_cal = default_calibration_profile().model_copy(
        update={
            "nozzle_diameter_mm": 0.6,
            "plate_type": "smooth_pei",
            "ams_flush_warn_ratio": 0.05,
            "ams_pla_max_dry_temp_c": 45.0,
        }
    )
    v3 = next_iteration(proj_dir, summary="Custom cal", repo_root=tmp_path)
    populate_valid_iteration(proj_dir, v3, include_slice=True, material=MaterialId.PLA_BASIC)
    t_custom = stage_print_job(proj_dir, "v003", require_tier3_pass=False, profile=custom_cal)
    assert t_custom.expected_nozzle_mm == 0.6
    assert t_custom.expected_plate_type == "smooth_pei"
    assert any("High AMS flush waste" in w for w in t_custom.warnings)

    # Stricter 45 C calibration dry cap blocks 46 C with PLA loaded
    blk_46 = validate_ams_drying(
        temp_c=46.0,
        duration_h=6.0,
        trays=[AmsTrayInfo(ams_id=0, slot=1, present=True, material_type="PLA")],
        human_pla_removed_confirmed=True,
        has_external_24v_adapter=False,
        printer_state=PrinterRunState.IDLE,
        profile=custom_cal,
    )
    assert blk_46.allowed is False

    # 5. Multi-AMS scoping in validate_ams_drying
    multi_trays = [
        AmsTrayInfo(ams_id=0, slot=1, present=True, material_type="PLA"),
        AmsTrayInfo(ams_id=1, slot=5, tray_id=0, present=True, material_type="PETG-CF"),
        *(AmsTrayInfo(ams_id=1, slot=5+i, tray_id=i, present=False) for i in range(1, 4)),
    ]
    # Drying AMS 1 (PETG-CF only) at 65 C while AMS 0 holds PLA -> ALLOWED
    res_ams1 = validate_ams_drying(
        temp_c=65.0,
        duration_h=8.0,
        trays=multi_trays,
        human_pla_removed_confirmed=True,
        has_external_24v_adapter=False,
        printer_state=PrinterRunState.IDLE,
        ams_id=1,
    )
    assert res_ams1.allowed is True

    # Drying AMS 0 (PLA) at 65 C -> BLOCKED
    res_ams0 = validate_ams_drying(
        temp_c=65.0,
        duration_h=8.0,
        trays=multi_trays,
        human_pla_removed_confirmed=True,
        has_external_24v_adapter=False,
        printer_state=PrinterRunState.IDLE,
        ams_id=0,
    )
    assert res_ams0.allowed is False

    # Drying AMS 2 (no trays reported while AMS 0/1 exist) at 65 C -> FAIL-CLOSED BLOCKED
    res_ams2 = validate_ams_drying(
        temp_c=65.0,
        duration_h=8.0,
        trays=multi_trays,
        human_pla_removed_confirmed=True,
        has_external_24v_adapter=False,
        printer_state=PrinterRunState.IDLE,
        ams_id=2,
    )
    assert res_ams2.allowed is False
    assert any("No tray telemetry reported for target AMS unit 2" in r for r in res_ams2.reasons)

    # 6. stage_ams_dry rejects non-finite values with ValueError (not OverflowError)
    with pytest.raises(ValueError, match="finite"):
        stage_ams_dry("petg_cf", temp_c=float("inf"), duration_h=8.0)
    with pytest.raises(ValueError, match="finite"):
        stage_ams_dry("petg_cf", temp_c=65.0, duration_h=float("nan"))

    # Also check GeometryQAReport + sha256_file sanity (keeps imports used)
    assert isinstance(
        GeometryQAReport.model_validate_json((v1 / IterationFiles.QA_GEOMETRY).read_text()),
        GeometryQAReport,
    )
    assert len(sha256_file(art["plate_path"])) == 64


def _lan_print_fixture(
    tmp_path: Path,
) -> tuple[BambuP2SLanAdapter, Path, StagedPrintTicket, dict[str, Any]]:
    adapter = BambuP2SLanAdapter(InMemoryCredentialStore())
    idle = {
        "print": {
            "gcode_state": "IDLE",
            "nozzle_diameter": 0.4,
            "ams": {"ams": [{"id": "0", "tray": [{"id": "0", "tray_type": "PLA"}]}]},
        }
    }
    adapter.ingest_mqtt_message(idle)
    plate = tmp_path / "plate.gcode.3mf"
    plate.write_bytes(b"synthetic plate")
    ticket = StagedPrintTicket(
        project_id="2026-12-11-race",
        ticket_id="p001",
        iteration="v001",
        plate_rel_path=plate.name,
        plate_sha256=sha256_file(plate),
        model_sha256=sha256_file(plate),
        tier1_qa_ok=True,
        tier2_slice_ok=True,
        tier3_review_verdict=ReviewVerdict.PASS,
        required_ams_slots=[1],
        air_quality_advisory="PLA",
    )
    return adapter, plate, ticket, idle


@pytest.mark.parametrize(
    "change",
    [
        {"gcode_state": "RUNNING"},
        {"nozzle_diameter": 0.6},
        {"ams": {"ams": [{"id": "0", "tray": [{"id": "0", "tray_type": "PETG"}]}]}},
    ],
)
def test_lan_rechecks_after_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: dict[str, Any]
) -> None:
    adapter, plate, ticket, _ = _lan_print_fixture(tmp_path)
    uploads: list[str] = []

    def upload(_data: bytes, name: str) -> str:
        uploads.append(name)
        adapter.ingest_mqtt_message({"print": change})
        return f"ftp:///cache/{name}"

    monkeypatch.setattr(adapter, "_upload_plate_bytes", upload)
    monkeypatch.setattr(adapter, "_publish", lambda _: pytest.fail("stale publication"))
    gate = adapter.start_print(ticket, plate, full_checklist_ack())
    assert len(uploads) == 1
    assert not gate.allowed and gate.reasons


@pytest.mark.parametrize("operation", ["print", "dry"])
@pytest.mark.parametrize("timeout", [False, True])
def test_lan_pending_start_needs_correlated_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str, timeout: bool
) -> None:
    adapter, plate, ticket, idle = _lan_print_fixture(tmp_path)
    second = ticket.model_copy(update={"ticket_id": "p002"})
    sent: list[dict[str, Any]] = []

    def publish(payload: dict[str, Any]) -> None:
        sent.append(payload["print"])
        adapter.ingest_mqtt_message(idle)  # Previous report arrives during publication.
        if timeout and len(sent) == 1:
            raise TimeoutError("Lost acknowledgement")

    monkeypatch.setattr(adapter, "_publish", publish)
    monkeypatch.setattr(adapter, "_upload_plate_bytes", lambda _d, name: f"ftp:///cache/{name}")

    def first_start() -> None:
        if operation == "print":
            assert adapter.start_print(ticket, plate, full_checklist_ack()).allowed
        else:
            assert adapter.start_ams_drying(45, 4, ams_id=0).allowed

    if timeout:
        with pytest.raises(TimeoutError):
            first_start()
    else:
        first_start()
    assert not adapter.start_print(second, plate, full_checklist_ack()).allowed
    assert not adapter.start_ams_drying(45, 4).allowed
    assert len(sent) == 1

    if operation == "print":
        name = sent[0]["subtask_name"]
        adapter.ingest_mqtt_message({"print": {"subtask_name": name}})
        adapter.ingest_mqtt_message({"print": {"gcode_state": "RUNNING"}})
        adapter.ingest_mqtt_message({"print": {"gcode_state": "RUNNING", "subtask_name": "other"}})
        adapter.ingest_mqtt_message(idle)
        assert not adapter.start_print(second, plate, full_checklist_ack()).allowed
        adapter.ingest_mqtt_message({"print": {"gcode_state": "RUNNING", "subtask_name": name}})
    else:
        def dry_report(unit: str, remaining: int | str) -> None:
            adapter.ingest_mqtt_message(
                {"print": {"ams": {"ams": [{"id": unit, "dry_time": remaining}]}}}
            )

        dry_report("1", 240)
        dry_report("0", 0)
        assert not adapter.start_ams_drying(45, 4).allowed
        dry_report("0", "240")
        dry_report("1", 0)
        dry_report("0", "invalid")
        adapter.ingest_mqtt_message(idle)
        assert not adapter.start_ams_drying(45, 4).allowed
        dry_report("0", "0")

    adapter.ingest_mqtt_message(idle)
    assert adapter.start_print(second, plate, full_checklist_ack()).allowed
    assert len(sent) == 2


def test_lan_skip_waits_for_report_without_simulating_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = BambuP2SLanAdapter(InMemoryCredentialStore())
    adapter.ingest_mqtt_message({"print": {"gcode_state": "RUNNING", "s_obj": [10]}})
    sent: list[dict[str, Any]] = []
    monkeypatch.setattr(adapter, "_publish", sent.append)
    assert adapter.skip_objects([20])
    assert adapter.get_telemetry().skipped_object_ids == [10]
    assert not adapter.skip_objects([30])
    adapter.ingest_mqtt_message({"print": {"s_obj": [10, 20]}})
    assert adapter.skip_objects([30])
    assert len(sent) == 2 and sent[-1]["print"]["obj_list"] == [10, 20, 30]
    assert adapter.get_telemetry().skipped_object_ids == [10, 20]


def test_ams_out_of_range_or_fractional_settings_never_reach_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = BambuP2SLanAdapter(InMemoryCredentialStore())
    monkeypatch.setattr(adapter, "get_telemetry", lambda: pytest.fail("unexpected telemetry"))
    for temp_c, hours in ((66, 4), (85, 8), (45.5, 6), (45, 0.5), (45, 4.5), (45, 25)):
        assert not adapter.start_ams_drying(temp_c, hours).allowed
        with pytest.raises(ValueError):
            adapter.build_ams_drying_command(temp_c=temp_c, duration_h=hours)


def test_local_auth_verifier_context_formatting_exit_codes_and_swift_compile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from harness.printer.local_auth import LocalAuthContext, MacOSLocalAuthVerifier

    # 1. Context formatting sanitizes control chars and caps length while preserving ticket details
    ctx = LocalAuthContext(
        action="app_start_print",
        project_id="2026-12-10-demo\nINJECTED",
        ticket_id="p001",
        iteration="v011",
        view_id="default",
        view_revision="fedcba987654" * 4,
        material="PLA Basic",
        estimated_time_s=1380,
        total_weight_g=16.4,
        plate_sha256="abcdef0123456789abcdef0123456789",
        summary="  Extra\tline\r\ninfo  ",
    )
    formatted = ctx.format_localized_reason()
    assert "\n" not in formatted and "\r" not in formatted
    assert "Start Physical Print" in formatted
    assert "p001" in formatted
    assert "v011" in formatted and "default" in formatted and "fedcba987654" in formatted
    assert "PLA Basic" in formatted
    assert "23m" in formatted
    assert "16.4g" in formatted
    assert "abcdef012345" in formatted
    assert "abcdef0123456789" not in formatted  # Truncated to [:12]

    # 2. Non-darwin host fails closed immediately
    non_mac = MacOSLocalAuthVerifier(cache_dir=tmp_path / "nonmac", platform_name="linux")
    res_linux = non_mac.verify(ctx)
    assert res_linux.approved is False
    assert res_linux.status == "unavailable"

    # 3. Deterministic exit code mapping (0=approved, 1=denied, 2=unavailable, timeout=denied)
    fake_bin = tmp_path / "fake-auth-bin"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_bin.chmod(0o700)
    verifier = MacOSLocalAuthVerifier(cache_dir=tmp_path / "cache", platform_name="darwin")
    monkeypatch.setattr(verifier, "ensure_helper_compiled", lambda: fake_bin)

    for rc, exp_approved, exp_status in (
        (0, True, "approved"),
        (1, False, "denied"),
        (2, False, "unavailable"),
        (99, False, "unavailable"),
    ):
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda cmd, _rc=rc, **_kw: subprocess.CompletedProcess(
                cmd, _rc, stdout="", stderr="err"
            ),
        )
        res = verifier.verify(ctx)
        assert res.approved is exp_approved
        assert res.status == exp_status

    def _raise_timeout(*_a: Any, **_kw: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd="fake", timeout=1.0)

    monkeypatch.setattr(subprocess, "run", _raise_timeout)
    res_to = verifier.verify(ctx)
    assert res_to.approved is False
    assert res_to.status == "denied"

    # 4. On macOS, verify the Swift LocalAuthentication helper compiles cleanly via swiftc
    if sys.platform == "darwin":
        monkeypatch.undo()
        real_verifier = MacOSLocalAuthVerifier(cache_dir=tmp_path / "swift_build")
        compiled = real_verifier.ensure_helper_compiled()
        assert compiled.is_file()
        assert compiled.stat().st_size > 0


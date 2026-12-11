"""Comprehensive Phase P5 Watchdog, Telemetry, Edge CV, Slicer Objects, CLI, and P6 Handoff tests.

100% offline and deterministic (injectable fake clocks & mock adapters; zero real network I/O).
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import types
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from harness.cli import main as cli_main
from harness.config import IterationFiles, PrintFiles, ProjectFiles
from harness.contracts import (
    MaterialId,
    PlateObjectInfo,
    PrinterConnectionMode,
    PrinterRunState,
    PrintTelemetryLog,
    PrintWatchdogConfig,
    Severity,
    StagedPrintTicket,
    WatchdogHealth,
)
from harness.memory.retro_harvest import harvest_retro
from harness.printer.base import submitted_job_name
from harness.printer.edge_cv import (
    EdgeCvRawResult,
    EwmaDefectSmoother,
    NoOpEdgeDefectDetector,
    PrintGuardHttpDetector,
    PrintGuardOnnxDetector,
    create_edge_defect_detector,
    validate_printguard_url,
)
from harness.printer.keychain import InMemoryCredentialStore, PrinterCredentials
from harness.printer.lan_adapter import BambuP2SLanAdapter
from harness.printer.mock_adapter import MockP2SAdapter
from harness.printer.telemetry import (
    USER_CANCEL_PRINT_ERROR_CODE,
    decode_hms_code,
    decode_print_error,
    get_stage_label,
    parse_p2s_telemetry_payload,
)
from harness.printer.watchdog import PrintWatchdog, load_persisted_print_monitor_status
from harness.project import create_project, next_iteration, read_ledger
from harness.validators.slicer_qa import extract_plate_objects_from_3mf, parse_sliced_3mf
from tests.factories import setup_isolated_workspace, write_real_png


class _FakeClock:
    """Deterministic monotonic + UTC wall clock for fast watchdog timing tests."""

    def __init__(self, start_mono: float = 1000.0) -> None:
        self.t = start_mono
        self._origin_dt = datetime(2026, 12, 9, 12, 0, 0, tzinfo=UTC)
        self._start_mono = start_mono

    def mono(self) -> float:
        return self.t

    def now(self) -> datetime:
        return self._origin_dt + timedelta(seconds=self.t - self._start_mono)

    def advance(self, seconds: float) -> None:
        self.t += seconds


class _ScriptedDetector:
    """Deterministic EdgeDefectDetector double returning scripted defect scores."""

    def __init__(self, scores: list[float], *, available: bool = True) -> None:
        self._scores = list(scores)
        self._available = available
        self.calls: list[Path] = []

    @property
    def backend(self) -> Any:
        return "http" if self._available else "none"

    def is_available(self) -> bool:
        return self._available

    def score_image(self, image_path: Path) -> EdgeCvRawResult:
        self.calls.append(image_path)
        if not self._available:
            return EdgeCvRawResult(available=False, backend="none", raw_score=None)
        score = self._scores.pop(0) if len(self._scores) > 1 else self._scores[0]
        return EdgeCvRawResult(
            available=True,
            backend="http",
            raw_score=score,
            defect_class="spaghetti" if score >= 0.5 else "ok",
            status_note="scripted test detector",
        )


def _make_project_and_ticket(
    tmp_path: Path,
    *,
    material_ids: list[str] | None = None,
    plate_objects: list[PlateObjectInfo] | None = None,
    label_object_enabled: bool = False,
) -> tuple[Path, Path, StagedPrintTicket]:
    repo = setup_isolated_workspace(tmp_path)
    proj_dir = create_project(
        slug="p5-watch",
        goal="Phase P5 watchdog test project",
        repo_root=repo,
        date_str="2026-12-09",
    )
    next_iteration(proj_dir, summary="v1", repo_root=repo)
    mats = material_ids or [str(MaterialId.PLA_BASIC)]
    sha = "a" * 64
    ticket = StagedPrintTicket(
        ticket_id="p001",
        project_id=proj_dir.name,
        iteration="v001",
        plate_rel_path=f"iterations/v001/{IterationFiles.PLATE_GCODE_3MF}",
        plate_sha256=sha,
        model_sha256=sha,
        material_ids=mats,
        required_ams_slots=[1],
        estimated_time_s=3600,
        total_weight_g=25.0,
        label_object_enabled=label_object_enabled,
        plate_objects=plate_objects or [],
        tier1_qa_ok=True,
        tier2_slice_ok=True,
        air_quality_advisory="15 m² study air advisory",
        status="simulated",
    )
    print_dir = proj_dir / ProjectFiles.PRINTS_DIR / "p001"
    print_dir.mkdir(parents=True, exist_ok=True)
    (print_dir / PrintFiles.STAGED_JSON).write_text(
        ticket.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return repo, proj_dir, ticket


def _make_running_mock(
    ticket: StagedPrintTicket | None = None, *, petg_cf: bool = False
) -> MockP2SAdapter:
    adapter = MockP2SAdapter(state=PrinterRunState.RUNNING)
    if ticket is not None:
        adapter._telemetry = adapter.get_telemetry().model_copy(
            update={"active_job_name": submitted_job_name(ticket)}
        )
    adapter.set_stage(0)
    adapter.set_temperatures(
        nozzle_temp_c=260.0 if petg_cf else 220.0,
        nozzle_target_c=260.0 if petg_cf else 220.0,
        bed_temp_c=70.0 if petg_cf else 55.0,
        bed_target_c=70.0 if petg_cf else 55.0,
    )
    adapter.advance_print(layer_num=1, total_layer_num=100, progress_pct=1, stage_code=0)
    return adapter


# ---------------------------------------------------------------------------
# 1. P2S HMS Codes, print_error, MQTT Fields & Cold-Import Purity
# ---------------------------------------------------------------------------
def test_p2s_hms_codes_slot_decoder_print_error_and_mqtt_fields() -> None:
    # Verified P2S XCAM / NPU AI codes
    spag = decode_hms_code(attr=0x0C000300, code=0x00030008)
    assert spag.code == "0C00_0300_0003_0008"
    assert spag.module == "xcam"
    assert spag.severity is Severity.INFO
    assert "spaghetti" in spag.message.lower()

    clump = decode_hms_code(raw_code="0C00_0300_0002_001C")
    assert clump.severity is Severity.WARN and "clumping" in clump.message.lower()

    clog = decode_hms_code(raw_code="0C00_0300_0002_000E")
    assert clog.severity is Severity.WARN and "clog" in clog.message.lower()

    marker = decode_hms_code(raw_code="0C00_0300_0002_000C")
    assert "marker" in marker.message.lower()

    cam_lost = decode_hms_code(raw_code="0C00_0100_0002_0008")
    assert "camera" in cam_lost.message.lower()

    # Fatal thermal codes (heatbed + hotend)
    bed_fatal = decode_hms_code(raw_code="0300_0100_0001_0008")
    assert bed_fatal.severity is Severity.CRITICAL and "heatbed" in bed_fatal.message.lower()
    nozzle_fatal = decode_hms_code(raw_code="0300_0200_0001_0009")
    assert nozzle_fatal.severity is Severity.CRITICAL and "hotend" in nozzle_fatal.message.lower()

    # Fixed 0700_2000_0002_0001 -> Slot 1 runout + slot pattern 2000..2300
    slot1_runout = decode_hms_code(raw_code="0700_2000_0002_0001")
    assert "Slot 1" in slot1_runout.message and "run out" in slot1_runout.message.lower()
    slot2_runout = decode_hms_code(raw_code="0700_2100_0002_0001")
    assert "Slot 2" in slot2_runout.message and "run out" in slot2_runout.message.lower()
    slot3_broken = decode_hms_code(raw_code="0700_2200_0002_0003")
    assert "Slot 3" in slot3_broken.message and "broken" in slot3_broken.message.lower()
    slot4_extrude = decode_hms_code(raw_code="0700_2300_0002_0009")
    assert "Slot 4" in slot4_extrude.message and "extrude" in slot4_extrude.message.lower()
    ams2_slot2 = decode_hms_code(raw_code="0701_2100_0002_0001")
    assert "AMS 2 Slot 2" in ams2_slot2.message

    # print_error decoding (uint32 and 8-hex)
    assert decode_print_error(0) == (None, None)
    assert decode_print_error("0") == (None, None)
    err_cancel, msg_cancel = decode_print_error(50348044)  # 0x0300400C
    assert err_cancel == USER_CANCEL_PRINT_ERROR_CODE
    assert msg_cancel is not None and "cancelled by user" in msg_cancel.lower()
    err_clump, msg_clump = decode_print_error(50348053)  # 0x03004015
    assert err_clump == "0300_4015"
    assert msg_clump is not None and "clumping" in msg_clump.lower()

    # Full P5 MQTT telemetry payload parsing
    snap = parse_p2s_telemetry_payload(
        {
            "print": {
                "gcode_state": "RUNNING",
                "stg_cur": 4,
                "print_error": 50348053,
                "mc_print_error_code": "1234",
                "spd_lvl": 3,
                "s_obj": [652, 52, 652, {"identify_id": 120}],
                "ams": {"tray_now": "3", "ams": []},
                "xcam": {
                    "spaghetti_detector": True,
                    "first_layer_inspector": True,
                    "buildplate_marker_detector": True,
                    "print_halt": False,
                    "halt_print_sensitivity": "low",
                },
            }
        }
    )
    assert snap.stage_code == 4
    assert snap.stage_label == get_stage_label(4) == "Changing filament"
    assert snap.print_error_code == "0300_4015"
    assert snap.mc_print_error_code == "1234"
    assert snap.speed_level == 3
    assert snap.skipped_object_ids == [52, 120, 652]
    assert snap.active_ams_tray == 3
    assert snap.xcam_enabled is True
    assert snap.xcam_spaghetti_detector is True
    assert snap.xcam_print_halt is False
    assert snap.xcam_halt_sensitivity == "low"


def test_p5_modules_cold_import_purity() -> None:
    """contracts, telemetry, edge_cv, and watchdog MUST NOT eagerly pull heavy deps."""
    forbidden = (
        "OCP",
        "build123d",
        "PIL",
        "paho",
        "httpx",
        "onnxruntime",
        "pyamg",
        "mcubes",
        "scipy",
    )
    for mod_name in (
        "harness.contracts",
        "harness.printer.telemetry",
        "harness.printer.edge_cv",
        "harness.printer.watchdog",
    ):
        code = (
            f"import {mod_name}, sys; "
            f"bad = [m for m in {forbidden!r} if m in sys.modules]; "
            f"assert not bad, f'Cold-import leak in {mod_name}: {{bad}}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 2. Adapter Event Listeners, Resume/Stop/Skip Commands & Slicer Object Map
# ---------------------------------------------------------------------------
def test_lan_and_mock_adapter_listeners_and_p5_commands() -> None:
    store = InMemoryCredentialStore(
        {
            "default": PrinterCredentials(
                ip="192.168.1.50", serial="01P00A000000001", access_code="12345678"
            )
        }
    )
    lan = BambuP2SLanAdapter(store)
    published: list[dict[str, Any]] = []
    lan._publish = lambda payload: published.append(dict(payload))  # type: ignore[method-assign]

    seen: list[PrinterRunState] = []

    def _on_snap(snap: Any) -> None:
        seen.append(snap.state)

    lan.add_telemetry_listener(_on_snap)
    lan.ingest_mqtt_message({"print": {"gcode_state": "RUNNING", "s_obj": [10]}})
    assert seen == [PrinterRunState.RUNNING]

    # A successful send must not invent a device acknowledgement.
    assert lan.resume_print() is False
    assert lan.skip_objects([20]) is True
    assert published[-1]["print"]["command"] == "skip_objects"
    assert published[-1]["print"]["obj_list"] == [10, 20]
    assert lan.get_telemetry().skipped_object_ids == [10]
    assert lan.skip_objects([30]) is False
    lan.ingest_mqtt_message({"print": {"s_obj": [10, 20]}})
    assert lan.skip_objects([30]) is True
    assert published[-1]["print"]["obj_list"] == [10, 20, 30]
    assert lan.get_telemetry().skipped_object_ids == [10, 20]

    # pause -> resume allowed; stop allowed
    lan.ingest_mqtt_message({"print": {"gcode_state": "PAUSE"}})
    assert lan.resume_print() is True
    assert published[-1]["print"]["command"] == "resume"
    assert lan.stop_print() is True
    assert published[-1]["print"]["command"] == "stop"

    lan.remove_telemetry_listener(_on_snap)
    lan.ingest_mqtt_message({"print": {"gcode_state": "IDLE"}})
    assert len(seen) == 3

    # Mock adapter helpers & cumulative skip_objects
    mock = _make_running_mock()
    mock_events: list[int | None] = []
    mock.add_telemetry_listener(lambda s: mock_events.append(s.stage_code))
    mock.set_stage(4)
    mock.set_speed_level(3)
    mock.set_xcam(halt_sensitivity="low")
    mock.set_print_error("0300_4015")
    assert mock.skip_objects([101]) is True
    assert mock.skip_objects([102]) is True
    assert mock.get_telemetry().skipped_object_ids == [101, 102]
    assert mock.pause_print() is True
    assert mock.resume_print() is True
    assert mock.get_telemetry().state is PrinterRunState.RUNNING
    assert mock.stop_print() is True
    assert mock.get_telemetry().state is PrinterRunState.FAILED
    assert mock.get_telemetry().print_error_code == USER_CANCEL_PRINT_ERROR_CODE
    assert 4 in mock_events


def test_slicer_qa_parses_label_object_enabled_and_plate_1_json_bboxes(tmp_path: Path) -> None:
    plate = tmp_path / "multi_obj.gcode.3mf"
    slice_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<config><plate>"
        '<metadata key="index" value="1"/>'
        '<metadata key="prediction" value="1800"/>'
        '<metadata key="weight" value="24.0"/>'
        '<metadata key="label_object_enabled" value="true"/>'
        '<filament id="1" type="PLA" color="#F4D03F" used_m="8.0" used_g="23.5" flush_g="0.5"/>'
        '<object identify_id="1610" name="Clock Housing" skipped="false"/>'
        '<object identify_id="1611" name="Bracket Lid" skipped="false"/>'
        "</plate></config>"
    )
    plate_json = {
        "bbox_objects": [
            {
                "id": 1610,
                "name": "Clock Housing",
                "bbox": [5.0, 41.2, 175.0, 138.8],
                "area": 11486.5,
            },
            {
                "id": 1611,
                "name": "Bracket Lid",
                "bbox": [180.0, 40.0, 235.0, 120.0],
                "area": 4400.0,
            },
        ],
        "version": 2,
    }
    with zipfile.ZipFile(plate, "w") as zf:
        zf.writestr("Metadata/slice_info.config", slice_xml)
        zf.writestr("Metadata/plate_1.json", json.dumps(plate_json))
        zf.writestr("Metadata/plate_1.gcode", "; total layer number: 80\nG28\n")

    report = parse_sliced_3mf(plate)
    assert report.ok is True
    assert report.label_object_enabled is True
    assert len(report.plate_objects) == 2
    assert report.plate_objects[0].identify_id == 1610
    assert report.plate_objects[0].name == "Clock Housing"
    assert report.plate_objects[0].bbox_mm == (5.0, 41.2, 175.0, 138.8)
    assert report.plate_objects[0].area_mm2 == pytest.approx(11486.5)

    lbl, objs = extract_plate_objects_from_3mf(plate)
    assert lbl is True and [o.identify_id for o in objs] == [1610, 1611]


# ---------------------------------------------------------------------------
# 3. Edge CV (PrintGuard HTTP, ONNX Lazy, EWMA & No-Op Fallback)
# ---------------------------------------------------------------------------
def test_edge_cv_noop_ssrf_http_onnx_and_ewma(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Default factory -> 100% safe NoOpEdgeDefectDetector
    monkeypatch.delenv("HARNESS_PRINTGUARD_URL", raising=False)
    monkeypatch.delenv("HARNESS_PRINTGUARD_ONNX_MODEL", raising=False)
    noop = create_edge_defect_detector()
    assert isinstance(noop, NoOpEdgeDefectDetector)
    assert noop.is_available() is False
    snap_img = tmp_path / "frame.png"
    write_real_png(snap_img)
    res_noop = noop.score_image(snap_img)
    assert res_noop.available is False and res_noop.raw_score is None

    # 2. SSRF guard: rejects public hosts, allows loopback, allows RFC1918 only with allow_lan
    assert validate_printguard_url("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"
    assert validate_printguard_url("http://localhost:8000") == "http://localhost:8000"
    with pytest.raises(ValueError, match="SSRF"):
        validate_printguard_url("https://evil.example.com/score")
    with pytest.raises(ValueError, match="SSRF"):
        validate_printguard_url("http://192.168.1.55:8000", allow_lan=False)
    assert (
        validate_printguard_url("http://192.168.1.55:8000", allow_lan=True)
        == "http://192.168.1.55:8000"
    )
    # Unspecified addresses rejected even with allow_lan=True; userinfo/query/fragment rejected
    for bad_url in (
        "http://0.0.0.0:8000",
        "http://[::]:8000",
        "http://[::ffff:0.0.0.0]:8000",
        "http://user:pass@127.0.0.1:8000",
        "http://127.0.0.1:8000?foo=bar",
        "http://127.0.0.1:8000#frag",
    ):
        with pytest.raises(ValueError):
            validate_printguard_url(bad_url, allow_lan=True)

    # 3. PrintGuardHttpDetector mocked health + score + trust_env=False + graceful timeout fallback
    class _FakeResp:
        def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=None, response=None)  # type: ignore[arg-type]

        def json(self) -> dict[str, Any]:
            return self._payload

    seen_trust_env: list[tuple[str, Any]] = []

    def _fake_get(*_a: Any, **kw: Any) -> _FakeResp:
        seen_trust_env.append(("get", kw.get("trust_env")))
        return _FakeResp(200, {"status": "ok"})

    def _fake_post(*_a: Any, **kw: Any) -> _FakeResp:
        seen_trust_env.append(("post", kw.get("trust_env")))
        return _FakeResp(200, {"prediction": {"score": 0.88, "label": "spaghetti"}})

    monkeypatch.setattr(httpx, "get", _fake_get)
    monkeypatch.setattr(httpx, "post", _fake_post)
    http_det = PrintGuardHttpDetector("http://127.0.0.1:8000", bearer_token="tok-123")
    assert http_det.is_available() is True
    r_http = http_det.score_image(snap_img)
    assert r_http.available is True
    assert r_http.raw_score == pytest.approx(0.88)
    assert r_http.defect_class == "spaghetti"
    assert seen_trust_env == [("get", False), ("post", False)]

    # Connection error degrades cleanly instead of crashing
    monkeypatch.setattr(
        httpx, "post", lambda *_a, **_kw: (_ for _ in ()).throw(httpx.ConnectError("down"))
    )
    r_down = http_det.score_image(snap_img)
    assert r_down.available is False and r_down.raw_score is None

    # 4. PrintGuardOnnxDetector with mocked onnxruntime (CoreML -> CPU + 224x224 NCHW float32)
    fake_model = tmp_path / "printguard.onnx"
    fake_model.write_bytes(b"fake-onnx")
    captured_shapes: list[tuple[int, ...]] = []

    class _FakeInput:
        name = "input"

    class _FakeSession:
        def __init__(self, _path: str, providers: list[str]) -> None:
            self.providers = providers

        def get_inputs(self) -> list[_FakeInput]:
            return [_FakeInput()]

        def run(self, _out: Any, feed: dict[str, Any]) -> list[Any]:
            arr = feed["input"]
            captured_shapes.append(tuple(arr.shape))
            assert arr.dtype == np.float32
            return [np.asarray([[-1.0, 2.0]], dtype=np.float32)]

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.get_available_providers = lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"]  # type: ignore[attr-defined]
    fake_ort.InferenceSession = _FakeSession  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    onnx_det = PrintGuardOnnxDetector(fake_model)
    assert onnx_det.is_available() is True
    r_onnx = onnx_det.score_image(snap_img)
    assert r_onnx.available is True
    assert r_onnx.raw_score is not None and r_onnx.raw_score > 0.9
    assert captured_shapes == [(1, 3, 224, 224)]

    # 5. EWMA smoother PLA vs PETG-CF thresholds + reset/stage-mask
    pla_sm = EwmaDefectSmoother(material_ids=["pla_basic"])
    cf_sm = EwmaDefectSmoother(material_ids=["petg_cf"])
    assert pla_sm.verify_threshold == pytest.approx(0.75)
    assert cf_sm.verify_threshold == pytest.approx(0.85)
    assert cf_sm.required_consecutive_frames == 4

    for _ in range(5):
        v = pla_sm.update(EdgeCvRawResult(available=True, backend="http", raw_score=0.95))
    assert v.ewma_score is not None and v.ewma_score >= 0.75
    assert v.consecutive_defect_frames >= 1
    masked = pla_sm.mask_for_stage(backend="http", available=True, stage_label="Changing filament")
    assert masked.masked_by_stage is True and masked.consecutive_defect_frames == 0


# ---------------------------------------------------------------------------
# 4. Watchdog GREEN Tier: Stage Gating, Milestones & 15 m² Air Timers
# ---------------------------------------------------------------------------
def test_watchdog_stage_gating_milestones_chamber_led_and_air_timers(tmp_path: Path) -> None:
    _repo, proj_dir, ticket = _make_project_and_ticket(tmp_path, material_ids=["pla_basic"])
    adapter = _make_running_mock(ticket)
    adapter.set_chamber_light(False)  # Verify watchdog briefly enables LED ON for captures!
    clock = _FakeClock()

    wd = PrintWatchdog(
        adapter,
        proj_dir,
        ticket,
        detector=_ScriptedDetector([0.99], available=True),
        clock=clock.mono,
        now_fn=clock.now,
    )
    wd.start(initial_telemetry=adapter.get_telemetry())

    # 1. Stage gating: stage_code=4 (filament swap) masks CV & thermal -> NO auto-pause!
    adapter.set_stage(4)
    adapter.set_temperatures(
        nozzle_temp_c=180.0, nozzle_target_c=220.0, bed_temp_c=55.0, bed_target_c=55.0
    )
    assert wd.wait_idle()
    clock.advance(60.0)
    adapter.emit_telemetry()
    assert wd.wait_idle()
    st_prep = wd.get_status()
    assert st_prep.health is WatchdogHealth.PREPARING
    assert st_prep.edge_cv.masked_by_stage is True
    assert adapter.get_telemetry().state is PrinterRunState.RUNNING

    # 2. Healthy printing milestones: L001, L003, P25, P50, P75, FINAL
    wd2 = PrintWatchdog(
        adapter,
        proj_dir,
        ticket,
        detector=NoOpEdgeDefectDetector(),
        clock=clock.mono,
        now_fn=clock.now,
    )
    wd.stop()
    adapter.set_temperatures(
        nozzle_temp_c=220.0, nozzle_target_c=220.0, bed_temp_c=55.0, bed_target_c=55.0
    )
    adapter.set_stage(0)
    wd2.start(initial_telemetry=adapter.get_telemetry())

    adapter.advance_print(layer_num=1, progress_pct=2, stage_code=0)
    adapter.advance_print(layer_num=3, progress_pct=8, stage_code=0)
    adapter.advance_print(layer_num=25, progress_pct=25, stage_code=0)
    adapter.advance_print(layer_num=50, progress_pct=50, stage_code=0)
    assert wd2.wait_idle()

    # PLA < 2 h -> no window alert yet; advance past 2 h -> triggers air_quality_2h_pla
    assert wd2.get_status().air_timers.window_ventilation_required is False
    clock.advance(7300.0)
    adapter.advance_print(layer_num=75, progress_pct=75, stage_code=0)
    assert wd2.wait_idle()
    st_2h = wd2.get_status()
    assert st_2h.air_timers.pla_2h_threshold_reached is True
    assert st_2h.air_timers.window_ventilation_required is True
    assert any(e.category == "air_quality_2h_pla" for e in st_2h.events)

    # Finish print -> captures FINAL, starts 20-min air timer, auto-finalizes telemetry.json!
    adapter.advance_print(layer_num=100, progress_pct=100, state=PrinterRunState.FINISH)
    assert wd2.wait_idle()
    assert wd2.active is False
    st_done = wd2.get_status()
    assert st_done.health is WatchdogHealth.COMPLETED
    assert [m.milestone for m in st_done.milestones] == [
        "L001",
        "L003",
        "P25",
        "P50",
        "P75",
        "FINAL",
    ]
    assert st_done.air_timers.post_print_purify_active is True
    assert st_done.air_timers.post_print_purify_remaining_s == 1200

    # Verify chamber light was toggled ON for captures and restored OFF
    led_actions = [c["on"] for c in adapter.command_log if c.get("action") == "set_chamber_light"]
    assert True in led_actions and False in led_actions

    # Durable P5 -> P6 artifacts written on disk
    tel_json = proj_dir / ProjectFiles.PRINTS_DIR / "p001" / PrintFiles.TELEMETRY_JSON
    snap_idx = proj_dir / ProjectFiles.PRINTS_DIR / "p001" / PrintFiles.SNAPSHOTS_DIR / "index.json"
    assert tel_json.is_file() and snap_idx.is_file()
    parsed_log = PrintTelemetryLog.model_validate_json(tel_json.read_text(encoding="utf-8"))
    assert parsed_log.final_health is WatchdogHealth.COMPLETED
    assert len(parsed_log.snapshot_rel_paths) == 6


def test_submitted_watchdog_waits_for_matching_running_before_timing(tmp_path: Path) -> None:
    _, project, original = _make_project_and_ticket(tmp_path)
    ticket = original.model_copy(update={"status": "submitted"})
    path = project / "prints" / ticket.ticket_id
    (path / "staged.json").write_text(ticket.model_dump_json(), encoding="utf-8")
    adapter = _make_running_mock(ticket)
    clock = _FakeClock()
    running = adapter.get_telemetry().model_copy(
        update={"mode": PrinterConnectionMode.PHASE1_LAN_DEV, "layer_num": 0}
    )
    wd = PrintWatchdog(adapter, project, ticket, clock=clock.mono, now_fn=clock.now)
    wd.start(initial_telemetry=running.model_copy(update={"state": PrinterRunState.PREPARE}))
    try:
        clock.advance(180)
        waiting = wd.get_status()
        assert waiting.started_at is None and not waiting.active
        assert waiting.air_timers.elapsed_print_s == 0
        assert wd.finalize().started_at is None and not (path / "telemetry.json").exists()
        assert wd.handle_telemetry(running).started_at == clock.now()
        for job in ("p001", None):
            unrelated = running.model_copy(
                update={
                    "active_job_name": job,
                    "state": PrinterRunState.FINISH,
                    "bed_temp_c": 25,
                }
            )
            status = wd.handle_telemetry(unrelated)
            assert (
                not status.active
                and not status.can_stop
                and not status.air_timers.bed_safe_to_remove
            )
            assert wd.health is not WatchdogHealth.COMPLETED
    finally:
        wd.stop()


def test_persisted_history_never_mixes_job_or_grants_controls(tmp_path: Path) -> None:
    _, project, ticket = _make_project_and_ticket(tmp_path, material_ids=["petg_cf"])
    path = project / "prints" / ticket.ticket_id / "telemetry.json"
    history = PrintTelemetryLog(
        project_id=project.name,
        print_id=ticket.ticket_id,
        iteration=ticket.iteration,
        final_health=WatchdogHealth.COMPLETED,
        final_printer_state=PrinterRunState.FINISH,
        finished_at=_FakeClock().now(),
        skipped_object_ids=[3],
    )
    path.write_text(history.model_dump_json(), encoding="utf-8")
    running = (
        _make_running_mock(ticket)
        .get_telemetry()
        .model_copy(
            update={"active_job_name": "other", "skipped_object_ids": [1], "bed_temp_c": 20}
        )
    )
    for telemetry in (running, None):
        state = load_persisted_print_monitor_status(project, live_telemetry=telemetry)
        assert state and state.skipped_object_ids == [3]
        assert not state.can_stop and not state.can_resume and not state.can_skip_objects
        assert not state.air_timers.bed_safe_to_remove
    for change in ({"project_id": "other"}, {"iteration": "v002"}, {"print_id": "p002"}):
        path.write_text(history.model_copy(update=change).model_dump_json(), encoding="utf-8")
        state = load_persisted_print_monitor_status(project, live_telemetry=running)
        assert state and state.skipped_object_ids == [] and state.telemetry_log_rel_path is None


def test_watchdog_petg_cf_air_and_bed_cooldown_gate(tmp_path: Path) -> None:
    _repo, proj_dir, ticket = _make_project_and_ticket(tmp_path, material_ids=["petg_cf"])
    adapter = _make_running_mock(ticket, petg_cf=True)
    clock = _FakeClock()

    wd = PrintWatchdog(adapter, proj_dir, ticket, clock=clock.mono, now_fn=clock.now)
    wd.start(initial_telemetry=adapter.get_telemetry())

    # PETG-CF requires immediate window ventilation + HEPA H13 + carbon
    st_run = wd.get_status()
    assert st_run.air_timers.material_profile == "petg_cf"
    assert not st_run.air_timers.bed_safe_to_remove
    assert st_run.air_timers.window_ventilation_required is True

    # Finish with hot bed (68 C >= 35 C) -> bed_safe_to_remove=False!
    adapter.advance_print(layer_num=100, progress_pct=100, state=PrinterRunState.FINISH)
    assert wd.wait_idle()
    st_hot = wd.get_status(live_telemetry=adapter.get_telemetry())
    assert st_hot.air_timers.petg_cf_cooldown_active is True
    assert st_hot.air_timers.bed_safe_to_remove is False
    for change in (
        {"online": False},
        {"bed_temp_c": 0},
        {"bed_temp_c": 35},
        {"state": PrinterRunState.RUNNING, "bed_temp_c": 25},
    ):
        unknown = adapter.get_telemetry().model_copy(update=change)
        assert not wd.get_status(live_telemetry=unknown).air_timers.bed_safe_to_remove

    # Cool bed to 32 C (< 35 C) & pass 20 min -> cooldown & post-print timers clear!
    clock.advance(1205.0)
    adapter.set_temperatures(nozzle_temp_c=30.0, bed_temp_c=32.0)
    st_cool = wd.get_status(live_telemetry=adapter.get_telemetry())
    assert st_cool.air_timers.bed_safe_to_remove is True
    assert st_cool.air_timers.petg_cf_cooldown_active is False
    assert st_cool.air_timers.post_print_purify_active is False


# ---------------------------------------------------------------------------
# 5. Watchdog YELLOW Tier: Thermal, Critical/Clumping HMS & Multi-Frame VERIFYING
# ---------------------------------------------------------------------------
def test_watchdog_thermal_nozzle_30s_and_bed_45s_auto_pause(tmp_path: Path) -> None:
    # A. Nozzle > 15 C deviation sustained > 30 s (active auto-pause explicitly opted in)
    _repo1, proj1, ticket1 = _make_project_and_ticket(tmp_path / "noz")
    adapter1 = _make_running_mock(ticket1)
    clock1 = _FakeClock()
    wd1 = PrintWatchdog(
        adapter1, proj1, ticket1, clock=clock1.mono, now_fn=clock1.now, advisory_only=False
    )
    wd1.start(initial_telemetry=adapter1.get_telemetry())

    adapter1.set_temperatures(
        nozzle_temp_c=200.0, nozzle_target_c=220.0, bed_temp_c=55.0, bed_target_c=55.0
    )
    assert wd1.wait_idle()
    clock1.advance(25.0)
    adapter1.emit_telemetry()
    assert wd1.wait_idle()
    assert adapter1.get_telemetry().state is PrinterRunState.RUNNING  # 25 s <= 30 s: NO pause!

    clock1.advance(6.0)  # 31 s > 30 s -> AUTO-PAUSE!
    adapter1.emit_telemetry()
    assert wd1.wait_idle()
    assert adapter1.get_telemetry().state is PrinterRunState.PAUSE
    assert wd1.health is WatchdogHealth.PAUSED_BY_WATCHDOG
    assert "thermal_anomaly" in wd1.build_telemetry_log().inferred_defects
    wd1.stop()

    # B. Bed > 10 C deviation sustained > 45 s
    _repo2, proj2, ticket2 = _make_project_and_ticket(tmp_path / "bed")
    adapter2 = _make_running_mock(ticket2)
    clock2 = _FakeClock()
    wd2 = PrintWatchdog(
        adapter2, proj2, ticket2, clock=clock2.mono, now_fn=clock2.now, advisory_only=False
    )
    wd2.start(initial_telemetry=adapter2.get_telemetry())

    adapter2.set_temperatures(
        nozzle_temp_c=220.0, nozzle_target_c=220.0, bed_temp_c=40.0, bed_target_c=55.0
    )
    assert wd2.wait_idle()
    clock2.advance(40.0)
    adapter2.emit_telemetry()
    assert wd2.wait_idle()
    assert adapter2.get_telemetry().state is PrinterRunState.RUNNING  # 40 s <= 45 s: NO pause!

    clock2.advance(6.0)  # 46 s > 45 s -> AUTO-PAUSE!
    adapter2.emit_telemetry()
    assert wd2.wait_idle()
    assert adapter2.get_telemetry().state is PrinterRunState.PAUSE
    assert wd2.health is WatchdogHealth.PAUSED_BY_WATCHDOG
    wd2.stop()


def test_watchdog_immediate_hms_clumping_vs_user_cancel_and_yellow_advisories(
    tmp_path: Path,
) -> None:
    # 1. Clumping HMS 0C00_0300_0002_001C -> immediate auto-pause (when advisory_only=False)
    _r1, proj1, t1 = _make_project_and_ticket(tmp_path / "clump")
    a1 = _make_running_mock(t1)
    wd1 = PrintWatchdog(a1, proj1, t1, advisory_only=False)
    wd1.start(initial_telemetry=a1.get_telemetry())
    a1.add_hms_alert(decode_hms_code(raw_code="0C00_0300_0002_001C"))
    assert wd1.wait_idle()
    assert a1.get_telemetry().state is PrinterRunState.PAUSE
    assert wd1.health is WatchdogHealth.PAUSED_BY_WATCHDOG
    assert "nozzle_clumping" in wd1.build_telemetry_log().inferred_defects
    wd1.stop()

    # 2. Build plate marker & camera degraded -> YELLOW advisory, NO auto-pause!
    _r2, proj2, t2 = _make_project_and_ticket(tmp_path / "advisory")
    a2 = _make_running_mock(t2)
    wd2 = PrintWatchdog(a2, proj2, t2)
    wd2.start(initial_telemetry=a2.get_telemetry())
    a2.add_hms_alert(decode_hms_code(raw_code="0C00_0300_0002_000C"))
    a2.add_hms_alert(decode_hms_code(raw_code="0C00_0100_0002_0008"))
    assert wd2.wait_idle()
    assert a2.get_telemetry().state is PrinterRunState.RUNNING
    st2 = wd2.get_status()
    assert st2.health is WatchdogHealth.YELLOW
    assert st2.camera_degraded is True

    # 3. User cancel (0300_400C + FAILED) -> CANCELLED (NOT FAILED / NOT auto-pause!)
    a2.stop_print()
    assert wd2.wait_idle()
    assert wd2.health is WatchdogHealth.CANCELLED
    assert wd2.active is False


def test_watchdog_verifying_never_pauses_on_one_frame_and_pauses_on_confirming_frames(
    tmp_path: Path,
) -> None:
    # A. Spaghetti HMS: 1 frame -> VERIFYING (NO pause), 2nd frame after 25 s -> AUTO-PAUSE!
    _r1, proj1, t1 = _make_project_and_ticket(tmp_path / "spag2")
    a1 = _make_running_mock(t1)
    clock1 = _FakeClock()
    wd1 = PrintWatchdog(
        a1,
        proj1,
        t1,
        clock=clock1.mono,
        now_fn=clock1.now,
        advisory_only=False,
        verify_interval_s=25.0,
        verify_required_frames=2,
    )
    wd1.start(initial_telemetry=a1.get_telemetry())

    # Frame 1 at t=0: spaghetti HMS -> VERIFYING, NOT paused!
    a1.add_hms_alert(decode_hms_code(raw_code="0C00_0300_0003_0008"))
    assert wd1.wait_idle()
    assert a1.get_telemetry().state is PrinterRunState.RUNNING
    assert wd1.health is WatchdogHealth.VERIFYING
    assert wd1.get_status().verifying_frames_collected == 1

    # At t=10 s (< 25 s): still VERIFYING, NOT paused!
    clock1.advance(10.0)
    a1.emit_telemetry()
    assert wd1.wait_idle()
    assert a1.get_telemetry().state is PrinterRunState.RUNNING
    assert wd1.health is WatchdogHealth.VERIFYING
    assert wd1.get_status().verifying_frames_collected == 1

    # At t=26 s (>= 25 s): confirming frame #2 -> AUTO-PAUSE!
    clock1.advance(16.0)
    a1.emit_telemetry()
    assert wd1.wait_idle()
    assert a1.get_telemetry().state is PrinterRunState.PAUSE
    assert wd1.get_status().health is WatchdogHealth.PAUSED_BY_WATCHDOG
    assert wd1.build_telemetry_log().auto_pause_count == 1
    assert any(e.event_type == "watchdog_auto_paused" for e in read_ledger(proj1))
    wd1.stop()

    # B. False alarm clears before confirming frame -> returns to GREEN without pausing!
    _r2, proj2, t2 = _make_project_and_ticket(tmp_path / "false_alarm")
    a2 = _make_running_mock(t2)
    clock2 = _FakeClock()
    wd2 = PrintWatchdog(
        a2,
        proj2,
        t2,
        clock=clock2.mono,
        now_fn=clock2.now,
        verify_interval_s=25.0,
        verify_required_frames=2,
    )
    wd2.start(initial_telemetry=a2.get_telemetry())
    a2.add_hms_alert(decode_hms_code(raw_code="0C00_0300_0003_0008"))
    assert wd2.wait_idle()
    assert wd2.health is WatchdogHealth.VERIFYING
    clock2.advance(30.0)
    a2.clear_hms_alerts()
    assert wd2.wait_idle()
    assert a2.get_telemetry().state is PrinterRunState.RUNNING
    assert wd2.get_status().health is WatchdogHealth.GREEN
    wd2.stop()

    # C. Pure Edge CV on PLA Basic strictly respects EWMA + 3-frame streak (NO raw spike bypass!)
    _r3, proj3, t3 = _make_project_and_ticket(tmp_path / "cv3", material_ids=["pla_basic"])
    a3 = _make_running_mock(t3)
    clock3 = _FakeClock()
    det = _ScriptedDetector([0.96], available=True)
    wd3 = PrintWatchdog(
        a3,
        proj3,
        t3,
        detector=det,
        clock=clock3.mono,
        now_fn=clock3.now,
        advisory_only=False,
        cv_sample_interval_s=15.0,
        verify_interval_s=20.0,
        verify_required_frames=3,
    )
    wd3.start(initial_telemetry=a3.get_telemetry())

    # Frames 1-2: raw=0.96 -> ewma=0.288, 0.490 (< 0.55 yellow) -> stays GREEN, NO pause!
    a3.advance_print(layer_num=1, progress_pct=2, stage_code=0)  # Frame 1 via L001
    assert wd3.wait_idle()
    assert wd3.health is WatchdogHealth.GREEN
    assert a3.get_telemetry().state is PrinterRunState.RUNNING

    clock3.advance(16.0)
    a3.emit_telemetry()  # Frame 2 -> ewma=0.490
    assert wd3.wait_idle()
    assert wd3.health is WatchdogHealth.GREEN
    assert a3.get_telemetry().state is PrinterRunState.RUNNING

    # Frame 3: ewma=0.631 >= 0.55 yellow -> enters VERIFYING (frame 1/3), still RUNNING!
    clock3.advance(16.0)
    a3.emit_telemetry()
    assert wd3.wait_idle()
    assert wd3.get_status().health is WatchdogHealth.VERIFYING
    assert wd3.get_status().verifying_frames_collected == 1
    assert a3.get_telemetry().state is PrinterRunState.RUNNING

    # Frames 4-6: ewma climbs 0.730 -> 0.799 (streak 1/3) -> 0.847 (streak 2/3) -> still VERIFYING!
    for _ in range(3):
        clock3.advance(21.0)
        a3.emit_telemetry()
        assert wd3.wait_idle()
        assert wd3.get_status().health is WatchdogHealth.VERIFYING
        assert a3.get_telemetry().state is PrinterRunState.RUNNING

    # Frame 7: ewma=0.881 >= 0.75 AND streak=3/3 AND confirming frames >= 3 -> AUTO-PAUSE!
    clock3.advance(21.0)
    a3.emit_telemetry()
    assert wd3.wait_idle()
    assert a3.get_telemetry().state is PrinterRunState.PAUSE
    assert wd3.get_status().health is WatchdogHealth.PAUSED_BY_WATCHDOG
    wd3.stop()


# ---------------------------------------------------------------------------
# 6. P6 Retro Harvest Handoff & CLI `uv run harness print watch`
# ---------------------------------------------------------------------------
def test_p6_retro_harvest_ingests_watchdog_telemetry_and_snapshots(tmp_path: Path) -> None:
    repo, proj_dir, ticket = _make_project_and_ticket(tmp_path)
    ws_before = (repo / "workshop" / "printer-profile.md").read_text(encoding="utf-8")

    adapter = _make_running_mock(ticket)
    clock = _FakeClock()
    wd = PrintWatchdog(adapter, proj_dir, ticket, clock=clock.mono, now_fn=clock.now)
    wd.start(initial_telemetry=adapter.get_telemetry())
    adapter.advance_print(layer_num=1, progress_pct=5, stage_code=0)
    adapter.add_hms_alert(decode_hms_code(raw_code="0C00_0300_0002_001C"))  # nozzle_clumping
    assert wd.wait_idle()
    wd.stop()

    packet = harvest_retro(proj_dir, repo_root=repo, verified_date="2026-12-10")
    assert packet.telemetry_logs_analyzed == 1
    assert len(packet.print_snapshot_paths) >= 1
    assert packet.recurring_defects.get("nozzle_clumping", 0) >= 1
    assert any(p.rule_id == "CAL-07" for p in packet.ace_proposals)
    assert "P5 Watchdog logs analyzed" in packet.summary_markdown
    # Workshop files remain strictly read-only
    assert (repo / "workshop" / "printer-profile.md").read_text(encoding="utf-8") == ws_before


def test_cli_print_watch_monitor_only_and_no_actuation_subcommands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, proj_dir, _ticket = _make_project_and_ticket(tmp_path)

    rc = cli_main(
        [
            "--repo-root",
            str(repo),
            "print",
            "watch",
            "--project",
            proj_dir.name,
            "--mock",
            "--duration",
            "0",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["project_id"] == proj_dir.name
    assert out["print_id"] == "p001"
    assert (proj_dir / ProjectFiles.PRINTS_DIR / "p001" / PrintFiles.TELEMETRY_JSON).is_file()

    # Strictly NO physical actuation commands on CLI!
    for forbidden_cmd in ("start", "resume", "stop", "skip", "skip-objects"):
        with pytest.raises(SystemExit) as exc_info:
            cli_main(["print", forbidden_cmd])
        assert exc_info.value.code == 2


# ---------------------------------------------------------------------------
# 7. Audit Hardening Regressions (MQTT Deadlock, PETG-CF EWMA, Retro Escape, CLI)
# ---------------------------------------------------------------------------
def test_mqtt_callback_thread_never_deadlocks_on_pause_or_led_and_watchdog_releases_lock(
    tmp_path: Path,
) -> None:
    """CRITICAL #1: Simulate Paho network thread where wait_for_publish only completes on loop."""
    store = InMemoryCredentialStore(
        {
            "default": PrinterCredentials(
                ip="192.168.1.50", serial="01P00A000000001", access_code="12345678"
            )
        }
    )
    lan = BambuP2SLanAdapter(store, timeout_s=2.0)

    class _SimMsgInfo:
        def __init__(self) -> None:
            self.rc = 0
            self._ev = threading.Event()

        def mark_published(self) -> None:
            self._ev.set()

        def wait_for_publish(self, timeout: float | None = None) -> None:
            self._ev.wait(timeout=timeout)

        def is_published(self) -> bool:
            return self._ev.is_set()

    class _SimPahoClient:
        """Simulates Paho's single network thread: publish acks happen ONLY on network loop."""

        def __init__(self) -> None:
            self._thread: threading.Thread | None = None
            self._pending: list[tuple[str, _SimMsgInfo]] = []
            self._pending_lock = threading.Lock()
            self.publish_threads: list[threading.Thread] = []
            self.published_commands: list[dict[str, Any]] = []
            self._stop = threading.Event()

        def publish(self, topic: str, payload: str) -> _SimMsgInfo:
            _ = topic
            cur = threading.current_thread()
            assert cur is not self._thread, (
                "DEADLOCK BUG: publish() ran synchronously on Paho's network thread!"
            )
            self.publish_threads.append(cur)
            self.published_commands.append(json.loads(payload))
            info = _SimMsgInfo()
            with self._pending_lock:
                self._pending.append((payload, info))
            return info

        def drain_writes(self) -> None:
            with self._pending_lock:
                batch = list(self._pending)
                self._pending.clear()
            for _, info in batch:
                info.mark_published()

        def disconnect(self) -> None:
            self._stop.set()

        def loop_stop(self) -> None:
            self._stop.set()

    sim_client = _SimPahoClient()
    lan._client = sim_client  # type: ignore[assignment]

    # Part A: Raw telemetry listener calling set_chamber_light & pause_print from MQTT thread
    callback_done = threading.Event()
    listener_results: list[tuple[str, bool]] = []

    def _raw_listener(snap: Any) -> None:
        if snap.state is PrinterRunState.RUNNING:
            listener_results.append(("led", lan.set_chamber_light(True)))
            listener_results.append(("pause", lan.pause_print()))
            callback_done.set()

    lan.add_telemetry_listener(_raw_listener)

    def _sim_mqtt_network_thread() -> None:
        sim_client._thread = threading.current_thread()
        # Deliver incoming MQTT message ON the network thread -> MUST NOT block!
        lan.ingest_mqtt_message(
            {"print": {"gcode_state": "RUNNING", "stg_cur": 0, "layer_num": 2}},
            async_notify=True,
        )
        # Keep pumping write acks like Paho's loop_write() until listener finishes
        deadline = time.monotonic() + 3.0
        while not callback_done.is_set() and time.monotonic() < deadline:
            sim_client.drain_writes()
            time.sleep(0.005)
        sim_client.drain_writes()

    net_thread = threading.Thread(target=_sim_mqtt_network_thread, name="sim-paho-net")
    net_thread.start()
    net_thread.join(timeout=4.0)
    assert not net_thread.is_alive()
    assert lan.wait_listeners_idle(timeout=2.0)
    assert listener_results == [("led", True), ("pause", True)]
    assert all(t is not net_thread for t in sim_client.publish_threads)
    lan.remove_telemetry_listener(_raw_listener)

    # Part B: Full PrintWatchdog on BambuP2SLanAdapter + non-blocking get_status during slow I/O
    _repo, proj_dir, ticket = _make_project_and_ticket(tmp_path / "wd_deadlock")
    ticket = ticket.model_copy(update={"status": "started"})
    lan.ingest_mqtt_message({"print": {"subtask_name": submitted_job_name(ticket)}})
    snap_started = threading.Event()
    allow_snap_finish = threading.Event()

    def _slow_capture(output_path: Path) -> Path:
        snap_started.set()
        allow_snap_finish.wait(timeout=3.0)
        write_real_png(output_path)
        return output_path

    lan.capture_bed_snapshot = _slow_capture  # type: ignore[method-assign]
    wd = PrintWatchdog(lan, proj_dir, ticket, advisory_only=False)
    wd.start(initial_telemetry=lan.get_telemetry())

    sim_client.published_commands.clear()
    wd_done = threading.Event()

    def _sim_mqtt_hms_thread() -> None:
        sim_client._thread = threading.current_thread()
        # Clumping HMS 0C00_0300_0002_001C with chamber light OFF -> LED + snapshot + pause_print!
        lan.ingest_mqtt_message(
            {
                "print": {
                    "gcode_state": "RUNNING",
                    "subtask_name": submitted_job_name(ticket),
                    "stg_cur": 0,
                    "layer_num": 5,
                    "lights_report": [{"node": "chamber_light", "mode": "off"}],
                    "hms": [{"attr": 0x0C000300, "code": 0x0002001C}],
                }
            },
            async_notify=True,
        )
        deadline = time.monotonic() + 4.0
        while not wd_done.is_set() and time.monotonic() < deadline:
            sim_client.drain_writes()
            time.sleep(0.005)
        sim_client.drain_writes()

    hms_thread = threading.Thread(target=_sim_mqtt_hms_thread, name="sim-paho-hms")
    hms_thread.start()

    # Wait until watchdog enters blocking snapshot I/O, then prove get_status() does NOT block!
    assert snap_started.wait(timeout=2.0)
    t0 = time.monotonic()
    st_mid = wd.get_status()
    elapsed_status = time.monotonic() - t0
    assert elapsed_status < 0.25, f"get_status() blocked on watchdog._lock ({elapsed_status:.2f}s)"
    assert st_mid.active is True

    allow_snap_finish.set()
    assert lan.wait_listeners_idle(timeout=3.0)
    assert wd.wait_idle(timeout=3.0)
    wd_done.set()
    hms_thread.join(timeout=3.0)
    assert not hms_thread.is_alive()

    assert wd.health is WatchdogHealth.YELLOW
    assert wd.build_telemetry_log().auto_pause_count == 0
    assert any(
        cmd.get("print", {}).get("command") == "pause" for cmd in sim_client.published_commands
    )
    assert not any(e.event_type == "watchdog_auto_paused" for e in read_ledger(proj_dir))
    assert any(e.title == "Pause requested" for e in wd.get_status().events)
    wd.stop()
    lan.disconnect()


def test_watchdog_petg_cf_ewma_blocks_noisy_spikes_and_requires_sustained_streak(
    tmp_path: Path,
) -> None:
    """HIGH #3: 2 noisy raw spikes on PETG-CF (ewma < 0.65) MUST NOT falsely auto-pause."""
    _repo, proj_dir, ticket = _make_project_and_ticket(
        tmp_path / "petg_ewma", material_ids=["petg_cf"]
    )
    adapter = _make_running_mock(ticket, petg_cf=True)
    clock = _FakeClock()

    # 2 noisy raw spikes at 0.86 (above verify_threshold=0.85 raw, but ewma=0.258 -> 0.439 < 0.65!)
    # followed by healthy frames, then sustained 0.98 defect frames to confirm real auto-pause.
    scores = [
        0.86,
        0.86,
        0.05,
        # Sustained confirmed spaghetti on PETG-CF (yellow=0.65, verify=0.85, required_streak=4)
        0.98,
        0.98,
        0.98,
        0.98,  # ewma=0.745 -> enters VERIFYING
        0.98,  # ewma=0.816 -> VERIFYING (streak 0/4)
        0.98,  # ewma=0.865 -> VERIFYING (streak 1/4)
        0.98,  # ewma=0.899 -> VERIFYING (streak 2/4)
        0.98,  # ewma=0.924 -> VERIFYING (streak 3/4)
        0.98,  # ewma=0.941 -> streak 4/4 -> AUTO-PAUSE!
    ]
    det = _ScriptedDetector(scores, available=True)
    wd = PrintWatchdog(
        adapter,
        proj_dir,
        ticket,
        detector=det,
        clock=clock.mono,
        now_fn=clock.now,
        advisory_only=False,
        cv_sample_interval_s=15.0,
        verify_interval_s=20.0,
        verify_required_frames=2,
    )
    wd.start(initial_telemetry=adapter.get_telemetry())

    # Spike 1 (0.86): ewma=0.258 < 0.65 -> stays GREEN, NO pause
    adapter.advance_print(layer_num=1, progress_pct=2, stage_code=0)
    assert wd.wait_idle()
    assert adapter.get_telemetry().state is PrinterRunState.RUNNING
    assert wd.health is WatchdogHealth.GREEN
    st1 = wd.get_status()
    assert st1.edge_cv.ewma_score is not None and st1.edge_cv.ewma_score < 0.65

    # Spike 2 (0.86): ewma=0.439 < 0.65 -> STILL GREEN, NO false VERIFYING or auto-pause!
    clock.advance(16.0)
    adapter.emit_telemetry()
    assert wd.wait_idle()
    assert adapter.get_telemetry().state is PrinterRunState.RUNNING
    assert wd.health is WatchdogHealth.GREEN
    st2 = wd.get_status()
    assert st2.edge_cv.ewma_score is not None and st2.edge_cv.ewma_score < 0.65
    assert st2.edge_cv.consecutive_defect_frames == 0

    # Recovery frame (0.05) -> stays GREEN
    clock.advance(16.0)
    adapter.emit_telemetry()
    assert wd.wait_idle()
    assert adapter.get_telemetry().state is PrinterRunState.RUNNING
    assert wd.health is WatchdogHealth.GREEN

    # Now sustained 0.98 frames: must NOT auto-pause until ewma >= 0.85 AND streak == 4!
    paused_at_step: int | None = None
    for step in range(1, 15):
        clock.advance(21.0)
        adapter.emit_telemetry()
        assert wd.wait_idle()
        if adapter.get_telemetry().state is PrinterRunState.PAUSE:
            paused_at_step = step
            break
        st_cur = wd.get_status()
        assert st_cur.edge_cv.consecutive_defect_frames < 4

    assert paused_at_step is not None
    st_paused = wd.get_status()
    assert st_paused.health is WatchdogHealth.PAUSED_BY_WATCHDOG
    assert st_paused.edge_cv.ewma_score is not None
    assert st_paused.edge_cv.ewma_score >= 0.85
    assert st_paused.edge_cv.consecutive_defect_frames >= 4
    wd.stop()


def test_p6_retro_harvest_rejects_snapshot_path_traversal_and_absolute_paths(
    tmp_path: Path,
) -> None:
    """MEDIUM #8: retro_harvest._discover_print_snapshots must fail closed on escaping paths."""
    repo, proj_dir, ticket = _make_project_and_ticket(tmp_path / "retro_escape")
    # Create an actual image outside project_dir so ../../secret.jpg resolves to a real file!
    secret_img = proj_dir.parent.parent / "secret.jpg"
    write_real_png(secret_img)

    valid_snap = proj_dir / ProjectFiles.PRINTS_DIR / "p001" / PrintFiles.SNAPSHOTS_DIR / "L001.jpg"
    write_real_png(valid_snap)

    tlog = PrintTelemetryLog(
        project_id=proj_dir.name,
        print_id=ticket.ticket_id,
        iteration=ticket.iteration,
        material_ids=ticket.material_ids,
        final_health=WatchdogHealth.COMPLETED,
        final_printer_state=PrinterRunState.FINISH,
        snapshot_rel_paths=[
            "/etc/passwd",
            "../../secret.jpg",
            "prints/p001/snapshots/L001.jpg",
        ],
    )
    tel_path = proj_dir / ProjectFiles.PRINTS_DIR / "p001" / PrintFiles.TELEMETRY_JSON
    tel_path.write_text(tlog.model_dump_json(indent=2) + "\n", encoding="utf-8")

    packet = harvest_retro(proj_dir, repo_root=repo, verified_date="2026-12-10")
    assert packet.print_snapshot_paths == ["prints/p001/snapshots/L001.jpg"]


def test_cli_print_watch_stops_watchdog_in_finally_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LOW #11: harness print watch must call watchdog.stop() even when an error occurs."""
    repo, proj_dir, _ticket = _make_project_and_ticket(tmp_path / "cli_finally")
    stop_called = {"count": 0}
    orig_stop = PrintWatchdog.stop

    def _spy_stop(self: PrintWatchdog, *a: Any, **kw: Any) -> Any:
        stop_called["count"] += 1
        return orig_stop(self, *a, **kw)

    monkeypatch.setattr(PrintWatchdog, "stop", _spy_stop)
    monkeypatch.setattr(
        PrintWatchdog,
        "start",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom during watch")),
    )

    with pytest.raises(RuntimeError, match="boom during watch"):
        cli_main(
            [
                "--repo-root",
                str(repo),
                "print",
                "watch",
                "--project",
                proj_dir.name,
                "--mock",
                "--duration",
                "0",
            ]
        )
    assert stop_called["count"] == 1


# ---------------------------------------------------------------------------
# 8. Stage P0: Default Advisory-Only Watchdog Mode
# ---------------------------------------------------------------------------
def test_watchdog_defaults_to_advisory_only_never_auto_pauses_and_logs_alerts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HARNESS_WATCHDOG_ADVISORY_ONLY", raising=False)
    assert PrintWatchdogConfig().advisory_only is True

    _repo, proj_dir, ticket = _make_project_and_ticket(tmp_path / "adv")
    adapter = _make_running_mock(ticket)
    clock = _FakeClock()

    wd = PrintWatchdog(adapter, proj_dir, ticket, clock=clock.mono, now_fn=clock.now)
    assert wd.advisory_only is True
    assert wd.get_status().advisory_only is True
    wd.start(initial_telemetry=adapter.get_telemetry())

    # 1. Clumping HMS + repeated telemetry ticks -> emits single advisory alert, NEVER pauses!
    adapter.add_hms_alert(decode_hms_code(raw_code="0C00_0300_0002_001C"))
    assert wd.wait_idle()
    assert adapter.get_telemetry().state is PrinterRunState.RUNNING
    assert wd.health is WatchdogHealth.YELLOW
    first_events = len(wd.get_status().events)
    first_snaps = len(wd.get_status().milestones)

    # Repeat ticks with same clumping HMS still active -> no duplicate HMS spam, still RUNNING,
    # while normal L001 milestone capture continues cleanly
    clock.advance(10.0)
    adapter.emit_telemetry()
    assert wd.wait_idle()
    assert adapter.get_telemetry().state is PrinterRunState.RUNNING
    assert len(wd.get_status().events) == first_events
    assert [m.milestone for m in wd.get_status().milestones] == ["HMS", "L001"]
    clock.advance(10.0)
    adapter.emit_telemetry()
    assert wd.wait_idle()
    assert len(wd.get_status().events) == first_events
    assert len(wd.get_status().milestones) == 2
    assert first_snaps == 1

    # 2. Sustained nozzle excursion -> advisory alert only, NEVER pauses!
    adapter.clear_hms_alerts()
    adapter.set_temperatures(
        nozzle_temp_c=195.0, nozzle_target_c=220.0, bed_temp_c=55.0, bed_target_c=55.0
    )
    assert wd.wait_idle()
    clock.advance(35.0)
    adapter.emit_telemetry()
    assert wd.wait_idle()
    assert adapter.get_telemetry().state is PrinterRunState.RUNNING
    assert wd.health is WatchdogHealth.YELLOW

    # 3. Multi-frame spaghetti HMS -> VERIFYING -> advisory alert only, NEVER pauses!
    adapter.set_temperatures(
        nozzle_temp_c=220.0, nozzle_target_c=220.0, bed_temp_c=55.0, bed_target_c=55.0
    )
    adapter.add_hms_alert(decode_hms_code(raw_code="0C00_0300_0003_0008"))
    assert wd.wait_idle()
    clock.advance(30.0)
    adapter.emit_telemetry()
    assert wd.wait_idle()
    assert adapter.get_telemetry().state is PrinterRunState.RUNNING
    assert wd.health is WatchdogHealth.YELLOW

    log = wd.stop()
    assert log.auto_pause_count == 0
    assert log.pause_count == 0
    assert "nozzle_clumping" in log.inferred_defects
    assert "thermal_anomaly" in log.inferred_defects
    assert "spaghetti" in log.inferred_defects
    assert all(not evt.auto_paused for evt in log.events)
    assert any(evt.severity is Severity.CRITICAL for evt in log.events)
    ledger_types = {entry.event_type for entry in read_ledger(proj_dir)}
    assert "watchdog_alert" in ledger_types
    assert "watchdog_auto_paused" not in ledger_types
    assert not any(c.get("action") == "pause_print" for c in adapter.command_log)

    # 4. Env var opt-in (0/false -> active; garbage -> fail-safe True) & config contract override
    monkeypatch.setenv("HARNESS_WATCHDOG_ADVISORY_ONLY", "garbage")
    assert PrintWatchdog(adapter, proj_dir, ticket).advisory_only is True
    monkeypatch.setenv("HARNESS_WATCHDOG_ADVISORY_ONLY", "0")
    assert PrintWatchdog(adapter, proj_dir, ticket).advisory_only is False
    monkeypatch.delenv("HARNESS_WATCHDOG_ADVISORY_ONLY", raising=False)
    assert (
        PrintWatchdog(
            adapter, proj_dir, ticket, config=PrintWatchdogConfig(advisory_only=False)
        ).advisory_only
        is False
    )

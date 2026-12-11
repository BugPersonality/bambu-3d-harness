"""Offline ``MockP2SAdapter`` simulator and default AMS 2 Pro tray loadout."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from harness.cad_lib.profiles import default_calibration_profile
from harness.config import DEFAULT_PLATE_TYPE, NOZZLE_DIAMETER_MM, PRINTER_MODEL
from harness.contracts import (
    AmsTrayInfo,
    HmsAlert,
    MaterialId,
    PrinterConnectionMode,
    PrinterRunState,
    PrinterTelemetrySnapshot,
    SafetyGateResult,
    StagedPrintTicket,
    normalize_material_id,
    utc_now,
)
from harness.printer.base import PrinterAdapter, submitted_job_name
from harness.printer.telemetry import (
    USER_CANCEL_PRINT_ERROR_CODE,
    decode_print_error,
    get_stage_label,
)

_MOCK_DEFAULT_REMAIN_PCT: Final[dict[int, int]] = {
    1: 85,
    2: 92,
    3: 78,
    4: 95,
}

_MATERIAL_TRAY_LABELS: Final[dict[str, tuple[str, str, str]]] = {
    str(MaterialId.PLA_BASIC): ("PLA", "PLA Basic", "PLA"),
    str(MaterialId.PLA_PLUS): ("PLA+", "PLA+", "PLA_PLUS"),
    str(MaterialId.PETG_CF): ("PETG-CF", "PETG-CF", "PETG_CF"),
    str(MaterialId.TPU): ("TPU", "TPU 95A", "TPU"),
}


def default_p2s_ams_trays() -> list[AmsTrayInfo]:
    """Default 4-slot AMS 2 Pro loadout derived from ``default_calibration_profile()``."""
    profile = default_calibration_profile()
    trays: list[AmsTrayInfo] = []
    for slot_cfg in profile.ams_slots:
        mat_id = normalize_material_id(slot_cfg.material_id)
        mat_cal = profile.materials.get(mat_id)
        mat_type, sub_brand, tag_mat = _MATERIAL_TRAY_LABELS.get(
            mat_id,
            (slot_cfg.material_id.upper(), slot_cfg.material_id, mat_id.upper()),
        )
        nozzle_nominal = mat_cal.nozzle_temp_c if mat_cal is not None else 220
        nozzle_min = nozzle_nominal - (20 if "petg" in mat_id else 30)
        nozzle_max = nozzle_nominal + 10
        dry_temp = mat_cal.recommended_drying_temp_c if mat_cal is not None else 45.0
        dry_hours = mat_cal.recommended_drying_hours if mat_cal is not None else 8.0
        color_tag = slot_cfg.color_name.strip().upper().replace(" ", "_") or "SLOT"
        trays.append(
            AmsTrayInfo(
                ams_id=0,
                slot=slot_cfg.slot,
                tray_id=slot_cfg.slot - 1,
                present=True,
                material_type=mat_type,
                tray_sub_brands=sub_brand,
                color_hex=slot_cfg.color_hex,
                remain_pct=_MOCK_DEFAULT_REMAIN_PCT.get(slot_cfg.slot, 85),
                nozzle_temp_min_c=nozzle_min,
                nozzle_temp_max_c=nozzle_max,
                drying_temp_c=dry_temp,
                drying_time_h=dry_hours,
                tag_uid=f"MOCK_{tag_mat}_{color_tag}_{slot_cfg.slot:02d}",
            )
        )
    return trays


class MockP2SAdapter(PrinterAdapter):
    """Full offline simulation of Bambu Lab P2S Combo (EU) + AMS 2 Pro.

    Initialized with 3x PLA Basic (Yellow, White, Red) + 1x PETG-CF (Black),
    0.4 mm hardened steel nozzle, Textured PEI plate, and ``has_external_24v_adapter=False``.
    Inherits the exact same ``PrinterAdapter`` Template Method safety gates
    (``verify_print_execution`` and ``validate_ams_drying``) as ``BambuP2SLanAdapter``.
    """

    def __init__(
        self,
        *,
        online: bool = True,
        state: PrinterRunState = PrinterRunState.IDLE,
        nozzle_diameter_mm: float | None = NOZZLE_DIAMETER_MM,
        plate_type: str = DEFAULT_PLATE_TYPE,
        has_external_24v_adapter: bool = False,
        ams_trays: list[AmsTrayInfo] | None = None,
        ams_humidity_pct: int = 24,
        ams_humidity_level: int = 2,
        ams_temp_c: float = 23.5,
    ) -> None:
        self._lock = threading.RLock()
        self._connected = online
        self._files: dict[str, bytes] = {}
        self._command_log: list[dict[str, Any]] = []
        self._snapshot_counter = 0
        effective_state = PrinterRunState.OFFLINE if not online else state
        initial_stage = 0 if effective_state is PrinterRunState.RUNNING else -1
        self._telemetry = PrinterTelemetrySnapshot(
            captured_at=utc_now(),
            mode=PrinterConnectionMode.MOCK,
            online=online,
            printer_model=PRINTER_MODEL,
            firmware_version="01.03.00.00",
            state=effective_state,
            nozzle_diameter_mm=nozzle_diameter_mm,
            nozzle_temp_c=26.0,
            nozzle_target_c=0.0,
            bed_temp_c=24.0,
            bed_target_c=0.0,
            chamber_temp_c=24.5,
            plate_type=plate_type,
            chamber_light_on=True,
            ams_humidity_pct=ams_humidity_pct,
            ams_humidity_level=ams_humidity_level,
            ams_temp_c=ams_temp_c,
            ams_dry_time_remaining_min=0,
            ams_trays=list(ams_trays) if ams_trays is not None else default_p2s_ams_trays(),
            hms_alerts=[],
            has_external_24v_adapter=has_external_24v_adapter,
            stage_code=initial_stage,
            stage_label=get_stage_label(initial_stage),
            speed_level=2,
            active_ams_tray=0,
            xcam_enabled=True,
            xcam_spaghetti_detector=True,
            xcam_first_layer_inspector=True,
            xcam_buildplate_marker_detector=True,
            xcam_print_halt=False,
            xcam_halt_sensitivity="medium",
        )

    def _actuation_lock(self) -> contextlib.AbstractContextManager[object]:
        return self._lock

    @property
    def command_log(self) -> list[dict[str, Any]]:
        """Return recorded mock hardware commands (never contains secrets)."""
        with self._lock:
            return list(self._command_log)

    def connect(self) -> None:
        with self._lock:
            self._connected = True
            new_state = (
                PrinterRunState.IDLE
                if self._telemetry.state is PrinterRunState.OFFLINE
                else self._telemetry.state
            )
            self._telemetry = self._telemetry.model_copy(
                update={"online": True, "state": new_state, "captured_at": utc_now()}
            )
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)

    def disconnect(self) -> None:
        with self._lock:
            self._connected = False
            self._telemetry = self._telemetry.model_copy(
                update={
                    "online": False,
                    "state": PrinterRunState.OFFLINE,
                    "captured_at": utc_now(),
                }
            )
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)

    def get_telemetry(self) -> PrinterTelemetrySnapshot:
        with self._lock:
            return self._telemetry.model_copy(update={"captured_at": utc_now()})

    def emit_telemetry(self) -> PrinterTelemetrySnapshot:
        """Force-dispatch the current telemetry snapshot to all subscribed listeners."""
        snap = self.get_telemetry()
        self._notify_telemetry_listeners(snap)
        return snap

    def set_state(self, state: PrinterRunState) -> None:
        with self._lock:
            updates: dict[str, Any] = {"state": state, "captured_at": utc_now()}
            if state is PrinterRunState.RUNNING and self._telemetry.stage_code in {None, -1, 255}:
                updates["stage_code"] = 0
                updates["stage_label"] = get_stage_label(0)
            elif state is PrinterRunState.IDLE:
                updates["stage_code"] = -1
                updates["stage_label"] = get_stage_label(-1)
            self._telemetry = self._telemetry.model_copy(update=updates)
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)

    def set_stage(
        self,
        stage_code: int | None,
        stage_label: str | None = None,
    ) -> PrinterTelemetrySnapshot:
        """Simulate Bambu MQTT ``stg_cur`` stage transition and notify listeners."""
        with self._lock:
            resolved_label = (
                stage_label if stage_label is not None else get_stage_label(stage_code)
            )
            self._telemetry = self._telemetry.model_copy(
                update={
                    "stage_code": stage_code,
                    "stage_label": resolved_label,
                    "captured_at": utc_now(),
                }
            )
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)
        return snap

    def set_print_error(
        self,
        print_error_code: str | int | None,
        *,
        mc_print_error_code: str | None = None,
    ) -> PrinterTelemetrySnapshot:
        """Simulate Bambu MQTT ``print_error`` / ``mc_print_error_code`` and notify listeners."""
        canonical, _ = decode_print_error(print_error_code)
        with self._lock:
            self._telemetry = self._telemetry.model_copy(
                update={
                    "print_error_code": canonical,
                    "mc_print_error_code": mc_print_error_code,
                    "captured_at": utc_now(),
                }
            )
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)
        return snap

    def set_speed_level(self, speed_level: int | None) -> PrinterTelemetrySnapshot:
        """Simulate Bambu MQTT ``spd_lvl`` (1..4) and notify listeners."""
        with self._lock:
            self._telemetry = self._telemetry.model_copy(
                update={"speed_level": speed_level, "captured_at": utc_now()}
            )
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)
        return snap

    def set_xcam(
        self,
        *,
        enabled: bool | None = None,
        spaghetti_detector: bool | None = None,
        first_layer_inspector: bool | None = None,
        buildplate_marker_detector: bool | None = None,
        print_halt: bool | None = None,
        halt_sensitivity: str | None = None,
    ) -> PrinterTelemetrySnapshot:
        """Simulate P2S onboard NPU ``xcam`` settings and notify listeners."""
        with self._lock:
            updates: dict[str, Any] = {"captured_at": utc_now()}
            if enabled is not None:
                updates["xcam_enabled"] = enabled
            if spaghetti_detector is not None:
                updates["xcam_spaghetti_detector"] = spaghetti_detector
            if first_layer_inspector is not None:
                updates["xcam_first_layer_inspector"] = first_layer_inspector
            if buildplate_marker_detector is not None:
                updates["xcam_buildplate_marker_detector"] = buildplate_marker_detector
            if print_halt is not None:
                updates["xcam_print_halt"] = print_halt
            if halt_sensitivity is not None:
                updates["xcam_halt_sensitivity"] = halt_sensitivity
            self._telemetry = self._telemetry.model_copy(update=updates)
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)
        return snap

    def set_temperatures(
        self,
        *,
        nozzle_temp_c: float,
        bed_temp_c: float,
        nozzle_target_c: float = 0.0,
        bed_target_c: float = 0.0,
        chamber_temp_c: float | None = None,
    ) -> PrinterTelemetrySnapshot:
        with self._lock:
            updates: dict[str, Any] = {
                "nozzle_temp_c": nozzle_temp_c,
                "bed_temp_c": bed_temp_c,
                "nozzle_target_c": nozzle_target_c,
                "bed_target_c": bed_target_c,
                "captured_at": utc_now(),
            }
            if chamber_temp_c is not None:
                updates["chamber_temp_c"] = chamber_temp_c
            self._telemetry = self._telemetry.model_copy(update=updates)
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)
        return snap

    def set_nozzle_diameter(self, diameter_mm: float | None) -> None:
        with self._lock:
            self._telemetry = self._telemetry.model_copy(
                update={"nozzle_diameter_mm": diameter_mm, "captured_at": utc_now()}
            )
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)

    def set_plate_type(self, plate_type: str | None) -> None:
        with self._lock:
            self._telemetry = self._telemetry.model_copy(
                update={"plate_type": plate_type, "captured_at": utc_now()}
            )
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)

    def set_external_24v_adapter(self, installed: bool) -> None:
        with self._lock:
            self._telemetry = self._telemetry.model_copy(
                update={"has_external_24v_adapter": installed, "captured_at": utc_now()}
            )
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)

    def set_ams_trays(self, trays: list[AmsTrayInfo]) -> None:
        with self._lock:
            self._telemetry = self._telemetry.model_copy(
                update={"ams_trays": list(trays), "captured_at": utc_now()}
            )
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)

    def remove_pla_spools(self) -> None:
        """Simulate physically removing all low-temp meltable spools from the AMS 2 Pro."""
        with self._lock:
            updated = [
                tray.model_copy(
                    update={
                        "present": False,
                        "material_type": "",
                        "tray_sub_brands": "",
                        "color_hex": None,
                        "remain_pct": None,
                        "tag_uid": None,
                    }
                )
                if tray.is_low_temp_meltable()
                else tray
                for tray in self._telemetry.ams_trays
            ]
            self._telemetry = self._telemetry.model_copy(
                update={"ams_trays": updated, "captured_at": utc_now()}
            )
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)

    def add_hms_alert(self, alert: HmsAlert) -> None:
        with self._lock:
            self._telemetry = self._telemetry.model_copy(
                update={
                    "hms_alerts": [*self._telemetry.hms_alerts, alert],
                    "captured_at": utc_now(),
                }
            )
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)

    def clear_hms_alerts(self) -> None:
        with self._lock:
            self._telemetry = self._telemetry.model_copy(
                update={"hms_alerts": [], "captured_at": utc_now()}
            )
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)

    def advance_print_progress(self, progress_pct: int, layer_num: int) -> None:
        self.advance_print(progress_pct=progress_pct, layer_num=layer_num)

    def advance_print(
        self,
        *,
        progress_pct: int | None = None,
        layer_num: int | None = None,
        total_layer_num: int | None = None,
        remaining_time_min: int | None = None,
        stage_code: int | None = None,
        state: PrinterRunState | None = None,
    ) -> PrinterTelemetrySnapshot:
        """Advance simulated print progress/layers/stage and notify listeners."""
        with self._lock:
            clamped_pct = (
                min(100, max(0, progress_pct))
                if progress_pct is not None
                else self._telemetry.progress_pct
            )
            new_layer = max(0, layer_num) if layer_num is not None else self._telemetry.layer_num
            new_state = state
            if new_state is None:
                new_state = (
                    PrinterRunState.FINISH if clamped_pct == 100 else self._telemetry.state
                )
            new_stage = stage_code if stage_code is not None else self._telemetry.stage_code
            if new_state is PrinterRunState.FINISH and stage_code is None:
                new_stage = -1
            updates: dict[str, Any] = {
                "progress_pct": clamped_pct,
                "layer_num": new_layer,
                "state": new_state,
                "stage_code": new_stage,
                "stage_label": get_stage_label(new_stage),
                "captured_at": utc_now(),
            }
            if total_layer_num is not None:
                updates["total_layer_num"] = max(0, total_layer_num)
            if remaining_time_min is not None:
                updates["remaining_time_min"] = max(0, remaining_time_min)
            self._telemetry = self._telemetry.model_copy(update=updates)
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)
        return snap

    def list_files(self, remote_dir: str | None = None) -> list[str]:
        _ = remote_dir
        with self._lock:
            return sorted(self._files.keys())

    def upload_plate(self, local_plate_path: Path, remote_filename: str | None = None) -> str:
        if not local_plate_path.is_file():
            raise FileNotFoundError(f"Plate file not found: {local_plate_path}")
        name = remote_filename or local_plate_path.name
        data = local_plate_path.read_bytes()
        with self._lock:
            self._files[name] = data
            self._command_log.append(
                {"action": "upload_plate", "filename": name, "bytes": len(data)}
            )
        return f"ftp:///cache/{name}"

    def _on_start_print_blocked(
        self,
        staged_ticket: StagedPrintTicket,
        gate: SafetyGateResult,
    ) -> None:
        self._command_log.append(
            {
                "action": "start_print_blocked",
                "ticket_id": staged_ticket.ticket_id,
                "reasons": list(gate.reasons),
            }
        )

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
        _ = plate_path
        self._files[remote_name] = plate_bytes
        self._command_log.append(
            {"action": "upload_plate", "filename": remote_name, "bytes": len(plate_bytes)}
        )
        remote_uri = f"ftp:///cache/{remote_name}"
        is_petg = any("petg" in m.lower() for m in staged_ticket.material_ids)
        nozzle_target = 260.0 if is_petg else 220.0
        bed_target = 70.0 if is_petg else 55.0
        self._telemetry = self._telemetry.model_copy(
            update={
                "state": PrinterRunState.RUNNING,
                "active_job_name": submitted_job_name(staged_ticket),
                "nozzle_target_c": nozzle_target,
                "nozzle_temp_c": nozzle_target,
                "bed_target_c": bed_target,
                "bed_temp_c": bed_target,
                "progress_pct": 1,
                "layer_num": 1,
                "total_layer_num": max(1, staged_ticket.estimated_time_s // 20),
                "remaining_time_min": max(1, staged_ticket.estimated_time_s // 60),
                "stage_code": 0,
                "stage_label": get_stage_label(0),
                "print_error_code": None,
                "mc_print_error_code": None,
                "skipped_object_ids": [],
                "captured_at": utc_now(),
            }
        )
        self._command_log.append(
            {
                "action": "start_print",
                "ticket_id": staged_ticket.ticket_id,
                "remote_uri": remote_uri,
                "plate_sha256": staged_ticket.plate_sha256,
                "use_ams": use_ams,
                "ams_mapping": ams_mapping,
            }
        )

    def pause_print(self) -> bool:
        with self._lock:
            if self._telemetry.state not in {PrinterRunState.RUNNING, PrinterRunState.PREPARE}:
                return False
            self._telemetry = self._telemetry.model_copy(
                update={
                    "state": PrinterRunState.PAUSE,
                    "stage_code": 16,
                    "stage_label": get_stage_label(16),
                    "captured_at": utc_now(),
                }
            )
            self._command_log.append({"action": "pause_print"})
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)
        return True

    def resume_print(self, *, expected_job_name: str | None = None) -> bool:
        with self._lock:
            if (
                expected_job_name is not None
                and self._telemetry.active_job_name != expected_job_name
            ):
                return False
            if not self._telemetry.online or self._telemetry.state is not PrinterRunState.PAUSE:
                return False
            self._telemetry = self._telemetry.model_copy(
                update={
                    "state": PrinterRunState.RUNNING,
                    "stage_code": 0,
                    "stage_label": get_stage_label(0),
                    "captured_at": utc_now(),
                }
            )
            self._command_log.append({"action": "resume_print"})
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)
        return True

    def stop_print(self, *, expected_job_name: str | None = None) -> bool:
        with self._lock:
            if (
                expected_job_name is not None
                and self._telemetry.active_job_name != expected_job_name
            ):
                return False
            if not self._telemetry.online or self._telemetry.state not in {
                PrinterRunState.PREPARE,
                PrinterRunState.RUNNING,
                PrinterRunState.PAUSE,
            }:
                return False
            self._telemetry = self._telemetry.model_copy(
                update={
                    "state": PrinterRunState.FAILED,
                    "print_error_code": USER_CANCEL_PRINT_ERROR_CODE,
                    "stage_code": -1,
                    "stage_label": get_stage_label(-1),
                    "captured_at": utc_now(),
                }
            )
            self._command_log.append({"action": "stop_print"})
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)
        return True

    def skip_objects(self, obj_ids: Sequence[int], *, expected_job_name: str | None = None) -> bool:
        clean_ids: list[int] = []
        for raw_id in obj_ids:
            if isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id < 0:
                raise ValueError(f"Invalid skip_objects identify_id: {raw_id!r}")
            clean_ids.append(raw_id)
        if not clean_ids:
            return False
        with self._lock:
            if (
                expected_job_name is not None
                and self._telemetry.active_job_name != expected_job_name
            ):
                return False
            if not self._telemetry.online or self._telemetry.state not in {
                PrinterRunState.RUNNING,
                PrinterRunState.PAUSE,
            }:
                return False
            cumulative = sorted(set(self._telemetry.skipped_object_ids) | set(clean_ids))
            self._telemetry = self._telemetry.model_copy(
                update={
                    "skipped_object_ids": cumulative,
                    "captured_at": utc_now(),
                }
            )
            self._command_log.append({"action": "skip_objects", "obj_list": cumulative})
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)
        return True

    def _on_start_ams_drying_blocked(
        self,
        *,
        temp_c: float,
        duration_h: float,
        gate: SafetyGateResult,
    ) -> None:
        self._command_log.append(
            {
                "action": "start_ams_drying_blocked",
                "temp_c": temp_c,
                "duration_h": duration_h,
                "reasons": list(gate.reasons),
            }
        )

    def _execute_start_ams_drying(
        self,
        *,
        temp_c: float,
        duration_h: float,
        rotate_tray: bool,
        ams_id: int,
    ) -> None:
        self._telemetry = self._telemetry.model_copy(
            update={
                "ams_temp_c": float(temp_c),
                "ams_dry_time_remaining_min": round(duration_h * 60),
                "captured_at": utc_now(),
            }
        )
        self._command_log.append(
            {
                "action": "start_ams_drying",
                "ams_id": ams_id,
                "temp_c": temp_c,
                "duration_h": duration_h,
                "rotate_tray": bool(rotate_tray),
            }
        )

    def stop_ams_drying(self, ams_id: int = 0) -> bool:
        with self._lock:
            self._telemetry = self._telemetry.model_copy(
                update={
                    "ams_dry_time_remaining_min": 0,
                    "ams_temp_c": 24.0,
                    "captured_at": utc_now(),
                }
            )
            self._command_log.append({"action": "stop_ams_drying", "ams_id": ams_id})
            return True

    def set_chamber_light(self, on: bool) -> bool:
        with self._lock:
            self._telemetry = self._telemetry.model_copy(
                update={"chamber_light_on": on, "captured_at": utc_now()}
            )
            self._command_log.append({"action": "set_chamber_light", "on": on})
            snap = self._telemetry
        self._notify_telemetry_listeners(snap)
        return True

    def capture_bed_snapshot(self, output_path: Path) -> Path:
        # Lazy Pillow import keeps mock_adapter/p2s_adapter free of eager PIL load
        from PIL import Image, ImageDraw

        output_path.parent.mkdir(parents=True, exist_ok=True)
        snap = self.get_telemetry()
        with self._lock:
            self._snapshot_counter += 1
            frame_seq = self._snapshot_counter

        img = Image.new("RGB", (640, 360), color=(15, 17, 23))
        draw = ImageDraw.Draw(img)
        # Simulated Textured PEI build plate rectangle + front-left cutter keep-out
        draw.rectangle([120, 60, 520, 300], fill=(42, 46, 56), outline=(120, 130, 145), width=2)
        draw.rectangle([120, 260, 155, 300], fill=(120, 36, 36), outline=(220, 38, 38), width=2)
        draw.text(
            (20, 16),
            f"MOCK P2S BED SNAPSHOT | STATE: {snap.state.value} | "
            f"L{snap.layer_num} ({snap.progress_pct}%) #{frame_seq}",
            fill=(240, 244, 248),
        )
        nozzle_label = (
            f"{snap.nozzle_diameter_mm}mm" if snap.nozzle_diameter_mm is not None else "unknown"
        )
        draw.text(
            (20, 320),
            f"Plate: {snap.plate_type} | Nozzle: {nozzle_label} | "
            f"AMS RH: {snap.ams_humidity_pct}% | LED: {snap.chamber_light_on}",
            fill=(160, 174, 192),
        )
        fmt = "PNG" if output_path.suffix.lower() == ".png" else "JPEG"
        img.save(output_path, format=fmt)

        with self._lock:
            self._telemetry = self._telemetry.model_copy(
                update={"bed_snapshot_path": str(output_path), "bed_snapshot_at": utc_now()}
            )
            self._command_log.append(
                {"action": "capture_bed_snapshot", "output_path": str(output_path)}
            )
        return output_path


__all__ = [
    "MockP2SAdapter",
    "default_p2s_ams_trays",
]

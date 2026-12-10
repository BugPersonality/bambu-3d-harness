"""Production local LAN adapter for Bambu Lab P2S + AMS 2 Pro (LAN-Only + Dev Mode)."""

from __future__ import annotations

import contextlib
import ftplib
import io
import json
import logging
import queue
import subprocess
import threading
import time
import urllib.parse
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import httpx
import paho.mqtt.client as mqtt

from harness.config import P2S_FTPS_PORT, P2S_MQTT_PORT, P2S_RTSPS_PORT
from harness.contracts import (
    MAX_AMS_SLOT,
    VT_TRAY_SLOT,
    PrinterConnectionMode,
    PrinterRunState,
    PrinterTelemetrySnapshot,
    StagedPrintTicket,
)
from harness.io_atomic import atomic_write_bytes
from harness.printer.base import PrinterAdapter
from harness.printer.ftps import (
    ImplicitFTP_TLS,
    _create_bambu_tls_context,
    probe_emmc_upload_dir,
)
from harness.printer.keychain import CredentialStore, PrinterCredentials
from harness.printer.telemetry import (
    deep_merge_bambu_state,
    normalize_plate_type,
    parse_p2s_telemetry_payload,
    redact_secrets,
)

logger = logging.getLogger(__name__)
_MAX_BED_SNAPSHOT_BYTES: Final[int] = 10 * 1024 * 1024  # 10 MiB hard download/frame cap
_LISTENER_QUEUE_MAXSIZE: Final[int] = 128
_DEFAULT_HTTPX_GET: Final[Any] = httpx.get
_HARNESS_TO_BAMBU_BED_TYPE: Final[dict[str, str]] = {
    "textured_pei": "textured_plate",
    "smooth_pei": "hot_plate",
    "engineering_plate": "eng_plate",
    "cool_plate": "cool_plate",
}
_AMS_HT_UNVERIFIED_MIN_ID: Final[int] = 128


def _to_bambu_bed_type(plate_type: str | None) -> str:
    """Convert canonical harness plate type (or Bambu alias) to MQTT ``bed_type`` wire value."""
    norm = normalize_plate_type(plate_type)
    return _HARNESS_TO_BAMBU_BED_TYPE.get(norm, "auto")


def _extract_plate_md5_from_3mf_bytes(
    plate_bytes: bytes,
    plate_gcode_param: str = "Metadata/plate_1.gcode",
) -> str:
    """Extract 32-char hex MD5 from ``Metadata/plate_N.gcode.md5`` inside a ``.gcode.3mf``."""
    target_member = f"{plate_gcode_param}.md5".lower()
    try:
        with zipfile.ZipFile(io.BytesIO(plate_bytes), "r") as zf:
            for name in zf.namelist():
                if name.lower() == target_member:
                    raw = zf.read(name).decode("ascii", errors="ignore").strip()
                    if len(raw) == 32 and all(ch in "0123456789abcdefABCDEF" for ch in raw):
                        return raw.upper()
    except (zipfile.BadZipFile, OSError, ValueError):
        pass
    return ""


def build_positional_ams_mapping(
    staged_ticket: StagedPrintTicket,
    telemetry: PrinterTelemetrySnapshot,
    *,
    ams_id: int | None = None,
) -> list[int]:
    """Build Bambu MQTT positional ``ams_mapping`` from 1-based slicer filament slots.

    Creates ``[-1] * max_slot`` and places ``(ams_id * 4) + tray_id`` at index ``slot - 1``
    for each used 1-based slicer filament slot (supporting multi-AMS slots ``1..16`` across
    AMS units ``0..3``). Fails closed when ``vt_tray=254`` is requested under AMS mapping,
    when ``ams_id >= 128`` (AMS HT / unverified mapping), or when any required tray is missing
    or empty.
    """
    if (
        VT_TRAY_SLOT in staged_ticket.required_ams_slots
        or VT_TRAY_SLOT in staged_ticket.filament_slots
    ):
        raise ValueError(
            "FAIL-CLOSED: External spool (vt_tray slot 254) cannot be mapped via AMS "
            "build_positional_ams_mapping; use use_ams=False"
        )

    raw_slots = (
        list(staged_ticket.filament_slots)
        if staged_ticket.filament_slots
        else list(staged_ticket.required_ams_slots)
    )
    if not raw_slots and staged_ticket.filament_usage:
        raw_slots = sorted({u.slot for u in staged_ticket.filament_usage})
    if not raw_slots:
        raw_slots = [1]

    clean_slots: list[int] = []
    for raw_slot in raw_slots:
        if (
            isinstance(raw_slot, bool)
            or not isinstance(raw_slot, int)
            or not (1 <= raw_slot <= MAX_AMS_SLOT)
        ):
            raise ValueError(
                f"FAIL-CLOSED: Invalid 1-based AMS filament slot {raw_slot!r} "
                f"(expected 1..{MAX_AMS_SLOT})"
            )
        if raw_slot not in clean_slots:
            clean_slots.append(raw_slot)
    clean_slots.sort()

    resolved_ams_id = ams_id
    if resolved_ams_id is None:
        if telemetry.primary_ams_id is not None:
            resolved_ams_id = telemetry.primary_ams_id
        elif telemetry.ams_trays:
            resolved_ams_id = telemetry.ams_trays[0].ams_id
        else:
            resolved_ams_id = 0

    if (
        isinstance(resolved_ams_id, bool)
        or not isinstance(resolved_ams_id, int)
        or resolved_ams_id < 0
    ):
        raise ValueError(f"Invalid AMS unit id: {resolved_ams_id!r}")
    if resolved_ams_id >= _AMS_HT_UNVERIFIED_MIN_ID:
        raise ValueError(
            f"FAIL-CLOSED: AMS unit id {resolved_ams_id} (>= {_AMS_HT_UNVERIFIED_MIN_ID}, "
            "AMS HT / unverified mapping) cannot be mapped automatically to ams_mapping"
        )

    max_slot = max(clean_slots)
    is_multi_ams = max_slot > 4
    low_slot_ams_id = 0 if (is_multi_ams and ams_id is None) else resolved_ams_id
    scoped_trays = {
        tray.slot: tray for tray in telemetry.ams_trays if tray.ams_id == low_slot_ams_id
    }
    mapping = [-1] * max_slot
    for slot in clean_slots:
        if slot <= 4:
            tray = scoped_trays.get(slot)
            if tray is None or not tray.present:
                raise ValueError(
                    f"FAIL-CLOSED: Required AMS slot {slot} on AMS unit {low_slot_ams_id} "
                    "is missing or empty in live telemetry"
                )
            if tray.ams_id >= _AMS_HT_UNVERIFIED_MIN_ID:
                raise ValueError(
                    f"FAIL-CLOSED: Tray in slot {slot} belongs to AMS unit {tray.ams_id} "
                    f"(>= {_AMS_HT_UNVERIFIED_MIN_ID})"
                )
            tray_id = tray.tray_id if tray.tray_id is not None else (slot - 1)
            if not (0 <= tray_id <= 3):
                raise ValueError(
                    f"FAIL-CLOSED: Unsupported tray_id {tray_id} for AMS slot {slot} "
                    f"on AMS unit {low_slot_ams_id}"
                )
            mapping[slot - 1] = (low_slot_ams_id * 4) + tray_id
            continue

        target_ams_id = (slot - 1) // 4
        target_tray_id = (slot - 1) % 4
        target_local_slot = target_tray_id + 1
        matched = next(
            (
                t
                for t in telemetry.ams_trays
                if 0 <= t.ams_id <= 3
                and t.ams_id == target_ams_id
                and (
                    t.slot == slot
                    or t.slot == target_local_slot
                    or t.tray_id == target_tray_id
                )
            ),
            None,
        )
        if matched is None or not matched.present:
            raise ValueError(
                f"FAIL-CLOSED: Required AMS slot {slot} (AMS {target_ams_id} slot "
                f"{target_local_slot}) is missing or empty in live telemetry"
            )
        if matched.ams_id >= _AMS_HT_UNVERIFIED_MIN_ID:
            raise ValueError(
                f"FAIL-CLOSED: Tray in slot {slot} belongs to AMS unit {matched.ams_id} "
                f"(>= {_AMS_HT_UNVERIFIED_MIN_ID})"
            )
        resolved_tray_id = matched.tray_id if matched.tray_id is not None else target_tray_id
        if not (0 <= resolved_tray_id <= 3):
            raise ValueError(
                f"FAIL-CLOSED: Unsupported tray_id {resolved_tray_id} for AMS slot {slot} "
                f"on AMS unit {target_ams_id}"
            )
        mapping[slot - 1] = (target_ams_id * 4) + resolved_tray_id
    return mapping


def _validate_bed_snapshot_image(raw: bytes) -> None:
    """Validate that ``raw`` is a non-empty, bounded, decodable PNG or JPEG image."""
    if not raw:
        raise ValueError("Bed snapshot image payload is empty")
    if len(raw) > _MAX_BED_SNAPSHOT_BYTES:
        raise ValueError(
            f"Bed snapshot exceeds maximum size ({len(raw)} > {_MAX_BED_SNAPSHOT_BYTES} bytes)"
        )
    # Lazy Pillow import keeps p2s_adapter/lan_adapter free of eager PIL startup cost
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(raw)) as img:
            if img.format not in {"PNG", "JPEG"}:
                raise ValueError(
                    f"Unsupported bed snapshot image format {img.format!r} (expected PNG or JPEG)"
                )
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ValueError("Bed snapshot image has non-positive dimensions")
            img.verify()
        with Image.open(io.BytesIO(raw)) as img_load:
            img_load.load()
    except (
        OSError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
        ValueError,
        SyntaxError,
    ) as exc:
        raise ValueError(f"Invalid or corrupt bed snapshot image: {exc}") from None


def _payload_has_live_run_state(payload: Mapping[str, Any]) -> bool:
    """Return True if an MQTT report contains a non-empty ``gcode_state`` (full/pushall frame)."""
    p_obj = payload.get("print")
    data: Mapping[str, Any] = p_obj if isinstance(p_obj, Mapping) else payload
    raw_state = data.get("gcode_state")
    return isinstance(raw_state, str) and bool(raw_state.strip())


def _extract_cred_secrets(creds: PrinterCredentials) -> tuple[str, ...]:
    """Collect sensitive credential tokens to scrub from all exception/log messages."""
    tokens: list[str] = [creds.access_code, creds.serial, creds.ip]
    quoted_code = urllib.parse.quote(creds.access_code, safe="")
    if quoted_code and quoted_code != creds.access_code:
        tokens.append(quoted_code)
    if creds.go2rtc_frame_url:
        tokens.append(creds.go2rtc_frame_url)
        try:
            parsed = urllib.parse.urlsplit(creds.go2rtc_frame_url)
            if parsed.password:
                tokens.append(parsed.password)
            if parsed.query:
                tokens.append(parsed.query)
        except ValueError:
            pass
    return tuple(dict.fromkeys(tok for tok in tokens if tok))


class BambuP2SLanAdapter(PrinterAdapter):
    """Production local LAN adapter for Bambu Lab P2S + AMS 2 Pro (LAN-Only + Dev Mode).

    Credentials are retrieved exclusively from ``CredentialStore`` (macOS Keychain)
    and never written to disk or exposed in exceptions/logs.
    """

    def __init__(
        self,
        credential_store: CredentialStore,
        *,
        profile: str = "default",
        has_external_24v_adapter: bool = False,
        mqtt_port: int = P2S_MQTT_PORT,
        ftps_port: int = P2S_FTPS_PORT,
        rtsps_port: int = P2S_RTSPS_PORT,
        ftp_factory: Callable[[], ImplicitFTP_TLS] | None = None,
        timeout_s: float = 15.0,
    ) -> None:
        self._credential_store = credential_store
        self._profile = profile
        self._has_external_24v_adapter = has_external_24v_adapter
        self._mqtt_port = mqtt_port
        self._ftps_port = ftps_port
        self._rtsps_port = rtsps_port
        self._ftp_factory = ftp_factory or (lambda: ImplicitFTP_TLS(timeout=timeout_s))
        self._timeout_s = timeout_s

        self._actuation_rlock = threading.RLock()
        self._client_lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._camera_lock = threading.Lock()
        self._seq_counter = 0
        self._merged_state: dict[str, Any] = {}
        self._online = False
        self._awaiting_fresh_pushall = True
        self._client: mqtt.Client | None = None
        self._probed_remote_dir: str | None = None
        self._probed_uri_prefix: str | None = None

        self._dispatch_cond = threading.Condition()
        self._dispatch_queue: queue.Queue[PrinterTelemetrySnapshot | None] = queue.Queue(
            maxsize=_LISTENER_QUEUE_MAXSIZE
        )
        self._dispatch_thread: threading.Thread | None = None
        self._dispatch_pending: int = 0
        self._dispatch_closing: bool = False

    def _actuation_lock(self) -> contextlib.AbstractContextManager[object]:
        return self._actuation_rlock

    def _next_seq(self) -> str:
        with self._state_lock:
            self._seq_counter += 1
            return str(self._seq_counter)

    def _require_credentials(self) -> PrinterCredentials:
        creds = self._credential_store.get_credentials(self._profile)
        if creds is None:
            raise RuntimeError(
                f"No Bambu P2S credentials found in CredentialStore for profile {self._profile!r}"
            )
        return creds

    def report_topic(self, serial: str) -> str:
        """Return MQTT telemetry subscribe topic ``device/<SERIAL>/report``."""
        return f"device/{serial}/report"

    def request_topic(self, serial: str) -> str:
        """Return MQTT command publish topic ``device/<SERIAL>/request``."""
        return f"device/{serial}/request"

    def build_pushall_command(self) -> dict[str, Any]:
        """Build ``pushall`` full-state sync payload."""
        return {"pushing": {"sequence_id": self._next_seq(), "command": "pushall"}}

    def build_project_file_command(
        self,
        plate_uri: str,
        subtask_name: str,
        *,
        use_ams: bool = True,
        ams_mapping: list[int] | None = None,
        plate_gcode_param: str = "Metadata/plate_1.gcode",
        file: str | None = None,
        md5: str = "",
        bed_type: str | None = None,
        layer_inspect: bool = True,
    ) -> dict[str, Any]:
        """Build MQTT ``project_file`` payload to start an uploaded ``.gcode.3mf``."""
        if file is not None and file.strip():
            file_basename = Path(file.strip()).name
        else:
            parsed_path = urllib.parse.urlsplit(plate_uri).path or plate_uri
            file_basename = Path(parsed_path).name
        return {
            "print": {
                "sequence_id": self._next_seq(),
                "command": "project_file",
                "param": plate_gcode_param,
                "file": file_basename,
                "url": plate_uri,
                "subtask_name": subtask_name,
                "project_id": "0",
                "profile_id": "0",
                "task_id": "0",
                "subtask_id": "0",
                "md5": md5,
                "bed_type": _to_bambu_bed_type(bed_type),
                "use_ams": use_ams,
                "ams_mapping": list(ams_mapping) if ams_mapping is not None else [0],
                "bed_leveling": True,
                "flow_cali": False,
                "vibration_cali": False,
                "layer_inspect": bool(layer_inspect),
                "timelapse": False,
            }
        }

    def build_pause_command(self) -> dict[str, Any]:
        """Build MQTT ``pause`` payload."""
        return {"print": {"sequence_id": self._next_seq(), "command": "pause"}}

    def build_resume_command(self) -> dict[str, Any]:
        """Build MQTT ``resume`` payload."""
        return {"print": {"sequence_id": self._next_seq(), "command": "resume"}}

    def build_stop_command(self) -> dict[str, Any]:
        """Build MQTT ``stop`` (cancel) payload."""
        return {"print": {"sequence_id": self._next_seq(), "command": "stop"}}

    def build_skip_objects_command(self, obj_ids: Sequence[int]) -> dict[str, Any]:
        """Build MQTT ``skip_objects`` payload with sorted deduplicated integer ``obj_list``."""
        clean_ids: list[int] = []
        for raw_id in obj_ids:
            if isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id < 0:
                raise ValueError(f"Invalid skip_objects identify_id: {raw_id!r}")
            clean_ids.append(raw_id)
        return {
            "print": {
                "sequence_id": self._next_seq(),
                "command": "skip_objects",
                "obj_list": sorted(set(clean_ids)),
            }
        }

    def build_ams_drying_command(
        self,
        *,
        temp_c: float,
        duration_h: float,
        mode: int = 1,
        rotate_tray: bool = False,
        ams_id: int = 0,
    ) -> dict[str, Any]:
        """Build MQTT ``ams_filament_drying`` payload for AMS 2 Pro (fw >= 01.02.00.00)."""
        temp_int = round(temp_c)
        return {
            "print": {
                "sequence_id": self._next_seq(),
                "ams_id": ams_id,
                "command": "ams_filament_drying",
                "mode": mode,
                "temp": temp_int,
                "cooling_temp": min(temp_int, 45),
                "duration": max(1, round(duration_h)),
                "humidity": 0,
                "rotate_tray": bool(rotate_tray),
            }
        }

    def build_chamber_light_command(self, on: bool) -> dict[str, Any]:
        """Build MQTT ``ledctrl`` payload for ``chamber_light``."""
        return {
            "system": {
                "sequence_id": self._next_seq(),
                "command": "ledctrl",
                "led_node": "chamber_light",
                "led_mode": "on" if on else "off",
                "led_on_time": 500,
                "led_off_time": 500,
                "loop_times": 0,
                "interval_time": 0,
            }
        }

    def _is_mqtt_network_thread(self) -> bool:
        with self._client_lock:
            client = self._client
            if client is None:
                return False
            return getattr(client, "_thread", None) is threading.current_thread()

    def _ensure_dispatch_thread_locked(self) -> None:
        if self._dispatch_thread is not None and self._dispatch_thread.is_alive():
            return
        self._dispatch_closing = False
        worker = threading.Thread(
            target=self._dispatch_worker_loop,
            name="bambu-lan-telemetry-dispatch",
            daemon=True,
        )
        self._dispatch_thread = worker
        worker.start()

    def _dispatch_worker_loop(self) -> None:
        while True:
            item = self._dispatch_queue.get()
            if item is None:
                return
            try:
                self._notify_telemetry_listeners(item)
            except Exception:
                logger.exception("BambuP2SLanAdapter telemetry listener dispatch failed")
            finally:
                with self._dispatch_cond:
                    self._dispatch_pending = max(0, self._dispatch_pending - 1)
                    if self._dispatch_pending == 0:
                        self._dispatch_cond.notify_all()

    def _dispatch_telemetry_async(self, snapshot: PrinterTelemetrySnapshot) -> None:
        """Enqueue ``snapshot`` for off-network-thread listener delivery (never blocks MQTT)."""
        with self._dispatch_cond:
            self._ensure_dispatch_thread_locked()
            while True:
                try:
                    self._dispatch_queue.put_nowait(snapshot)
                    self._dispatch_pending += 1
                    break
                except queue.Full:
                    try:
                        dropped = self._dispatch_queue.get_nowait()
                        if dropped is not None:
                            self._dispatch_pending = max(0, self._dispatch_pending - 1)
                    except queue.Empty:
                        break
            self._dispatch_cond.notify_all()

    def _stop_listener_dispatcher(self, *, timeout: float = 5.0) -> None:
        with self._dispatch_cond:
            self._dispatch_closing = True
            worker = self._dispatch_thread
            if worker is not None and worker.is_alive():
                while True:
                    try:
                        self._dispatch_queue.put_nowait(None)
                        break
                    except queue.Full:
                        try:
                            dropped = self._dispatch_queue.get_nowait()
                            if dropped is not None:
                                self._dispatch_pending = max(0, self._dispatch_pending - 1)
                        except queue.Empty:
                            break
            self._dispatch_cond.notify_all()

        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=max(0.0, float(timeout)))
            with self._dispatch_cond:
                if not worker.is_alive():
                    self._dispatch_thread = None

    def wait_listeners_idle(self, timeout: float = 5.0) -> bool:
        """Wait until all asynchronously dispatched telemetry listener notifications complete."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._dispatch_cond:
            while self._dispatch_pending > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._dispatch_cond.wait(timeout=remaining)
            return True

    def ingest_mqtt_message(
        self,
        payload: Mapping[str, Any],
        *,
        async_notify: bool = False,
    ) -> PrinterTelemetrySnapshot:
        """Merge an incoming MQTT JSON report (``pushall`` or delta) into local state cache."""
        with self._state_lock:
            self._merged_state = deep_merge_bambu_state(self._merged_state, payload)
            if self._awaiting_fresh_pushall:
                if _payload_has_live_run_state(payload):
                    self._awaiting_fresh_pushall = False
                    self._online = True
            else:
                self._online = True
            snapshot = parse_p2s_telemetry_payload(
                self._merged_state,
                mode=PrinterConnectionMode.PHASE1_LAN_DEV,
                online=self._online,
                has_external_24v_adapter=self._has_external_24v_adapter,
            )
        if async_notify or self._is_mqtt_network_thread():
            self._dispatch_telemetry_async(snapshot)
        else:
            self._notify_telemetry_listeners(snapshot)
        return snapshot

    def connect(self) -> None:
        with self._client_lock:
            if self._client is not None:
                self.disconnect()
            creds = self._require_credentials()
            secret_tokens = _extract_cred_secrets(creds)
            client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2)
            client.username_pw_set("bblp", creds.access_code)
            client.tls_set_context(_create_bambu_tls_context())

            report_topic = self.report_topic(creds.serial)
            request_topic = self.request_topic(creds.serial)

            def _on_connect(
                cl: mqtt.Client,
                _userdata: Any,
                _flags: Any,
                reason_code: Any,
                _properties: Any = None,
            ) -> None:
                if not getattr(reason_code, "is_failure", False):
                    # Invalidate any prior state and stay offline until fresh pushall arrives
                    with self._state_lock:
                        self._online = False
                        self._merged_state = {}
                        self._awaiting_fresh_pushall = True
                    cl.subscribe(report_topic)
                    cl.publish(request_topic, json.dumps(self.build_pushall_command()))

            def _on_disconnect(
                _cl: mqtt.Client,
                _userdata: Any,
                _disconnect_flags: Any,
                _reason_code: Any,
                _properties: Any = None,
            ) -> None:
                with self._state_lock:
                    self._online = False
                    self._merged_state = {}
                    self._awaiting_fresh_pushall = True

            def _on_message(_cl: mqtt.Client, _userdata: Any, msg: mqtt.MQTTMessage) -> None:
                try:
                    parsed = json.loads(msg.payload.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    return
                if isinstance(parsed, Mapping):
                    self.ingest_mqtt_message(parsed, async_notify=True)

            client.on_connect = _on_connect
            client.on_disconnect = _on_disconnect
            client.on_message = _on_message
            with self._state_lock:
                self._online = False
                self._merged_state = {}
                self._awaiting_fresh_pushall = True
            try:
                client.connect(creds.ip, self._mqtt_port, keepalive=60)
                client.loop_start()
            except Exception as exc:
                with contextlib.suppress(Exception):
                    client.loop_stop()
                safe_msg = redact_secrets(str(exc), secrets=secret_tokens)
                raise RuntimeError(f"MQTT connection failed: {safe_msg}") from None
            self._client = client

    def disconnect(self) -> None:
        with self._client_lock:
            client = self._client
            self._client = None
            if client is not None:
                with contextlib.suppress(Exception):
                    client.disconnect()
                client.loop_stop()
        with self._state_lock:
            self._online = False
            self._merged_state = {}
            self._awaiting_fresh_pushall = True
        self._stop_listener_dispatcher()

    def _publish(self, payload: Mapping[str, Any]) -> None:
        creds = self._require_credentials()
        secret_tokens = _extract_cred_secrets(creds)
        with self._client_lock:
            client = self._client
            if client is None:
                raise RuntimeError("MQTT client is not connected; call connect() first")
            if getattr(client, "_thread", None) is threading.current_thread():
                raise RuntimeError(
                    "Cannot call blocking MQTT _publish() from Paho's network callback thread"
                )
            try:
                info = client.publish(self.request_topic(creds.serial), json.dumps(payload))
            except Exception as exc:
                safe_msg = redact_secrets(str(exc), secrets=secret_tokens)
                raise RuntimeError(f"MQTT publish failed: {safe_msg}") from None
        if info.rc != mqtt.MQTT_ERR_SUCCESS:
            raise RuntimeError(f"MQTT publish failed with error code {info.rc}")
        try:
            info.wait_for_publish(timeout=self._timeout_s)
        except Exception as exc:
            safe_msg = redact_secrets(str(exc), secrets=secret_tokens)
            raise RuntimeError(f"MQTT publish wait failed: {safe_msg}") from None
        if not info.is_published():
            raise RuntimeError(
                f"MQTT publish timed out after {self._timeout_s}s before broker acknowledgement"
            )

    def get_telemetry(self) -> PrinterTelemetrySnapshot:
        with self._state_lock:
            is_live = self._online and not self._awaiting_fresh_pushall
            return parse_p2s_telemetry_payload(
                self._merged_state if is_live else {},
                mode=PrinterConnectionMode.PHASE1_LAN_DEV,
                online=is_live,
                has_external_24v_adapter=self._has_external_24v_adapter,
            )

    def _open_ftps(self) -> ImplicitFTP_TLS:
        creds = self._require_credentials()
        secret_tokens = _extract_cred_secrets(creds)
        ftp = self._ftp_factory()
        try:
            ftp.connect(host=creds.ip, port=self._ftps_port, timeout=self._timeout_s)
            ftp.login(user="bblp", passwd=creds.access_code)
            ftp.prot_p()
            return ftp
        except Exception as exc:
            with contextlib.suppress(OSError):
                ftp.close()
            safe_msg = redact_secrets(str(exc), secrets=secret_tokens)
            raise RuntimeError(f"FTPS connection failed: {safe_msg}") from None

    def list_files(self, remote_dir: str | None = None) -> list[str]:
        creds = self._require_credentials()
        secret_tokens = _extract_cred_secrets(creds)
        ftp = self._open_ftps()
        try:
            target_dir = remote_dir
            if target_dir is None:
                target_dir, prefix = probe_emmc_upload_dir(ftp)
                with self._state_lock:
                    self._probed_remote_dir = target_dir
                    self._probed_uri_prefix = prefix
            else:
                ftp.cwd(target_dir)
            return list(ftp.nlst())
        except Exception as exc:
            safe_msg = redact_secrets(str(exc), secrets=secret_tokens)
            raise RuntimeError(f"FTPS list_files failed: {safe_msg}") from None
        finally:
            try:
                ftp.quit()
            except (ftplib.Error, OSError, EOFError):
                with contextlib.suppress(OSError):
                    ftp.close()

    def _upload_plate_bytes(self, data: bytes, filename: str) -> str:
        if not filename or any(ch in filename for ch in ("\r", "\n", "/", "\\", "\x00")):
            raise ValueError(
                f"Invalid FTPS remote filename {filename!r}: must be a plain basename"
            )
        creds = self._require_credentials()
        secret_tokens = _extract_cred_secrets(creds)
        ftp = self._open_ftps()
        try:
            with self._state_lock:
                cached_dir = self._probed_remote_dir
                cached_prefix = self._probed_uri_prefix
            if cached_dir is None or cached_prefix is None:
                remote_dir, uri_prefix = probe_emmc_upload_dir(ftp)
                with self._state_lock:
                    self._probed_remote_dir = remote_dir
                    self._probed_uri_prefix = uri_prefix
            else:
                ftp.cwd(cached_dir)
                uri_prefix = cached_prefix

            ftp.storbinary(f"STOR {filename}", io.BytesIO(data))
            return f"{uri_prefix}{filename}"
        except Exception as exc:
            safe_msg = redact_secrets(str(exc), secrets=secret_tokens)
            raise RuntimeError(f"FTPS upload failed: {safe_msg}") from None
        finally:
            try:
                ftp.quit()
            except (ftplib.Error, OSError, EOFError):
                with contextlib.suppress(OSError):
                    ftp.close()

    def upload_plate(self, local_plate_path: Path, remote_filename: str | None = None) -> str:
        if not local_plate_path.is_file():
            raise FileNotFoundError(f"Plate file not found: {local_plate_path}")
        filename = remote_filename or local_plate_path.name
        return self._upload_plate_bytes(local_plate_path.read_bytes(), filename)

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
        if use_ams and (
            VT_TRAY_SLOT in staged_ticket.required_ams_slots
            or VT_TRAY_SLOT in staged_ticket.filament_slots
        ):
            raise ValueError(
                "FAIL-CLOSED: External spool (vt_tray slot 254) ticket cannot execute with "
                "use_ams=True; pass use_ams=False (or omit use_ams to auto-select external spool)"
            )
        if ams_mapping is not None:
            mapping = list(ams_mapping)
        elif use_ams:
            mapping = build_positional_ams_mapping(staged_ticket, self.get_telemetry())
        else:
            raw_slots = (
                list(staged_ticket.filament_slots)
                if staged_ticket.filament_slots
                else list(staged_ticket.required_ams_slots)
            )
            valid_slots = sorted(
                {
                    s
                    for s in raw_slots
                    if not isinstance(s, bool)
                    and isinstance(s, int)
                    and 1 <= s <= MAX_AMS_SLOT
                }
            )
            if valid_slots:
                mapping = [-1] * max(valid_slots)
                for s in valid_slots:
                    mapping[s - 1] = VT_TRAY_SLOT
            else:
                mapping = [VT_TRAY_SLOT]

        plate_md5 = _extract_plate_md5_from_3mf_bytes(plate_bytes)
        remote_uri = self._upload_plate_bytes(plate_bytes, remote_name)
        cmd = self.build_project_file_command(
            remote_uri,
            subtask_name=staged_ticket.ticket_id,
            use_ams=use_ams,
            ams_mapping=mapping,
            file=remote_name,
            md5=plate_md5,
            bed_type=staged_ticket.expected_plate_type,
            layer_inspect=True,
        )
        self._publish(cmd)
        # Optimistically mark PREPARE under lock until live MQTT reflects RUNNING,
        # preventing concurrent start_print/start_ams_drying from racing past IDLE.
        with self._state_lock:
            p_raw = self._merged_state.get("print")
            if isinstance(p_raw, Mapping):
                updated_print = dict(p_raw)
                updated_print["gcode_state"] = PrinterRunState.PREPARE.value
                updated_print["subtask_name"] = staged_ticket.ticket_id
                self._merged_state = {**self._merged_state, "print": updated_print}
            else:
                self._merged_state = {
                    **self._merged_state,
                    "gcode_state": PrinterRunState.PREPARE.value,
                    "subtask_name": staged_ticket.ticket_id,
                }

    def pause_print(self) -> bool:
        with self._actuation_lock():
            telemetry = self.get_telemetry()
            if not telemetry.online or telemetry.state not in {
                PrinterRunState.RUNNING,
                PrinterRunState.PREPARE,
            }:
                return False
            self._publish(self.build_pause_command())
            return True

    def resume_print(self) -> bool:
        with self._actuation_lock():
            telemetry = self.get_telemetry()
            if not telemetry.online or telemetry.state is not PrinterRunState.PAUSE:
                return False
            self._publish(self.build_resume_command())
            return True

    def stop_print(self) -> bool:
        with self._actuation_lock():
            telemetry = self.get_telemetry()
            if not telemetry.online or telemetry.state not in {
                PrinterRunState.PREPARE,
                PrinterRunState.RUNNING,
                PrinterRunState.PAUSE,
            }:
                return False
            self._publish(self.build_stop_command())
            return True

    def skip_objects(self, obj_ids: Sequence[int]) -> bool:
        clean_ids: list[int] = []
        for raw_id in obj_ids:
            if isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id < 0:
                raise ValueError(f"Invalid skip_objects identify_id: {raw_id!r}")
            clean_ids.append(raw_id)
        if not clean_ids:
            return False
        with self._actuation_lock():
            telemetry = self.get_telemetry()
            if not telemetry.online or telemetry.state not in {
                PrinterRunState.RUNNING,
                PrinterRunState.PAUSE,
            }:
                return False
            cumulative = sorted(set(telemetry.skipped_object_ids) | set(clean_ids))
            self._publish(self.build_skip_objects_command(cumulative))
            with self._state_lock:
                p_raw = self._merged_state.get("print")
                if isinstance(p_raw, Mapping):
                    updated_print = dict(p_raw)
                    updated_print["s_obj"] = list(cumulative)
                    self._merged_state = {**self._merged_state, "print": updated_print}
                else:
                    self._merged_state = {**self._merged_state, "s_obj": list(cumulative)}
            return True

    def _execute_start_ams_drying(
        self,
        *,
        temp_c: float,
        duration_h: float,
        rotate_tray: bool,
        ams_id: int,
    ) -> None:
        cmd = self.build_ams_drying_command(
            temp_c=temp_c,
            duration_h=duration_h,
            mode=1,
            rotate_tray=rotate_tray,
            ams_id=ams_id,
        )
        self._publish(cmd)

    def stop_ams_drying(self, ams_id: int = 0) -> bool:
        cmd = self.build_ams_drying_command(
            temp_c=45.0,
            duration_h=1.0,
            mode=0,
            rotate_tray=False,
            ams_id=ams_id,
        )
        self._publish(cmd)
        return True

    def set_chamber_light(self, on: bool) -> bool:
        self._publish(self.build_chamber_light_command(on))
        return True

    def _download_go2rtc_frame(self, url: str) -> bytes:
        """Download a single go2rtc frame with strict size capping."""
        if httpx.get is _DEFAULT_HTTPX_GET:
            with httpx.stream("GET", url, timeout=self._timeout_s) as resp:
                resp.raise_for_status()
                raw_cl = resp.headers.get("content-length")
                if raw_cl is not None:
                    try:
                        if int(raw_cl) > _MAX_BED_SNAPSHOT_BYTES:
                            raise ValueError(
                                f"go2rtc bed snapshot Content-Length ({raw_cl}) exceeds "
                                f"{_MAX_BED_SNAPSHOT_BYTES} byte limit"
                            )
                    except ValueError as exc:
                        if "exceeds" in str(exc):
                            raise
                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes():
                    total += len(chunk)
                    if total > _MAX_BED_SNAPSHOT_BYTES:
                        raise ValueError(
                            f"go2rtc bed snapshot exceeded {_MAX_BED_SNAPSHOT_BYTES} byte limit"
                        )
                    chunks.append(chunk)
                return b"".join(chunks)

        resp = httpx.get(url, timeout=self._timeout_s)
        resp.raise_for_status()
        raw = bytes(resp.content)
        if len(raw) > _MAX_BED_SNAPSHOT_BYTES:
            raise ValueError(
                f"go2rtc bed snapshot exceeded {_MAX_BED_SNAPSHOT_BYTES} byte limit"
            )
        return raw

    def capture_bed_snapshot(self, output_path: Path) -> Path:
        creds = self._require_credentials()
        secret_tokens = _extract_cred_secrets(creds)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with self._camera_lock:
            if creds.go2rtc_frame_url:
                try:
                    raw_bytes = self._download_go2rtc_frame(creds.go2rtc_frame_url)
                    _validate_bed_snapshot_image(raw_bytes)
                except Exception as exc:
                    safe_err = redact_secrets(str(exc), secrets=secret_tokens)
                    raise RuntimeError(f"go2rtc bed snapshot failed: {safe_err}") from None
                atomic_write_bytes(output_path, raw_bytes)
                return output_path

            if any(ch in creds.ip for ch in ("\r", "\n", "'", '"', "\x00", " ")):
                raise RuntimeError("RTSPS bed snapshot failed: invalid printer host")

            quoted_code = urllib.parse.quote(creds.access_code, safe="")
            rtsp_url = (
                f"rtsps://bblp:{quoted_code}@{creds.ip}:{self._rtsps_port}/streaming/live/1"
            )
            # Deliver the RTSPS URL and transport option via stdin ffconcat script so:
            # 1) access_code NEVER appears in process argv (`ps aux`), env, or temp files;
            # 2) ffmpeg concat demuxer accepts `option rtsp_transport tcp` strictly AFTER `file`.
            ffconcat_stdin = (
                f"ffconcat version 1.0\nfile '{rtsp_url}'\noption rtsp_transport tcp\n"
            ).encode()
            is_png = output_path.suffix.lower() == ".png"
            codec_args = ["-vcodec", "png"] if is_png else ["-vcodec", "mjpeg", "-q:v", "2"]
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-protocol_whitelist",
                "pipe,rtsps,rtsp,tls,tcp,crypto,rtp",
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
                *codec_args,
                "pipe:1",
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    input=ffconcat_stdin,
                    capture_output=True,
                    timeout=self._timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                raise RuntimeError(
                    f"RTSPS bed snapshot timed out after {self._timeout_s}s"
                ) from None
            except OSError as exc:
                safe_err = redact_secrets(str(exc), secrets=secret_tokens)
                raise RuntimeError(f"RTSPS bed snapshot execution failed: {safe_err}") from None

            if proc.returncode != 0:
                stderr_text = (
                    proc.stderr.decode("utf-8", errors="replace")
                    if isinstance(proc.stderr, bytes)
                    else str(proc.stderr or "")
                )
                safe_stderr = redact_secrets(stderr_text, secrets=secret_tokens)
                raise RuntimeError(
                    f"RTSPS bed snapshot failed (exit={proc.returncode}): {safe_stderr.strip()}"
                )

            frame_bytes = (
                proc.stdout
                if isinstance(proc.stdout, bytes)
                else str(proc.stdout or "").encode("latin-1", errors="ignore")
            )
            try:
                _validate_bed_snapshot_image(frame_bytes)
            except ValueError as exc:
                safe_err = redact_secrets(str(exc), secrets=secret_tokens)
                raise RuntimeError(f"RTSPS bed snapshot failed: {safe_err}") from None

            atomic_write_bytes(output_path, frame_bytes)
            return output_path


__all__ = ["BambuP2SLanAdapter", "build_positional_ams_mapping"]

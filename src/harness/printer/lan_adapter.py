"""Production local LAN adapter for Bambu Lab P2S + AMS 2 Pro (LAN-Only + Dev Mode)."""

from __future__ import annotations

import contextlib
import ftplib
import io
import json
import subprocess
import threading
import urllib.parse
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import httpx
import paho.mqtt.client as mqtt

from harness.config import P2S_FTPS_PORT, P2S_MQTT_PORT, P2S_RTSPS_PORT
from harness.contracts import (
    PrinterConnectionMode,
    PrinterTelemetrySnapshot,
    StagedPrintTicket,
)
from harness.printer.base import PrinterAdapter
from harness.printer.ftps import (
    ImplicitFTP_TLS,
    _create_bambu_tls_context,
    probe_emmc_upload_dir,
)
from harness.printer.keychain import CredentialStore, PrinterCredentials
from harness.printer.telemetry import (
    deep_merge_bambu_state,
    parse_p2s_telemetry_payload,
    redact_secrets,
)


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

        self._state_lock = threading.Lock()
        self._camera_lock = threading.Lock()
        self._seq_counter = 0
        self._merged_state: dict[str, Any] = {}
        self._online = False
        self._client: mqtt.Client | None = None
        self._probed_remote_dir: str | None = None
        self._probed_uri_prefix: str | None = None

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
    ) -> dict[str, Any]:
        """Build MQTT ``project_file`` payload to start an uploaded ``.gcode.3mf``."""
        return {
            "print": {
                "sequence_id": self._next_seq(),
                "command": "project_file",
                "param": plate_gcode_param,
                "url": plate_uri,
                "subtask_name": subtask_name,
                "use_ams": use_ams,
                "ams_mapping": list(ams_mapping) if ams_mapping is not None else [0],
                "bed_leveling": True,
                "flow_cali": False,
                "vibration_cali": False,
                "timelapse": False,
            }
        }

    def build_pause_command(self) -> dict[str, Any]:
        """Build MQTT ``pause`` payload."""
        return {"print": {"sequence_id": self._next_seq(), "command": "pause"}}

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

    def ingest_mqtt_message(self, payload: Mapping[str, Any]) -> PrinterTelemetrySnapshot:
        """Merge an incoming MQTT JSON report (``pushall`` or delta) into local state cache."""
        with self._state_lock:
            self._merged_state = deep_merge_bambu_state(self._merged_state, payload)
            self._online = True
            snapshot = parse_p2s_telemetry_payload(
                self._merged_state,
                mode=PrinterConnectionMode.PHASE1_LAN_DEV,
                online=True,
                has_external_24v_adapter=self._has_external_24v_adapter,
            )
        return snapshot

    def connect(self) -> None:
        if self._client is not None:
            self.disconnect()
        creds = self._require_credentials()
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
                cl.subscribe(report_topic)
                cl.publish(request_topic, json.dumps(self.build_pushall_command()))
                with self._state_lock:
                    self._online = True

        def _on_disconnect(
            _cl: mqtt.Client,
            _userdata: Any,
            _disconnect_flags: Any,
            _reason_code: Any,
            _properties: Any = None,
        ) -> None:
            with self._state_lock:
                self._online = False

        def _on_message(_cl: mqtt.Client, _userdata: Any, msg: mqtt.MQTTMessage) -> None:
            try:
                parsed = json.loads(msg.payload.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return
            if isinstance(parsed, Mapping):
                self.ingest_mqtt_message(parsed)

        client.on_connect = _on_connect
        client.on_disconnect = _on_disconnect
        client.on_message = _on_message
        client.connect(creds.ip, self._mqtt_port, keepalive=60)
        client.loop_start()
        self._client = client

    def disconnect(self) -> None:
        if self._client is not None:
            try:
                with contextlib.suppress(Exception):
                    self._client.disconnect()
                self._client.loop_stop()
            finally:
                self._client = None
        with self._state_lock:
            self._online = False

    def _publish(self, payload: Mapping[str, Any]) -> None:
        creds = self._require_credentials()
        if self._client is None:
            raise RuntimeError("MQTT client is not connected; call connect() first")
        info = self._client.publish(self.request_topic(creds.serial), json.dumps(payload))
        if info.rc != mqtt.MQTT_ERR_SUCCESS:
            raise RuntimeError(f"MQTT publish failed with error code {info.rc}")
        info.wait_for_publish(timeout=self._timeout_s)
        if not info.is_published():
            raise RuntimeError(
                f"MQTT publish timed out after {self._timeout_s}s before broker acknowledgement"
            )

    def get_telemetry(self) -> PrinterTelemetrySnapshot:
        with self._state_lock:
            return parse_p2s_telemetry_payload(
                self._merged_state,
                mode=PrinterConnectionMode.PHASE1_LAN_DEV,
                online=self._online,
                has_external_24v_adapter=self._has_external_24v_adapter,
            )

    def _open_ftps(self) -> ImplicitFTP_TLS:
        creds = self._require_credentials()
        ftp = self._ftp_factory()
        try:
            ftp.connect(host=creds.ip, port=self._ftps_port, timeout=self._timeout_s)
            ftp.login(user="bblp", passwd=creds.access_code)
            ftp.prot_p()
            return ftp
        except Exception as exc:
            with contextlib.suppress(OSError):
                ftp.close()
            safe_msg = redact_secrets(str(exc), secrets=(creds.access_code,))
            raise RuntimeError(f"FTPS connection failed: {safe_msg}") from None

    def list_files(self, remote_dir: str | None = None) -> list[str]:
        creds = self._require_credentials()
        ftp = self._open_ftps()
        try:
            target_dir = remote_dir
            if target_dir is None:
                target_dir, prefix = probe_emmc_upload_dir(ftp)
                self._probed_remote_dir = target_dir
                self._probed_uri_prefix = prefix
            else:
                ftp.cwd(target_dir)
            return list(ftp.nlst())
        except Exception as exc:
            safe_msg = redact_secrets(str(exc), secrets=(creds.access_code,))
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
        ftp = self._open_ftps()
        try:
            if self._probed_remote_dir is None or self._probed_uri_prefix is None:
                remote_dir, uri_prefix = probe_emmc_upload_dir(ftp)
                self._probed_remote_dir = remote_dir
                self._probed_uri_prefix = uri_prefix
            else:
                ftp.cwd(self._probed_remote_dir)
                uri_prefix = self._probed_uri_prefix

            ftp.storbinary(f"STOR {filename}", io.BytesIO(data))
            return f"{uri_prefix}{filename}"
        except Exception as exc:
            safe_msg = redact_secrets(str(exc), secrets=(creds.access_code,))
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
        remote_uri = self._upload_plate_bytes(plate_bytes, remote_name)
        mapping = (
            ams_mapping
            if ams_mapping is not None
            else [max(0, s - 1) for s in staged_ticket.required_ams_slots] or [0]
        )
        cmd = self.build_project_file_command(
            remote_uri,
            subtask_name=staged_ticket.ticket_id,
            use_ams=use_ams,
            ams_mapping=mapping,
        )
        self._publish(cmd)

    def pause_print(self) -> bool:
        self._publish(self.build_pause_command())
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

    def capture_bed_snapshot(self, output_path: Path) -> Path:
        creds = self._require_credentials()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with self._camera_lock:
            if creds.go2rtc_frame_url:
                parsed_go2rtc = urllib.parse.urlsplit(creds.go2rtc_frame_url)
                secret_tokens = [creds.access_code, creds.go2rtc_frame_url]
                if parsed_go2rtc.password:
                    secret_tokens.append(parsed_go2rtc.password)
                if parsed_go2rtc.query:
                    secret_tokens.append(parsed_go2rtc.query)
                try:
                    resp = httpx.get(creds.go2rtc_frame_url, timeout=self._timeout_s)
                    resp.raise_for_status()
                except Exception as exc:
                    safe_err = redact_secrets(str(exc), secrets=secret_tokens)
                    raise RuntimeError(f"go2rtc bed snapshot failed: {safe_err}") from None
                output_path.write_bytes(resp.content)
                return output_path

            rtsp_url = (
                f"rtsps://bblp:{creds.access_code}@{creds.ip}:{self._rtsps_port}/streaming/live/1"
            )
            cmd = [
                "ffmpeg",
                "-rtsp_transport",
                "tcp",
                "-y",
                "-i",
                rtsp_url,
                "-frames:v",
                "1",
                "-q:v",
                "2",
                str(output_path),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self._timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                raise RuntimeError(
                    f"RTSPS bed snapshot timed out after {self._timeout_s}s"
                ) from None
            except OSError as exc:
                safe_err = redact_secrets(str(exc), secrets=(creds.access_code,))
                raise RuntimeError(f"RTSPS bed snapshot execution failed: {safe_err}") from None

            if proc.returncode != 0 or not output_path.is_file():
                safe_stderr = redact_secrets(proc.stderr, secrets=(creds.access_code,))
                raise RuntimeError(
                    f"RTSPS bed snapshot failed (exit={proc.returncode}): {safe_stderr.strip()}"
                )
            return output_path


__all__ = ["BambuP2SLanAdapter"]

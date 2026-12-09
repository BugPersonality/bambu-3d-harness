"""Bambu Lab P2S Combo (EU) + AMS 2 Pro hardware adapter & offline MockP2SAdapter.

Implements:
- ``ImplicitFTP_TLS``: Python 3.12 implicit-TLS (`:990`) FTPS client with TLS session
  reuse on the data channel (avoiding ``FTP_TLS`` double-wrap) and safe eMMC directory probe
- ``deep_merge_bambu_state`` & ``parse_p2s_telemetry_payload``: ``pushall`` + delta merging,
  AMS 2 Pro tray/humidity/drying parsing, and Bambu HMS ``attr``/``code`` hex decoding
- ``PrinterAdapter`` ABC + ``BambuP2SLanAdapter`` (MQTT TLS `:8883`, FTPS `:990`,
  RTSPS `:322` / ``go2rtc`` mutex-serialized snapshots)
- ``MockP2SAdapter``: full offline simulation initialized with 3x PLA Basic + 1x PETG-CF
  and enforcing the exact same ``verify_print_execution`` & ``validate_ams_drying`` interlocks.
"""

from __future__ import annotations

import contextlib
import ftplib
import io
import json
import re
import socket
import ssl
import subprocess
import threading
import urllib.parse
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import httpx
import paho.mqtt.client as mqtt
from PIL import Image, ImageDraw

from harness.config import (
    DEFAULT_PLATE_TYPE,
    NOZZLE_DIAMETER_MM,
    P2S_FTPS_PORT,
    P2S_MQTT_PORT,
    P2S_RTSPS_PORT,
    PRINTER_MODEL,
)
from harness.contracts import (
    AmsTrayInfo,
    HmsAlert,
    PrintChecklistAck,
    PrinterConnectionMode,
    PrinterRunState,
    PrinterTelemetrySnapshot,
    SafetyGateResult,
    Severity,
    StagedPrintTicket,
    utc_now,
)
from harness.guards.print_guard import (
    PrintGuardError,
    validate_ams_drying,
    verify_print_execution,
)
from harness.printer.keychain import CredentialStore, PrinterCredentials

_HMS_MODULE_PREFIXES: Final[dict[str, str]] = {
    "03": "mc",
    "05": "ap",
    "07": "ams",
    "08": "toolhead",
    "0C": "xcam",
}

_HMS_KNOWN_MESSAGES: Final[dict[str, str]] = {
    "0300_0100_0001_0001": "Heatbed temperature abnormal / sensor fault",
    "0300_0200_0001_0001": "Nozzle temperature abnormal / thermal runaway protection",
    "0300_1200_0002_0001": "Onboard AI detected possible spaghetti or build plate defect",
    "0300_1300_0002_0001": "Onboard AI detected nozzle clumping or foreign object on bed",
    "0500_0300_0001_0002": "Mainboard to toolhead communication timeout",
    "0700_2000_0002_0001": "AMS filament moisture / drying advised",
    "0700_2000_0002_0002": "AMS filament runout detected",
    "0700_8010_0001_0002": "AMS assist motor overloaded — check spool tangle or PTFE bend",
    "0700_8010_0002_0001": "AMS failed to pull back filament",
    "0C00_0100_0002_0001": "Chamber camera / AI visibility low (verify chamber LED is ON)",
}

_EMMC_PROBE_CANDIDATES: Final[tuple[str, ...]] = ("/cache", "/model", "/")
_URL_CREDS_RE: Final[re.Pattern[str]] = re.compile(r"((?:rtsps?|https?)://[^:/@]+:)([^@]+)(@)")


def redact_secrets(text: str, *, secrets: Sequence[str] = ()) -> str:
    """Redact RTSPS/HTTP URL passwords and explicitly supplied secret tokens from ``text``."""
    cleaned = _URL_CREDS_RE.sub(r"\1***\3", text)
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, "***")
    return cleaned


def decode_hms_code(
    *,
    attr: int | None = None,
    code: int | None = None,
    raw_code: str | None = None,
) -> HmsAlert:
    """Decode a Bambu Lab HMS alert from MQTT ``(attr, code)`` ints or 16-hex string."""
    if raw_code is not None:
        hex16 = re.sub(r"[^0-9a-fA-F]", "", raw_code).upper()
        if len(hex16) != 16:
            return HmsAlert(
                code=raw_code.strip() or "UNKNOWN",
                module="unknown",
                severity=Severity.WARN,
                message=f"Unrecognized HMS code format: {raw_code}",
            )
    elif attr is not None and code is not None:
        hex16 = f"{attr & 0xFFFFFFFF:08X}{code & 0xFFFFFFFF:08X}"
    else:
        return HmsAlert(
            code="UNKNOWN",
            module="unknown",
            severity=Severity.WARN,
            message="Incomplete HMS payload",
        )

    g1, g2, g3, g4 = hex16[0:4], hex16[4:8], hex16[8:12], hex16[12:16]
    canonical = f"{g1}_{g2}_{g3}_{g4}"
    module = _HMS_MODULE_PREFIXES.get(g1[:2], "system")

    if g3 == "0001":
        severity = Severity.CRITICAL
    elif g3 == "0002":
        severity = Severity.WARN
    elif g3 == "0003":
        severity = Severity.INFO
    else:
        severity = Severity.WARN

    message = _HMS_KNOWN_MESSAGES.get(
        canonical,
        f"Bambu HMS alert {canonical} (module={module}, level={g3})",
    )
    return HmsAlert(code=canonical, module=module, severity=severity, message=message)


def parse_hms_alerts(raw_hms: Any) -> list[HmsAlert]:
    """Parse the MQTT ``print.hms`` list into decoded ``HmsAlert`` models."""
    if not isinstance(raw_hms, list):
        return []
    alerts: list[HmsAlert] = []
    for item in raw_hms:
        if isinstance(item, Mapping):
            attr_val = item.get("attr")
            code_val = item.get("code")
            if isinstance(attr_val, int) and isinstance(code_val, int):
                alerts.append(decode_hms_code(attr=attr_val, code=code_val))
            elif isinstance(code_val, str):
                alerts.append(decode_hms_code(raw_code=code_val))
        elif isinstance(item, str):
            alerts.append(decode_hms_code(raw_code=item))
    return alerts


_TRAY_IDENTITY_FIELDS: Final[tuple[str, ...]] = (
    "tray_sub_brands",
    "tag_uid",
    "tray_color",
    "tray_info_idx",
    "drying_temp",
    "drying_time",
    "nozzle_temp_min",
    "nozzle_temp_max",
)


def _merge_dict_list_by_key(
    base_list: list[Any],
    delta_list: list[Any],
    key: str,
    *,
    is_tray_list: bool = False,
) -> list[Any]:
    merged: list[Any] = [dict(item) if isinstance(item, dict) else item for item in base_list]
    index_by_key: dict[str, int] = {}
    for idx, item in enumerate(merged):
        if isinstance(item, dict) and key in item:
            index_by_key[str(item[key])] = idx

    for delta_item in delta_list:
        if isinstance(delta_item, dict) and key in delta_item:
            k_str = str(delta_item[key])
            if k_str in index_by_key:
                target_idx = index_by_key[k_str]
                existing = merged[target_idx]
                if isinstance(existing, dict):
                    if is_tray_list:
                        # Empty-slot delta containing ONLY {"id": ...} clears the entire slot
                        if set(delta_item.keys()) == {key}:
                            merged[target_idx] = {key: delta_item[key]}
                            continue
                        # If tray_type changed (including to ""), wipe stale spool identity fields
                        if "tray_type" in delta_item and str(
                            delta_item.get("tray_type") or ""
                        ) != str(existing.get("tray_type") or ""):
                            cleaned = {
                                k: v
                                for k, v in existing.items()
                                if k not in _TRAY_IDENTITY_FIELDS
                            }
                            merged[target_idx] = deep_merge_bambu_state(cleaned, delta_item)
                            continue
                    merged[target_idx] = deep_merge_bambu_state(existing, delta_item)
                else:
                    merged[target_idx] = dict(delta_item)
            else:
                index_by_key[k_str] = len(merged)
                merged.append(dict(delta_item))
        else:
            merged.append(delta_item)
    return merged


def deep_merge_bambu_state(
    base: Mapping[str, Any],
    delta: Mapping[str, Any],
) -> dict[str, Any]:
    """Deeply merge a Bambu MQTT delta report into the cached ``pushall`` state."""
    result: dict[str, Any] = dict(base)
    for key, val in delta.items():
        existing = result.get(key)
        if isinstance(existing, dict) and isinstance(val, Mapping):
            result[key] = deep_merge_bambu_state(existing, val)
        elif isinstance(existing, list) and isinstance(val, list):
            if key == "tray":
                result[key] = _merge_dict_list_by_key(existing, val, "id", is_tray_list=True)
            elif key == "ams":
                result[key] = _merge_dict_list_by_key(existing, val, "id")
            elif key == "lights_report":
                result[key] = _merge_dict_list_by_key(existing, val, "node")
            else:
                # Lists like hms or stg represent current full snapshots in Bambu reports
                result[key] = list(val)
        else:
            result[key] = val
    return result


def _as_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_opt_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _as_opt_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _normalize_bambu_color(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().lstrip("#")
    if re.fullmatch(r"[0-9a-fA-F]{8}", cleaned):
        return f"#{cleaned[:6].upper()}"
    if re.fullmatch(r"[0-9a-fA-F]{6}", cleaned):
        return f"#{cleaned.upper()}"
    return None


def _parse_ams_trays(ams_unit: Mapping[str, Any], ams_id: int) -> list[AmsTrayInfo]:
    raw_trays = ams_unit.get("tray")
    if not isinstance(raw_trays, list):
        return []

    trays: list[AmsTrayInfo] = []
    for raw in raw_trays:
        if not isinstance(raw, Mapping):
            continue
        tray_id = _as_opt_int(raw.get("id"))
        if tray_id is None or not (0 <= tray_id <= 3):
            continue
        material_type = str(raw.get("tray_type") or "").strip()
        sub_brands = str(raw.get("tray_sub_brands") or "").strip()
        color_hex = _normalize_bambu_color(raw.get("tray_color"))
        tag_uid_raw = str(raw.get("tag_uid") or "").strip()
        tag_uid = tag_uid_raw if tag_uid_raw and set(tag_uid_raw) != {"0"} else None
        remain_raw = _as_opt_int(raw.get("remain"))
        remain_pct = remain_raw if (remain_raw is not None and 0 <= remain_raw <= 100) else None

        # Explicit boolean present field if provided; otherwise infer conservatively.
        # Note: a loaded non-RFID spool may report remain >= 0 or tray_info_idx / color
        # without tray_type -> present=True & is_unknown_material()=True (fail-closed!).
        if isinstance(raw.get("present"), bool):
            present = bool(raw["present"])
        else:
            tray_info_idx = str(raw.get("tray_info_idx") or "").strip()
            has_presence_signal = bool(
                material_type
                or sub_brands
                or color_hex
                or tag_uid
                or tray_info_idx
                or (remain_pct is not None and remain_pct > 0)
            )
            present = has_presence_signal

        trays.append(
            AmsTrayInfo(
                ams_id=ams_id,
                slot=tray_id + 1,
                tray_id=tray_id,
                present=present,
                material_type=material_type,
                tray_sub_brands=sub_brands,
                color_hex=color_hex,
                remain_pct=remain_pct,
                nozzle_temp_min_c=_as_opt_int(raw.get("nozzle_temp_min")),
                nozzle_temp_max_c=_as_opt_int(raw.get("nozzle_temp_max")),
                drying_temp_c=_as_opt_float(raw.get("drying_temp")),
                drying_time_h=_as_opt_float(raw.get("drying_time")),
                tag_uid=tag_uid,
            )
        )

    trays.sort(key=lambda t: t.slot)
    return trays


def parse_p2s_telemetry_payload(
    payload: Mapping[str, Any],
    *,
    mode: PrinterConnectionMode = PrinterConnectionMode.PHASE1_LAN_DEV,
    online: bool = True,
    has_external_24v_adapter: bool = False,
) -> PrinterTelemetrySnapshot:
    """Normalize a merged Bambu P2S MQTT state dict into ``PrinterTelemetrySnapshot``."""
    p_obj = payload.get("print")
    data: Mapping[str, Any] = p_obj if isinstance(p_obj, Mapping) else payload

    if not online:
        run_state = PrinterRunState.OFFLINE
    else:
        raw_state = str(data.get("gcode_state") or "UNKNOWN").strip().upper()
        try:
            run_state = PrinterRunState(raw_state)
        except ValueError:
            run_state = PrinterRunState.UNKNOWN

    nozzle_diam = _as_float(data.get("nozzle_diameter"), default=NOZZLE_DIAMETER_MM)
    if nozzle_diam <= 0.0:
        nozzle_diam = NOZZLE_DIAMETER_MM

    chamber_light_on: bool | None = None
    lights = data.get("lights_report")
    if isinstance(lights, list):
        for light in lights:
            if isinstance(light, Mapping) and light.get("node") == "chamber_light":
                mode_val = str(light.get("mode") or "").lower()
                if mode_val in {"on", "flashing"}:
                    chamber_light_on = True
                elif mode_val == "off":
                    chamber_light_on = False

    ams_humidity_pct: int | None = None
    ams_humidity_level: int | None = None
    ams_temp_c: float | None = None
    ams_dry_time_min = 0
    ams_trays: list[AmsTrayInfo] = []

    ams_root = data.get("ams")
    if isinstance(ams_root, Mapping):
        ams_units = ams_root.get("ams")
        if isinstance(ams_units, list) and ams_units:
            unit0 = ams_units[0]
            if isinstance(unit0, Mapping):
                ams_id = _as_int(unit0.get("id"), default=0)
                hum_raw = _as_opt_int(unit0.get("humidity_raw"))
                if hum_raw is not None and 0 <= hum_raw <= 100:
                    ams_humidity_pct = hum_raw
                hum_lvl = _as_opt_int(unit0.get("humidity"))
                if hum_lvl is not None and 0 <= hum_lvl <= 5:
                    ams_humidity_level = hum_lvl
                ams_temp_c = _as_opt_float(unit0.get("temp"))
                ams_dry_time_min = max(0, _as_int(unit0.get("dry_time"), default=0))
                ams_trays = _parse_ams_trays(unit0, ams_id)

    plate_raw = data.get("plate_type") or data.get("bed_type")
    plate_type = str(plate_raw).strip() if plate_raw else None

    job_raw = data.get("subtask_name") or data.get("gcode_file")
    active_job = str(job_raw).strip() if job_raw else None

    fw_raw = data.get("firmware_version") or data.get("ota_ver")
    firmware_version = str(fw_raw).strip() if fw_raw else None

    progress_pct = min(100, max(0, _as_int(data.get("mc_percent"), default=0)))

    return PrinterTelemetrySnapshot(
        captured_at=utc_now(),
        mode=mode,
        online=online,
        printer_model=PRINTER_MODEL,
        firmware_version=firmware_version,
        state=run_state,
        nozzle_diameter_mm=nozzle_diam,
        nozzle_temp_c=_as_float(data.get("nozzle_temper"), default=0.0),
        nozzle_target_c=_as_float(data.get("nozzle_target_temper"), default=0.0),
        bed_temp_c=_as_float(data.get("bed_temper"), default=0.0),
        bed_target_c=_as_float(data.get("bed_target_temper"), default=0.0),
        chamber_temp_c=_as_opt_float(data.get("chamber_temper")),
        plate_type=plate_type,
        chamber_light_on=chamber_light_on,
        active_job_name=active_job,
        progress_pct=progress_pct,
        layer_num=max(0, _as_int(data.get("layer_num"), default=0)),
        total_layer_num=max(0, _as_int(data.get("total_layer_num"), default=0)),
        remaining_time_min=max(0, _as_int(data.get("mc_remaining_time"), default=0)),
        ams_humidity_pct=ams_humidity_pct,
        ams_humidity_level=ams_humidity_level,
        ams_temp_c=ams_temp_c,
        ams_dry_time_remaining_min=ams_dry_time_min,
        ams_trays=ams_trays,
        hms_alerts=parse_hms_alerts(data.get("hms")),
        has_external_24v_adapter=has_external_24v_adapter,
    )


def _create_bambu_tls_context() -> ssl.SSLContext:
    """Create a TLS client context for Bambu LAN self-signed certs on trusted local LAN."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


class ImplicitFTP_TLS(ftplib.FTP_TLS):
    """Python 3.12 implicit-TLS FTPS (``:990``) client with data-channel TLS session reuse.

    Two critical Python 3.12 ``ftplib.FTP_TLS`` fixes for Bambu Lab printers:
    1. Wraps the control socket in TLS inside ``connect()`` *before* reading the
       initial 220 welcome banner (implicit TLS; prevents sending illegal ``AUTH TLS``).
    2. Overrides ``ntransfercmd()`` to call ``ftplib.FTP.ntransfercmd`` directly
       (avoiding ``FTP_TLS`` double-wrapping!) and wraps the data socket ONCE with
       ``session=getattr(self.sock, "session", None)``.
    """

    _prot_p: bool

    def __init__(
        self,
        host: str = "",
        user: str = "",
        passwd: str = "",
        acct: str = "",
        *,
        context: ssl.SSLContext | None = None,
        timeout: float = 15.0,
    ) -> None:
        tls_ctx = context if context is not None else _create_bambu_tls_context()
        super().__init__(
            host=host,
            user=user,
            passwd=passwd,
            acct=acct,
            context=tls_ctx,
            timeout=timeout,
        )

    def connect(
        self,
        host: str = "",
        port: int = 0,
        timeout: float = -999,
        source_address: tuple[str, int] | None = None,
    ) -> str:
        if host != "":
            self.host = host
        if port > 0:
            self.port = port
        elif self.port == ftplib.FTP_PORT:
            self.port = P2S_FTPS_PORT
        if timeout != -999:
            self.timeout = timeout
        if source_address is not None:
            self.source_address = source_address

        raw_sock = socket.create_connection(
            (self.host, self.port),
            self.timeout,
            source_address=self.source_address,
        )
        self.af = raw_sock.family
        self.sock = self.context.wrap_socket(raw_sock, server_hostname=self.host)
        self.file = self.sock.makefile("r", encoding=self.encoding)
        self.welcome = self.getresp()
        return self.welcome

    def ntransfercmd(
        self,
        cmd: str,
        rest: int | str | None = None,
    ) -> tuple[socket.socket, int | None]:
        # Call base FTP.ntransfercmd (NOT super().ntransfercmd!) to avoid double-wrapping TLS
        conn, size = ftplib.FTP.ntransfercmd(self, cmd, rest)
        if getattr(self, "_prot_p", False):
            session = getattr(self.sock, "session", None)
            conn = self.context.wrap_socket(
                conn,
                server_hostname=self.host,
                session=session,
            )
        return conn, size

    def storbinary(
        self,
        cmd: str,
        fp: Any,
        blocksize: int = 8192,
        callback: Callable[[bytes], object] | None = None,
        rest: int | str | None = None,
    ) -> str:
        self.voidcmd("TYPE I")
        with self.transfercmd(cmd, rest) as conn:
            while buf := fp.read(blocksize):
                conn.sendall(buf)
                if callback is not None:
                    callback(buf)
            if isinstance(conn, ssl.SSLSocket):
                # Bambu embedded FTPS often closes data channel without TLS close_notify
                with contextlib.suppress(ssl.SSLError, TimeoutError, OSError):
                    conn.unwrap()
        return self.voidresp()

    def retrlines(
        self,
        cmd: str,
        callback: Callable[[str], object] | None = None,
    ) -> str:
        cb: Callable[[str], object] = callback if callback is not None else print
        self.sendcmd("TYPE A")
        with self.transfercmd(cmd) as conn, conn.makefile("r", encoding=self.encoding) as fp:
            while True:
                line = fp.readline(self.maxline + 1)
                if len(line) > self.maxline:
                    raise ftplib.Error(f"got more than {self.maxline} bytes")
                if not line:
                    break
                if line.endswith("\r\n"):
                    line = line[:-2]
                elif line.endswith("\n"):
                    line = line[:-1]
                cb(line)
            if isinstance(conn, ssl.SSLSocket):
                with contextlib.suppress(ssl.SSLError, TimeoutError, OSError):
                    conn.unwrap()
        return self.voidresp()

    def retrbinary(
        self,
        cmd: str,
        callback: Callable[[bytes], object],
        blocksize: int = 8192,
        rest: int | str | None = None,
    ) -> str:
        self.voidcmd("TYPE I")
        with self.transfercmd(cmd, rest) as conn:
            while data := conn.recv(blocksize):
                callback(data)
            if isinstance(conn, ssl.SSLSocket):
                with contextlib.suppress(ssl.SSLError, TimeoutError, OSError):
                    conn.unwrap()
        return self.voidresp()


def probe_emmc_upload_dir(
    ftp: ftplib.FTP,
    candidates: Sequence[str] = _EMMC_PROBE_CANDIDATES,
) -> tuple[str, str]:
    """Safely probe P2S internal eMMC directories (``/cache``, ``/model``, ``/``).

    Returns ``(remote_dir, project_file_uri_prefix)``.
    """
    for remote_dir in candidates:
        stripped = remote_dir.strip("/")
        norm_dir = "/" if not stripped else f"/{stripped}"
        try:
            ftp.cwd(norm_dir)
            # Confirm directory listing succeeds without 550 error
            ftp.nlst()
            uri_prefix = "ftp:///" if norm_dir == "/" else f"ftp://{norm_dir}/"
            return norm_dir, uri_prefix
        except ftplib.error_perm:
            continue
    return "/", "ftp:///"


def default_p2s_ams_trays() -> list[AmsTrayInfo]:
    """Default 4-slot AMS 2 Pro loadout matching ``workshop/printer-calibration.json``."""
    return [
        AmsTrayInfo(
            ams_id=0,
            slot=1,
            tray_id=0,
            present=True,
            material_type="PLA",
            tray_sub_brands="PLA Basic",
            color_hex="#F4D03F",
            remain_pct=85,
            nozzle_temp_min_c=190,
            nozzle_temp_max_c=230,
            drying_temp_c=45.0,
            drying_time_h=8.0,
            tag_uid="MOCK_PLA_YELLOW_01",
        ),
        AmsTrayInfo(
            ams_id=0,
            slot=2,
            tray_id=1,
            present=True,
            material_type="PLA",
            tray_sub_brands="PLA Basic",
            color_hex="#F8F9FA",
            remain_pct=92,
            nozzle_temp_min_c=190,
            nozzle_temp_max_c=230,
            drying_temp_c=45.0,
            drying_time_h=8.0,
            tag_uid="MOCK_PLA_WHITE_02",
        ),
        AmsTrayInfo(
            ams_id=0,
            slot=3,
            tray_id=2,
            present=True,
            material_type="PLA",
            tray_sub_brands="PLA Basic",
            color_hex="#DC2626",
            remain_pct=78,
            nozzle_temp_min_c=190,
            nozzle_temp_max_c=230,
            drying_temp_c=45.0,
            drying_time_h=8.0,
            tag_uid="MOCK_PLA_RED_03",
        ),
        AmsTrayInfo(
            ams_id=0,
            slot=4,
            tray_id=3,
            present=True,
            material_type="PETG-CF",
            tray_sub_brands="PETG-CF",
            color_hex="#1F2937",
            remain_pct=95,
            nozzle_temp_min_c=240,
            nozzle_temp_max_c=270,
            drying_temp_c=65.0,
            drying_time_h=8.0,
            tag_uid="MOCK_PETG_CF_BLACK_04",
        ),
    ]


class PrinterAdapter(ABC):
    """Abstract interface for Bambu Lab P2S + AMS 2 Pro telemetry and safety-gated actuation."""

    @abstractmethod
    def connect(self) -> None:
        """Establish telemetry connection to the printer."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close any active network connections cleanly."""

    @abstractmethod
    def get_telemetry(self) -> PrinterTelemetrySnapshot:
        """Return the latest normalized telemetry snapshot."""

    def get_ams_trays(self) -> list[AmsTrayInfo]:
        """Return current AMS 2 Pro slot states."""
        return list(self.get_telemetry().ams_trays)

    def get_hms_alerts(self) -> list[HmsAlert]:
        """Return current decoded HMS alerts."""
        return list(self.get_telemetry().hms_alerts)

    @abstractmethod
    def list_files(self, remote_dir: str | None = None) -> list[str]:
        """List files stored on the printer's internal eMMC."""

    @abstractmethod
    def upload_plate(self, local_plate_path: Path, remote_filename: str | None = None) -> str:
        """Upload a ``plate.gcode.3mf`` file and return its printer-side URI."""

    @abstractmethod
    def start_print(
        self,
        staged_ticket: StagedPrintTicket,
        plate_path: Path,
        checklist_ack: PrintChecklistAck,
        *,
        use_ams: bool = True,
        ams_mapping: list[int] | None = None,
        raise_on_block: bool = False,
    ) -> SafetyGateResult:
        """Verify Pre-Flight safety gate, upload plate, and start the print job."""

    @abstractmethod
    def pause_print(self) -> bool:
        """Pause the currently running print (safe reversible intervention)."""

    @abstractmethod
    def start_ams_drying(
        self,
        temp_c: float,
        duration_h: float,
        *,
        human_pla_removed_confirmed: bool = False,
        rotate_tray: bool = False,
        ams_id: int = 0,
        raise_on_block: bool = False,
    ) -> SafetyGateResult:
        """Verify AMS 2 Pro safety interlocks and start filament drying."""

    @abstractmethod
    def stop_ams_drying(self, ams_id: int = 0) -> bool:
        """Stop an active AMS 2 Pro drying cycle."""

    @abstractmethod
    def set_chamber_light(self, on: bool) -> bool:
        """Turn the P2S chamber LED light ON or OFF."""

    @abstractmethod
    def capture_bed_snapshot(self, output_path: Path) -> Path:
        """Capture a single bed camera frame to ``output_path``."""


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

    def start_print(
        self,
        staged_ticket: StagedPrintTicket,
        plate_path: Path,
        checklist_ack: PrintChecklistAck,
        *,
        use_ams: bool = True,
        ams_mapping: list[int] | None = None,
        raise_on_block: bool = False,
    ) -> SafetyGateResult:
        telemetry = self.get_telemetry()
        # Read bytes once to eliminate any TOCTOU swap between SHA-256 verification and upload
        plate_bytes = plate_path.read_bytes() if plate_path.is_file() else None
        gate = verify_print_execution(
            staged_ticket,
            plate_path,
            checklist_ack,
            telemetry,
            plate_bytes=plate_bytes,
        )
        if not gate.allowed:
            if raise_on_block:
                raise PrintGuardError(gate.reasons)
            return gate

        assert plate_bytes is not None
        remote_name = f"{staged_ticket.project_id}_{staged_ticket.iteration}_{plate_path.name}"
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
        return gate

    def pause_print(self) -> bool:
        self._publish(self.build_pause_command())
        return True

    def start_ams_drying(
        self,
        temp_c: float,
        duration_h: float,
        *,
        human_pla_removed_confirmed: bool = False,
        rotate_tray: bool = False,
        ams_id: int = 0,
        raise_on_block: bool = False,
    ) -> SafetyGateResult:
        telemetry = self.get_telemetry()
        effective_state = (
            PrinterRunState.OFFLINE if not telemetry.online else telemetry.state
        )
        gate = validate_ams_drying(
            temp_c=temp_c,
            duration_h=duration_h,
            trays=telemetry.ams_trays,
            human_pla_removed_confirmed=human_pla_removed_confirmed,
            has_external_24v_adapter=telemetry.has_external_24v_adapter,
            printer_state=effective_state,
            rotate_tray=rotate_tray,
        )
        if not gate.allowed:
            if raise_on_block:
                raise PrintGuardError(gate.reasons)
            return gate

        cmd = self.build_ams_drying_command(
            temp_c=temp_c,
            duration_h=duration_h,
            mode=1,
            rotate_tray=rotate_tray,
            ams_id=ams_id,
        )
        self._publish(cmd)
        return gate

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

            rtsp_url = f"rtsps://bblp:{creds.access_code}@{creds.ip}:{self._rtsps_port}/streaming/live/1"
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


class MockP2SAdapter(PrinterAdapter):
    """Full offline simulation of Bambu Lab P2S Combo (EU) + AMS 2 Pro.

    Initialized with 3x PLA Basic (Yellow, White, Red) + 1x PETG-CF (Black),
    0.4 mm hardened steel nozzle, Textured PEI plate, and ``has_external_24v_adapter=False``.
    Enforces the exact same ``verify_print_execution`` and ``validate_ams_drying``
    safety interlocks as the live LAN adapter.
    """

    def __init__(
        self,
        *,
        online: bool = True,
        state: PrinterRunState = PrinterRunState.IDLE,
        nozzle_diameter_mm: float = NOZZLE_DIAMETER_MM,
        plate_type: str = DEFAULT_PLATE_TYPE,
        has_external_24v_adapter: bool = False,
        ams_trays: list[AmsTrayInfo] | None = None,
        ams_humidity_pct: int = 24,
        ams_humidity_level: int = 2,
        ams_temp_c: float = 23.5,
    ) -> None:
        self._lock = threading.Lock()
        self._connected = online
        self._files: dict[str, bytes] = {}
        self._command_log: list[dict[str, Any]] = []
        effective_state = PrinterRunState.OFFLINE if not online else state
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
        )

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

    def get_telemetry(self) -> PrinterTelemetrySnapshot:
        with self._lock:
            return self._telemetry.model_copy(update={"captured_at": utc_now()})

    def set_state(self, state: PrinterRunState) -> None:
        with self._lock:
            self._telemetry = self._telemetry.model_copy(
                update={"state": state, "captured_at": utc_now()}
            )

    def set_temperatures(
        self,
        *,
        nozzle_temp_c: float,
        bed_temp_c: float,
        nozzle_target_c: float = 0.0,
        bed_target_c: float = 0.0,
    ) -> None:
        with self._lock:
            self._telemetry = self._telemetry.model_copy(
                update={
                    "nozzle_temp_c": nozzle_temp_c,
                    "bed_temp_c": bed_temp_c,
                    "nozzle_target_c": nozzle_target_c,
                    "bed_target_c": bed_target_c,
                    "captured_at": utc_now(),
                }
            )

    def set_nozzle_diameter(self, diameter_mm: float) -> None:
        with self._lock:
            self._telemetry = self._telemetry.model_copy(
                update={"nozzle_diameter_mm": diameter_mm, "captured_at": utc_now()}
            )

    def set_plate_type(self, plate_type: str | None) -> None:
        with self._lock:
            self._telemetry = self._telemetry.model_copy(
                update={"plate_type": plate_type, "captured_at": utc_now()}
            )

    def set_external_24v_adapter(self, installed: bool) -> None:
        with self._lock:
            self._telemetry = self._telemetry.model_copy(
                update={"has_external_24v_adapter": installed, "captured_at": utc_now()}
            )

    def set_ams_trays(self, trays: list[AmsTrayInfo]) -> None:
        with self._lock:
            self._telemetry = self._telemetry.model_copy(
                update={"ams_trays": list(trays), "captured_at": utc_now()}
            )

    def remove_pla_spools(self) -> None:
        """Simulate physically removing all PLA/TPU spools from the AMS 2 Pro."""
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

    def add_hms_alert(self, alert: HmsAlert) -> None:
        with self._lock:
            self._telemetry = self._telemetry.model_copy(
                update={
                    "hms_alerts": [*self._telemetry.hms_alerts, alert],
                    "captured_at": utc_now(),
                }
            )

    def clear_hms_alerts(self) -> None:
        with self._lock:
            self._telemetry = self._telemetry.model_copy(
                update={"hms_alerts": [], "captured_at": utc_now()}
            )

    def advance_print_progress(self, progress_pct: int, layer_num: int) -> None:
        with self._lock:
            clamped = min(100, max(0, progress_pct))
            new_state = PrinterRunState.FINISH if clamped == 100 else self._telemetry.state
            self._telemetry = self._telemetry.model_copy(
                update={
                    "progress_pct": clamped,
                    "layer_num": max(0, layer_num),
                    "state": new_state,
                    "captured_at": utc_now(),
                }
            )

    def list_files(self, remote_dir: str | None = None) -> list[str]:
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

    def start_print(
        self,
        staged_ticket: StagedPrintTicket,
        plate_path: Path,
        checklist_ack: PrintChecklistAck,
        *,
        use_ams: bool = True,
        ams_mapping: list[int] | None = None,
        raise_on_block: bool = False,
    ) -> SafetyGateResult:
        # Read plate bytes once before acquiring lock (zero TOCTOU, no disk I/O under lock)
        plate_bytes = plate_path.read_bytes() if plate_path.is_file() else None
        remote_name = f"{staged_ticket.project_id}_{staged_ticket.iteration}_{plate_path.name}"
        with self._lock:
            telemetry = self._telemetry.model_copy(update={"captured_at": utc_now()})
            gate = verify_print_execution(
                staged_ticket,
                plate_path,
                checklist_ack,
                telemetry,
                plate_bytes=plate_bytes,
            )
            if not gate.allowed:
                self._command_log.append(
                    {
                        "action": "start_print_blocked",
                        "ticket_id": staged_ticket.ticket_id,
                        "reasons": list(gate.reasons),
                    }
                )
            else:
                assert plate_bytes is not None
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
                        "active_job_name": staged_ticket.ticket_id,
                        "nozzle_target_c": nozzle_target,
                        "nozzle_temp_c": nozzle_target,
                        "bed_target_c": bed_target,
                        "bed_temp_c": bed_target,
                        "progress_pct": 1,
                        "layer_num": 1,
                        "total_layer_num": max(1, staged_ticket.estimated_time_s // 20),
                        "remaining_time_min": max(1, staged_ticket.estimated_time_s // 60),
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

        if not gate.allowed and raise_on_block:
            raise PrintGuardError(gate.reasons)
        return gate

    def pause_print(self) -> bool:
        with self._lock:
            if self._telemetry.state not in {PrinterRunState.RUNNING, PrinterRunState.PREPARE}:
                return False
            self._telemetry = self._telemetry.model_copy(
                update={"state": PrinterRunState.PAUSE, "captured_at": utc_now()}
            )
            self._command_log.append({"action": "pause_print"})
            return True

    def start_ams_drying(
        self,
        temp_c: float,
        duration_h: float,
        *,
        human_pla_removed_confirmed: bool = False,
        rotate_tray: bool = False,
        ams_id: int = 0,
        raise_on_block: bool = False,
    ) -> SafetyGateResult:
        with self._lock:
            telemetry = self._telemetry.model_copy(update={"captured_at": utc_now()})
            effective_state = (
                PrinterRunState.OFFLINE if not telemetry.online else telemetry.state
            )
            gate = validate_ams_drying(
                temp_c=temp_c,
                duration_h=duration_h,
                trays=telemetry.ams_trays,
                human_pla_removed_confirmed=human_pla_removed_confirmed,
                has_external_24v_adapter=telemetry.has_external_24v_adapter,
                printer_state=effective_state,
                rotate_tray=rotate_tray,
            )
            if not gate.allowed:
                self._command_log.append(
                    {
                        "action": "start_ams_drying_blocked",
                        "temp_c": temp_c,
                        "duration_h": duration_h,
                        "reasons": list(gate.reasons),
                    }
                )
            else:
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

        if not gate.allowed and raise_on_block:
            raise PrintGuardError(gate.reasons)
        return gate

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
            return True

    def capture_bed_snapshot(self, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        snap = self.get_telemetry()

        img = Image.new("RGB", (640, 360), color=(15, 17, 23))
        draw = ImageDraw.Draw(img)
        # Simulated Textured PEI build plate rectangle + front-left cutter keep-out
        draw.rectangle([120, 60, 520, 300], fill=(42, 46, 56), outline=(120, 130, 145), width=2)
        draw.rectangle([120, 260, 155, 300], fill=(120, 36, 36), outline=(220, 38, 38), width=2)
        draw.text(
            (20, 16),
            f"MOCK P2S BED SNAPSHOT | STATE: {snap.state.value}",
            fill=(240, 244, 248),
        )
        draw.text(
            (20, 320),
            f"Plate: {snap.plate_type} | Nozzle: {snap.nozzle_diameter_mm}mm | "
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
    "BambuP2SLanAdapter",
    "ImplicitFTP_TLS",
    "MockP2SAdapter",
    "PrinterAdapter",
    "decode_hms_code",
    "deep_merge_bambu_state",
    "default_p2s_ams_trays",
    "parse_hms_alerts",
    "parse_p2s_telemetry_payload",
    "probe_emmc_upload_dir",
    "redact_secrets",
]

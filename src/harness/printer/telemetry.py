"""Pure Bambu Lab P2S + AMS 2 Pro telemetry parsing, delta merge, HMS decode, and redaction.

Zero network, MQTT, FTPS, or ``PIL`` dependencies so lightweight callers and tests can
import telemetry helpers without pulling in transport or imaging libraries.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Final

from harness.config import PRINTER_MODEL
from harness.contracts import (
    AmsTrayInfo,
    HmsAlert,
    PrinterConnectionMode,
    PrinterRunState,
    PrinterTelemetrySnapshot,
    Severity,
    utc_now,
)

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

_URL_CREDS_RE: Final[re.Pattern[str]] = re.compile(
    r"((?:rtsps?|https?|ftps?|mqtts?)://[^:/@\s]+:)([^@\s]+)(@)",
    re.IGNORECASE,
)

_TRAY_IDENTITY_FIELDS: Final[tuple[str, ...]] = (
    "present",
    "remain",
    "tray_sub_brands",
    "tag_uid",
    "tray_color",
    "tray_info_idx",
    "drying_temp",
    "drying_time",
    "nozzle_temp_min",
    "nozzle_temp_max",
)


def _delta_has_tray_presence_signal(delta_item: Mapping[str, Any]) -> bool:
    """Return True if a tray delta implies a spool is now present in the slot."""
    if str(delta_item.get("tray_type") or "").strip():
        return True
    if str(delta_item.get("tray_sub_brands") or "").strip():
        return True
    if _normalize_bambu_color(delta_item.get("tray_color")) is not None:
        return True
    tag_raw = str(delta_item.get("tag_uid") or "").strip()
    if tag_raw and set(tag_raw) != {"0"}:
        return True
    if str(delta_item.get("tray_info_idx") or "").strip():
        return True
    remain = _as_opt_int(delta_item.get("remain"))
    return remain is not None and 0 < remain <= 100


def redact_secrets(text: str, *, secrets: Sequence[str] = ()) -> str:
    """Redact RTSPS/HTTP/FTPS/MQTTS URL passwords and supplied secret tokens from ``text``."""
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
                        # Clear sticky present=False when a delta reports new spool presence
                        if (
                            existing.get("present") is False
                            and "present" not in delta_item
                            and _delta_has_tray_presence_signal(delta_item)
                        ):
                            cleaned_presence = {
                                k: v for k, v in existing.items() if k != "present"
                            }
                            merged[target_idx] = deep_merge_bambu_state(
                                cleaned_presence, delta_item
                            )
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
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _as_opt_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _as_int(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed):
        return default
    return int(parsed)


def _as_opt_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return int(parsed)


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

        nozzle_min_raw = _as_opt_int(raw.get("nozzle_temp_min"))
        nozzle_min = (
            nozzle_min_raw if (nozzle_min_raw is not None and 0 <= nozzle_min_raw <= 350) else None
        )
        nozzle_max_raw = _as_opt_int(raw.get("nozzle_temp_max"))
        nozzle_max = (
            nozzle_max_raw if (nozzle_max_raw is not None and 0 <= nozzle_max_raw <= 350) else None
        )
        dry_temp_raw = _as_opt_float(raw.get("drying_temp"))
        dry_temp = (
            dry_temp_raw if (dry_temp_raw is not None and 0.0 <= dry_temp_raw <= 100.0) else None
        )
        dry_time_raw = _as_opt_float(raw.get("drying_time"))
        dry_time = (
            dry_time_raw if (dry_time_raw is not None and 0.0 <= dry_time_raw <= 48.0) else None
        )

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
                nozzle_temp_min_c=nozzle_min,
                nozzle_temp_max_c=nozzle_max,
                drying_temp_c=dry_temp,
                drying_time_h=dry_time,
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

    raw_nozzle = _as_opt_float(data.get("nozzle_diameter"))
    nozzle_diam: float | None = (
        raw_nozzle if (raw_nozzle is not None and raw_nozzle > 0.0) else None
    )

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
            parsed_units: list[tuple[int, Mapping[str, Any]]] = []
            for idx, unit in enumerate(ams_units):
                if not isinstance(unit, Mapping):
                    continue
                raw_id = _as_opt_int(unit.get("id"))
                unit_id = raw_id if (raw_id is not None and raw_id >= 0) else idx
                parsed_units.append((unit_id, unit))

            if parsed_units:
                primary_unit = next(
                    (unit for uid, unit in parsed_units if uid == 0),
                    parsed_units[0][1],
                )
                hum_raw = _as_opt_int(primary_unit.get("humidity_raw"))
                if hum_raw is not None and 0 <= hum_raw <= 100:
                    ams_humidity_pct = hum_raw
                hum_lvl = _as_opt_int(primary_unit.get("humidity"))
                if hum_lvl is not None and 0 <= hum_lvl <= 5:
                    ams_humidity_level = hum_lvl
                ams_temp_c = _as_opt_float(primary_unit.get("temp"))
                ams_dry_time_min = max(0, _as_int(primary_unit.get("dry_time"), default=0))

                for unit_id, unit in sorted(parsed_units, key=lambda pair: pair[0]):
                    ams_trays.extend(_parse_ams_trays(unit, unit_id))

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


__all__ = [
    "decode_hms_code",
    "deep_merge_bambu_state",
    "parse_hms_alerts",
    "parse_p2s_telemetry_payload",
    "redact_secrets",
]

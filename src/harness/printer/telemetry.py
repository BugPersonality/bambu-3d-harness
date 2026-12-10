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
    # Heatbed fatal thermal (0300_0100_0001_*)
    "0300_0100_0001_0001": "Heatbed temperature abnormal / heater short circuit",
    "0300_0100_0001_0002": "Heatbed temperature sensor open circuit",
    "0300_0100_0001_0003": "Heatbed over-temperature protection triggered",
    "0300_0100_0001_0006": "Heatbed thermistor short circuit",
    "0300_0100_0001_0007": "Heatbed thermistor open circuit",
    "0300_0100_0001_0008": "Heatbed heating abnormality detected",
    # Hotend/nozzle fatal thermal (0300_0200_0001_*)
    "0300_0200_0001_0001": "Nozzle temperature abnormal / thermal runaway protection",
    "0300_0200_0001_0002": "Nozzle temperature sensor open circuit",
    "0300_0200_0001_0003": "Nozzle over-temperature protection triggered",
    "0300_0200_0001_0006": "Nozzle thermistor short circuit",
    "0300_0200_0001_0007": "Nozzle thermistor open circuit",
    "0300_0200_0001_0008": "Nozzle heating abnormality detected",
    "0300_0200_0001_0009": "Hotend not properly seated or quick-swap latch open",
    # Legacy onboard AI codes preserved for backward compatibility
    "0300_1200_0002_0001": "Onboard AI detected possible spaghetti or build plate defect",
    "0300_1300_0002_0001": "Onboard AI detected nozzle clumping or foreign object on bed",
    # AP / Mainboard
    "0500_0300_0001_0002": "Mainboard to toolhead communication timeout",
    # AMS 2 Pro slot, buffer, cutter & motor faults (0700_*)
    "0700_0100_0001_0001": "AMS assist motor hardware fault",
    "0700_0100_0002_0001": "AMS assist motor fault — inspect spool and PTFE path",
    "0700_2000_0002_0001": "AMS Slot 1 filament has run out",
    "0700_2000_0002_0002": "AMS Slot 1 is empty",
    "0700_2000_0002_0003": "AMS Slot 1 filament broken inside AMS",
    "0700_2000_0002_0004": "AMS Slot 1 filament broken inside toolhead",
    "0700_2000_0002_0009": "AMS Slot 1 failed to extrude filament (clog or slip)",
    "0700_4000_0002_0001": "AMS filament buffer signal lost",
    "0700_4000_0002_0003": "AMS Hub communication abnormal",
    "0700_4000_0002_0004": "AMS filament buffer spring or spool tangle abnormal",
    "0700_4500_0002_0001": "Toolhead filament cutter sensor fault",
    "0700_4500_0002_0003": "Toolhead filament cutter handle not released",
    "0700_8010_0001_0002": "AMS assist motor overloaded — check spool tangle or PTFE bend",
    "0700_8010_0002_0001": "AMS failed to pull back filament",
    # XCAM / P2S NPU AI & Live View Camera (0C00_*)
    "0C00_0100_0002_0001": "Chamber camera / AI visibility low (verify chamber LED is ON)",
    "0C00_0100_0002_0008": (
        "Failed to get image from Live View Camera (onboard AI temporarily disabled)"
    ),
    "0C00_0300_0002_000C": "Build plate localization marker not detected (check plate alignment)",
    "0C00_0300_0002_000E": "Onboard AI detected nozzle covered with clogged/clumped material",
    "0C00_0300_0002_001C": "Onboard AI detected potential hotend clumping / blob",
    "0C00_0300_0003_0008": "Onboard AI detected possible spaghetti defects (verify camera frame)",
}

PRINT_ERROR_KNOWN_MESSAGES: Final[dict[str, str]] = {
    "0300_400C": "Printing was cancelled by user",
    "0300_4015": "Nozzle clumping detection / nozzle offset calibration failed",
    "0500_4003": "Print file parsing error (corrupt .gcode.3mf or eMMC transfer)",
}

USER_CANCEL_PRINT_ERROR_CODE: Final[str] = "0300_400C"
SPAGHETTI_HMS_CODES: Final[frozenset[str]] = frozenset(
    {"0C00_0300_0003_0008", "0300_1200_0002_0001"}
)
CLUMPING_HMS_CODES: Final[frozenset[str]] = frozenset(
    {"0C00_0300_0002_001C", "0C00_0300_0002_000E", "0300_1300_0002_0001"}
)
CAMERA_DEGRADED_HMS_CODES: Final[frozenset[str]] = frozenset(
    {"0C00_0100_0002_0008", "0C00_0100_0002_0001"}
)
PLATE_MARKER_HMS_CODES: Final[frozenset[str]] = frozenset({"0C00_0300_0002_000C"})

CURRENT_STAGE_LABELS: Final[dict[int, str]] = {
    -1: "Idle",
    0: "Printing",
    1: "Auto bed leveling",
    2: "Preheating heatbed",
    3: "Vibration compensation",
    4: "Changing filament",
    5: "M400 pause",
    6: "Paused (filament runout)",
    7: "Heating hotend",
    8: "Calibrating extrusion",
    9: "Scanning bed surface",
    10: "Inspecting first layer",
    11: "Identifying build plate",
    12: "Calibrating Micro Lidar",
    13: "Homing toolhead",
    14: "Cleaning nozzle tip",
    15: "Checking extruder temperature",
    16: "Paused by user",
    17: "Paused (front cover falling)",
    18: "Calibrating Micro Lidar",
    19: "Calibrating extrusion flow",
    20: "Paused (nozzle temperature malfunction)",
    21: "Paused (heatbed temperature malfunction)",
    22: "Filament unloading",
    23: "Paused (skipped step)",
    24: "Filament loading",
    25: "Calibrating motor noise",
    26: "Paused (AMS lost)",
    27: "Paused (low fan speed)",
    28: "Paused (chamber temperature error)",
    29: "Cooling chamber",
    30: "Paused by G-code",
    31: "Motor noise showoff",
    32: "Paused (nozzle filament covered)",
    33: "Paused (cutter error)",
    34: "Paused (first layer error)",
    35: "Paused (nozzle clog)",
    49: "Preparing",
    255: "Idle",
}

PREP_MASK_STAGE_CODES: Final[frozenset[int]] = frozenset(
    {1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18, 19, 22, 24, 25, 29, 31, 49}
)
USER_PAUSE_STAGE_CODES: Final[frozenset[int]] = frozenset({5, 16, 30})
FAULT_STAGE_CODES: Final[frozenset[int]] = frozenset(
    {6, 17, 20, 21, 23, 26, 27, 28, 32, 33, 34, 35}
)

_AMS_SLOT_FAULT_MESSAGES: Final[dict[str, str]] = {
    "0001": "filament has run out",
    "0002": "is empty",
    "0003": "filament broken inside AMS",
    "0004": "filament broken inside toolhead",
    "0009": "failed to extrude filament (clog or slip)",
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
    "tray_uuid",
    "tray_color",
    "tray_info_idx",
    "drying_temp",
    "drying_time",
    "nozzle_temp_min",
    "nozzle_temp_max",
)

_PLATE_TYPE_ALIASES: Final[dict[str, str]] = {
    "textured_plate": "textured_pei",
    "textured_pei": "textured_pei",
    "textured_pei_plate": "textured_pei",
    "pei_textured": "textured_pei",
    "hot_plate": "smooth_pei",
    "smooth_pei": "smooth_pei",
    "smooth_pei_plate": "smooth_pei",
    "high_temp": "smooth_pei",
    "high_temp_plate": "smooth_pei",
    "high_temp_pei": "smooth_pei",
    "eng_plate": "engineering_plate",
    "engineering": "engineering_plate",
    "engineering_plate": "engineering_plate",
    "cool_plate": "cool_plate",
    "cool": "cool_plate",
    "supertack": "cool_plate",
    "supertack_plate": "cool_plate",
}


def normalize_plate_type(raw: str | None) -> str:
    """Normalize Bambu MQTT / Studio plate aliases to canonical harness names.

    Returns ``""`` for unset / ``"auto"`` / ``"none"`` / ``"unknown"`` values.
    """
    if not raw:
        return ""
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(raw).strip().lower()).strip("_")
    if not cleaned or cleaned in {"auto", "none", "unknown"}:
        return ""
    direct = _PLATE_TYPE_ALIASES.get(cleaned)
    if direct is not None:
        return direct
    stripped = re.sub(r"_plate$", "", cleaned)
    return _PLATE_TYPE_ALIASES.get(stripped, stripped)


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
    uuid_raw = str(delta_item.get("tray_uuid") or "").strip()
    if uuid_raw and set(uuid_raw) != {"0"}:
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


def get_stage_label(stage_code: int | None) -> str | None:
    """Map Bambu MQTT ``stg_cur`` integer stage ID to a plain-language stage label."""
    if stage_code is None:
        return None
    return CURRENT_STAGE_LABELS.get(stage_code, f"Stage {stage_code}")


def decode_print_error(raw: Any) -> tuple[str | None, str | None]:
    """Decode MQTT ``print_error`` (uint32 int or 8-hex string) to ``(XXXX_XXXX, message)``."""
    if raw is None or isinstance(raw, bool):
        return None, None
    hex8: str | None = None
    if isinstance(raw, int):
        if raw == 0:
            return None, None
        hex8 = f"{raw & 0xFFFFFFFF:08X}"
    elif isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned or cleaned == "0":
            return None, None
        if cleaned.lower().startswith("0x"):
            cleaned = cleaned[2:]
        if cleaned.isdigit() and "_" not in raw and "-" not in raw:
            val = int(cleaned)
            if val == 0:
                return None, None
            hex8 = f"{val & 0xFFFFFFFF:08X}"
        else:
            stripped = re.sub(r"[^0-9a-fA-F]", "", cleaned).upper()
            if not stripped or set(stripped) == {"0"}:
                return None, None
            if len(stripped) <= 8:
                hex8 = stripped.zfill(8)
    if hex8 is None:
        return None, None
    canonical = f"{hex8[0:4]}_{hex8[4:8]}"
    msg = PRINT_ERROR_KNOWN_MESSAGES.get(canonical, f"Bambu print error {canonical}")
    return canonical, msg


def _decode_hms_pattern_message(g1: str, g2: str, g3: str, g4: str) -> str | None:
    """Decode parameterized Bambu HMS code families (AMS slots, fatal thermal, motor)."""
    if g1 in {"0700", "0701", "0702", "0703"} and g2 in {"2000", "2100", "2200", "2300"}:
        ams_idx = int(g1[3])
        slot_num = int(g2[1], 16) + 1
        prefix = f"AMS Slot {slot_num}" if ams_idx == 0 else f"AMS {ams_idx + 1} Slot {slot_num}"
        fault = _AMS_SLOT_FAULT_MESSAGES.get(g4)
        if fault is not None:
            return f"{prefix} {fault}"
        return f"{prefix} filament fault ({g1}_{g2}_{g3}_{g4})"
    if g1 in {"0700", "0701", "0702", "0703"} and g2 == "8010":
        return "AMS assist motor overloaded — check spool tangle or PTFE bend"
    if g1 == "0300" and g2 == "0100" and g3 == "0001":
        return f"Heatbed fatal thermal/sensor fault ({g1}_{g2}_{g3}_{g4})"
    if g1 == "0300" and g2 == "0200" and g3 == "0001":
        return f"Nozzle/hotend fatal thermal/sensor fault ({g1}_{g2}_{g3}_{g4})"
    return None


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

    message = _HMS_KNOWN_MESSAGES.get(canonical)
    if message is None:
        message = _decode_hms_pattern_message(g1, g2, g3, g4)
    if message is None:
        message = f"Bambu HMS alert {canonical} (module={module}, level={g3})"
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
            if (
                key == "vt_tray"
                and "tray_type" in val
                and str(val.get("tray_type") or "") != str(existing.get("tray_type") or "")
            ):
                cleaned_vt = {k: v for k, v in existing.items() if k not in _TRAY_IDENTITY_FIELDS}
                result[key] = deep_merge_bambu_state(cleaned_vt, val)
            else:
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


def _parse_single_tray(
    raw: Mapping[str, Any],
    *,
    ams_id: int,
    forced_tray_id: int | None = None,
) -> AmsTrayInfo | None:
    if forced_tray_id is not None:
        tray_id = forced_tray_id
        slot = 254 if tray_id == 254 else tray_id + 1
    else:
        parsed_id = _as_opt_int(raw.get("id"))
        if parsed_id is None or not (0 <= parsed_id <= 3):
            return None
        tray_id = parsed_id
        slot = tray_id + 1

    material_type = str(raw.get("tray_type") or "").strip()
    sub_brands = str(raw.get("tray_sub_brands") or "").strip()
    color_hex = _normalize_bambu_color(raw.get("tray_color"))
    tag_uid_raw = str(raw.get("tag_uid") or "").strip()
    tag_uid = tag_uid_raw if tag_uid_raw and set(tag_uid_raw) != {"0"} else None
    tray_uuid_raw = str(raw.get("tray_uuid") or "").strip()
    tray_uuid = tray_uuid_raw if tray_uuid_raw and set(tray_uuid_raw) != {"0"} else None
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
            or tray_uuid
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

    return AmsTrayInfo(
        ams_id=ams_id,
        slot=slot,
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
        tray_uuid=tray_uuid,
    )


def _parse_ams_trays(ams_unit: Mapping[str, Any], ams_id: int) -> list[AmsTrayInfo]:
    raw_trays = ams_unit.get("tray")
    if not isinstance(raw_trays, list):
        return []

    trays: list[AmsTrayInfo] = []
    for raw in raw_trays:
        if not isinstance(raw, Mapping):
            continue
        parsed = _parse_single_tray(raw, ams_id=ams_id)
        if parsed is not None:
            trays.append(parsed)

    trays.sort(key=lambda t: t.slot)
    return trays


def _extract_nozzle_diameter_mm(data: Mapping[str, Any]) -> float | None:
    """Extract nozzle diameter (mm) from top-level or ``print.device.extruder.*``."""
    direct = _as_opt_float(data.get("nozzle_diameter"))
    if direct is not None and direct > 0.0:
        return direct

    device = data.get("device")
    if not isinstance(device, Mapping):
        return None

    def _from_entry(entry: Any) -> float | None:
        if not isinstance(entry, Mapping):
            return None
        for key in ("nozzle_diameter", "diameter"):
            val = _as_opt_float(entry.get(key))
            if val is not None and val > 0.0:
                return val
        return None

    for section_key in ("extruder", "nozzle"):
        section = device.get(section_key)
        if not isinstance(section, Mapping):
            continue
        found = _from_entry(section)
        if found is not None:
            return found
        found = _from_entry(section.get("nozzle"))
        if found is not None:
            return found
        info = section.get("info")
        if isinstance(info, Mapping):
            found = _from_entry(info)
            if found is not None:
                return found
        elif isinstance(info, list):
            ordered = sorted(
                (item for item in info if isinstance(item, Mapping)),
                key=lambda item: (0 if _as_opt_int(item.get("id")) == 0 else 1),
            )
            for item in ordered:
                found = _from_entry(item)
                if found is not None:
                    return found
                sub = _from_entry(item.get("nozzle"))
                if sub is not None:
                    return sub
    return None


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

    nozzle_diam: float | None = _extract_nozzle_diameter_mm(data)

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
    primary_ams_id: int | None = None
    ams_trays: list[AmsTrayInfo] = []
    vt_tray: AmsTrayInfo | None = None
    active_ams_tray: int | None = None

    ams_root = data.get("ams")
    if isinstance(ams_root, Mapping):
        raw_tray_now = _as_opt_int(ams_root.get("tray_now"))
        if raw_tray_now is not None and 0 <= raw_tray_now <= 255:
            active_ams_tray = raw_tray_now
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
                primary_ams_id, primary_unit = next(
                    ((uid, unit) for uid, unit in parsed_units if uid == 0),
                    parsed_units[0],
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

    raw_vt_tray = data.get("vt_tray")
    if isinstance(raw_vt_tray, Mapping):
        vt_tray = _parse_single_tray(raw_vt_tray, ams_id=255, forced_tray_id=254)

    stage_code = _as_opt_int(data.get("stg_cur"))
    stage_label = get_stage_label(stage_code)

    print_error_code, _ = decode_print_error(data.get("print_error"))

    raw_mc_err = data.get("mc_print_error_code")
    mc_print_error_code: str | None = None
    if raw_mc_err is not None and not isinstance(raw_mc_err, bool):
        mc_str = str(raw_mc_err).strip()
        if mc_str and mc_str != "0":
            mc_print_error_code = mc_str

    raw_spd = _as_opt_int(data.get("spd_lvl"))
    speed_level: int | None = raw_spd if (raw_spd is not None and 1 <= raw_spd <= 4) else None

    skipped_ids: set[int] = set()
    raw_s_obj = data.get("s_obj")
    if isinstance(raw_s_obj, list):
        for item in raw_s_obj:
            if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
                skipped_ids.add(item)
            elif isinstance(item, Mapping):
                oid = _as_opt_int(item.get("identify_id", item.get("id")))
                if oid is not None and oid >= 0:
                    skipped_ids.add(oid)
            elif isinstance(item, str):
                oid = _as_opt_int(item)
                if oid is not None and oid >= 0:
                    skipped_ids.add(oid)
    skipped_object_ids = sorted(skipped_ids)

    xcam_enabled: bool | None = None
    xcam_spaghetti_detector: bool | None = None
    xcam_first_layer_inspector: bool | None = None
    xcam_buildplate_marker_detector: bool | None = None
    xcam_print_halt: bool | None = None
    xcam_halt_sensitivity: str | None = None
    raw_xcam = data.get("xcam")
    if isinstance(raw_xcam, Mapping):
        if isinstance(raw_xcam.get("spaghetti_detector"), bool):
            xcam_spaghetti_detector = raw_xcam["spaghetti_detector"]
        if isinstance(raw_xcam.get("first_layer_inspector"), bool):
            xcam_first_layer_inspector = raw_xcam["first_layer_inspector"]
        if isinstance(raw_xcam.get("buildplate_marker_detector"), bool):
            xcam_buildplate_marker_detector = raw_xcam["buildplate_marker_detector"]
        if isinstance(raw_xcam.get("print_halt"), bool):
            xcam_print_halt = raw_xcam["print_halt"]
        raw_sens = raw_xcam.get("halt_print_sensitivity")
        if isinstance(raw_sens, str) and raw_sens.strip():
            xcam_halt_sensitivity = raw_sens.strip().lower()
        if isinstance(raw_xcam.get("enabled"), bool):
            xcam_enabled = raw_xcam["enabled"]
        else:
            detector_flags = [
                flag
                for flag in (
                    xcam_spaghetti_detector,
                    xcam_first_layer_inspector,
                    xcam_buildplate_marker_detector,
                )
                if flag is not None
            ]
            if detector_flags:
                xcam_enabled = any(detector_flags)

    plate_raw = data.get("plate_type") or data.get("bed_type")
    plate_norm = normalize_plate_type(str(plate_raw)) if plate_raw else ""
    plate_type = plate_norm or None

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
        primary_ams_id=primary_ams_id,
        ams_trays=ams_trays,
        vt_tray=vt_tray,
        hms_alerts=parse_hms_alerts(data.get("hms")),
        has_external_24v_adapter=has_external_24v_adapter,
        stage_code=stage_code,
        stage_label=stage_label,
        print_error_code=print_error_code,
        mc_print_error_code=mc_print_error_code,
        speed_level=speed_level,
        skipped_object_ids=skipped_object_ids,
        active_ams_tray=active_ams_tray,
        xcam_enabled=xcam_enabled,
        xcam_spaghetti_detector=xcam_spaghetti_detector,
        xcam_first_layer_inspector=xcam_first_layer_inspector,
        xcam_buildplate_marker_detector=xcam_buildplate_marker_detector,
        xcam_print_halt=xcam_print_halt,
        xcam_halt_sensitivity=xcam_halt_sensitivity,
    )


__all__ = [
    "CAMERA_DEGRADED_HMS_CODES",
    "CLUMPING_HMS_CODES",
    "CURRENT_STAGE_LABELS",
    "FAULT_STAGE_CODES",
    "PLATE_MARKER_HMS_CODES",
    "PREP_MASK_STAGE_CODES",
    "PRINT_ERROR_KNOWN_MESSAGES",
    "SPAGHETTI_HMS_CODES",
    "USER_CANCEL_PRINT_ERROR_CODE",
    "USER_PAUSE_STAGE_CODES",
    "decode_hms_code",
    "decode_print_error",
    "deep_merge_bambu_state",
    "get_stage_label",
    "normalize_plate_type",
    "parse_hms_alerts",
    "parse_p2s_telemetry_payload",
    "redact_secrets",
]

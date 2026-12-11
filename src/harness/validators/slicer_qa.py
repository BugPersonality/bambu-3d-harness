"""Tier 2 headless Bambu Studio CLI wrapper and ``.gcode.3mf`` post-slice QA parser.

When ``BambuStudio.app`` is absent on the host machine, :func:`run_slicer_qa` returns an
honest ``SlicerQAReport(ok=False, status="slicer_unavailable", ...)`` and NEVER fabricates
a passing verdict.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, cast

from harness.config import (
    AMS_FLUSH_WARN_RATIO,
    BUILD_VOLUME_MM,
    DEFAULT_PLATE_TYPE,
    EXTRUDER_CLEARANCE_RADIUS_MM,
    IterationFiles,
    get_bambu_studio_cli_path,
    get_p2s_template_path,
)
from harness.contracts import (
    VT_TRAY_SLOT,
    CalibrationProfile,
    FilamentUsage,
    PlateObjectInfo,
    Severity,
    SlicerQAReport,
    SlicerWarning,
    has_incompatible_monolithic_materials,
    normalize_material_id,
)
from harness.io_atomic import sha256_file as compute_file_sha256
from harness.mesh.threemf import (
    MAX_XML_BYTES as _MAX_XML_BYTES,
)
from harness.mesh.threemf import (
    THREEMF_CORE_NS as _THREEMF_CORE_NS,
)
from harness.mesh.threemf import (
    inject_model_into_template,
)
from harness.mesh.threemf import (
    is_safe_zip_member as _is_safe_zip_member,
)
from harness.mesh.threemf import (
    read_zip_member_bounded as _read_zip_member_bounded,
)
from harness.mesh.threemf import (
    safe_xml_fromstring as _safe_xml_fromstring,
)
from harness.validators.bambu_profiles import (
    FIT_COUPON_MAX_TIME_S,
    FIT_COUPON_MAX_WEIGHT_G,
    VALID_SLICER_PRESETS,
    SlicerPreset,
    SlicerProfileOverrides,
    _find_bambu_profiles_dir,
    _inspect_3mf_filament_hints,
    _prepare_bambu_p2s_profile_args,
    _resolve_bambu_profile_chain,
    _select_bambu_filament_profile,
    _set_profile_value,
    build_merged_project_settings_config,
)
from harness.validators.bambu_profiles import (
    normalize_hex_color as _normalize_hex_color,
)

_MD5_HEX_RE = re.compile(r"^[0-9a-fA-F]{32}$")
_CONFIG_BLOCK_START_RE = re.compile(r"^;\s*CONFIG_BLOCK_START\b", re.IGNORECASE)
_CONFIG_BLOCK_END_RE = re.compile(r"^;\s*CONFIG_BLOCK_END\b", re.IGNORECASE)
_EXECUTABLE_BLOCK_START_RE = re.compile(r"^;\s*EXECUTABLE_BLOCK_START\b", re.IGNORECASE)
_P2S_START_GCODE_RE = re.compile(r"^;\s*=+\s*P2S\s+start\s+gcode\b", re.IGNORECASE)
_FOREIGN_START_BANNER_RE = re.compile(
    r"^;\s*=+\s*(?:machine\s*:|(?!P2S\b)[A-Za-z0-9_-]+\s+start\s+gcode\b)",
    re.IGNORECASE,
)
_M140_HEAT_RE = re.compile(r"^M140\b.*\bS([+-]?(?:\d+(?:\.\d*)?|\.\d+))", re.IGNORECASE)
_M109_HEAT_RE = re.compile(r"^M109\b.*\bS([+-]?(?:\d+(?:\.\d*)?|\.\d+))", re.IGNORECASE)
_LAYER_COUNT_RE = re.compile(
    r"^\s*;\s*(?:total\s+layer\s+number|total\s+layers\s+count)\s*[:=]\s*(\d+)",
    re.IGNORECASE,
)
_GCODE_WEIGHT_RE = re.compile(
    r"^\s*;\s*total\s+filament\s+weight\s*\[g\]\s*[:=]\s*"
    r"([0-9]+(?:\.[0-9]+)?(?:\s*,\s*[0-9]+(?:\.[0-9]+)?)*)",
    re.IGNORECASE,
)
_GCODE_FLUSH_RE = re.compile(
    r"^\s*;\s*(?:total\s+|filament\s+)?flush\s+weight\s*\[g\]\s*[:=]\s*"
    r"([0-9]+(?:\.[0-9]+)?(?:\s*,\s*[0-9]+(?:\.[0-9]+)?)*)",
    re.IGNORECASE,
)
_GCODE_TIME_RE = re.compile(
    r"^\s*;.*?(?:total\s+estimated\s+time|estimated\s+printing\s+time)\b[^:=]*[:=]\s*([^;]+)$",
    re.IGNORECASE,
)
_GCODE_VERSION_RE = re.compile(
    r"^\s*;\s*(?:generated\s+by\s+)?BambuStudio\s+([0-9A-Za-z._-]+)",
    re.IGNORECASE,
)
_M620_TOOLCHANGE_RE = re.compile(r"\bM620\s+S(\d+)A\b", re.IGNORECASE)
_M82_RE = re.compile(r"^M82\b", re.IGNORECASE)
_M83_RE = re.compile(r"^M83\b", re.IGNORECASE)
_G92_RE = re.compile(r"^G92\b", re.IGNORECASE)
_G_MOVE_RE = re.compile(r"^G0?[0123]\b", re.IGNORECASE)
_VG_MOVE_RE = re.compile(r"^;\s*VG0?[01]\b", re.IGNORECASE)
_E_PARAM_RE = re.compile(r"(?:^|\s)E([+-]?(?:\d+(?:\.\d*)?|\.\d+))", re.IGNORECASE)
_FLUSH_START_RE = re.compile(r"^;\s*FLUSH_START\b", re.IGNORECASE)
_FLUSH_END_RE = re.compile(r"^;\s*FLUSH_END\b", re.IGNORECASE)
_VFLUSH_START_RE = re.compile(r"^;\s*VFLUSH_START\b", re.IGNORECASE)
_VFLUSH_END_RE = re.compile(r"^;\s*VFLUSH_END\b", re.IGNORECASE)
_FEATURE_RE = re.compile(r"^;\s*FEATURE\s*:\s*(.+)$", re.IGNORECASE)
_PRINTABLE_AREA_PT_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*[xX]\s*([+-]?\d+(?:\.\d+)?)\s*$")
_XMLNS_DECL_RE = re.compile(rb'xmlns(?::([A-Za-z0-9_.-]+))?\s*=\s*"([^"]+)"')

_FLOATING_KEYWORDS = (
    "floating",
    "in the air",
    "cantilever",
    "unsupported region",
    "floating_region",
    "floating_cantilever",
)
_FLOATING_ERROR_CODES = {
    "1000c001",
    "floating_region",
    "floating_cantilever",
    "warn_floating_region",
}
_HARD_FAIL_KEYWORDS = (
    "outside the print volume",
    "outside print volume",
    "collision",
    "exceeds build volume",
    "empty plate",
)

_MAX_GCODE_BYTES = 256 * 1024 * 1024  # 256 MiB streaming cap for sliced plate G-code
_MAX_GCODE_LINE_CHARS = 1024 * 1024  # 1 MiB cap per single G-code line

_FILAMENT_DIAMETER_MM = 1.75
_FILAMENT_AREA_MM2 = math.pi * (_FILAMENT_DIAMETER_MM / 2.0) ** 2
_DEFAULT_DENSITY_PLA_G_CM3 = 1.24
_DEFAULT_DENSITY_PETG_CF_G_CM3 = 1.27

_IDENTITY_3MF_TRANSFORM: tuple[float, ...] = (
    1.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
)
_STD_3MF_NAMESPACES: dict[str, str] = {
    "": _THREEMF_CORE_NS,
    "m": "http://schemas.microsoft.com/3dmanufacturing/material/2015/02",
    "p": "http://schemas.microsoft.com/3dmanufacturing/production/2015/06",
    "b": "http://schemas.microsoft.com/3dmanufacturing/beamlattice/2017/02",
    "s": "http://schemas.microsoft.com/3dmanufacturing/slice/2015/07",
    "t": "http://schemas.microsoft.com/3dmanufacturing/trianglesets/2021/07",
    "sc": "http://schemas.microsoft.com/3dmanufacturing/securecontent/2019/04",
}


@dataclass
class _GcodeParseResult:
    """Detailed G-code stream parse result including flush, prime-tower, and P2S checks."""

    version: str | None = None
    layer_count: int = 0
    time_s: int = 0
    weight_g: float = 0.0
    flush_g: float = 0.0
    toolchanges: list[str] = field(default_factory=list)
    filament_slots: set[int] = field(default_factory=set)
    flush_mm_by_slot: dict[int, float] = field(default_factory=dict)
    prime_tower_mm_by_slot: dict[int, float] = field(default_factory=dict)
    has_config_block: bool = False
    has_executable_block: bool = False
    has_p2s_start_gcode: bool = False
    has_foreign_machine_banner: bool = False
    has_bed_heat_m140: bool = False
    has_nozzle_heat_m109: bool = False


class _HashingBufferedStream(io.BufferedIOBase):
    """Streaming wrapper that computes exact byte-level MD5 while enforcing a byte cap."""

    def __init__(self, inner: Any, *, max_bytes: int) -> None:
        self._inner = inner
        self._max_bytes = max_bytes
        self._bytes_read = 0
        self._hasher = hashlib.md5(usedforsecurity=False)

    def readable(self) -> bool:
        return True

    def _account(self, chunk: bytes) -> bytes:
        if chunk:
            self._bytes_read += len(chunk)
            if self._bytes_read > self._max_bytes:
                raise ValueError(f"G-code stream exceeds safety limit ({self._max_bytes} bytes)")
            self._hasher.update(chunk)
        return chunk

    def read(self, size: int | None = -1) -> bytes:
        n = -1 if size is None else size
        data: bytes = self._inner.read(n)
        return self._account(data)

    def read1(self, size: int = -1) -> bytes:
        if hasattr(self._inner, "read1"):
            data: bytes = self._inner.read1(size)
        else:
            data = self._inner.read(size)
        return self._account(data)

    def drain(self) -> None:
        while True:
            chunk = self.read(65536)
            if not chunk:
                break

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()

    def close(self) -> None:
        try:
            self._inner.close()
        finally:
            super().close()


def _extract_first_scalar(val: Any) -> Any:
    """Unwrap single-element JSON config arrays used by Bambu Studio settings."""
    if isinstance(val, list):
        return val[0] if val else None
    return val


def _parse_printable_area_dims(raw_area: Any) -> tuple[float, float] | None:
    """Parse Bambu ``printable_area`` (e.g. ``['0x0', '256x0', '256x256', '0x256']``) -> (W, D)."""
    if not isinstance(raw_area, list) or len(raw_area) < 3:
        return None
    xs: list[float] = []
    ys: list[float] = []
    for item in raw_area:
        if not isinstance(item, str):
            return None
        match = _PRINTABLE_AREA_PT_RE.match(item)
        if not match:
            return None
        x_val = float(match.group(1))
        y_val = float(match.group(2))
        if not (math.isfinite(x_val) and math.isfinite(y_val)):
            return None
        xs.append(x_val)
        ys.append(y_val)
    return (max(xs) - min(xs), max(ys) - min(ys))


def _is_textured_pei_bed_name(bed_name: str) -> bool:
    """Return True if a Bambu Studio ``curr_bed_type`` token refers to Textured PEI."""
    low = bed_name.strip().lower()
    return "textured" in low and ("pei" in low or low == "textured_plate")


def _parse_project_settings_warnings(
    raw_bytes: bytes,
    *,
    profile: CalibrationProfile | None = None,
) -> list[SlicerWarning]:
    """Inspect optional ``Metadata/project_settings.config`` for P2S calibration traps."""
    if len(raw_bytes) > _MAX_XML_BYTES:
        raise ValueError(
            f"Metadata/project_settings.config exceeds size cap ({len(raw_bytes)} bytes)"
        )
    try:
        cfg = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [
            SlicerWarning(
                code="PROJECT_SETTINGS_CORRUPT",
                message=(
                    f"Metadata/project_settings.config is corrupt or unreadable JSON ({exc}); "
                    "verify P2S slicer settings manually."
                ),
                severity=Severity.WARN,
                is_hard_fail=False,
            )
        ]
    if not isinstance(cfg, dict):
        return [
            SlicerWarning(
                code="PROJECT_SETTINGS_CORRUPT",
                message=(
                    "Metadata/project_settings.config root must be a JSON object; "
                    "verify P2S slicer settings manually."
                ),
                severity=Severity.WARN,
                is_hard_fail=False,
            )
        ]

    found: list[SlicerWarning] = []

    raw_xy_comp = _extract_first_scalar(cfg.get("xy_hole_compensation"))
    if raw_xy_comp is not None and str(raw_xy_comp).strip() != "":
        try:
            xy_comp = float(raw_xy_comp)
        except (TypeError, ValueError):
            found.append(
                SlicerWarning(
                    code="XY_HOLE_COMPENSATION_INVALID",
                    message=(
                        f"[CAL-04] Slicer xy_hole_compensation has invalid non-numeric value "
                        f"{raw_xy_comp!r} (must be 0.0 mm)."
                    ),
                    severity=Severity.FAIL,
                    is_hard_fail=True,
                )
            )
        else:
            if not math.isfinite(xy_comp):
                found.append(
                    SlicerWarning(
                        code="XY_HOLE_COMPENSATION_INVALID",
                        message=(
                            f"[CAL-04] Slicer xy_hole_compensation has non-finite value "
                            f"{raw_xy_comp!r} (must be 0.0 mm)."
                        ),
                        severity=Severity.FAIL,
                        is_hard_fail=True,
                    )
                )
            elif abs(xy_comp) > 1e-6:
                found.append(
                    SlicerWarning(
                        code="XY_HOLE_COMPENSATION_NONZERO",
                        message=(
                            f"[CAL-04] Slicer xy_hole_compensation is {xy_comp:g} mm "
                            "(must be 0.0 mm; clearances live exclusively in CAD)."
                        ),
                        severity=Severity.FAIL,
                        is_hard_fail=True,
                    )
                )

    raw_infill = _extract_first_scalar(cfg.get("sparse_infill_pattern"))
    if isinstance(raw_infill, str) and raw_infill.strip().lower() == "grid":
        found.append(
            SlicerWarning(
                code="INFILL_GRID_DISALLOWED",
                message=(
                    "[CAL-05] Slicer sparse_infill_pattern is 'grid', which risks nozzle "
                    "scraping on P2S. Switch to 'gyroid' (15-25%)."
                ),
                severity=Severity.WARN,
                is_hard_fail=False,
            )
        )

    expected_bx, expected_by, _expected_bz = (
        profile.build_volume_mm if profile is not None else BUILD_VOLUME_MM
    )
    if cfg.get("printable_area"):
        dims = _parse_printable_area_dims(cfg["printable_area"])
        if dims is None:
            found.append(
                SlicerWarning(
                    code="PRINTABLE_AREA_MISMATCH",
                    message=(
                        f"Slicer printable_area ({cfg['printable_area']!r}) is malformed; "
                        f"expected {expected_bx:g}x{expected_by:g} mm P2S build plate."
                    ),
                    severity=Severity.FAIL,
                    is_hard_fail=True,
                )
            )
        else:
            pa_w, pa_d = dims
            if abs(pa_w - expected_bx) > 1.0 or abs(pa_d - expected_by) > 1.0:
                found.append(
                    SlicerWarning(
                        code="PRINTABLE_AREA_MISMATCH",
                        message=(
                            f"Slicer printable_area is {pa_w:g}x{pa_d:g} mm, which does not match "
                            f"calibrated build volume {expected_bx:g}x{expected_by:g} mm "
                            "(possible generic slicer fallback profile)."
                        ),
                        severity=Severity.FAIL,
                        is_hard_fail=True,
                    )
                )

    expected_plate = (profile.plate_type if profile is not None else DEFAULT_PLATE_TYPE).lower()
    raw_bed = _extract_first_scalar(cfg.get("curr_bed_type"))
    if (
        isinstance(raw_bed, str)
        and raw_bed.strip()
        and "textured" in expected_plate
        and "pei" in expected_plate
        and not _is_textured_pei_bed_name(raw_bed)
    ):
        found.append(
            SlicerWarning(
                code="BED_TYPE_MISMATCH",
                message=(
                    f"Slicer curr_bed_type is {raw_bed!r} instead of 'Textured PEI Plate' "
                    "(verify plate preset matches the physical P2S Textured PEI sheet)."
                ),
                severity=Severity.WARN,
                is_hard_fail=False,
            )
        )

    return found


def detect_bambu_studio_cli(cli_path: Path | str | None = None) -> Path | None:
    """Return the executable Bambu Studio CLI path if installed, else ``None``."""
    candidate = Path(cli_path) if cli_path is not None else get_bambu_studio_cli_path()
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return candidate.resolve()
    return None


def _parse_float(value: str | None, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        parsed = float(value.strip())
    except (ValueError, TypeError):
        return default
    return parsed if math.isfinite(parsed) else default


def _parse_int(value: str | None, default: int = 0) -> int:
    if value is None:
        return default
    try:
        parsed = float(value.strip())
    except (ValueError, TypeError):
        return default
    if not math.isfinite(parsed):
        return default
    return round(parsed)


def _parse_duration_text(text: str) -> int:
    """Parse human duration like ``1h 23m 45s`` or ``42m 10s`` into seconds."""
    total = 0
    for amount, unit in re.findall(r"(\d+)\s*([dhms])", text.lower()):
        n = int(amount)
        if unit == "d":
            total += n * 86400
        elif unit == "h":
            total += n * 3600
        elif unit == "m":
            total += n * 60
        elif unit == "s":
            total += n
    return total


def _is_floating_warning(code: str, message: str) -> bool:
    code_l = code.strip().lower()
    msg_l = message.strip().lower()
    if code_l in _FLOATING_ERROR_CODES:
        return True
    return any(tok in msg_l or tok in code_l for tok in _FLOATING_KEYWORDS)


def _is_hard_fail_warning(code: str, message: str) -> bool:
    if _is_floating_warning(code, message):
        return True
    msg_l = message.strip().lower()
    return any(tok in msg_l for tok in _HARD_FAIL_KEYWORDS)


def _parse_bool_flag(raw: str | None) -> bool:
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _is_wipe_tower_object(obj_id: int, name: str | None) -> bool:
    """Return True if a ``plate_1.json`` ``bbox_objects`` entry is Bambu's prime/wipe tower."""
    if obj_id == 1000:
        return True
    if name is None:
        return False
    norm = "_".join(name.strip().lower().replace("-", "_").split())
    return norm in {"wipe_tower", "prime_tower"}


def _normalize_plate_object_name(name: str | None) -> str:
    if not name:
        return ""
    return " ".join(name.strip().lower().split())


def _parse_plate_json_bboxes(
    raw_bytes: bytes,
) -> dict[int, tuple[tuple[float, float, float, float] | None, float | None, str | None]]:
    """Parse optional ``Metadata/plate_1.json`` ``bbox_objects`` into a map keyed by object ID."""
    if len(raw_bytes) > _MAX_XML_BYTES:
        raise ValueError(f"Metadata/plate_1.json exceeds size cap ({len(raw_bytes)} bytes)")
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    raw_objs = data.get("bbox_objects")
    if not isinstance(raw_objs, list):
        return {}

    result: dict[
        int, tuple[tuple[float, float, float, float] | None, float | None, str | None]
    ] = {}
    for entry in raw_objs:
        if not isinstance(entry, dict):
            continue
        raw_id = entry.get("id")
        if isinstance(raw_id, bool) or not isinstance(raw_id, (int, float, str)):
            continue
        try:
            obj_id = int(raw_id)
        except (TypeError, ValueError):
            continue
        if obj_id < 0:
            continue

        raw_name = entry.get("name")
        name = str(raw_name).strip() if isinstance(raw_name, str) and raw_name.strip() else None
        if _is_wipe_tower_object(obj_id, name):
            continue

        bbox_tuple: tuple[float, float, float, float] | None = None
        raw_bbox = entry.get("bbox")
        if isinstance(raw_bbox, list) and len(raw_bbox) == 4:
            try:
                coords = [float(v) for v in raw_bbox]
            except (TypeError, ValueError):
                coords = []
            if len(coords) == 4 and all(math.isfinite(c) for c in coords):
                bbox_tuple = (
                    round(coords[0], 3),
                    round(coords[1], 3),
                    round(coords[2], 3),
                    round(coords[3], 3),
                )

        area_mm2: float | None = None
        raw_area = entry.get("area")
        if (
            isinstance(raw_area, (int, float))
            and not isinstance(raw_area, bool)
            and math.isfinite(raw_area)
            and raw_area >= 0.0
        ):
            area_mm2 = round(float(raw_area), 3)

        result[obj_id] = (bbox_tuple, area_mm2, name)

    return result


def _merge_plate_objects(
    xml_objects: list[PlateObjectInfo],
    bbox_map: dict[
        int, tuple[tuple[float, float, float, float] | None, float | None, str | None]
    ],
) -> list[PlateObjectInfo]:
    """Join ``Metadata/slice_info.config`` objects with ``Metadata/plate_1.json`` bounding boxes.

    Matches by ``identify_id`` first, then falls back by normalized object ``name`` for
    Bambu Studio 02.09+ archives where ``plate_1.json`` IDs differ from ``slice_info.config``
    ``identify_id`` values, while filtering out ``wipe_tower`` / ``id == 1000``.
    """
    filtered_bbox_map = {
        oid: val for oid, val in bbox_map.items() if not _is_wipe_tower_object(oid, val[2])
    }
    if not xml_objects and not filtered_bbox_map:
        return []

    if not xml_objects:
        return [
            PlateObjectInfo(
                identify_id=obj_id,
                name=json_name or f"Object {obj_id}",
                bbox_mm=bbox_mm,
                area_mm2=area_mm2,
                skipped=False,
            )
            for obj_id, (bbox_mm, area_mm2, json_name) in sorted(filtered_bbox_map.items())
        ]

    # Pass 1: exact identify_id match
    matched_by_idx: dict[int, int] = {}
    used_json_ids: set[int] = set()
    for idx, obj in enumerate(xml_objects):
        if obj.identify_id in filtered_bbox_map:
            matched_by_idx[idx] = obj.identify_id
            used_json_ids.add(obj.identify_id)

    # Pass 2: normalized name fallback for remaining unmatched XML objects
    by_norm_name: dict[str, deque[int]] = {}
    for json_id in sorted(filtered_bbox_map):
        if json_id in used_json_ids:
            continue
        norm_json_name = _normalize_plate_object_name(filtered_bbox_map[json_id][2])
        if norm_json_name:
            by_norm_name.setdefault(norm_json_name, deque()).append(json_id)

    merged: list[PlateObjectInfo] = []
    for idx, obj in enumerate(xml_objects):
        matched_id: int | None = matched_by_idx.get(idx)
        if matched_id is None:
            norm_xml_name = _normalize_plate_object_name(obj.name)
            queue = by_norm_name.get(norm_xml_name)
            if queue:
                matched_id = queue.popleft()
                used_json_ids.add(matched_id)

        if matched_id is not None:
            bbox_mm, area_mm2, json_name = filtered_bbox_map[matched_id]
            merged.append(
                obj.model_copy(
                    update={
                        "name": obj.name or json_name or f"Object {obj.identify_id}",
                        "bbox_mm": bbox_mm if bbox_mm is not None else obj.bbox_mm,
                        "area_mm2": area_mm2 if area_mm2 is not None else obj.area_mm2,
                    }
                )
            )
        else:
            merged.append(obj)

    return merged


def _parse_slice_info_xml(
    xml_bytes: bytes,
) -> tuple[
    str | None,
    int,
    float,
    list[FilamentUsage],
    list[SlicerWarning],
    bool,
    bool,
    list[PlateObjectInfo],
]:
    """Parse ``Metadata/slice_info.config`` into structured stats, warnings, and plate objects."""
    root = _safe_xml_fromstring(xml_bytes)

    slicer_version: str | None = None
    header = root.find("header")
    if header is not None:
        for item in header.findall("header_item"):
            key = (item.attrib.get("key") or "").strip().lower()
            val = (item.attrib.get("value") or "").strip()
            if val and key in {"x-bbl-client-version", "client_version", "version"}:
                slicer_version = val
                break
        if slicer_version is None:
            ver_el = header.find("version")
            if ver_el is not None and ver_el.text and ver_el.text.strip():
                slicer_version = ver_el.text.strip()

    estimated_time_s = 0
    weight_meta_g = 0.0
    filament_map: dict[int, FilamentUsage] = {}
    warnings: list[SlicerWarning] = []
    has_floating = False
    label_object_enabled = False
    object_map: dict[int, PlateObjectInfo] = {}

    plates = root.findall("plate")
    if len(plates) > 1:
        raise ValueError("Multiple plates in slice_info.config, select one plate per archive")
    if not plates:
        plates = [root]

    for plate in plates:
        # Handle <metadata key="..." value="..."/> tags
        for meta in plate.findall("metadata"):
            key = (meta.attrib.get("key") or "").strip().lower()
            meta_val = meta.attrib.get("value")
            if key == "prediction":
                estimated_time_s += _parse_int(meta_val, 0)
            elif key == "weight":
                weight_meta_g += _parse_float(meta_val, 0.0)
            elif key == "label_object_enabled":
                if _parse_bool_flag(meta_val):
                    label_object_enabled = True
            elif not key:
                # Variant nested XML (<metadata><print_time>...</print_time>...</metadata>)
                pt_el = meta.find("print_time")
                if pt_el is not None and pt_el.text:
                    estimated_time_s += _parse_int(pt_el.text, 0)
                w_el = meta.find("weight")
                if w_el is not None and w_el.text:
                    weight_meta_g += _parse_float(w_el.text, 0.0)

        # Handle <object identify_id="..." name="..." skipped="..."/> entries for Skip Objects
        for obj_el in plate.findall("object"):
            raw_oid = obj_el.attrib.get("identify_id") or obj_el.attrib.get("id")
            if raw_oid is None:
                continue
            try:
                oid = int(raw_oid.strip())
            except ValueError:
                continue
            if oid < 0 or oid in object_map:
                continue
            name = (obj_el.attrib.get("name") or "").strip() or f"Object {oid}"
            skipped = _parse_bool_flag(obj_el.attrib.get("skipped"))
            object_map[oid] = PlateObjectInfo(
                identify_id=oid,
                name=name,
                skipped=skipped,
            )

        # Handle <filament .../> directly under <plate> or nested inside <metadata>
        for fil_el in plate.findall(".//filament"):
            slot = int(fil_el.attrib.get("id") or fil_el.findtext("id") or "0")
            raw_mat = fil_el.attrib.get("type") or (
                fil_el.findtext("type") if fil_el.find("type") is not None else ""
            )
            mat = raw_mat.strip() if raw_mat else ""
            color_raw = fil_el.attrib.get("color") or (
                fil_el.findtext("color") if fil_el.find("color") is not None else None
            )
            used_g = _parse_float(
                fil_el.attrib.get("used_g")
                or (fil_el.findtext("used_g") if fil_el.find("used_g") is not None else None),
                0.0,
            )
            used_m = _parse_float(
                fil_el.attrib.get("used_m")
                or (fil_el.findtext("used_m") if fil_el.find("used_m") is not None else None),
                0.0,
            )
            flush_g = _parse_float(
                fil_el.attrib.get("flush_g")
                or (fil_el.findtext("flush_g") if fil_el.find("flush_g") is not None else None),
                0.0,
            )

            if slot in filament_map:
                prev = filament_map[slot]
                color = _normalize_hex_color(color_raw)
                if (
                    prev.material
                    and mat
                    and normalize_material_id(prev.material) != normalize_material_id(mat)
                ) or (prev.color_hex and color and prev.color_hex != color):
                    raise ValueError(f"Conflicting material or color for filament slot {slot}")
                filament_map[slot] = FilamentUsage(
                    slot=slot,
                    material=prev.material or mat,
                    color_hex=prev.color_hex or color,
                    used_g=round(prev.used_g + max(0.0, used_g), 4),
                    used_m=round(prev.used_m + max(0.0, used_m), 4),
                    flush_g=round(prev.flush_g + max(0.0, flush_g), 4),
                )
            else:
                filament_map[slot] = FilamentUsage(
                    slot=slot,
                    material=mat,
                    color_hex=_normalize_hex_color(color_raw),
                    used_g=round(max(0.0, used_g), 4),
                    used_m=round(max(0.0, used_m), 4),
                    flush_g=round(max(0.0, flush_g), 4),
                )

        # Handle <warning code="..." message="..."/> and Bambu variant (error_code / msg)
        for warn_el in plate.findall(".//warning"):
            code = (
                warn_el.attrib.get("code")
                or warn_el.attrib.get("error_code")
                or "SLICER_WARNING"
            ).strip()
            msg = (
                warn_el.attrib.get("message")
                or warn_el.attrib.get("msg")
                or (warn_el.text or "")
            ).strip()
            if not msg:
                msg = f"Slicer reported warning {code}"
            is_floating = _is_floating_warning(code, msg)
            is_hard = _is_hard_fail_warning(code, msg)
            if is_floating:
                has_floating = True
            severity = (
                Severity.CRITICAL
                if is_floating
                else (Severity.FAIL if is_hard else Severity.WARN)
            )
            warnings.append(
                SlicerWarning(
                    code=code,
                    message=msg,
                    severity=severity,
                    is_hard_fail=is_hard,
                )
            )

    filaments = [filament_map[k] for k in sorted(filament_map)]
    plate_objects = list(object_map.values())
    return (
        slicer_version,
        estimated_time_s,
        weight_meta_g,
        filaments,
        warnings,
        has_floating,
        label_object_enabled,
        plate_objects,
    )


def extract_plate_objects_from_3mf(
    plate_path: Path | str,
) -> tuple[bool, list[PlateObjectInfo]]:
    """Extract ``(label_object_enabled, plate_objects)`` from a sliced ``.gcode.3mf``."""
    p_path = Path(plate_path)
    if not p_path.is_file() or not zipfile.is_zipfile(p_path):
        return False, []
    try:
        with zipfile.ZipFile(p_path, "r") as zf:
            names = zf.namelist()
            for name in names:
                if not _is_safe_zip_member(name):
                    return False, []
            slice_info_name = next(
                (n for n in names if n.lower() == "metadata/slice_info.config"),
                None,
            )
            plate_json_names = sorted(
                n
                for n in names
                if n.lower().startswith("metadata/plate_") and n.lower().endswith(".json")
            )
            label_enabled = False
            xml_objects: list[PlateObjectInfo] = []
            if slice_info_name is not None:
                slice_bytes = _read_zip_member_bounded(zf, slice_info_name, _MAX_XML_BYTES)
                (
                    _ver,
                    _time,
                    _wt,
                    _fils,
                    _warns,
                    _flt,
                    label_enabled,
                    xml_objects,
                ) = _parse_slice_info_xml(slice_bytes)

            bbox_map: dict[
                int, tuple[tuple[float, float, float, float] | None, float | None, str | None]
            ] = {}
            for pj_name in plate_json_names:
                pj_bytes = _read_zip_member_bounded(zf, pj_name, _MAX_XML_BYTES)
                bbox_map.update(_parse_plate_json_bboxes(pj_bytes))
            return label_enabled, _merge_plate_objects(xml_objects, bbox_map)
    except (ET.ParseError, zipfile.BadZipFile, zlib.error, ValueError, OSError):
        return False, []


def _iter_bounded_gcode_lines(
    lines: io.TextIOBase | list[str],
) -> Any:
    """Yield G-code lines enforcing a per-line character cap against single-line bombs."""
    if isinstance(lines, io.TextIOBase):
        while True:
            line = lines.readline(_MAX_GCODE_LINE_CHARS + 1)
            if not line:
                break
            if len(line) > _MAX_GCODE_LINE_CHARS and not line.endswith(("\n", "\r")):
                raise ValueError(
                    f"G-code line exceeds safety limit ({_MAX_GCODE_LINE_CHARS} chars)"
                )
            yield line
    else:
        for line in lines:
            if len(line) > _MAX_GCODE_LINE_CHARS:
                raise ValueError(
                    f"G-code line exceeds safety limit ({_MAX_GCODE_LINE_CHARS} chars)"
                )
            yield line


def _sum_csv_floats(raw: str) -> float | None:
    """Parse and sum comma-separated finite float values (e.g. ``'33.14,26.71'``)."""
    values: list[float] = []
    for tok in raw.split(","):
        cleaned = tok.strip()
        if not cleaned:
            continue
        val = float(cleaned)
        if not math.isfinite(val):
            return None
        values.append(val)
    return round(sum(values), 4) if values else None


def _parse_gcode_lines_detailed(
    lines: io.TextIOBase | list[str],
) -> _GcodeParseResult:
    """Stream-extract version, layers, weights, M620 swaps, flush, and P2S start G-code."""
    res = _GcodeParseResult()
    bytes_seen = 0
    active_slot: int | None = None
    in_config_block = False
    in_flush = False
    in_vflush = False
    in_prime_tower = False
    relative_e = False
    cur_e = 0.0

    for line in _iter_bounded_gcode_lines(lines):
        bytes_seen += len(line)
        if bytes_seen > _MAX_GCODE_BYTES:
            raise ValueError(f"G-code stream exceeds safety limit ({_MAX_GCODE_BYTES} bytes)")
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(";"):
            if _CONFIG_BLOCK_START_RE.match(stripped):
                res.has_config_block = True
                in_config_block = True
                continue
            if _CONFIG_BLOCK_END_RE.match(stripped):
                in_config_block = False
                continue
            if in_config_block:
                # Ignore dumped slicer settings inside CONFIG_BLOCK so stale comments like
                # `; machine_start_gcode = ...` can never spoof executable P2S start checks.
                continue

            if _EXECUTABLE_BLOCK_START_RE.match(stripped):
                res.has_executable_block = True
            elif _P2S_START_GCODE_RE.match(stripped):
                res.has_p2s_start_gcode = True
            elif _FOREIGN_START_BANNER_RE.match(stripped):
                res.has_foreign_machine_banner = True

            if res.version is None:
                m_ver = _GCODE_VERSION_RE.match(stripped)
                if m_ver:
                    res.version = m_ver.group(1)
            if res.layer_count == 0:
                m_lay = _LAYER_COUNT_RE.match(stripped)
                if m_lay:
                    res.layer_count = int(m_lay.group(1))
            m_wt = _GCODE_WEIGHT_RE.match(stripped)
            if m_wt:
                summed_wt = _sum_csv_floats(m_wt.group(1))
                if summed_wt is not None:
                    res.weight_g = summed_wt
            m_fl = _GCODE_FLUSH_RE.match(stripped)
            if m_fl:
                summed_fl = _sum_csv_floats(m_fl.group(1))
                if summed_fl is not None:
                    res.flush_g = summed_fl
            if res.time_s == 0:
                m_tm = _GCODE_TIME_RE.match(stripped)
                if m_tm:
                    res.time_s = _parse_duration_text(m_tm.group(1))

            if _FLUSH_START_RE.match(stripped):
                in_flush = True
            elif _FLUSH_END_RE.match(stripped):
                in_flush = False
            elif _VFLUSH_START_RE.match(stripped):
                in_vflush = True
            elif _VFLUSH_END_RE.match(stripped):
                in_vflush = False
            elif m_feat := _FEATURE_RE.match(stripped):
                in_prime_tower = m_feat.group(1).strip().lower() == "prime tower"
            elif in_vflush and _VG_MOVE_RE.match(stripped):
                m_ve = _E_PARAM_RE.search(stripped)
                if m_ve:
                    v_val = float(m_ve.group(1))
                    if math.isfinite(v_val) and v_val > 0.0:
                        slot_1b = (active_slot + 1) if active_slot is not None else 1
                        res.flush_mm_by_slot[slot_1b] = (
                            res.flush_mm_by_slot.get(slot_1b, 0.0) + v_val
                        )
            continue

        if in_config_block:
            continue

        # Strip inline comment before inspecting G-code command
        code_part = stripped.split(";", 1)[0].strip()
        if not code_part:
            continue

        if not res.has_bed_heat_m140:
            m_bed = _M140_HEAT_RE.match(code_part)
            if m_bed:
                temp_b = float(m_bed.group(1))
                if math.isfinite(temp_b) and temp_b > 0.0:
                    res.has_bed_heat_m140 = True
        if not res.has_nozzle_heat_m109:
            m_noz = _M109_HEAT_RE.match(code_part)
            if m_noz:
                temp_n = float(m_noz.group(1))
                if math.isfinite(temp_n) and temp_n > 0.0:
                    res.has_nozzle_heat_m109 = True

        m_tc = _M620_TOOLCHANGE_RE.search(code_part)
        if m_tc:
            slot_idx = int(m_tc.group(1))
            # Exclude 254/255 (external spool / unload-to-idle command, not an AMS slot)
            if slot_idx != 255:
                if 0 <= slot_idx < 254:
                    res.filament_slots.add(slot_idx + 1)
                if active_slot is not None and slot_idx != active_slot:
                    res.toolchanges.append(f"M620 S{slot_idx}A")
                active_slot = slot_idx
            continue

        if _M83_RE.match(code_part):
            relative_e = True
            continue
        if _M82_RE.match(code_part):
            relative_e = False
            continue
        if _G92_RE.match(code_part):
            m_e = _E_PARAM_RE.search(code_part)
            if m_e:
                e_val = float(m_e.group(1))
                if math.isfinite(e_val):
                    cur_e = e_val
            continue

        if _G_MOVE_RE.match(code_part):
            m_e = _E_PARAM_RE.search(code_part)
            if m_e:
                e_val = float(m_e.group(1))
                if math.isfinite(e_val):
                    if relative_e:
                        delta_e = e_val
                        cur_e += e_val
                    else:
                        delta_e = e_val - cur_e
                        cur_e = e_val
                    if delta_e > 0.0:
                        slot_1b = (active_slot + 1) if active_slot is not None else 1
                        if in_flush:
                            res.flush_mm_by_slot[slot_1b] = (
                                res.flush_mm_by_slot.get(slot_1b, 0.0) + delta_e
                            )
                        elif in_prime_tower:
                            res.prime_tower_mm_by_slot[slot_1b] = (
                                res.prime_tower_mm_by_slot.get(slot_1b, 0.0) + delta_e
                            )

    return res


def _parse_gcode_lines(
    lines: io.TextIOBase | list[str],
) -> tuple[str | None, int, int, float, float, list[str]]:
    """Stream-extract version, layer count, fallback time/weights, and ``M620`` toolchanges."""
    parsed = _parse_gcode_lines_detailed(lines)
    return (
        parsed.version,
        parsed.layer_count,
        parsed.time_s,
        parsed.weight_g,
        parsed.flush_g,
        parsed.toolchanges,
    )


def _parse_gcode_metadata(
    gcode_text: str,
) -> tuple[str | None, int, int, float, float, list[str]]:
    """Extract version, layer count, fallback time/weights, and ``M620`` toolchanges."""
    return _parse_gcode_lines(gcode_text.splitlines())


def _grams_per_mm_for_slot(
    slot_1b: int,
    filament_by_slot: dict[int, FilamentUsage],
) -> float:
    """Derive filament linear mass (g/mm) from ``slice_info.config`` or nominal density."""
    fil = filament_by_slot.get(slot_1b)
    if fil is not None and fil.used_g > 0.0 and fil.used_m > 0.0:
        ratio = fil.used_g / (fil.used_m * 1000.0)
        if math.isfinite(ratio) and ratio > 0.0:
            return ratio

    mat_str = fil.material if fil is not None else ""
    if not mat_str and filament_by_slot:
        mat_str = next(iter(filament_by_slot.values())).material
    density = (
        _DEFAULT_DENSITY_PETG_CF_G_CM3
        if "petg" in mat_str.strip().lower()
        else _DEFAULT_DENSITY_PLA_G_CM3
    )
    return (_FILAMENT_AREA_MM2 * density) / 1000.0


def recompute_plate_gcode_md5(
    threemf_path: Path | str,
    *,
    out_path: Path | str | None = None,
) -> dict[str, str]:
    """Recompute ``Metadata/plate_N.gcode.md5`` digests inside a ``.gcode.3mf`` archive.

    Intended for post-processed ``.gcode.3mf`` files whose ``Metadata/plate_*.gcode``
    entries were edited after slicing. Writes the updated archive atomically via a
    same-directory temp file and ``os.replace``.

    Returns a mapping ``{gcode_member_name: UPPERCASE_MD5_HEX}``.
    """
    src = Path(threemf_path)
    if not src.is_file():
        raise FileNotFoundError(f"Sliced 3MF archive not found: {src}")
    if not zipfile.is_zipfile(src):
        raise zipfile.BadZipFile(f"File {src.name} is not a valid ZIP/.3mf archive")

    dst = Path(out_path) if out_path is not None else src

    entries: list[tuple[str, int, bytes]] = []
    gcode_digests: dict[str, str] = {}
    gcode_md5_targets: dict[str, tuple[str, bytes]] = {}

    with zipfile.ZipFile(src, "r") as zin:
        for info in zin.infolist():
            name = info.filename
            if not _is_safe_zip_member(name):
                raise ValueError(f"Unsafe ZIP entry path in archive: {name!r}")
            payload = _read_zip_member_bounded(zin, name, _MAX_GCODE_BYTES)
            entries.append((name, info.compress_type, payload))
            low = name.lower()
            if low.startswith("metadata/plate_") and low.endswith(".gcode"):
                digest = hashlib.md5(payload, usedforsecurity=False).hexdigest().upper()
                gcode_digests[name] = digest
                gcode_md5_targets[f"{low}.md5"] = (f"{name}.md5", digest.encode("ascii"))

    if not gcode_digests:
        raise ValueError(f"Archive {src.name} contains no Metadata/plate_*.gcode entries")

    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        written_md5_lowers: set[str] = set()
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for name, comp_type, payload in entries:
                low = name.lower()
                if low in gcode_md5_targets:
                    if low in written_md5_lowers:
                        continue
                    target_name, md5_bytes = gcode_md5_targets[low]
                    zout.writestr(
                        target_name,
                        md5_bytes,
                        compress_type=comp_type
                        if comp_type in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
                        else zipfile.ZIP_DEFLATED,
                    )
                    written_md5_lowers.add(low)
                else:
                    zout.writestr(
                        name,
                        payload,
                        compress_type=comp_type
                        if comp_type in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
                        else zipfile.ZIP_DEFLATED,
                    )
            for md5_low, (target_name, md5_bytes) in gcode_md5_targets.items():
                if md5_low not in written_md5_lowers:
                    zout.writestr(target_name, md5_bytes, compress_type=zipfile.ZIP_DEFLATED)
        os.replace(tmp_path, dst)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return gcode_digests


def _extract_project_printer_hints(raw_bytes: bytes) -> tuple[str, str]:
    """Return ``(printer_model, printer_settings_id)`` from ``project_settings.config``."""
    try:
        cfg = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "", ""
    if not isinstance(cfg, dict):
        return "", ""
    pm = _extract_first_scalar(cfg.get("printer_model"))
    psid = _extract_first_scalar(cfg.get("printer_settings_id"))
    return (
        pm.strip() if isinstance(pm, str) else "",
        psid.strip() if isinstance(psid, str) else "",
    )


def parse_sliced_3mf(
    plate_path: Path | str,
    *,
    model_sha256: str | None = None,
    profile: CalibrationProfile | None = None,
    preset: SlicerPreset = "standard",
    strict_p2s_checks: bool | None = None,
) -> SlicerQAReport:
    """Parse a sliced Bambu ``.gcode.3mf`` archive into a validated ``SlicerQAReport``."""
    if preset not in VALID_SLICER_PRESETS:
        raise ValueError(
            f"Invalid slicer preset {preset!r}; expected one of {sorted(VALID_SLICER_PRESETS)}"
        )

    p_path = Path(plate_path)
    if not p_path.is_file():
        raise FileNotFoundError(f"Sliced 3MF archive not found: {p_path}")

    plate_sha256 = compute_file_sha256(p_path)

    if not zipfile.is_zipfile(p_path):
        return SlicerQAReport(
            ok=False,
            status="fail",
            plate_path=str(p_path),
            plate_sha256=plate_sha256,
            model_sha256=model_sha256,
            message=f"File {p_path.name} is not a valid ZIP/.3mf archive.",
        )

    try:
        with zipfile.ZipFile(p_path, "r") as zf:
            names = zf.namelist()
            name_by_lower: dict[str, str] = {}
            for name in names:
                if not _is_safe_zip_member(name):
                    raise ValueError(f"Unsafe ZIP entry path in archive: {name!r}")
                if name.lower() in name_by_lower:
                    raise ValueError(f"Ambiguous duplicate archive entry: {name!r}")
                name_by_lower[name.lower()] = name

            slice_info_name = name_by_lower.get("metadata/slice_info.config")
            project_settings_name = name_by_lower.get("metadata/project_settings.config")
            gcode_names = sorted(
                n
                for n in names
                if n.lower().startswith("metadata/plate_") and n.lower().endswith(".gcode")
            )
            if len(gcode_names) > 1:
                raise ValueError("Multiple G-code plates, select one plate per archive")

            if slice_info_name is None and not gcode_names:
                return SlicerQAReport(
                    ok=False,
                    status="fail",
                    plate_path=str(p_path),
                    plate_sha256=plate_sha256,
                    model_sha256=model_sha256,
                    message=(
                        f"Archive {p_path.name} does not contain Metadata/slice_info.config "
                        "or Metadata/plate_*.gcode (not a sliced .gcode.3mf)."
                    ),
                )

            slicer_version: str | None = None
            estimated_time_s = 0
            weight_meta_g = 0.0
            filaments: list[FilamentUsage] = []
            warnings: list[SlicerWarning] = []
            has_floating = False
            label_object_enabled = False
            xml_plate_objects: list[PlateObjectInfo] = []
            plate_json_names = sorted(
                n
                for n in names
                if n.lower().startswith("metadata/plate_") and n.lower().endswith(".json")
            )

            if slice_info_name is not None:
                slice_bytes = _read_zip_member_bounded(zf, slice_info_name, _MAX_XML_BYTES)
                (
                    slicer_version,
                    estimated_time_s,
                    weight_meta_g,
                    filaments,
                    warnings,
                    has_floating,
                    label_object_enabled,
                    xml_plate_objects,
                ) = _parse_slice_info_xml(slice_bytes)

            bbox_map: dict[
                int, tuple[tuple[float, float, float, float] | None, float | None, str | None]
            ] = {}
            for pj_name in plate_json_names:
                pj_bytes = _read_zip_member_bounded(zf, pj_name, _MAX_XML_BYTES)
                bbox_map.update(_parse_plate_json_bboxes(pj_bytes))
            plate_objects = _merge_plate_objects(xml_plate_objects, bbox_map)

            ps_printer_model = ""
            ps_printer_settings_id = ""
            if project_settings_name is not None:
                ps_bytes = _read_zip_member_bounded(zf, project_settings_name, _MAX_XML_BYTES)
                warnings.extend(_parse_project_settings_warnings(ps_bytes, profile=profile))
                ps_printer_model, ps_printer_settings_id = _extract_project_printer_hints(ps_bytes)

            used_materials = [
                f.material
                for f in filaments
                if f.material.strip() and (f.used_g > 0.0 or f.used_m > 0.0)
            ]
            if not used_materials:
                used_materials = [f.material for f in filaments if f.material.strip()]
            if len(used_materials) >= 2 and has_incompatible_monolithic_materials(used_materials):
                warnings.append(
                    SlicerWarning(
                        code="INCOMPATIBLE_MONOLITHIC_MATERIALS",
                        message=(
                            "[CAL-06] Sliced plate mixes incompatible monolithic polymers "
                            f"({', '.join(used_materials)}). Never fuse PLA and PETG/PETG-CF "
                            "in one monolithic body."
                        ),
                        severity=Severity.CRITICAL,
                        is_hard_fail=True,
                    )
                )

            layer_count = 0
            gcode_time_s = 0
            gcode_weight_g = 0.0
            gcode_flush_g = 0.0
            toolchanges: list[str] = []
            gcode_filament_slots: set[int] = set()
            flush_mm_by_slot: dict[int, float] = {}
            prime_tower_mm_by_slot: dict[int, float] = {}
            per_plate_gcode: list[tuple[str, _GcodeParseResult, str, str | None]] = []

            for gcode_name in gcode_names:
                g_info = zf.getinfo(gcode_name)
                if g_info.file_size > _MAX_GCODE_BYTES:
                    raise ValueError(
                        f"{gcode_name} exceeds G-code size cap ({g_info.file_size} bytes)"
                    )
                with zf.open(gcode_name, "r") as raw_stream:
                    hashing_stream = _HashingBufferedStream(raw_stream, max_bytes=_MAX_GCODE_BYTES)
                    text_stream = io.TextIOWrapper(
                        cast(BinaryIO, hashing_stream), encoding="utf-8", errors="replace"
                    )
                    parsed_gc = _parse_gcode_lines_detailed(text_stream)
                    text_stream.detach()
                    hashing_stream.drain()
                    actual_md5 = hashing_stream.hexdigest().upper()

                md5_member = name_by_lower.get(f"{gcode_name.lower()}.md5")
                declared_md5: str | None = None
                if md5_member is not None:
                    declared_md5 = (
                        _read_zip_member_bounded(zf, md5_member, 4096)
                        .decode("utf-8", errors="replace")
                        .strip()
                    )

                per_plate_gcode.append((gcode_name, parsed_gc, actual_md5, declared_md5))

                if slicer_version is None and parsed_gc.version is not None:
                    slicer_version = parsed_gc.version
                layer_count += parsed_gc.layer_count
                gcode_time_s += parsed_gc.time_s
                gcode_weight_g += parsed_gc.weight_g
                gcode_flush_g += parsed_gc.flush_g
                toolchanges.extend(parsed_gc.toolchanges)
                gcode_filament_slots.update(parsed_gc.filament_slots)
                for slot_k, mm_v in parsed_gc.flush_mm_by_slot.items():
                    flush_mm_by_slot[slot_k] = flush_mm_by_slot.get(slot_k, 0.0) + mm_v
                for slot_k, mm_v in parsed_gc.prime_tower_mm_by_slot.items():
                    prime_tower_mm_by_slot[slot_k] = prime_tower_mm_by_slot.get(slot_k, 0.0) + mm_v

            has_bambu_plate_artifacts = any(
                low == "metadata/filament_sequence.json"
                or (
                    low.startswith(("metadata/plate_", "metadata/top_", "metadata/pick_"))
                    and low.endswith(".png")
                )
                for low in name_by_lower
            )
            is_real_slicer_output = has_bambu_plate_artifacts or any(
                pg.has_config_block
                or pg.has_executable_block
                or pg.has_p2s_start_gcode
                or pg.has_foreign_machine_banner
                for _, pg, _, _ in per_plate_gcode
            )
            enforce_real_checks = (
                strict_p2s_checks if strict_p2s_checks is not None else is_real_slicer_output
            )
            if profile is not None:
                target_is_p2s = "p2s" in profile.printer_model.lower()
            elif ps_printer_model or ps_printer_settings_id:
                target_is_p2s = "p2s" in f"{ps_printer_model} {ps_printer_settings_id}".lower()
            else:
                target_is_p2s = True

            for gcode_name, parsed_gc, actual_md5, declared_md5 in per_plate_gcode:
                if declared_md5 is not None:
                    if not _MD5_HEX_RE.match(declared_md5) or not hmac.compare_digest(
                        declared_md5.upper(), actual_md5
                    ):
                        warnings.append(
                            SlicerWarning(
                                code="GCODE_MD5_MISMATCH",
                                message=(
                                    f"{gcode_name}.md5 digest mismatch: "
                                    f"declared={declared_md5!r}, actual={actual_md5!r}. "
                                    "Run recompute_plate_gcode_md5() after editing G-code."
                                ),
                                severity=Severity.CRITICAL,
                                is_hard_fail=True,
                            )
                        )
                elif enforce_real_checks:
                    warnings.append(
                        SlicerWarning(
                            code="GCODE_MD5_MISSING",
                            message=(
                                f"Real slicer archive is missing {gcode_name}.md5 integrity "
                                "sidecar; run recompute_plate_gcode_md5() before LAN upload."
                            ),
                            severity=Severity.WARN,
                            is_hard_fail=False,
                        )
                    )

                if enforce_real_checks and (strict_p2s_checks is True or target_is_p2s):
                    missing_parts: list[str] = []
                    if not parsed_gc.has_p2s_start_gcode:
                        missing_parts.append("';======== P2S start gcode' header")
                    if not parsed_gc.has_bed_heat_m140:
                        missing_parts.append("bed heating command (M140 S>0)")
                    if not parsed_gc.has_nozzle_heat_m109:
                        missing_parts.append("nozzle heating command (M109 S>0)")
                    if missing_parts:
                        warnings.append(
                            SlicerWarning(
                                code="MACHINE_START_GCODE_MISMATCH",
                                message=(
                                    f"{gcode_name} failed P2S start G-code verification: missing "
                                    + ", ".join(missing_parts)
                                    + " (possible non-P2S or fallback slicer profile)."
                                ),
                                severity=Severity.CRITICAL,
                                is_hard_fail=True,
                            )
                        )
    except (
        ET.ParseError,
        zipfile.BadZipFile,
        zlib.error,
        ValueError,
        RuntimeError,
        EOFError,
        OverflowError,
    ) as exc:
        return SlicerQAReport(
            ok=False,
            status="fail",
            plate_path=str(p_path),
            plate_sha256=plate_sha256,
            model_sha256=model_sha256,
            message=f"Failed to parse sliced archive {p_path.name}: {exc}",
        )

    if estimated_time_s == 0 and gcode_time_s > 0:
        estimated_time_s = gcode_time_s

    sum_used_g = sum(f.used_g for f in filaments)
    sum_flush_g = sum(f.flush_g for f in filaments)

    filament_by_slot = {f.slot: f for f in filaments}
    gcode_waste_g_by_slot: dict[int, float] = {}
    for slot_k in set(flush_mm_by_slot) | set(prime_tower_mm_by_slot):
        waste_mm = flush_mm_by_slot.get(slot_k, 0.0) + prime_tower_mm_by_slot.get(slot_k, 0.0)
        if waste_mm > 0.0:
            gcode_waste_g_by_slot[slot_k] = waste_mm * _grams_per_mm_for_slot(
                slot_k, filament_by_slot
            )
    gcode_integrated_waste_g = sum(gcode_waste_g_by_slot.values())

    # Priority: 1. real G-code FLUSH_START/VFLUSH_START/Prime tower integration,
    # 2. G-code header flush comment, 3. legacy mock XML flush_g attribute fallback.
    if gcode_integrated_waste_g > 0.0:
        total_flush_g = round(gcode_integrated_waste_g, 4)
        filaments = [
            f.model_copy(update={"flush_g": round(gcode_waste_g_by_slot.get(f.slot, 0.0), 4)})
            for f in filaments
        ]
    elif gcode_flush_g > 0.0:
        total_flush_g = round(gcode_flush_g, 4)
    elif sum_flush_g > 0.0:
        total_flush_g = round(sum_flush_g, 4)
    else:
        total_flush_g = 0.0

    if weight_meta_g > 0.0:
        total_weight_g = round(weight_meta_g, 4)
    elif sum_used_g > 0.0:
        # Purge is a breakdown of the material used. Never bill it twice.
        total_weight_g = round(sum_used_g, 4)
    else:
        total_weight_g = round(gcode_weight_g, 4)

    if layer_count <= 0:
        warnings.append(
            SlicerWarning(
                code="SLICE_ZERO_LAYERS",
                message=(
                    "Sliced archive reports 0 layers; verify model geometry sits inside the "
                    "P2S build volume and slicer settings loaded properly."
                ),
                severity=Severity.FAIL,
                is_hard_fail=True,
            )
        )
    if total_weight_g <= 0.0:
        warnings.append(
            SlicerWarning(
                code="SLICE_ZERO_WEIGHT",
                message=(
                    "Sliced archive reports 0.0 g total filament weight (likely missing filament "
                    "density from an unresolved profile fallback)."
                ),
                severity=Severity.FAIL,
                is_hard_fail=True,
            )
        )

    flush_warn_ratio = (
        profile.ams_flush_warn_ratio if profile is not None else AMS_FLUSH_WARN_RATIO
    )
    flush_ratio = round(total_flush_g / total_weight_g, 4) if total_weight_g > 0.0 else 0.0
    flush_warning = flush_ratio > flush_warn_ratio

    if flush_warning:
        warnings.append(
            SlicerWarning(
                code="AMS_FLUSH_HIGH",
                message=(
                    f"AMS purge waste is {flush_ratio * 100:.1f}% of total print weight "
                    f"({total_flush_g:.1f} g / {total_weight_g:.1f} g), exceeding the "
                    f"{flush_warn_ratio * 100:.0f}% threshold. Consider splitting by color "
                    "or batching multiple copies on the plate."
                ),
                severity=Severity.WARN,
                is_hard_fail=False,
            )
        )

    if preset == "fit_coupon_rd":
        exceeded: list[str] = []
        if estimated_time_s > FIT_COUPON_MAX_TIME_S:
            exceeded.append(f"time {estimated_time_s} s > {FIT_COUPON_MAX_TIME_S} s (15 min)")
        if total_weight_g > FIT_COUPON_MAX_WEIGHT_G:
            exceeded.append(f"filament {total_weight_g:.2f} g > {FIT_COUPON_MAX_WEIGHT_G:.1f} g")
        if exceeded:
            warnings.append(
                SlicerWarning(
                    code="COUPON_BUDGET_EXCEEDED",
                    message=(
                        "Fit-Test Coupon exceeds fast-coupon budget ("
                        + ", ".join(exceeded)
                        + "). Trim the coupon to only the mating feature (<= 15 min / <= 15 g)."
                    ),
                    severity=Severity.WARN,
                    is_hard_fail=False,
                )
            )

    has_hard_fail = has_floating or any(w.is_hard_fail for w in warnings)
    if has_hard_fail:
        status = "fail"
        ok = False
        summary = (
            "Slicer QA failed: floating region or critical printability warning detected."
            if has_floating
            else "Slicer QA failed due to critical slicer warning."
        )
    elif flush_warning or warnings:
        status = "warn"
        ok = True
        summary = (
            f"Sliced with {len(warnings)} warning(s) "
            f"(flush ratio {flush_ratio * 100:.1f}%, {len(toolchanges)} toolchanges)."
        )
    else:
        status = "pass"
        ok = True
        summary = (
            f"Sliced cleanly: {layer_count} layers, {total_weight_g:.1f} g, "
            f"{estimated_time_s // 60} min, {len(toolchanges)} AMS toolchanges."
        )

    active_slice_slots = {
        f.slot for f in filaments if f.slot >= 1 and (f.used_g > 0.0 or f.used_m > 0.0)
    }
    if not active_slice_slots:
        active_slice_slots = {f.slot for f in filaments if f.slot >= 1}
    filament_slots = sorted(active_slice_slots | {s for s in gcode_filament_slots if s >= 1})

    return SlicerQAReport(
        ok=ok,
        status=status,
        slicer_version=slicer_version,
        plate_path=str(p_path),
        plate_sha256=plate_sha256,
        model_sha256=model_sha256,
        estimated_time_s=estimated_time_s,
        layer_count=layer_count,
        total_weight_g=total_weight_g,
        total_flush_g=total_flush_g,
        flush_ratio=flush_ratio,
        flush_warning=flush_warning,
        filament_slots=filament_slots,
        filament_usage=filaments,
        toolchanges=toolchanges,
        toolchange_count=len(toolchanges),
        label_object_enabled=label_object_enabled,
        plate_objects=plate_objects,
        has_floating_region_warning=has_floating,
        warnings=warnings,
        message=summary,
    )


# ---------------------------------------------------------------------------
# Pure-stdlib 3MF bounds inspection & centered CAD -> Bambu plate translation
# ---------------------------------------------------------------------------
def _parse_3mf_transform(raw: str | None) -> tuple[float, ...]:
    """Parse a 12-float 3MF row-vector affine matrix, defaulting to identity."""
    if not raw or not raw.strip():
        return _IDENTITY_3MF_TRANSFORM
    parts = raw.strip().split()
    if len(parts) != 12:
        return _IDENTITY_3MF_TRANSFORM
    try:
        vals = tuple(float(tok) for tok in parts)
    except ValueError:
        return _IDENTITY_3MF_TRANSFORM
    if not all(math.isfinite(v) for v in vals):
        return _IDENTITY_3MF_TRANSFORM
    return vals


def _compose_3mf_transforms(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, ...]:
    """Compose two 4x3 row-vector 3MF affine matrices (apply ``a`` first, then ``b``)."""
    out = [0.0] * 12
    for r in range(3):
        ra = r * 3
        for c in range(3):
            out[ra + c] = a[ra] * b[c] + a[ra + 1] * b[3 + c] + a[ra + 2] * b[6 + c]
    for c in range(3):
        out[9 + c] = a[9] * b[c] + a[10] * b[3 + c] + a[11] * b[6 + c] + b[9 + c]
    return tuple(out)


def _format_3mf_transform(matrix: tuple[float, ...]) -> str:
    """Format a 12-float 3MF transform string without trailing zeros or ``-0``."""
    tokens: list[str] = []
    for val in matrix:
        cleaned = 0.0 if abs(val) < 1e-12 else val
        tok = f"{cleaned:.6f}".rstrip("0").rstrip(".")
        tokens.append(tok or "0")
    return " ".join(tokens)


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _get_attr_local(el: ET.Element, local_name: str) -> str | None:
    if local_name in el.attrib:
        return el.attrib[local_name]
    suffix = f"}}{local_name}"
    for key, val in el.attrib.items():
        if key.endswith(suffix):
            return val
    return None


def _inspect_3mf_xy_bounds(
    threemf_path: Path,
) -> tuple[float, float, float, float] | None:
    """Compute world XY bounds ``(min_x, max_x, min_y, max_y)`` of a ``.3mf`` using pure stdlib."""
    if not threemf_path.is_file() or not zipfile.is_zipfile(threemf_path):
        return None
    with zipfile.ZipFile(threemf_path, "r") as zf:
        member_map: dict[str, str] = {}
        for name in zf.namelist():
            if not _is_safe_zip_member(name):
                raise ValueError(f"Unsafe ZIP entry path in 3MF archive: {name!r}")
            member_map[name.lower().lstrip("/")] = name

        root_key = "3d/3dmodel.model"
        if root_key not in member_map:
            return None

        parsed_roots: dict[str, ET.Element] = {}
        objects_by_file: dict[str, dict[str, ET.Element]] = {}
        local_bbox_cache: dict[
            tuple[str, str], tuple[float, float, float, float, float, float] | None
        ] = {}

        def _load_model(norm_key: str) -> tuple[ET.Element, dict[str, ET.Element]] | None:
            if norm_key in parsed_roots:
                return parsed_roots[norm_key], objects_by_file[norm_key]
            actual_name = member_map.get(norm_key)
            if actual_name is None:
                return None
            raw_xml = _read_zip_member_bounded(zf, actual_name, _MAX_XML_BYTES)
            root_el = _safe_xml_fromstring(raw_xml)
            obj_map: dict[str, ET.Element] = {}
            for child in root_el:
                if _local_tag(child.tag) == "resources":
                    for res_el in child:
                        if _local_tag(res_el.tag) == "object" and "id" in res_el.attrib:
                            obj_map[res_el.attrib["id"]] = res_el
            parsed_roots[norm_key] = root_el
            objects_by_file[norm_key] = obj_map
            return root_el, obj_map

        root_loaded = _load_model(root_key)
        if root_loaded is None:
            return None
        root_el, root_objs = root_loaded

        min_x = math.inf
        max_x = -math.inf
        min_y = math.inf
        max_y = -math.inf

        def _update_xy(x_val: float, y_val: float) -> None:
            nonlocal min_x, max_x, min_y, max_y
            if x_val < min_x:
                min_x = x_val
            if x_val > max_x:
                max_x = x_val
            if y_val < min_y:
                min_y = y_val
            if y_val > max_y:
                max_y = y_val

        def _local_mesh_bbox(
            file_key: str, obj_id: str, mesh_el: ET.Element
        ) -> tuple[float, float, float, float, float, float] | None:
            cache_key = (file_key, obj_id)
            if cache_key in local_bbox_cache:
                return local_bbox_cache[cache_key]
            lx0 = ly0 = lz0 = math.inf
            lx1 = ly1 = lz1 = -math.inf
            found_any = False
            for child in mesh_el:
                if _local_tag(child.tag) != "vertices":
                    continue
                for v_el in child:
                    if _local_tag(v_el.tag) != "vertex":
                        continue
                    try:
                        vx = float(v_el.attrib["x"])
                        vy = float(v_el.attrib["y"])
                        vz = float(v_el.attrib["z"])
                    except (KeyError, ValueError):
                        continue
                    if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)):
                        continue
                    found_any = True
                    if vx < lx0:
                        lx0 = vx
                    if vx > lx1:
                        lx1 = vx
                    if vy < ly0:
                        ly0 = vy
                    if vy > ly1:
                        ly1 = vy
                    if vz < lz0:
                        lz0 = vz
                    if vz > lz1:
                        lz1 = vz
            result = (lx0, lx1, ly0, ly1, lz0, lz1) if found_any else None
            local_bbox_cache[cache_key] = result
            return result

        def _visit_object(
            file_key: str,
            obj_id: str,
            matrix: tuple[float, ...],
            visiting: frozenset[tuple[str, str]],
            depth: int = 0,
        ) -> None:
            if depth > 16 or (file_key, obj_id) in visiting:
                return
            loaded = _load_model(file_key)
            if loaded is None:
                return
            _, obj_map = loaded
            obj_el = obj_map.get(obj_id)
            if obj_el is None:
                return
            next_visiting = visiting | {(file_key, obj_id)}
            is_axis_aligned = (
                abs(matrix[1]) < 1e-12
                and abs(matrix[2]) < 1e-12
                and abs(matrix[3]) < 1e-12
                and abs(matrix[5]) < 1e-12
                and abs(matrix[6]) < 1e-12
                and abs(matrix[7]) < 1e-12
            )
            for child in obj_el:
                tag = _local_tag(child.tag)
                if tag == "mesh":
                    if is_axis_aligned:
                        lb = _local_mesh_bbox(file_key, obj_id, child)
                        if lb is not None:
                            lx0, lx1, ly0, ly1, _lz0, _lz1 = lb
                            wx0 = lx0 * matrix[0] + matrix[9]
                            wx1 = lx1 * matrix[0] + matrix[9]
                            wy0 = ly0 * matrix[4] + matrix[10]
                            wy1 = ly1 * matrix[4] + matrix[10]
                            _update_xy(wx0, wy0)
                            _update_xy(wx1, wy1)
                    else:
                        for sub in child:
                            if _local_tag(sub.tag) != "vertices":
                                continue
                            for v_el in sub:
                                if _local_tag(v_el.tag) != "vertex":
                                    continue
                                try:
                                    vx = float(v_el.attrib["x"])
                                    vy = float(v_el.attrib["y"])
                                    vz = float(v_el.attrib["z"])
                                except (KeyError, ValueError):
                                    continue
                                if not (
                                    math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)
                                ):
                                    continue
                                wx = vx * matrix[0] + vy * matrix[3] + vz * matrix[6] + matrix[9]
                                wy = vx * matrix[1] + vy * matrix[4] + vz * matrix[7] + matrix[10]
                                _update_xy(wx, wy)
                elif tag == "components":
                    for comp in child:
                        if _local_tag(comp.tag) != "component":
                            continue
                        comp_oid = comp.attrib.get("objectid")
                        if not comp_oid:
                            continue
                        comp_path = _get_attr_local(comp, "path")
                        target_key = (
                            comp_path.lstrip("/").lower()
                            if comp_path and comp_path.strip()
                            else file_key
                        )
                        comp_m = _parse_3mf_transform(comp.attrib.get("transform"))
                        _visit_object(
                            target_key,
                            comp_oid,
                            _compose_3mf_transforms(comp_m, matrix),
                            next_visiting,
                            depth + 1,
                        )

        build_items: list[ET.Element] = []
        for child in root_el:
            if _local_tag(child.tag) == "build":
                for item in child:
                    if _local_tag(item.tag) == "item" and "objectid" in item.attrib:
                        build_items.append(item)

        if build_items:
            for item in build_items:
                item_m = _parse_3mf_transform(item.attrib.get("transform"))
                _visit_object(root_key, item.attrib["objectid"], item_m, frozenset())
        else:
            for oid in root_objs:
                _visit_object(root_key, oid, _IDENTITY_3MF_TRANSFORM, frozenset())

    if not all(math.isfinite(v) for v in (min_x, max_x, min_y, max_y)):
        return None
    return (min_x, max_x, min_y, max_y)


def _register_xml_namespaces(raw_xml: bytes) -> None:
    """Register standard 3MF namespaces and any prefixes declared in ``raw_xml``."""
    for prefix, uri in _STD_3MF_NAMESPACES.items():
        ET.register_namespace(prefix, uri)
    for m_ns in _XMLNS_DECL_RE.finditer(raw_xml[:4096]):
        prefix_b, uri_b = m_ns.group(1), m_ns.group(2)
        prefix_s = prefix_b.decode("ascii", errors="ignore") if prefix_b else ""
        uri_s = uri_b.decode("utf-8", errors="ignore")
        if uri_s:
            ET.register_namespace(prefix_s, uri_s)


def _is_bbs_3mf_model_xml(raw_xml: bytes) -> bool:
    """Return True if ``3D/3dmodel.model`` declares Bambu Studio BBS project headers."""
    try:
        root = _safe_xml_fromstring(raw_xml)
    except (ET.ParseError, ValueError):
        return False
    for child in root:
        if _local_tag(child.tag) != "metadata":
            continue
        m_name = (child.attrib.get("name") or "").strip()
        m_val = (child.text or "").strip()
        if m_name == "BambuStudio:3mfVersion":
            return True
        if m_name == "Application" and m_val.lower().startswith("bambustudio"):
            return True
    return False


def _strip_bbs_3mf_headers(root: ET.Element) -> bool:
    """Remove ``BambuStudio:3mfVersion`` / ``Application: BambuStudio*`` metadata nodes."""
    removed = False
    for child in list(root):
        if _local_tag(child.tag) != "metadata":
            continue
        m_name = (child.attrib.get("name") or "").strip()
        m_val = (child.text or "").strip()
        if m_name == "BambuStudio:3mfVersion" or (
            m_name == "Application" and m_val.lower().startswith("bambustudio")
        ):
            root.remove(child)
            removed = True
    return removed


def _normalize_vt_tray_extruder_in_model_settings(raw_xml: bytes) -> tuple[bytes, bool]:
    """Remap external ``vt_tray`` ``extruder="254"`` -> ``"1"`` in temp ``working.3mf``."""
    try:
        root = _safe_xml_fromstring(raw_xml)
    except (ET.ParseError, ValueError):
        return raw_xml, False
    changed = False
    for meta in root.iter("metadata"):
        if (meta.attrib.get("key") or "").strip().lower() == "extruder":
            raw_val = (meta.attrib.get("value") or "").strip()
            if raw_val == str(VT_TRAY_SLOT):
                meta.attrib["value"] = "1"
                changed = True
    if not changed:
        return raw_xml, False
    return b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="utf-8"), True


def _translate_3mf_to_plate_frame(
    src_3mf: Path,
    dst_3mf: Path,
    *,
    build_volume_mm: tuple[float, float, float] = BUILD_VOLUME_MM,
    strip_project_settings: bool = False,
    replacement_project_settings: bytes | None = None,
) -> tuple[Path, bool]:
    """Translate centered CAD ``[-bx/2, +bx/2]`` 3MF into Bambu ``[0, bx]`` plate coords.

    Never mutates ``src_3mf``. Protects Bambu Studio ``02.09.02.62`` from ``Slic3r::CLI::run``
    NULL-pointer SIGSEGV on partial or missing ``Metadata/project_settings.config``:
    - When ``src_3mf`` is a BBS Project 3MF (``BambuStudio:3mfVersion`` or
      ``Application: BambuStudio*``) and ``replacement_project_settings`` is supplied,
      replaces/injects ``Metadata/project_settings.config`` with the complete flattened P2S
      config (preserving ``3D/Objects/*.model``, ``model_settings.config``, and
      ``custom_gcode_per_layer.xml`` Z-swaps).
    - When ``strip_project_settings=True`` without replacement on a BBS 3MF, strips both
      ``Metadata/project_settings.config`` and the BBS header tags so ``load_bbs_3mf`` never
      runs on an empty config.
    - When ``strip_project_settings=True`` on a non-BBS 3MF, removes
      ``Metadata/project_settings.config`` cleanly.
    - Remaps external ``vt_tray`` ``extruder="254"`` -> ``"1"`` inside temporary
      ``Metadata/model_settings.config`` so Bambu CLI never indexes filament #254 out-of-bounds.
    """
    bounds = _inspect_3mf_xy_bounds(src_3mf)
    bx, by, _bz = build_volume_mm
    half_x = bx / 2.0
    half_y = by / 2.0

    needs_shift = False
    if bounds is not None:
        min_x, max_x, min_y, max_y = bounds
        is_centered_cad = min_x < -0.5 or min_y < -0.5
        fits_centered_bed = (
            min_x >= -half_x - 0.5
            and max_x <= half_x + 0.5
            and min_y >= -half_y - 0.5
            and max_y <= half_y + 0.5
        )
        needs_shift = is_centered_cad and fits_centered_bed

    has_project_settings = False
    is_bbs_3mf = False
    has_vt_tray_extruder = False
    if src_3mf.is_file() and zipfile.is_zipfile(src_3mf):
        with zipfile.ZipFile(src_3mf, "r") as zchk:
            names = zchk.namelist()
            has_project_settings = any(
                n.lower() == "metadata/project_settings.config" for n in names
            )
            model_entry = next((n for n in names if n.lower() == "3d/3dmodel.model"), None)
            if model_entry is not None and _is_safe_zip_member(model_entry):
                is_bbs_3mf = _is_bbs_3mf_model_xml(
                    _read_zip_member_bounded(zchk, model_entry, _MAX_XML_BYTES)
                )
            ms_entry = next(
                (n for n in names if n.lower() == "metadata/model_settings.config"), None
            )
            if ms_entry is not None and _is_safe_zip_member(ms_entry):
                ms_raw = _read_zip_member_bounded(zchk, ms_entry, _MAX_XML_BYTES)
                has_vt_tray_extruder = f'"{VT_TRAY_SLOT}"'.encode() in ms_raw

    replace_ps = bool(is_bbs_3mf and replacement_project_settings is not None)
    needs_strip = bool(strip_project_settings and has_project_settings and not replace_ps)
    strip_bbs_headers = bool(needs_strip and is_bbs_3mf)

    if not needs_shift and not replace_ps and not needs_strip and not has_vt_tray_extruder:
        return src_3mf, False

    with zipfile.ZipFile(src_3mf, "r") as zin:
        entries: dict[str, bytes] = {}
        model_key: str | None = None
        ps_key: str | None = None
        ms_key: str | None = None
        for name in zin.namelist():
            if not _is_safe_zip_member(name):
                raise ValueError(f"Unsafe ZIP entry path in 3MF archive: {name!r}")
            low = name.lower()
            if needs_strip and low == "metadata/project_settings.config":
                continue
            if replace_ps and low == "metadata/project_settings.config":
                ps_key = name
                continue
            data = _read_zip_member_bounded(zin, name, _MAX_GCODE_BYTES)
            entries[name] = data
            if low == "3d/3dmodel.model":
                model_key = name
            elif low == "metadata/model_settings.config":
                ms_key = name

    if replace_ps and replacement_project_settings is not None:
        entries[ps_key or "Metadata/project_settings.config"] = replacement_project_settings

    ms_changed = False
    if ms_key is not None and has_vt_tray_extruder:
        entries[ms_key], ms_changed = _normalize_vt_tray_extruder_in_model_settings(entries[ms_key])

    if (needs_shift or strip_bbs_headers) and model_key is not None:
        raw_model_xml = entries[model_key]
        _register_xml_namespaces(raw_model_xml)
        root = _safe_xml_fromstring(raw_model_xml)

        if strip_bbs_headers:
            _strip_bbs_3mf_headers(root)

        if needs_shift:
            shifted_items = 0
            for child in root:
                if _local_tag(child.tag) == "build":
                    for item in child:
                        if _local_tag(item.tag) == "item":
                            mat = list(_parse_3mf_transform(item.attrib.get("transform")))
                            mat[9] += half_x
                            mat[10] += half_y
                            item.attrib["transform"] = _format_3mf_transform(tuple(mat))
                            shifted_items += 1

            if shifted_items == 0:
                for el in root.iter():
                    if _local_tag(el.tag) == "vertex" and "x" in el.attrib and "y" in el.attrib:
                        try:
                            vx = float(el.attrib["x"]) + half_x
                            vy = float(el.attrib["y"]) + half_y
                        except ValueError:
                            continue
                        el.attrib["x"] = f"{vx:.6f}"
                        el.attrib["y"] = f"{vy:.6f}"

        entries[model_key] = b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(
            root, encoding="utf-8"
        )
    elif (
        needs_shift
        and model_key is None
        and not replace_ps
        and not needs_strip
        and not ms_changed
    ):
        return src_3mf, False

    dst_3mf.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst_3mf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, payload in entries.items():
            zout.writestr(name, payload)
    return dst_3mf, needs_shift and model_key is not None


# ---------------------------------------------------------------------------
# Subprocess result.json structured error parsing & CLI execution
# ---------------------------------------------------------------------------
def _parse_cli_failure_warnings(
    tmp_root: Path,
    exit_code: int,
    stderr_tail: str,
) -> tuple[list[SlicerWarning], str]:
    """Read ``tmp_root/result.json`` (if present) and emit structured CLI failure warnings."""
    result_path = tmp_root / "result.json"
    return_code: int | None = None
    return_code_string = ""
    error_string = ""

    if result_path.is_file():
        try:
            raw_bytes = result_path.read_bytes()
            if len(raw_bytes) <= _MAX_XML_BYTES:
                data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
                if isinstance(data, dict):
                    rc_val = data.get("return_code")
                    if isinstance(rc_val, int) and not isinstance(rc_val, bool):
                        return_code = rc_val
                    rcs_val = data.get("return_code_string")
                    if isinstance(rcs_val, str):
                        return_code_string = rcs_val.strip()
                    err_val = data.get("error_string")
                    if isinstance(err_val, str):
                        error_string = err_val.strip()
        except (OSError, json.JSONDecodeError):
            pass

    combined_l = f"{return_code_string} {error_string} {stderr_tail}".lower()
    detail = error_string or stderr_tail or f"exit={exit_code}"

    if (
        return_code == -63
        or exit_code == 193
        or "by_object_collision" in combined_l
        or "print-by-object" in combined_l
        or "too close to others" in combined_l
    ):
        code = "CLI_SLICING_BY_OBJECT_COLLISION"
        msg = (
            f"Bambu Studio print-by-object toolhead collision (return_code={return_code or -63}, "
            f"exit={exit_code}; P2S extruder_clearance_radius={EXTRUDER_CLEARANCE_RADIUS_MM:g} "
            f"mm): {detail}"
        )
    elif (
        return_code == -50
        or exit_code == 206
        or "nothing to be sliced" in combined_l
        or "outside the print volume" in combined_l
        or "no object fully inside" in combined_l
    ):
        code = "CLI_OUTSIDE_PRINT_VOLUME"
        msg = (
            f"Bambu Studio reported object outside print volume / empty plate "
            f"(return_code={return_code if return_code is not None else -50}, exit={exit_code}): "
            f"{detail}"
        )
    elif return_code_string:
        code = return_code_string
        msg = f"Bambu Studio CLI failed ({code}, exit={exit_code}): {detail}"
    elif return_code is not None and return_code != 0:
        code = f"CLI_RETURN_CODE_{abs(return_code)}"
        msg = f"Bambu Studio CLI failed (return_code={return_code}, exit={exit_code}): {detail}"
    else:
        code = f"CLI_EXIT_{exit_code}"
        msg = f"Bambu Studio CLI failed (exit={exit_code}): {detail}"

    warning = SlicerWarning(
        code=code,
        message=msg,
        severity=Severity.FAIL,
        is_hard_fail=True,
    )
    return [warning], detail


def _normalize_print_sequence(print_sequence: str) -> str:
    cleaned = " ".join(print_sequence.strip().lower().replace("_", " ").split())
    if cleaned in {"by layer", "by object"}:
        return cleaned
    raise ValueError(
        f"Invalid print_sequence {print_sequence!r}; expected 'by layer' or 'by object'."
    )


def _atomic_copy_file(src: Path, dst: Path) -> None:
    """Atomically copy ``src`` to ``dst`` via a same-directory temp file + ``os.replace``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copyfile(src, tmp_path)
        os.replace(tmp_path, dst)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _is_bundled_cli(cli: Path) -> bool:
    """Distinguish a native app bundle from standalone wrappers and fixture scripts."""
    if cli.parts[-3:] != ("Contents", "MacOS", "BambuStudio"):
        return False
    if cli.parents[2].suffix != ".app" or not (cli.parents[1] / "Info.plist").is_file():
        return False
    with cli.open("rb") as stream:
        # macOS 64-bit Mach-O or universal binary.
        return stream.read(4).hex() in {"cffaedfe", "feedfacf", "cafebabe", "cafebabf"}


def run_slicer_qa(
    model_path: Path | str,
    *,
    out_plate_path: Path | str | None = None,
    template_path: Path | str | None = None,
    cli_path: Path | str | None = None,
    timeout_s: int = 180,
    profile: CalibrationProfile | None = None,
    print_sequence: str = "by layer",
    arrange: bool = False,
    preset: SlicerPreset = "standard",
    overrides: SlicerProfileOverrides | None = None,
) -> SlicerQAReport:
    """Run headless Bambu Studio CLI slicing and return a validated ``SlicerQAReport``.

    Returns an honest ``status="slicer_unavailable"`` (``ok=False``) when
    ``BambuStudio.app`` is not installed on the host.
    """
    seq_mode = _normalize_print_sequence(print_sequence)
    if preset not in VALID_SLICER_PRESETS:
        raise ValueError(
            f"Invalid slicer preset {preset!r}; expected one of {sorted(VALID_SLICER_PRESETS)}"
        )
    m_path = Path(model_path)
    if not m_path.is_file():
        raise FileNotFoundError(f"Model file not found: {m_path}")

    model_sha256 = compute_file_sha256(m_path)
    cli = detect_bambu_studio_cli(cli_path)
    if cli is None:
        expected = Path(cli_path) if cli_path is not None else get_bambu_studio_cli_path()
        return SlicerQAReport(
            ok=False,
            status="slicer_unavailable",
            model_sha256=model_sha256,
            message=(
                f"Bambu Studio CLI is not installed at {expected}. "
                "Install BambuStudio.app to enable Tier 2 headless slicing, "
                "or slice manually in Bambu Studio GUI."
            ),
        )

    plate_out = (
        Path(out_plate_path)
        if out_plate_path is not None
        else m_path.parent / IterationFiles.PLATE_GCODE_3MF
    )
    plate_out.parent.mkdir(parents=True, exist_ok=True)

    tpl = Path(template_path) if template_path is not None else get_p2s_template_path()
    build_vol = profile.build_volume_mm if profile is not None else BUILD_VOLUME_MM
    profiles_root = _find_bambu_profiles_dir(cli)
    bundled = _is_bundled_cli(cli)
    if bundled and profiles_root is None:
        return SlicerQAReport(
            ok=False,
            status="fail",
            model_sha256=model_sha256,
            message="Bambu Studio P2S profiles are missing. Cannot verify filament settings.",
        )

    with tempfile.TemporaryDirectory(prefix="harness_slice_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        use_template = tpl.is_file()
        if use_template:
            staged_input = inject_model_into_template(m_path, tpl, tmp_root / "working_tpl.3mf")
        else:
            staged_input = m_path

        # Build flattened P2S profile args BEFORE stripping embedded project_settings.config
        # so slot colors/types from model.3mf still flow into --load-filaments.
        profile_args: list[str] = []
        if profiles_root is not None:
            try:
                profile_args = _prepare_bambu_p2s_profile_args(
                    profiles_root,
                    tmp_root / "profiles",
                    model_3mf=m_path if m_path.suffix.lower() == ".3mf" else None,
                    profile=profile,
                    print_sequence=seq_mode,
                    preset=preset,
                    overrides=overrides,
                )
            except (OSError, ValueError) as exc:
                return SlicerQAReport(
                    ok=False,
                    status="fail",
                    model_sha256=model_sha256,
                    message=f"Cannot prepare P2S profiles: {exc}",
                )

        # Auto-translate canonical centered [-128, +128] CAD 3MF into Bambu [0, 256] plate coords.
        # For BBS 3MFs (BambuStudio:3mfVersion), replace Metadata/project_settings.config with the
        # complete flattened P2S JSON merged from p2s_machine + p2s_process + p2s_filament_slot_*
        # so Bambu Studio 02.09.02.62 load_bbs_3mf never crashes on empty/partial configs; for
        # non-BBS 3MFs, strip any legacy partial project_settings.config. Never mutates model.3mf.
        if staged_input.suffix.lower() == ".3mf":
            replacement_ps = (
                build_merged_project_settings_config(
                    tmp_root / "profiles",
                    build_height_mm=build_vol[2],
                )
                if profile_args
                else None
            )
            slice_input, _was_shifted = _translate_3mf_to_plate_frame(
                staged_input,
                tmp_root / "working.3mf",
                build_volume_mm=build_vol,
                strip_project_settings=bool(profile_args),
                replacement_project_settings=replacement_ps,
            )
        else:
            slice_input = staged_input

        export_basename = IterationFiles.PLATE_GCODE_3MF
        tmp_plate_out = tmp_root / export_basename

        cmd = [
            str(cli),
            "--slice",
            "0",
            "--arrange",
            "1" if arrange else "0",
            "--ensure-on-bed",
            "--outputdir",
            str(tmp_root),
            *profile_args,
            "--export-3mf",
            export_basename,
            str(slice_input),
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(tmp_root),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return SlicerQAReport(
                ok=False,
                status="fail",
                model_sha256=model_sha256,
                warnings=[
                    SlicerWarning(
                        code="CLI_TIMEOUT",
                        message=(
                            f"Bambu Studio CLI timed out after {timeout_s} s slicing {m_path.name}."
                        ),
                        severity=Severity.FAIL,
                        is_hard_fail=True,
                    )
                ],
                message=f"Bambu Studio CLI timed out after {timeout_s} s slicing {m_path.name}.",
            )
        except OSError as exc:
            return SlicerQAReport(
                ok=False,
                status="fail",
                model_sha256=model_sha256,
                warnings=[
                    SlicerWarning(
                        code="CLI_LAUNCH_ERROR",
                        message=f"Failed to launch Bambu Studio CLI ({cli}): {exc}",
                        severity=Severity.FAIL,
                        is_hard_fail=True,
                    )
                ],
                message=f"Failed to launch Bambu Studio CLI ({cli}): {exc}",
            )

        if proc.returncode != 0 or not tmp_plate_out.is_file():
            stderr_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
            cli_warnings, detail = _parse_cli_failure_warnings(
                tmp_root, proc.returncode, stderr_tail
            )
            return SlicerQAReport(
                ok=False,
                status="fail",
                model_sha256=model_sha256,
                warnings=cli_warnings,
                message=(
                    f"Bambu Studio CLI failed ({cli_warnings[0].code}, exit={proc.returncode}) "
                    f"while slicing {m_path.name}: {detail}"
                ),
            )

        report = parse_sliced_3mf(
            tmp_plate_out,
            model_sha256=model_sha256,
            profile=profile,
            preset=preset,
            strict_p2s_checks=True if bundled else None,
        )
        if not report.ok:
            return report.model_copy(update={"plate_path": None, "plate_sha256": None})
        from harness.guards._artifact_proofs import is_single_plate_archive

        if (
            not is_single_plate_archive(tmp_plate_out)
            or compute_file_sha256(m_path) != model_sha256
        ):
            return SlicerQAReport(
                ok=False,
                status="fail",
                model_sha256=model_sha256,
                message="Expected exactly plate_1 from an unchanged model.",
            )
        if bundled and (report.slicer_version or "").strip().lower() in {"", "unknown"}:
            return SlicerQAReport(
                ok=False,
                status="fail",
                model_sha256=model_sha256,
                message="The sliced archive lacks a Bambu Studio version.",
            )
        if bundled:
            for usage in report.filament_usage:
                if not (usage.used_g or usage.used_m):
                    continue
                slot = usage.slot if usage.slot != VT_TRAY_SLOT else 1
                config = tmp_root / "profiles" / f"p2s_filament_slot_{slot}.json"
                expected_material = ""
                if config.is_file():
                    loaded = json.loads(config.read_bytes())
                    material = _extract_first_scalar(loaded.get("filament_type"))
                    expected_material = normalize_material_id(str(material or ""))
                sliced_material = normalize_material_id(usage.material)
                if not expected_material or expected_material != sliced_material:
                    return SlicerQAReport(
                        ok=False,
                        status="fail",
                        model_sha256=model_sha256,
                        message=(
                            f"Slot {slot}: expected {expected_material!r}, "
                            f"sliced {usage.material!r}."
                        ),
                    )
        _atomic_copy_file(tmp_plate_out, plate_out)
        return report.model_copy(
            update={
                "plate_path": str(plate_out),
                "source": "bambu_cli" if bundled else "synthetic",
            }
        )


__all__ = [
    "SlicerPreset",
    "SlicerProfileOverrides",
    "_find_bambu_profiles_dir",
    "_inspect_3mf_filament_hints",
    "_prepare_bambu_p2s_profile_args",
    "_resolve_bambu_profile_chain",
    "_select_bambu_filament_profile",
    "_set_profile_value",
    "detect_bambu_studio_cli",
    "extract_plate_objects_from_3mf",
    "inject_model_into_template",
    "parse_sliced_3mf",
    "recompute_plate_gcode_md5",
    "run_slicer_qa",
]

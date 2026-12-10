"""Stage-only PA & Flow calibration slicing, G-code verifier, and measurement recorder.

Clean-room implementation for Bambu Lab P2S + AMS 2 Pro:
- Strictly **STAGE-ONLY**: ZERO print actuation, ZERO MQTT/FTPS uploads, ZERO ``--start``.
- Locates bundled Bambu Studio calibration assets (``pa_pattern.3mf``,
  ``flowrate-test-pass1.3mf`` [9 tiles], ``flowrate-test-pass2.3mf`` [10 tiles]) with a
  configurable override path for isolated unit tests.
- Slices calibration plates headlessly via Bambu Studio CLI inside an isolated temporary
  ``--outputdir`` (zero ``result.json`` leaks into the workspace), using single-filament
  flattened P2S profiles from :mod:`harness.validators.bambu_profiles`.
- Replaces or injects ``M900 K<val>`` strictly via ``re.sub`` / ``re.subn`` (never skipping
  when a profile or G-code already defines ``M900 K``) and refreshes
  ``Metadata/plate_1.gcode.md5`` via :func:`harness.validators.slicer_qa.recompute_plate_gcode_md5`.
- Deterministically verifies calibration ``.gcode.3mf`` archives:
  - ``M624`` / ``M625`` object boundaries (stack-safe, filtering multi-object timelapse masks)
  - Per-tile ``G1``/``G2``/``G3`` ``E`` extrusion sums supporting both relative (``M83``) and
    absolute (``M82`` + ``G92 E...``) extrusion
  - Exact tile counts (9 for Flow Pass 1, 10 for Flow Pass 2), strict monotonic ordering,
    per-tile ``E_i / E_0`` within ``±4%`` of the expected modifier curve, span ratios
    (``max/min > 1.35`` for Pass 1, ``> 1.07`` for Pass 2)
  - Dynamic material heating commands (``M140`` / ``M109`` matching the material profile)
  - Valid ``Metadata/plate_1.gcode.md5`` integrity sidecar
- Records structured measurements to ``prints/<pNNN>/postmortem/calibration.json`` for
  human-gated harvesting by :mod:`harness.memory.retro_harvest` (NEVER edits ``workshop/``).
"""

from __future__ import annotations

import base64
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
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO, Final, Literal, cast

from pydantic import Field, model_validator

from harness.config import (
    BUILD_VOLUME_MM,
    DEFAULT_PLATE_TYPE,
    EXTRUDER_CLEARANCE_DIST_TO_ROD_MM,
    EXTRUDER_CLEARANCE_HEIGHT_TO_ROD_MM,
    EXTRUDER_CLEARANCE_RADIUS_MM,
    PRINT_ID_RE,
    PrintFiles,
    ProjectFiles,
    get_bambu_studio_cli_path,
    get_calibration_path,
)
from harness.contracts import (
    CalibrationProfile,
    HarnessModel,
    MaterialCalibration,
    MaterialId,
    Severity,
    Sha256Hex,
    normalize_material_id,
    utc_now,
)
from harness.io_atomic import atomic_write_text
from harness.io_atomic import sha256_file as compute_file_sha256
from harness.mesh.threemf import MAX_XML_BYTES, is_safe_zip_member, read_zip_member_bounded
from harness.mesh.threemf import safe_xml_fromstring as _safe_xml_fromstring
from harness.validators.bambu_profiles import (
    P2S_MACHINE_PROFILE,
    P2S_PROCESS_PROFILE,
    _set_profile_value,
    apply_pressure_advance_to_filament,
    find_bambu_profiles_dir,
    index_bambu_profiles,
    resolve_bambu_bed_type,
    resolve_bambu_profile_chain,
    select_bambu_filament_profile,
)
from harness.validators.slicer_qa import (
    detect_bambu_studio_cli,
    parse_sliced_3mf,
    recompute_plate_gcode_md5,
)

CalibrationMode = Literal["pa", "flow1", "flow2"]
VALID_CALIBRATION_MODES: Final[frozenset[str]] = frozenset({"pa", "flow1", "flow2"})

CALIB_ASSET_REL_PATHS: Final[dict[CalibrationMode, str]] = {
    "pa": "pressure_advance/pa_pattern.3mf",
    "flow1": "filament_flow/flowrate-test-pass1.3mf",
    "flow2": "filament_flow/flowrate-test-pass2.3mf",
}

FLOW_PASS1_TILE_COUNT: Final[int] = 9
FLOW_PASS2_TILE_COUNT: Final[int] = 10

FLOW_PASS1_MODIFIERS_PCT: Final[tuple[int, ...]] = (-20, -15, -10, -5, 0, 5, 10, 15, 20)
FLOW_PASS2_MODIFIERS_PCT: Final[tuple[int, ...]] = (-9, -8, -7, -6, -5, -4, -3, -2, -1, 0)

FLOW_PASS1_MODIFIER_BY_NAME: Final[dict[str, float]] = {
    (f"flowrate_m{abs(pct)}" if pct < 0 else f"flowrate_{pct}"): round(1.0 + pct / 100.0, 4)
    for pct in FLOW_PASS1_MODIFIERS_PCT
}
FLOW_PASS2_MODIFIER_BY_NAME: Final[dict[str, float]] = {
    (f"flowrate_m{abs(pct)}" if pct < 0 else f"flowrate_{pct}"): round(1.0 + pct / 100.0, 4)
    for pct in FLOW_PASS2_MODIFIERS_PCT
}

FLOW_PASS1_MIN_SPAN_RATIO: Final[float] = 1.35
FLOW_PASS2_MIN_SPAN_RATIO: Final[float] = 1.07
FLOW_RATIO_TOLERANCE: Final[float] = 0.04
DEFAULT_TEMP_TOLERANCE_C: Final[float] = 5.0

CALIBRATION_RECORD_FILENAME: Final[str] = "calibration.json"

_MAX_GCODE_BYTES: Final[int] = 256 * 1024 * 1024
_MAX_GCODE_LINE_CHARS: Final[int] = 1024 * 1024
_MD5_HEX_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-fA-F]{32}$")
_CONFIG_BLOCK_START_RE: Final[re.Pattern[str]] = re.compile(
    r"^;\s*CONFIG_BLOCK_START\b", re.IGNORECASE
)
_CONFIG_BLOCK_END_RE: Final[re.Pattern[str]] = re.compile(
    r"^;\s*CONFIG_BLOCK_END\b", re.IGNORECASE
)
_EXECUTABLE_BLOCK_START_RE: Final[re.Pattern[str]] = re.compile(
    r"^;\s*EXECUTABLE_BLOCK_START\b", re.IGNORECASE
)
_P2S_START_GCODE_RE: Final[re.Pattern[str]] = re.compile(
    r"^;\s*=+\s*P2S\s+start\s+gcode\b", re.IGNORECASE
)
_LAYER_MARKER_RE: Final[re.Pattern[str]] = re.compile(
    r"^;\s*(?:CHANGE_LAYER|LAYER_CHANGE)\b", re.IGNORECASE
)
_START_OBJ_COMMENT_RE: Final[re.Pattern[str]] = re.compile(
    r"^;\s*start\s+printing\s+object,\s*unique\s+label\s+id\s*:\s*(\d+)\b",
    re.IGNORECASE,
)
_FLOWRATE_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^flowrate_(m)?(\d+)$", re.IGNORECASE)
_M140_RE: Final[re.Pattern[str]] = re.compile(
    r"^M140\b[^;\r\n]*?\bS([+-]?(?:\d+(?:\.\d*)?|\.\d+))", re.IGNORECASE
)
_M109_RE: Final[re.Pattern[str]] = re.compile(
    r"^M109\b[^;\r\n]*?\bS([+-]?(?:\d+(?:\.\d*)?|\.\d+))", re.IGNORECASE
)
_M900_K_SUB_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)^([ \t]*M900\b[^;\r\n]*?\bK)"
    r"(?:[+-]?(?:\d+(?:\.\d*)?|\.\d+)|\[[^\]]+\]|\{[^}]+\})"
)
_M900_K_VAL_RE: Final[re.Pattern[str]] = re.compile(
    r"^M900\b[^;\r\n]*?\bK([+-]?(?:\d+(?:\.\d*)?|\.\d+))", re.IGNORECASE
)
_M624_RE: Final[re.Pattern[str]] = re.compile(r"^M624\s+(\S+)", re.IGNORECASE)
_M625_RE: Final[re.Pattern[str]] = re.compile(r"^M625\b", re.IGNORECASE)
_M82_RE: Final[re.Pattern[str]] = re.compile(r"^M82\b", re.IGNORECASE)
_M83_RE: Final[re.Pattern[str]] = re.compile(r"^M83\b", re.IGNORECASE)
_G92_RE: Final[re.Pattern[str]] = re.compile(r"^G92\b", re.IGNORECASE)
_G_MOVE_RE: Final[re.Pattern[str]] = re.compile(r"^G0?[0123]\b", re.IGNORECASE)
_E_PARAM_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:^|\s)E([+-]?(?:\d+(?:\.\d*)?|\.\d+))", re.IGNORECASE
)
_P2S_VARIANT_LIST_KEYS: Final[frozenset[str]] = frozenset(
    {
        "nozzle_temperature",
        "nozzle_temperature_initial_layer",
        "filament_flow_ratio",
    }
)


# ---------------------------------------------------------------------------
# Structured Pydantic Models
# ---------------------------------------------------------------------------
class FlowTileMeasurement(HarnessModel):
    """Per-tile extrusion verification breakdown parsed from ``M624``/``M625`` blocks."""

    tile_index: int = Field(ge=0)
    object_name: str = Field(min_length=1)
    m624_token: str = Field(min_length=1)
    identify_id: int | None = None
    expected_modifier: float = Field(gt=0.0)
    expected_ratio: float = Field(gt=0.0)
    extrusion_mm: float
    actual_ratio: float
    relative_error: float
    within_tolerance: bool


class CalibrationVerificationFinding(HarnessModel):
    """Diagnostic finding emitted by :func:`verify_calibration_gcode_3mf`."""

    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    severity: Severity = Severity.FAIL
    is_hard_fail: bool = True


class CalibrationVerificationReport(HarnessModel):
    """Deterministic verification result for a staged PA or Flow ``.gcode.3mf``."""

    ok: bool
    mode: CalibrationMode
    material_id: str
    plate_path: str
    plate_sha256: Sha256Hex | None = None
    md5_valid: bool = False
    declared_md5: str | None = None
    actual_md5: str | None = None
    has_p2s_start_gcode: bool = False
    observed_bed_temps_c: list[float] = Field(default_factory=list)
    observed_nozzle_temps_c: list[float] = Field(default_factory=list)
    expected_bed_temp_c: float | None = None
    expected_nozzle_temp_c: float | None = None
    observed_pa_k_values: list[float] = Field(default_factory=list)
    expected_tile_count: int | None = None
    observed_tile_count: int = 0
    tiles: list[FlowTileMeasurement] = Field(default_factory=list)
    monotonic_extrusion: bool | None = None
    max_min_ratio: float | None = None
    min_required_span_ratio: float | None = None
    max_abs_relative_error: float | None = None
    findings: list[CalibrationVerificationFinding] = Field(default_factory=list)
    summary: str = ""


class CalibrationStageResult(HarnessModel):
    """Stage-only result from slicing and verifying a Bambu P2S calibration plate."""

    ok: bool
    status: Literal["staged", "slicer_unavailable", "slice_failed", "verification_failed"]
    mode: CalibrationMode
    material_id: str
    asset_path: str | None = None
    plate_path: str | None = None
    plate_sha256: Sha256Hex | None = None
    slicer_version: str | None = None
    estimated_time_s: int = 0
    total_weight_g: float = 0.0
    applied_base_flow_ratio: float | None = None
    applied_pressure_advance_k: float | None = None
    verification: CalibrationVerificationReport | None = None
    message: str = ""


class CalibrationMeasurementRecord(HarnessModel):
    """Recorded PA / Flow measurement in ``prints/<pNNN>/postmortem/calibration.json``."""

    schema_version: str = "1.0"
    project_id: str = Field(min_length=1)
    print_id: str = Field(pattern=r"^p\d{3}$")
    material_id: str = Field(min_length=1)
    mode: Literal["pa", "flow1", "flow2", "combined"] = "combined"
    pressure_advance_k: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    flow_ratio: float | None = Field(default=None, ge=0.5, le=1.5, allow_inf_nan=False)
    pass1_selected_pct: float | None = Field(default=None, ge=-50.0, le=50.0, allow_inf_nan=False)
    pass2_selected_pct: float | None = Field(default=None, ge=-20.0, le=20.0, allow_inf_nan=False)
    base_flow_ratio: float | None = Field(default=None, ge=0.5, le=1.5, allow_inf_nan=False)
    plate_path: str | None = None
    plate_sha256: Sha256Hex | None = None
    notes: str = ""
    recorded_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _require_at_least_one_measurement(self) -> CalibrationMeasurementRecord:
        if self.pressure_advance_k is None and self.flow_ratio is None:
            raise ValueError(
                "At least one of pressure_advance_k or flow_ratio must be provided in a "
                "calibration measurement record."
            )
        return self


# ---------------------------------------------------------------------------
# Asset Discovery
# ---------------------------------------------------------------------------
def find_bambu_calib_dir(
    cli_path: Path | str | None = None,
    *,
    calib_dir: Path | str | None = None,
) -> Path | None:
    """Locate Bambu Studio's bundled ``Resources/calib`` directory.

    Precedence:
    1. Explicit ``calib_dir`` override argument.
    2. ``HARNESS_BAMBU_CALIB_DIR`` environment variable.
    3. ``Resources/calib`` (or ``resources/calib``) relative to the detected Bambu Studio CLI.
    """
    if calib_dir is not None:
        explicit = Path(calib_dir).expanduser()
        return explicit.resolve() if explicit.is_dir() else None

    env_calib = os.environ.get("HARNESS_BAMBU_CALIB_DIR")
    if env_calib:
        env_path = Path(env_calib).expanduser()
        if env_path.is_dir():
            return env_path.resolve()

    cli = detect_bambu_studio_cli(cli_path)
    if cli is None:
        cli_candidate = Path(cli_path) if cli_path is not None else get_bambu_studio_cli_path()
    else:
        cli_candidate = cli

    candidates = [
        cli_candidate.parent.parent / "Resources" / "calib",
        cli_candidate.parent / "resources" / "calib",
        cli_candidate.parent.parent / "resources" / "calib",
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand.resolve()
    return None


def resolve_calibration_asset(
    mode: CalibrationMode,
    *,
    cli_path: Path | str | None = None,
    calib_dir: Path | str | None = None,
) -> Path:
    """Resolve the bundled ``.3mf`` calibration asset path for ``mode``."""
    if mode not in CALIB_ASSET_REL_PATHS:
        raise ValueError(
            f"Invalid calibration mode {mode!r}; expected one of {sorted(VALID_CALIBRATION_MODES)}"
        )
    root = find_bambu_calib_dir(cli_path, calib_dir=calib_dir)
    rel = CALIB_ASSET_REL_PATHS[mode]
    if root is None:
        raise FileNotFoundError(
            f"Bambu Studio calibration directory not found for asset {rel!r}. "
            "Install BambuStudio.app or pass --calib-dir / HARNESS_BAMBU_CALIB_DIR."
        )
    asset = (root / rel).resolve()
    if not asset.is_relative_to(root) or not asset.is_file():
        raise FileNotFoundError(
            f"Calibration asset {rel!r} not found under {root} (expected {asset})."
        )
    return asset


# ---------------------------------------------------------------------------
# M900 K Post-Processing (re.sub) + MD5 Recomputation
# ---------------------------------------------------------------------------
def _format_k_value(k_value: float) -> str:
    """Format a finite Pressure Advance K factor cleanly (e.g. ``0.025`` -> ``'0.025'``)."""
    if not math.isfinite(k_value) or not (0.0 <= k_value <= 1.0):
        raise ValueError(f"pressure_advance_k must be finite in [0.0, 1.0]; got {k_value!r}")
    text = f"{k_value:.4f}".rstrip("0")
    if text.endswith("."):
        text += "0"
    return text


def replace_or_inject_m900_k(gcode_text: str, k_value: float) -> tuple[str, int]:
    """Replace existing active ``M900 K...`` via ``re.sub`` or insert when missing.

    Strictly operates on executable G-code outside ``; CONFIG_BLOCK_START`` ..
    ``; CONFIG_BLOCK_END`` and skips commented ``; M900`` lines. Never skips when
    the G-code already defines one or more active ``M900 K<old>`` commands.

    Returns ``(updated_gcode, replaced_count)`` where ``replaced_count == 0`` indicates
    a fresh ``M900 K<val> L1000 M10`` command was inserted.
    """
    k_str = _format_k_value(k_value)
    lines = gcode_text.splitlines(keepends=True)
    if not lines:
        return f"M900 K{k_str} L1000 M10 ; calibrated pressure advance\n", 0

    in_config_block = False
    replaced_count = 0
    out_lines: list[str] = []
    insert_idx: int | None = None
    first_config_idx: int | None = None
    after_exec_idx: int | None = None

    for line in lines:
        stripped = line.strip()
        if _CONFIG_BLOCK_START_RE.match(stripped):
            in_config_block = True
            if first_config_idx is None:
                first_config_idx = len(out_lines)
            out_lines.append(line)
            continue
        if _CONFIG_BLOCK_END_RE.match(stripped):
            in_config_block = False
            out_lines.append(line)
            continue

        if in_config_block:
            out_lines.append(line)
            continue

        if _EXECUTABLE_BLOCK_START_RE.match(stripped) or _P2S_START_GCODE_RE.match(stripped):
            out_lines.append(line)
            after_exec_idx = len(out_lines)
            continue

        if insert_idx is None and (
            _LAYER_MARKER_RE.match(stripped) or _M624_RE.match(stripped.split(";", 1)[0].strip())
        ):
            insert_idx = len(out_lines)

        if not stripped.startswith(";"):
            updated_line, n_subs = _M900_K_SUB_RE.subn(rf"\g<1>{k_str}", line, count=1)
            if n_subs > 0:
                replaced_count += n_subs
                out_lines.append(updated_line)
                continue

        out_lines.append(line)

    if replaced_count > 0:
        return "".join(out_lines), replaced_count

    inject_line = f"M900 K{k_str} L1000 M10 ; calibrated pressure advance\n"
    target_idx = (
        insert_idx
        if insert_idx is not None
        else (
            after_exec_idx
            if after_exec_idx is not None
            else (first_config_idx if first_config_idx is not None else len(out_lines))
        )
    )
    if target_idx > 0 and not out_lines[target_idx - 1].endswith(("\n", "\r")):
        out_lines[target_idx - 1] += "\n"
    out_lines.insert(target_idx, inject_line)
    return "".join(out_lines), 0


def patch_gcode_3mf_pressure_advance(
    threemf_path: Path | str,
    k_value: float,
    *,
    out_path: Path | str | None = None,
) -> tuple[dict[str, str], int]:
    """Post-process ``Metadata/plate_*.gcode`` with ``M900 K<k_value>`` and recompute MD5.

    Writes atomically via a same-directory temp file and calls
    :func:`harness.validators.slicer_qa.recompute_plate_gcode_md5` so
    ``Metadata/plate_1.gcode.md5`` stays cryptographically synchronized.
    """
    _format_k_value(k_value)  # Validate early before touching archive
    src = Path(threemf_path)
    if not src.is_file():
        raise FileNotFoundError(f"Sliced 3MF archive not found: {src}")
    if not zipfile.is_zipfile(src):
        raise zipfile.BadZipFile(f"File {src.name} is not a valid ZIP/.3mf archive")

    dst = Path(out_path) if out_path is not None else src
    entries: list[tuple[str, int, bytes]] = []
    gcode_found = False
    total_replaced = 0

    with zipfile.ZipFile(src, "r") as zin:
        for info in zin.infolist():
            name = info.filename
            if not is_safe_zip_member(name):
                raise ValueError(f"Unsafe ZIP entry path in archive: {name!r}")
            payload = read_zip_member_bounded(zin, name, _MAX_GCODE_BYTES)
            low = name.lower()
            if low.startswith("metadata/plate_") and low.endswith(".gcode"):
                gcode_found = True
                text = payload.decode("utf-8", errors="replace")
                updated_text, replaced = replace_or_inject_m900_k(text, k_value)
                total_replaced += replaced
                payload = updated_text.encode("utf-8")
            entries.append((name, info.compress_type, payload))

    if not gcode_found:
        raise ValueError(f"Archive {src.name} contains no Metadata/plate_*.gcode entries")

    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for name, comp_type, payload in entries:
                zout.writestr(
                    name,
                    payload,
                    compress_type=(
                        comp_type
                        if comp_type in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
                        else zipfile.ZIP_DEFLATED
                    ),
                )
        os.replace(tmp_path, dst)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    digests = recompute_plate_gcode_md5(dst)
    return digests, total_replaced


# ---------------------------------------------------------------------------
# Deterministic G-code Verifier (M624/M625 + G1 E + Heating + MD5)
# ---------------------------------------------------------------------------
def _decode_bambu_m624_bitmask(token: str) -> int | None:
    """Decode a canonical Bambu Studio 64/128-bit base64 ``M624`` object bitmask.

    Returns ``None`` for non-bitmask tokens (e.g. plain object identifiers in synthetic G-code)
    so human-readable test object names are never misclassified as multi-object masks.
    """
    if len(token) not in {12, 24}:
        return None
    if len(token) == 12 and not token.endswith("="):
        return None
    try:
        raw = base64.b64decode(token, validate=True)
    except (ValueError, TypeError):
        return None
    if len(raw) not in {8, 16}:
        return None
    if base64.b64encode(raw).decode("ascii") != token:
        return None
    return int.from_bytes(raw, "little")


def _parse_flowrate_object_modifier(name: str) -> float | None:
    """Parse ``flowrate_m20`` -> ``0.80`` or ``flowrate_15`` -> ``1.15``."""
    match = _FLOWRATE_NAME_RE.match(name.strip())
    if not match:
        return None
    neg = bool(match.group(1))
    pct = int(match.group(2))
    signed_pct = -pct if neg else pct
    return round(1.0 + signed_pct / 100.0, 4)


def _extract_slice_info_objects(zf: zipfile.ZipFile, name_by_lower: dict[str, str]) -> list[
    tuple[int, str]
]:
    """Return ordered ``[(identify_id, name), ...]`` from ``Metadata/slice_info.config``."""
    si_name = name_by_lower.get("metadata/slice_info.config")
    if si_name is None:
        return []
    try:
        raw = read_zip_member_bounded(zf, si_name, MAX_XML_BYTES)
        root = _safe_xml_fromstring(raw)
    except (ET.ParseError, ValueError, zipfile.BadZipFile, zlib.error):
        return []
    objs: list[tuple[int, str]] = []
    for obj_el in root.findall(".//plate/object"):
        raw_id = obj_el.attrib.get("identify_id") or obj_el.attrib.get("id")
        obj_name = (obj_el.attrib.get("name") or "").strip()
        if raw_id is None or not obj_name:
            continue
        try:
            oid = int(raw_id.strip())
        except ValueError:
            continue
        objs.append((oid, obj_name))
    return objs


def _lookup_material_cal(
    profile: CalibrationProfile | None,
    material_id: str,
) -> MaterialCalibration | None:
    if profile is None:
        return None
    norm = normalize_material_id(material_id)
    if norm in profile.materials:
        return profile.materials[norm]
    if norm == "pla_plus" and "pla_basic" in profile.materials:
        return profile.materials["pla_basic"]
    return None


def _iter_bounded_text_lines(stream: io.TextIOBase) -> Any:
    while True:
        line = stream.readline(_MAX_GCODE_LINE_CHARS + 1)
        if not line:
            break
        if len(line) > _MAX_GCODE_LINE_CHARS and not line.endswith(("\n", "\r")):
            raise ValueError(f"G-code line exceeds safety limit ({_MAX_GCODE_LINE_CHARS} chars)")
        yield line


def verify_calibration_gcode_3mf(
    plate_path: Path | str,
    *,
    mode: CalibrationMode,
    material_id: str = MaterialId.PLA_BASIC,
    profile: CalibrationProfile | None = None,
    expected_bed_temp_c: float | None = None,
    expected_nozzle_temp_c: float | None = None,
    expected_pa_k: float | None = None,
    ratio_tolerance: float = FLOW_RATIO_TOLERANCE,
    temp_tolerance_c: float = DEFAULT_TEMP_TOLERANCE_C,
    require_p2s_start_gcode: bool = True,
) -> CalibrationVerificationReport:
    """Deterministically verify a staged PA or Flow Pass 1/2 ``.gcode.3mf`` archive."""
    if mode not in VALID_CALIBRATION_MODES:
        raise ValueError(
            f"Invalid calibration mode {mode!r}; expected one of {sorted(VALID_CALIBRATION_MODES)}"
        )

    p_path = Path(plate_path)
    norm_mat = normalize_material_id(material_id)
    mat_cal = _lookup_material_cal(profile, norm_mat)

    exp_bed = (
        float(expected_bed_temp_c)
        if expected_bed_temp_c is not None
        else (float(mat_cal.bed_temp_c) if mat_cal is not None else None)
    )
    exp_noz = (
        float(expected_nozzle_temp_c)
        if expected_nozzle_temp_c is not None
        else (float(mat_cal.nozzle_temp_c) if mat_cal is not None else None)
    )
    exp_tiles = (
        FLOW_PASS1_TILE_COUNT
        if mode == "flow1"
        else (FLOW_PASS2_TILE_COUNT if mode == "flow2" else None)
    )
    min_span = (
        FLOW_PASS1_MIN_SPAN_RATIO
        if mode == "flow1"
        else (FLOW_PASS2_MIN_SPAN_RATIO if mode == "flow2" else None)
    )

    if not p_path.is_file():
        return CalibrationVerificationReport(
            ok=False,
            mode=mode,
            material_id=norm_mat,
            plate_path=str(p_path),
            expected_bed_temp_c=exp_bed,
            expected_nozzle_temp_c=exp_noz,
            expected_tile_count=exp_tiles,
            min_required_span_ratio=min_span,
            findings=[
                CalibrationVerificationFinding(
                    code="ARCHIVE_MISSING",
                    message=f"Calibration archive not found: {p_path}",
                )
            ],
            summary=f"Calibration archive not found: {p_path}",
        )

    plate_sha256 = compute_file_sha256(p_path)
    if not zipfile.is_zipfile(p_path):
        return CalibrationVerificationReport(
            ok=False,
            mode=mode,
            material_id=norm_mat,
            plate_path=str(p_path),
            plate_sha256=plate_sha256,
            expected_bed_temp_c=exp_bed,
            expected_nozzle_temp_c=exp_noz,
            expected_tile_count=exp_tiles,
            min_required_span_ratio=min_span,
            findings=[
                CalibrationVerificationFinding(
                    code="INVALID_ARCHIVE",
                    message=f"File {p_path.name} is not a valid ZIP/.3mf archive.",
                )
            ],
            summary=f"File {p_path.name} is not a valid ZIP/.3mf archive.",
        )

    findings: list[CalibrationVerificationFinding] = []
    declared_md5: str | None = None
    actual_md5: str | None = None
    md5_valid = False
    has_p2s_start = False
    bed_temps: list[float] = []
    nozzle_temps: list[float] = []
    pa_k_values: list[float] = []
    total_positive_e = 0.0

    # Ordered tile tracking
    tile_order: list[str] = []
    tile_extrusion: dict[str, float] = {}
    tile_label_id: dict[str, int] = {}
    tile_bit_idx: dict[str, int] = {}
    slice_objects: list[tuple[int, str]] = []

    try:
        with zipfile.ZipFile(p_path, "r") as zf:
            names = zf.namelist()
            name_by_lower: dict[str, str] = {}
            for name in names:
                if not is_safe_zip_member(name):
                    raise ValueError(f"Unsafe ZIP entry path in archive: {name!r}")
                name_by_lower.setdefault(name.lower(), name)

            gcode_member = name_by_lower.get("metadata/plate_1.gcode")
            if gcode_member is None:
                gcode_member = next(
                    (
                        n
                        for n in sorted(names)
                        if n.lower().startswith("metadata/plate_") and n.lower().endswith(".gcode")
                    ),
                    None,
                )
            if gcode_member is None:
                return CalibrationVerificationReport(
                    ok=False,
                    mode=mode,
                    material_id=norm_mat,
                    plate_path=str(p_path),
                    plate_sha256=plate_sha256,
                    expected_bed_temp_c=exp_bed,
                    expected_nozzle_temp_c=exp_noz,
                    expected_tile_count=exp_tiles,
                    min_required_span_ratio=min_span,
                    findings=[
                        CalibrationVerificationFinding(
                            code="GCODE_MISSING",
                            message=f"Archive {p_path.name} contains no Metadata/plate_1.gcode.",
                        )
                    ],
                    summary=f"Archive {p_path.name} contains no Metadata/plate_1.gcode.",
                )

            slice_objects = _extract_slice_info_objects(zf, name_by_lower)

            md5_member = name_by_lower.get(f"{gcode_member.lower()}.md5")
            if md5_member is not None:
                declared_md5 = (
                    read_zip_member_bounded(zf, md5_member, 4096)
                    .decode("utf-8", errors="replace")
                    .strip()
                )

            g_info = zf.getinfo(gcode_member)
            if g_info.file_size > _MAX_GCODE_BYTES:
                raise ValueError(
                    f"{gcode_member} exceeds G-code size cap ({g_info.file_size} bytes)"
                )

            hasher = hashlib.md5(usedforsecurity=False)
            bytes_read = 0
            in_config_block = False
            relative_e = False
            cur_e = 0.0
            pending_label_id: int | None = None
            m624_stack: list[str | None] = []

            raw_bytes = read_zip_member_bounded(zf, gcode_member, _MAX_GCODE_BYTES)
            bytes_read = len(raw_bytes)
            hasher.update(raw_bytes)
            actual_md5 = hasher.hexdigest().upper()

            text_stream = io.TextIOWrapper(
                cast(BinaryIO, io.BytesIO(raw_bytes)),
                encoding="utf-8",
                errors="replace",
            )
            for line in _iter_bounded_text_lines(text_stream):
                stripped = line.strip()
                if not stripped:
                    continue

                if stripped.startswith(";"):
                    if _CONFIG_BLOCK_START_RE.match(stripped):
                        in_config_block = True
                        continue
                    if _CONFIG_BLOCK_END_RE.match(stripped):
                        in_config_block = False
                        continue
                    if in_config_block:
                        continue
                    if _P2S_START_GCODE_RE.match(stripped):
                        has_p2s_start = True
                    m_lbl = _START_OBJ_COMMENT_RE.match(stripped)
                    if m_lbl:
                        pending_label_id = int(m_lbl.group(1))
                    continue

                if in_config_block:
                    continue

                code_part = stripped.split(";", 1)[0].strip()
                if not code_part:
                    continue

                m_bed = _M140_RE.match(code_part)
                if m_bed:
                    t_bed = float(m_bed.group(1))
                    if math.isfinite(t_bed) and t_bed > 0.0:
                        bed_temps.append(t_bed)
                    continue

                m_noz = _M109_RE.match(code_part)
                if m_noz:
                    t_noz = float(m_noz.group(1))
                    if math.isfinite(t_noz) and t_noz > 0.0:
                        nozzle_temps.append(t_noz)
                    continue

                m_pa = _M900_K_VAL_RE.match(code_part)
                if m_pa:
                    k_val = float(m_pa.group(1))
                    if math.isfinite(k_val):
                        pa_k_values.append(k_val)
                    continue

                m_624 = _M624_RE.match(code_part)
                if m_624:
                    token = m_624.group(1)
                    mask = _decode_bambu_m624_bitmask(token)
                    if mask is not None:
                        if mask == 0 or mask.bit_count() > 1:
                            # Multi-object timelapse/layer-end mask: push None sentinel so its
                            # matching M625 pops cleanly without polluting tile accounting.
                            m624_stack.append(None)
                            pending_label_id = None
                            continue
                        bit_idx = mask.bit_length() - 1
                        tile_bit_idx[token] = bit_idx
                    m624_stack.append(token)
                    if token not in tile_extrusion:
                        tile_order.append(token)
                        tile_extrusion[token] = 0.0
                    if pending_label_id is not None and token not in tile_label_id:
                        tile_label_id[token] = pending_label_id
                    pending_label_id = None
                    continue

                if _M625_RE.match(code_part):
                    if m624_stack:
                        m624_stack.pop()
                    pending_label_id = None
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
                                total_positive_e += delta_e
                            if m624_stack and m624_stack[-1] is not None:
                                active_tok = m624_stack[-1]
                                tile_extrusion[active_tok] += delta_e

            _ = bytes_read
    except (
        ET.ParseError,
        zipfile.BadZipFile,
        zlib.error,
        ValueError,
        RuntimeError,
        OSError,
    ) as exc:
        return CalibrationVerificationReport(
            ok=False,
            mode=mode,
            material_id=norm_mat,
            plate_path=str(p_path),
            plate_sha256=plate_sha256,
            expected_bed_temp_c=exp_bed,
            expected_nozzle_temp_c=exp_noz,
            expected_tile_count=exp_tiles,
            min_required_span_ratio=min_span,
            findings=[
                CalibrationVerificationFinding(
                    code="PARSE_ERROR",
                    message=f"Failed to parse calibration archive {p_path.name}: {exc}",
                )
            ],
            summary=f"Failed to parse calibration archive {p_path.name}: {exc}",
        )

    # 1. MD5 integrity sidecar verification
    if declared_md5 is None:
        findings.append(
            CalibrationVerificationFinding(
                code="GCODE_MD5_MISSING",
                message=(
                    "Missing Metadata/plate_1.gcode.md5 integrity sidecar; "
                    "run recompute_plate_gcode_md5()."
                ),
                severity=Severity.CRITICAL,
                is_hard_fail=True,
            )
        )
    elif actual_md5 is None or not _MD5_HEX_RE.match(declared_md5) or not hmac.compare_digest(
        declared_md5.upper(), actual_md5
    ):
        findings.append(
            CalibrationVerificationFinding(
                code="GCODE_MD5_MISMATCH",
                message=(
                    f"Metadata/plate_1.gcode.md5 mismatch: declared={declared_md5!r}, "
                    f"actual={actual_md5!r} (tampered or stale MD5 sidecar)."
                ),
                severity=Severity.CRITICAL,
                is_hard_fail=True,
            )
        )
    else:
        md5_valid = True

    # 2. P2S start G-code banner check
    if require_p2s_start_gcode and not has_p2s_start:
        findings.append(
            CalibrationVerificationFinding(
                code="MACHINE_START_GCODE_MISMATCH",
                message=(
                    "Calibration G-code is missing ';======== P2S start gcode' header "
                    "(possible wrong printer profile)."
                ),
                severity=Severity.CRITICAL,
                is_hard_fail=True,
            )
        )

    # 3. Dynamic material heating checks (M140 + M109)
    unique_bed_temps = sorted(set(bed_temps))
    unique_nozzle_temps = sorted(set(nozzle_temps))
    if not unique_bed_temps:
        findings.append(
            CalibrationVerificationFinding(
                code="MISSING_BED_HEATING",
                message="Calibration G-code contains no positive bed heating command (M140 S>0).",
                severity=Severity.CRITICAL,
                is_hard_fail=True,
            )
        )
    elif exp_bed is not None and not any(
        abs(t - exp_bed) <= temp_tolerance_c for t in unique_bed_temps
    ):
        findings.append(
            CalibrationVerificationFinding(
                code="BED_TEMP_MISMATCH",
                message=(
                    f"Bed heating M140 temps {unique_bed_temps} do not match expected "
                    f"{norm_mat} bed_temp_c={exp_bed:g} °C (±{temp_tolerance_c:g} °C)."
                ),
                severity=Severity.CRITICAL,
                is_hard_fail=True,
            )
        )

    if not unique_nozzle_temps:
        findings.append(
            CalibrationVerificationFinding(
                code="MISSING_NOZZLE_HEATING",
                message=(
                    "Calibration G-code contains no positive nozzle heating command (M109 S>0)."
                ),
                severity=Severity.CRITICAL,
                is_hard_fail=True,
            )
        )
    elif exp_noz is not None and not any(
        abs(t - exp_noz) <= temp_tolerance_c for t in unique_nozzle_temps
    ):
        findings.append(
            CalibrationVerificationFinding(
                code="NOZZLE_TEMP_MISMATCH",
                message=(
                    f"Nozzle heating M109 temps {unique_nozzle_temps} do not match expected "
                    f"{norm_mat} nozzle_temp_c={exp_noz:g} °C (±{temp_tolerance_c:g} °C)."
                ),
                severity=Severity.CRITICAL,
                is_hard_fail=True,
            )
        )

    # 4. Mode-specific verification
    distinct_pa_ks = sorted(set(pa_k_values))
    tiles: list[FlowTileMeasurement] = []
    monotonic_ok: bool | None = None
    max_min_ratio: float | None = None
    max_abs_err: float | None = None

    if mode == "pa":
        if len(distinct_pa_ks) < 2 or max(distinct_pa_ks) <= min(distinct_pa_ks):
            findings.append(
                CalibrationVerificationFinding(
                    code="PA_SWEEP_MISSING",
                    message=(
                        f"PA pattern G-code must sweep >= 2 distinct M900 K values; "
                        f"observed {distinct_pa_ks}."
                    ),
                    severity=Severity.FAIL,
                    is_hard_fail=True,
                )
            )
        if total_positive_e <= 0.0:
            findings.append(
                CalibrationVerificationFinding(
                    code="ZERO_EXTRUSION",
                    message="PA pattern G-code contains zero positive extrusion.",
                    severity=Severity.FAIL,
                    is_hard_fail=True,
                )
            )
    else:
        # Optional expected PA K check for Flow Pass 1 / Pass 2
        if expected_pa_k is not None:
            if not distinct_pa_ks:
                findings.append(
                    CalibrationVerificationFinding(
                        code="MISSING_PA_K",
                        message=(
                            f"Expected calibrated M900 K{expected_pa_k:.4f} in {mode} G-code, "
                            "but no active M900 K command was found."
                        ),
                        severity=Severity.FAIL,
                        is_hard_fail=True,
                    )
                )
            elif not any(abs(k - expected_pa_k) <= 1e-4 for k in distinct_pa_ks):
                findings.append(
                    CalibrationVerificationFinding(
                        code="PA_K_MISMATCH",
                        message=(
                            f"Observed M900 K values {distinct_pa_ks} do not match expected "
                            f"calibrated K={expected_pa_k:.4f}."
                        ),
                        severity=Severity.FAIL,
                        is_hard_fail=True,
                    )
                )

        assert exp_tiles is not None
        assert min_span is not None
        expected_curve = (
            [round(1.0 + pct / 100.0, 4) for pct in FLOW_PASS1_MODIFIERS_PCT]
            if mode == "flow1"
            else [round(1.0 + pct / 100.0, 4) for pct in FLOW_PASS2_MODIFIERS_PCT]
        )

        # Map each discovered M624 token -> (object_name, identify_id)
        name_by_identify_id = {oid: name for oid, name in slice_objects}
        resolved_entries: list[tuple[str, str, int | None, float]] = []
        for token in tile_order:
            oid = tile_label_id.get(token)
            obj_name: str | None = None
            if oid is not None and oid in name_by_identify_id:
                obj_name = name_by_identify_id[oid]
            elif token in tile_bit_idx:
                b_idx = tile_bit_idx[token]
                if 0 <= b_idx < len(slice_objects):
                    oid = slice_objects[b_idx][0]
                    obj_name = slice_objects[b_idx][1]
            if not obj_name:
                obj_name = token
            resolved_entries.append((token, obj_name, oid, round(tile_extrusion[token], 6)))

        if len(resolved_entries) != exp_tiles:
            findings.append(
                CalibrationVerificationFinding(
                    code="FLOW_TILE_COUNT_MISMATCH",
                    message=(
                        f"{mode} expected exactly {exp_tiles} M624 calibration tiles, "
                        f"but parsed {len(resolved_entries)}."
                    ),
                    severity=Severity.FAIL,
                    is_hard_fail=True,
                )
            )
        else:
            # Determine ordering & expected modifiers per tile
            parsed_mods = [_parse_flowrate_object_modifier(e[1]) for e in resolved_entries]
            if (
                all(m is not None for m in parsed_mods)
                and sorted(cast(list[float], parsed_mods)) == sorted(expected_curve)
            ):
                paired = sorted(
                    zip(resolved_entries, cast(list[float], parsed_mods), strict=True),
                    key=lambda item: item[1],
                )
            else:
                paired = list(zip(resolved_entries, expected_curve, strict=True))

            # Anchor E_0 at the nominal 1.00 tile (flowrate_0) when present, else tile 0
            ref_pair = next((p for p in paired if abs(p[1] - 1.0) < 1e-6), paired[0])
            ref_e = ref_pair[0][3]
            ref_mod = ref_pair[1]

            if ref_e <= 0.0:
                findings.append(
                    CalibrationVerificationFinding(
                        code="FLOW_ZERO_REFERENCE_EXTRUSION",
                        message=(
                            f"Reference tile {ref_pair[0][1]!r} has non-positive extrusion "
                            f"({ref_e:.4f} mm)."
                        ),
                        severity=Severity.FAIL,
                        is_hard_fail=True,
                    )
                )
            else:
                out_of_tol_details: list[str] = []
                for idx, ((token, obj_name, oid, ext_mm), exp_mod) in enumerate(paired):
                    exp_ratio = exp_mod / ref_mod
                    act_ratio = ext_mm / ref_e
                    rel_err = (act_ratio - exp_ratio) / exp_ratio
                    within = abs(rel_err) <= ratio_tolerance
                    if not within:
                        out_of_tol_details.append(
                            f"{obj_name}: actual={act_ratio:.4f} vs expected={exp_ratio:.4f} "
                            f"({rel_err * 100:+.2f}%)"
                        )
                    tiles.append(
                        FlowTileMeasurement(
                            tile_index=idx,
                            object_name=obj_name,
                            m624_token=token,
                            identify_id=oid,
                            expected_modifier=exp_mod,
                            expected_ratio=round(exp_ratio, 6),
                            extrusion_mm=round(ext_mm, 4),
                            actual_ratio=round(act_ratio, 6),
                            relative_error=round(rel_err, 6),
                            within_tolerance=within,
                        )
                    )

                max_abs_err = round(max(abs(t.relative_error) for t in tiles), 6)

                # Strict monotonic extrusion ordering across ascending flow modifiers
                non_mono_pairs: list[str] = []
                for i in range(len(tiles) - 1):
                    if not (tiles[i].extrusion_mm < tiles[i + 1].extrusion_mm):
                        non_mono_pairs.append(
                            f"{tiles[i].object_name}({tiles[i].extrusion_mm:.3f}) >= "
                            f"{tiles[i + 1].object_name}({tiles[i + 1].extrusion_mm:.3f})"
                        )
                monotonic_ok = len(non_mono_pairs) == 0
                if not monotonic_ok:
                    findings.append(
                        CalibrationVerificationFinding(
                            code="FLOW_NON_MONOTONIC",
                            message=(
                                "Per-tile extrusion is not strictly monotonic across expected "
                                f"flow curve: {'; '.join(non_mono_pairs)}."
                            ),
                            severity=Severity.FAIL,
                            is_hard_fail=True,
                        )
                    )

                if out_of_tol_details:
                    findings.append(
                        CalibrationVerificationFinding(
                            code="FLOW_RATIO_OUT_OF_TOLERANCE",
                            message=(
                                f"Per-tile E_i/E_0 ratio exceeded ±{ratio_tolerance * 100:.1f}% "
                                f"tolerance: {'; '.join(out_of_tol_details)}."
                            ),
                            severity=Severity.FAIL,
                            is_hard_fail=True,
                        )
                    )

                min_e = min(t.extrusion_mm for t in tiles)
                max_e = max(t.extrusion_mm for t in tiles)
                if min_e <= 0.0:
                    findings.append(
                        CalibrationVerificationFinding(
                            code="FLOW_SPAN_TOO_NARROW",
                            message=(
                                f"Minimum tile extrusion is non-positive ({min_e:.4f} mm); "
                                f"cannot meet max/min > {min_span:.2f}."
                            ),
                            severity=Severity.FAIL,
                            is_hard_fail=True,
                        )
                    )
                else:
                    max_min_ratio = round(max_e / min_e, 6)
                    if not (max_min_ratio > min_span):
                        findings.append(
                            CalibrationVerificationFinding(
                                code="FLOW_SPAN_TOO_NARROW",
                                message=(
                                    f"{mode} extrusion span max/min={max_min_ratio:.4f} does not "
                                    f"exceed required threshold > {min_span:.2f}."
                                ),
                                severity=Severity.FAIL,
                                is_hard_fail=True,
                            )
                        )

    ok = not any(f.is_hard_fail for f in findings)
    if ok:
        if mode == "pa":
            summary = (
                f"PA calibration plate verified ({norm_mat}): {len(distinct_pa_ks)} distinct "
                f"M900 K steps ({distinct_pa_ks[0]:g}..{distinct_pa_ks[-1]:g}), "
                f"bed={unique_bed_temps}, nozzle={unique_nozzle_temps}, MD5 valid."
            )
        else:
            summary = (
                f"{mode} calibration plate verified ({norm_mat}): {len(tiles)} monotonic tiles, "
                f"max/min={max_min_ratio:.4f} (> {min_span:.2f}), "
                f"max |err|={(max_abs_err or 0.0) * 100:.2f}% (<= {ratio_tolerance * 100:.1f}%), "
                "MD5 valid."
            )
    else:
        codes = ", ".join(f.code for f in findings if f.is_hard_fail)
        summary = f"Calibration verification failed ({mode}, {norm_mat}): {codes}."

    return CalibrationVerificationReport(
        ok=ok,
        mode=mode,
        material_id=norm_mat,
        plate_path=str(p_path),
        plate_sha256=plate_sha256,
        md5_valid=md5_valid,
        declared_md5=declared_md5,
        actual_md5=actual_md5,
        has_p2s_start_gcode=has_p2s_start,
        observed_bed_temps_c=unique_bed_temps,
        observed_nozzle_temps_c=unique_nozzle_temps,
        expected_bed_temp_c=exp_bed,
        expected_nozzle_temp_c=exp_noz,
        observed_pa_k_values=distinct_pa_ks,
        expected_tile_count=exp_tiles,
        observed_tile_count=len(tile_order),
        tiles=tiles,
        monotonic_extrusion=monotonic_ok,
        max_min_ratio=max_min_ratio,
        min_required_span_ratio=min_span,
        max_abs_relative_error=max_abs_err,
        findings=findings,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# Stage-Only Calibration Slicing Pipeline
# ---------------------------------------------------------------------------
def _inject_flow_model_settings(
    src_3mf: Path,
    dst_3mf: Path,
    modifier_by_name: dict[str, float],
) -> None:
    """Create a temporary 3MF copy injecting per-object ``print_flow_ratio`` metadata."""
    with zipfile.ZipFile(src_3mf, "r") as zin:
        entries: dict[str, bytes] = {}
        model_key: str | None = None
        for name in zin.namelist():
            if not is_safe_zip_member(name):
                raise ValueError(f"Unsafe ZIP entry path in calibration 3MF: {name!r}")
            if name.lower() == "metadata/project_settings.config":
                continue
            data = read_zip_member_bounded(zin, name, _MAX_GCODE_BYTES)
            entries[name] = data
            if name.lower() == "3d/3dmodel.model":
                model_key = name

    if model_key is None:
        raise ValueError(f"Calibration 3MF {src_3mf.name} is missing 3D/3dmodel.model")

    root = _safe_xml_fromstring(entries[model_key])
    cfg_lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<config>"]
    matched_count = 0
    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1] if "}" in el.tag else el.tag
        if tag != "object" or "id" not in el.attrib:
            continue
        oid = el.attrib["id"].strip()
        oname = (el.attrib.get("name") or f"object_{oid}").strip()
        ratio = modifier_by_name.get(oname)
        if ratio is None:
            parsed = _parse_flowrate_object_modifier(oname)
            ratio = parsed if parsed is not None else 1.0
        else:
            matched_count += 1
        cfg_lines.extend(
            [
                f'  <object id="{oid}">',
                f'    <metadata key="name" value="{oname}"/>',
                '    <metadata key="extruder" value="1"/>',
                f'    <metadata key="print_flow_ratio" value="{ratio:.4f}"/>',
                "  </object>",
            ]
        )
    cfg_lines.append("</config>")

    if matched_count != len(modifier_by_name):
        raise ValueError(
            f"Calibration 3MF {src_3mf.name} matched {matched_count}/{len(modifier_by_name)} "
            f"expected flowrate_* tile objects."
        )

    entries["Metadata/model_settings.config"] = ("\n".join(cfg_lines) + "\n").encode("utf-8")
    dst_3mf.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst_3mf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, payload in entries.items():
            zout.writestr(name, payload)


def _prepare_single_filament_p2s_profiles(
    profiles_root: Path,
    out_dir: Path,
    *,
    mode: CalibrationMode,
    material_id: str,
    profile: CalibrationProfile | None,
    base_flow_ratio: float | None,
    pressure_advance_k: float | None,
    nozzle_temp_c: int | None,
    bed_temp_c: int | None,
) -> tuple[list[str], int | None, int | None, float | None]:
    """Write single-filament flattened P2S machine/process/filament JSONs for calibration."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prof_index = index_bambu_profiles(profiles_root)
    norm_mat = normalize_material_id(material_id)
    mat_cal = _lookup_material_cal(profile, norm_mat)

    plate_type = profile.plate_type if profile is not None else DEFAULT_PLATE_TYPE
    bed_type_str, bed_temp_key, bed_init_temp_key = resolve_bambu_bed_type(plate_type)
    build_height_mm = profile.build_volume_mm[2] if profile is not None else BUILD_VOLUME_MM[2]

    machine_cfg = resolve_bambu_profile_chain(
        profiles_root, "machine", P2S_MACHINE_PROFILE, index=prof_index
    )
    _set_profile_value(machine_cfg, "curr_bed_type", bed_type_str)
    _set_profile_value(machine_cfg, "extruder_clearance_radius", EXTRUDER_CLEARANCE_RADIUS_MM)
    _set_profile_value(machine_cfg, "extruder_clearance_max_radius", EXTRUDER_CLEARANCE_RADIUS_MM)
    _set_profile_value(
        machine_cfg, "extruder_clearance_height_to_rod", EXTRUDER_CLEARANCE_HEIGHT_TO_ROD_MM
    )
    _set_profile_value(
        machine_cfg, "extruder_clearance_dist_to_rod", EXTRUDER_CLEARANCE_DIST_TO_ROD_MM
    )
    machine_cfg["from"] = "system"
    machine_cfg["instantiation"] = "true"
    if not str(machine_cfg.get("printer_settings_id") or "").strip():
        machine_cfg["printer_settings_id"] = str(machine_cfg.get("name") or P2S_MACHINE_PROFILE)
    if not str(machine_cfg.get("printable_height") or "").strip():
        machine_cfg["printable_height"] = str(round(build_height_mm))

    process_cfg = resolve_bambu_profile_chain(
        profiles_root, "process", P2S_PROCESS_PROFILE, index=prof_index
    )
    _set_profile_value(
        process_cfg,
        "xy_hole_compensation",
        profile.xy_hole_compensation_mm if profile is not None else 0.0,
    )
    _set_profile_value(
        process_cfg,
        "xy_contour_compensation",
        profile.xy_contour_compensation_mm if profile is not None else 0.0,
    )
    _set_profile_value(
        process_cfg,
        "elefant_foot_compensation",
        profile.elefant_foot_compensation_mm if profile is not None else 0.15,
    )
    _set_profile_value(process_cfg, "curr_bed_type", bed_type_str)
    _set_profile_value(process_cfg, "print_sequence", "by layer")
    _set_profile_value(process_cfg, "label_objects", "1")
    if mode == "pa":
        _set_profile_value(process_cfg, "layer_height", "0.20")
        _set_profile_value(process_cfg, "initial_layer_print_height", "0.25")
    process_cfg["from"] = "system"
    process_cfg["instantiation"] = "true"
    if not str(process_cfg.get("print_settings_id") or "").strip():
        process_cfg["print_settings_id"] = str(process_cfg.get("name") or P2S_PROCESS_PROFILE)

    fil_name = select_bambu_filament_profile(profiles_root, norm_mat, index=prof_index)
    fil_cfg = resolve_bambu_profile_chain(profiles_root, "filament", fil_name, index=prof_index)
    fil_cfg["from"] = "system"
    fil_cfg["instantiation"] = "true"
    raw_variants = fil_cfg.get("filament_extruder_variant")
    if not isinstance(raw_variants, list) or not raw_variants:
        fil_cfg["filament_extruder_variant"] = ["Direct Drive Standard"]

    eff_noz = (
        nozzle_temp_c
        if nozzle_temp_c is not None
        else (mat_cal.nozzle_temp_c if mat_cal is not None else None)
    )
    eff_bed = (
        bed_temp_c
        if bed_temp_c is not None
        else (mat_cal.bed_temp_c if mat_cal is not None else None)
    )
    eff_flow = (
        base_flow_ratio
        if base_flow_ratio is not None
        else (mat_cal.flow_ratio if mat_cal is not None else None)
    )
    if eff_noz is not None:
        _set_profile_value(fil_cfg, "nozzle_temperature", eff_noz, as_list=True)
        _set_profile_value(fil_cfg, "nozzle_temperature_initial_layer", eff_noz, as_list=True)
    if eff_bed is not None:
        _set_profile_value(fil_cfg, bed_temp_key, eff_bed, as_list=True)
        _set_profile_value(fil_cfg, bed_init_temp_key, eff_bed, as_list=True)
    if eff_flow is not None:
        _set_profile_value(fil_cfg, "filament_flow_ratio", eff_flow, as_list=True)

    # For Flow Pass 1/2, inject calibrated PA K into filament_start_gcode (never overwrite PA sweep)
    if mode != "pa" and pressure_advance_k is not None:
        apply_pressure_advance_to_filament(fil_cfg, pressure_advance_k)

    # Preserve Bambu Studio 02.09.02.62 3-element variant list alignment
    variant_len = len(fil_cfg["filament_extruder_variant"])
    if variant_len > 1:
        for key in _P2S_VARIANT_LIST_KEYS:
            cur = fil_cfg.get(key)
            if isinstance(cur, list) and len(cur) == 1:
                fil_cfg[key] = [cur[0]] * variant_len

    # Read back effective numeric flow/temps if profile defaults were used
    if eff_flow is None:
        raw_fr: Any = fil_cfg.get("filament_flow_ratio")
        first_fr: Any = raw_fr[0] if isinstance(raw_fr, list) and raw_fr else raw_fr
        if isinstance(first_fr, (int, float, str)) and not isinstance(first_fr, bool):
            try:
                eff_flow = float(first_fr)
            except ValueError:
                eff_flow = None

    machine_path = out_dir / "p2s_machine.json"
    process_path = out_dir / "p2s_process.json"
    filament_path = out_dir / "p2s_filament_calib.json"
    machine_path.write_text(json.dumps(machine_cfg, indent=2), encoding="utf-8")
    process_path.write_text(json.dumps(process_cfg, indent=2), encoding="utf-8")
    filament_path.write_text(json.dumps(fil_cfg, indent=2), encoding="utf-8")

    return (
        [
            "--load-settings",
            f"{machine_path};{process_path}",
            "--load-filaments",
            str(filament_path),
        ],
        eff_noz,
        eff_bed,
        eff_flow,
    )


def _atomic_copy_file(src: Path, dst: Path) -> None:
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


def _load_default_calibration(repo_root: Path | None) -> CalibrationProfile | None:
    cal_path = get_calibration_path(repo_root)
    if not cal_path.is_file():
        return None
    return CalibrationProfile.model_validate_json(cal_path.read_text(encoding="utf-8"))


def stage_calibration_plate(
    mode: CalibrationMode,
    *,
    out_plate_path: Path | str,
    material_id: str = MaterialId.PLA_BASIC,
    profile: CalibrationProfile | None = None,
    repo_root: Path | str | None = None,
    cli_path: Path | str | None = None,
    calib_dir: Path | str | None = None,
    base_flow_ratio: float | None = None,
    pressure_advance_k: float | None = None,
    nozzle_temp_c: int | None = None,
    bed_temp_c: int | None = None,
    timeout_s: int = 180,
) -> CalibrationStageResult:
    """Slice and deterministically verify a stage-only P2S calibration ``.gcode.3mf``.

    Strictly stage-only: never connects to a printer, uploads via FTPS, or starts a print.
    Runs Bambu Studio CLI strictly inside an isolated temporary ``--outputdir`` (zero
    ``result.json`` leaks into the repo or output directory).
    """
    if mode not in VALID_CALIBRATION_MODES:
        raise ValueError(
            f"Invalid calibration mode {mode!r}; expected one of {sorted(VALID_CALIBRATION_MODES)}"
        )
    if base_flow_ratio is not None and (
        not math.isfinite(base_flow_ratio) or not (0.5 <= base_flow_ratio <= 1.5)
    ):
        raise ValueError(
            f"base_flow_ratio must be finite in [0.5, 1.5]; got {base_flow_ratio!r}"
        )
    if pressure_advance_k is not None:
        _format_k_value(pressure_advance_k)
    if nozzle_temp_c is not None and not (100 <= nozzle_temp_c <= 350):
        raise ValueError(f"nozzle_temp_c must be in [100, 350]; got {nozzle_temp_c!r}")
    if bed_temp_c is not None and not (0 <= bed_temp_c <= 130):
        raise ValueError(f"bed_temp_c must be in [0, 130]; got {bed_temp_c!r}")

    norm_mat = normalize_material_id(material_id)
    resolved_repo = Path(repo_root).resolve() if repo_root is not None else None
    cal_profile = profile if profile is not None else _load_default_calibration(resolved_repo)
    mat_cal = _lookup_material_cal(cal_profile, norm_mat)

    eff_pa_k: float | None = None
    if mode != "pa":
        eff_pa_k = (
            pressure_advance_k
            if pressure_advance_k is not None
            else (mat_cal.pressure_advance_k if mat_cal is not None else None)
        )

    cli = detect_bambu_studio_cli(cli_path)
    if cli is None:
        expected = Path(cli_path) if cli_path is not None else get_bambu_studio_cli_path()
        return CalibrationStageResult(
            ok=False,
            status="slicer_unavailable",
            mode=mode,
            material_id=norm_mat,
            applied_base_flow_ratio=base_flow_ratio,
            applied_pressure_advance_k=eff_pa_k,
            message=(
                f"Bambu Studio CLI is not installed at {expected}. "
                "Install BambuStudio.app to stage P2S calibration plates."
            ),
        )

    asset_path = resolve_calibration_asset(mode, cli_path=cli, calib_dir=calib_dir)
    profiles_root = find_bambu_profiles_dir(cli)
    if profiles_root is None:
        return CalibrationStageResult(
            ok=False,
            status="slice_failed",
            mode=mode,
            material_id=norm_mat,
            asset_path=str(asset_path),
            applied_base_flow_ratio=base_flow_ratio,
            applied_pressure_advance_k=eff_pa_k,
            message=(
                f"Bundled Bambu BBL profiles directory not found relative to {cli}."
            ),
        )

    plate_out = Path(out_plate_path).resolve()

    with tempfile.TemporaryDirectory(prefix="harness_calib_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        slice_out_dir = tmp_root / "out"
        slice_out_dir.mkdir(parents=True, exist_ok=True)

        if mode == "flow1":
            working_3mf = tmp_root / "flowrate_pass1.3mf"
            _inject_flow_model_settings(asset_path, working_3mf, FLOW_PASS1_MODIFIER_BY_NAME)
            arrange_flag = "1"
        elif mode == "flow2":
            working_3mf = tmp_root / "flowrate_pass2.3mf"
            _inject_flow_model_settings(asset_path, working_3mf, FLOW_PASS2_MODIFIER_BY_NAME)
            arrange_flag = "1"
        else:
            # Preserve pa_pattern.3mf intact (custom_gcode_per_layer.xml + 1-filament structure)
            working_3mf = tmp_root / "pa_pattern.3mf"
            shutil.copyfile(asset_path, working_3mf)
            arrange_flag = "0"

        profile_args, eff_noz, eff_bed, eff_flow = _prepare_single_filament_p2s_profiles(
            profiles_root,
            tmp_root / "profiles",
            mode=mode,
            material_id=norm_mat,
            profile=cal_profile,
            base_flow_ratio=base_flow_ratio,
            pressure_advance_k=eff_pa_k,
            nozzle_temp_c=nozzle_temp_c,
            bed_temp_c=bed_temp_c,
        )

        export_basename = f"calib_{mode}_{norm_mat}.gcode.3mf"
        tmp_plate_out = slice_out_dir / export_basename
        cmd = [
            str(cli),
            "--slice",
            "0",
            "--arrange",
            arrange_flag,
            "--ensure-on-bed",
            "--outputdir",
            str(slice_out_dir),
            *profile_args,
            "--export-3mf",
            export_basename,
            str(working_3mf),
        ]

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(slice_out_dir),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return CalibrationStageResult(
                ok=False,
                status="slice_failed",
                mode=mode,
                material_id=norm_mat,
                asset_path=str(asset_path),
                applied_base_flow_ratio=eff_flow,
                applied_pressure_advance_k=eff_pa_k,
                message=(
                    f"Bambu Studio CLI timed out after {timeout_s} s slicing {asset_path.name}."
                ),
            )
        except OSError as exc:
            return CalibrationStageResult(
                ok=False,
                status="slice_failed",
                mode=mode,
                material_id=norm_mat,
                asset_path=str(asset_path),
                applied_base_flow_ratio=eff_flow,
                applied_pressure_advance_k=eff_pa_k,
                message=f"Failed to launch Bambu Studio CLI ({cli}): {exc}",
            )

        if proc.returncode != 0 or not tmp_plate_out.is_file():
            detail = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()[-400:]
            res_json = slice_out_dir / "result.json"
            if res_json.is_file():
                try:
                    rj_data = json.loads(res_json.read_text(encoding="utf-8", errors="replace"))
                    if isinstance(rj_data, dict) and rj_data.get("error_string"):
                        detail = str(rj_data["error_string"]).strip()
                except (OSError, json.JSONDecodeError):
                    pass
            return CalibrationStageResult(
                ok=False,
                status="slice_failed",
                mode=mode,
                material_id=norm_mat,
                asset_path=str(asset_path),
                applied_base_flow_ratio=eff_flow,
                applied_pressure_advance_k=eff_pa_k,
                message=(
                    f"Bambu Studio CLI failed (exit={proc.returncode}) slicing "
                    f"{asset_path.name}: {detail}"
                ),
            )

        # Post-process M900 K via re.sub and refresh MD5 when calibrating Flow with a known PA K
        if mode != "pa" and eff_pa_k is not None:
            patch_gcode_3mf_pressure_advance(tmp_plate_out, eff_pa_k)

        verification = verify_calibration_gcode_3mf(
            tmp_plate_out,
            mode=mode,
            material_id=norm_mat,
            profile=cal_profile,
            expected_bed_temp_c=float(eff_bed) if eff_bed is not None else None,
            expected_nozzle_temp_c=float(eff_noz) if eff_noz is not None else None,
            expected_pa_k=eff_pa_k if mode != "pa" else None,
        )
        if not verification.ok:
            return CalibrationStageResult(
                ok=False,
                status="verification_failed",
                mode=mode,
                material_id=norm_mat,
                asset_path=str(asset_path),
                applied_base_flow_ratio=eff_flow,
                applied_pressure_advance_k=eff_pa_k,
                verification=verification,
                message=verification.summary,
            )

        _atomic_copy_file(tmp_plate_out, plate_out)

    # Re-stamp verified plate path + extract slicer time/weight metadata
    final_verification = verification.model_copy(update={"plate_path": str(plate_out)})
    slicer_meta = parse_sliced_3mf(plate_out, profile=cal_profile, strict_p2s_checks=False)
    return CalibrationStageResult(
        ok=True,
        status="staged",
        mode=mode,
        material_id=norm_mat,
        asset_path=str(asset_path),
        plate_path=str(plate_out),
        plate_sha256=final_verification.plate_sha256,
        slicer_version=slicer_meta.slicer_version,
        estimated_time_s=slicer_meta.estimated_time_s,
        total_weight_g=slicer_meta.total_weight_g,
        applied_base_flow_ratio=eff_flow,
        applied_pressure_advance_k=eff_pa_k,
        verification=final_verification,
        message=(
            f"Staged verified P2S {mode} calibration plate for {norm_mat} at {plate_out} "
            "(stage-only; start manually via 3D Studio or Bambu Studio)."
        ),
    )


# ---------------------------------------------------------------------------
# Measurement Recording (prints/<pNNN>/postmortem/calibration.json)
# ---------------------------------------------------------------------------
def compute_calibrated_flow_ratio(
    base_flow_ratio: float,
    *,
    pass1_pct: float | None = None,
    pass2_pct: float | None = None,
) -> float:
    """Compute updated flow ratio from Bambu Flow Pass 1 and/or Pass 2 tile selections."""
    if not math.isfinite(base_flow_ratio) or not (0.5 <= base_flow_ratio <= 1.5):
        raise ValueError(f"base_flow_ratio must be finite in [0.5, 1.5]; got {base_flow_ratio!r}")
    flow = base_flow_ratio
    if pass1_pct is not None:
        if not math.isfinite(pass1_pct) or not (-50.0 <= pass1_pct <= 50.0):
            raise ValueError(f"pass1_pct must be finite in [-50, 50]; got {pass1_pct!r}")
        flow = flow * (100.0 + pass1_pct) / 100.0
    if pass2_pct is not None:
        if not math.isfinite(pass2_pct) or not (-20.0 <= pass2_pct <= 20.0):
            raise ValueError(f"pass2_pct must be finite in [-20, 20]; got {pass2_pct!r}")
        flow = flow * (100.0 + pass2_pct) / 100.0
    result = round(flow, 4)
    if not (0.5 <= result <= 1.5):
        raise ValueError(f"Computed flow_ratio {result} is outside valid bounds [0.5, 1.5].")
    return result


def record_calibration_measurement(
    project: Path | str,
    *,
    print_id: str,
    material_id: str = MaterialId.PLA_BASIC,
    pressure_advance_k: float | None = None,
    flow_ratio: float | None = None,
    mode: Literal["pa", "flow1", "flow2", "combined"] | None = None,
    base_flow_ratio: float | None = None,
    pass1_selected_pct: float | None = None,
    pass2_selected_pct: float | None = None,
    plate_path: Path | str | None = None,
    notes: str = "",
    repo_root: Path | str | None = None,
    recorded_at: datetime | None = None,
) -> tuple[Path, CalibrationMeasurementRecord]:
    """Write ``prints/<pNNN>/postmortem/calibration.json`` (NEVER mutates ``workshop/``).

    If ``flow_ratio`` is omitted while ``base_flow_ratio`` and at least one of
    ``pass1_selected_pct`` / ``pass2_selected_pct`` are given, computes ``flow_ratio``
    deterministically via :func:`compute_calibrated_flow_ratio`.
    """
    clean_pid = print_id.strip()
    if not PRINT_ID_RE.match(clean_pid):
        raise ValueError(f"Invalid print_id {print_id!r}; expected format pNNN (e.g. 'p001').")

    from harness.project import resolve_project_dir

    resolved_repo = Path(repo_root).resolve() if repo_root is not None else None
    proj_dir = resolve_project_dir(str(project), repo_root=resolved_repo).resolve()
    norm_mat = normalize_material_id(material_id)

    resolved_flow = flow_ratio
    if resolved_flow is None and base_flow_ratio is not None and (
        pass1_selected_pct is not None or pass2_selected_pct is not None
    ):
        resolved_flow = compute_calibrated_flow_ratio(
            base_flow_ratio,
            pass1_pct=pass1_selected_pct,
            pass2_pct=pass2_selected_pct,
        )

    eff_mode: Literal["pa", "flow1", "flow2", "combined"]
    if mode is not None:
        eff_mode = mode
    elif pressure_advance_k is not None and resolved_flow is None:
        eff_mode = "pa"
    elif resolved_flow is not None and pressure_advance_k is None:
        if pass2_selected_pct is not None:
            eff_mode = "flow2"
        elif pass1_selected_pct is not None:
            eff_mode = "flow1"
        else:
            eff_mode = "flow2"
    else:
        eff_mode = "combined"

    plate_sha: str | None = None
    plate_str: str | None = None
    if plate_path is not None:
        pp = Path(plate_path)
        plate_str = str(pp)
        if pp.is_file():
            plate_sha = compute_file_sha256(pp)

    record = CalibrationMeasurementRecord(
        project_id=proj_dir.name,
        print_id=clean_pid,
        material_id=norm_mat,
        mode=eff_mode,
        pressure_advance_k=round(pressure_advance_k, 4)
        if pressure_advance_k is not None
        else None,
        flow_ratio=round(resolved_flow, 4) if resolved_flow is not None else None,
        pass1_selected_pct=pass1_selected_pct,
        pass2_selected_pct=pass2_selected_pct,
        base_flow_ratio=base_flow_ratio,
        plate_path=plate_str,
        plate_sha256=plate_sha,
        notes=notes.strip(),
        recorded_at=recorded_at if recorded_at is not None else utc_now(),
    )

    out_path = (
        proj_dir / ProjectFiles.PRINTS_DIR / clean_pid / PrintFiles.POSTMORTEM_DIR
        / CALIBRATION_RECORD_FILENAME
    ).resolve()
    if not out_path.is_relative_to(proj_dir):
        raise ValueError(f"Calibration record path escaped project directory: {out_path}")

    atomic_write_text(out_path, record.model_dump_json(indent=2) + "\n")
    return out_path, record


__all__ = [
    "CALIBRATION_RECORD_FILENAME",
    "CALIB_ASSET_REL_PATHS",
    "DEFAULT_TEMP_TOLERANCE_C",
    "FLOW_PASS1_MIN_SPAN_RATIO",
    "FLOW_PASS1_MODIFIERS_PCT",
    "FLOW_PASS1_MODIFIER_BY_NAME",
    "FLOW_PASS1_TILE_COUNT",
    "FLOW_PASS2_MIN_SPAN_RATIO",
    "FLOW_PASS2_MODIFIERS_PCT",
    "FLOW_PASS2_MODIFIER_BY_NAME",
    "FLOW_PASS2_TILE_COUNT",
    "FLOW_RATIO_TOLERANCE",
    "VALID_CALIBRATION_MODES",
    "CalibrationMeasurementRecord",
    "CalibrationMode",
    "CalibrationStageResult",
    "CalibrationVerificationFinding",
    "CalibrationVerificationReport",
    "FlowTileMeasurement",
    "compute_calibrated_flow_ratio",
    "find_bambu_calib_dir",
    "patch_gcode_3mf_pressure_advance",
    "record_calibration_measurement",
    "replace_or_inject_m900_k",
    "resolve_calibration_asset",
    "stage_calibration_plate",
    "verify_calibration_gcode_3mf",
]

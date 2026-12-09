"""Tier 2 headless Bambu Studio CLI wrapper and ``.gcode.3mf`` post-slice QA parser.

When ``BambuStudio.app`` is absent on the host machine, :func:`run_slicer_qa` returns an
honest ``SlicerQAReport(ok=False, status="slicer_unavailable", ...)`` and NEVER fabricates
a passing verdict.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path, PurePosixPath
from typing import Any

import trimesh

from harness.cad_lib.export import compute_file_sha256
from harness.cad_lib.profiles import has_incompatible_monolithic_materials
from harness.config import (
    AMS_FLUSH_WARN_RATIO,
    IterationFiles,
    get_bambu_studio_cli_path,
    get_p2s_template_path,
)
from harness.contracts import (
    FilamentUsage,
    Severity,
    SlicerQAReport,
    SlicerWarning,
)

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?$")
_LAYER_COUNT_RE = re.compile(
    r"^\s*;\s*(?:total\s+layer\s+number|total\s+layers\s+count)\s*[:=]\s*(\d+)",
    re.IGNORECASE,
)
_GCODE_WEIGHT_RE = re.compile(
    r"^\s*;\s*total\s+filament\s+weight\s*\[g\]\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
_GCODE_FLUSH_RE = re.compile(
    r"^\s*;\s*(?:total\s+|filament\s+)?flush\s+weight\s*\[g\]\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
_GCODE_TIME_RE = re.compile(
    r"^\s*;\s*estimated\s+printing\s+time\b.*?[:=]\s*(.+)$",
    re.IGNORECASE,
)
_GCODE_VERSION_RE = re.compile(
    r"^\s*;\s*generated\s+by\s+BambuStudio\s+([0-9A-Za-z._-]+)",
    re.IGNORECASE,
)
_M620_TOOLCHANGE_RE = re.compile(r"\bM620\s+S(\d+)A\b", re.IGNORECASE)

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

_MAX_XML_BYTES = 16 * 1024 * 1024  # 16 MiB cap against XML/ZIP bombs
_MAX_GCODE_BYTES = 256 * 1024 * 1024  # 256 MiB streaming cap for sliced plate G-code
_DISALLOWED_XML_RE = re.compile(rb"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)


def _is_safe_zip_member(name: str) -> bool:
    """Return True iff ``name`` is a safe relative ZIP archive path (no zip slip)."""
    if not name or name.startswith("/") or "\\" in name:
        return False
    if ":" in name.split("/", 1)[0]:
        return False
    parts = PurePosixPath(name).parts
    return not any(p in ("", "..", "/") for p in parts)


def _extract_first_scalar(val: Any) -> Any:
    """Unwrap single-element JSON config arrays used by Bambu Studio settings."""
    if isinstance(val, list):
        return val[0] if val else None
    return val


def _parse_project_settings_warnings(raw_bytes: bytes) -> list[SlicerWarning]:
    """Inspect optional ``Metadata/project_settings.config`` for P2S calibration traps."""
    if len(raw_bytes) > _MAX_XML_BYTES:
        raise ValueError(
            f"Metadata/project_settings.config exceeds size cap ({len(raw_bytes)} bytes)"
        )
    try:
        cfg = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return []
    if not isinstance(cfg, dict):
        return []

    found: list[SlicerWarning] = []

    raw_xy_comp = _extract_first_scalar(cfg.get("xy_hole_compensation"))
    if raw_xy_comp is not None and str(raw_xy_comp).strip() != "":
        try:
            xy_comp = float(raw_xy_comp)
        except (TypeError, ValueError):
            xy_comp = 0.0
        if abs(xy_comp) > 1e-6:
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

    return found


def _safe_xml_fromstring(xml_bytes: bytes) -> ET.Element:
    """Parse XML bytes while rejecting oversized payloads and DOCTYPE/ENTITY declarations."""
    if len(xml_bytes) > _MAX_XML_BYTES:
        raise ValueError(f"XML payload exceeds safety limit ({len(xml_bytes)} > {_MAX_XML_BYTES})")
    if _DISALLOWED_XML_RE.search(xml_bytes):
        raise ValueError("Disallowed XML DOCTYPE/ENTITY declaration detected")
    return ET.fromstring(xml_bytes)


def _minimal_stl_model_settings(name: str) -> bytes:
    """Generate minimal Bambu ``Metadata/model_settings.config`` for a single-object STL."""
    cfg_root = ET.Element("config")
    obj_el = ET.SubElement(cfg_root, "object", {"id": "1"})
    ET.SubElement(obj_el, "metadata", {"key": "name", "value": name})
    ET.SubElement(obj_el, "metadata", {"key": "extruder", "value": "1"})
    part_el = ET.SubElement(obj_el, "part", {"id": "1", "subtype": "normal_part"})
    ET.SubElement(part_el, "metadata", {"key": "name", "value": name})
    ET.SubElement(part_el, "metadata", {"key": "extruder", "value": "1"})
    ET.indent(cfg_root, space="  ")
    body: bytes = ET.tostring(cfg_root, encoding="utf-8")
    return b'<?xml version="1.0" encoding="UTF-8"?>\n' + body


def detect_bambu_studio_cli(cli_path: Path | str | None = None) -> Path | None:
    """Return the executable Bambu Studio CLI path if installed, else ``None``."""
    candidate = Path(cli_path) if cli_path is not None else get_bambu_studio_cli_path()
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return candidate.resolve()
    return None


def _normalize_hex_color(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if not cleaned.startswith("#"):
        cleaned = f"#{cleaned}"
    if _HEX_COLOR_RE.match(cleaned):
        return cleaned.upper()
    return None


def _parse_float(value: str | None, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value.strip())
    except (ValueError, TypeError):
        return default


def _parse_int(value: str | None, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return round(float(value.strip()))
    except (ValueError, TypeError):
        return default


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


def _stl_to_3mf_model_xml(stl_path: Path) -> bytes:
    """Convert a binary/ASCII STL mesh into a valid ``3D/3dmodel.model`` XML payload."""
    loaded = trimesh.load(str(stl_path), force="mesh", process=False)
    mesh = loaded.to_mesh() if isinstance(loaded, trimesh.Scene) else loaded
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"Failed to load triangle mesh from {stl_path}")

    ns_core = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
    ET.register_namespace("", ns_core)
    model_el = ET.Element(f"{{{ns_core}}}model", {"unit": "millimeter", "xml:lang": "en-US"})
    resources_el = ET.SubElement(model_el, f"{{{ns_core}}}resources")
    obj_el = ET.SubElement(
        resources_el, f"{{{ns_core}}}object", {"id": "1", "type": "model", "name": stl_path.stem}
    )
    mesh_el = ET.SubElement(obj_el, f"{{{ns_core}}}mesh")
    verts_el = ET.SubElement(mesh_el, f"{{{ns_core}}}vertices")
    for vx, vy, vz in mesh.vertices:
        ET.SubElement(
            verts_el,
            f"{{{ns_core}}}vertex",
            {"x": f"{float(vx):.6f}", "y": f"{float(vy):.6f}", "z": f"{float(vz):.6f}"},
        )
    tris_el = ET.SubElement(mesh_el, f"{{{ns_core}}}triangles")
    for v1, v2, v3 in mesh.faces:
        ET.SubElement(
            tris_el,
            f"{{{ns_core}}}triangle",
            {"v1": str(int(v1)), "v2": str(int(v2)), "v3": str(int(v3))},
        )
    build_el = ET.SubElement(model_el, f"{{{ns_core}}}build")
    ET.SubElement(build_el, f"{{{ns_core}}}item", {"objectid": "1"})

    xml_body: bytes = ET.tostring(model_el, encoding="utf-8")
    return b'<?xml version="1.0" encoding="UTF-8"?>\n' + xml_body


def inject_model_into_template(
    model_path: Path | str,
    template_path: Path | str,
    out_working_3mf: Path | str,
) -> Path:
    """Inject ``model.3mf`` or ``model.stl`` geometry into a copy of ``p2s_base_template.3mf``.

    Preserves the template's verified Bambu P2S ``Metadata/project_settings.config``
    (avoiding the CLI ``inherits`` profile resolution bug) while replacing 3D geometry
    and merging per-part AMS extruder assignments from ``model.3mf`` when available.
    """
    m_path = Path(model_path)
    t_path = Path(template_path)
    out_path = Path(out_working_3mf)

    if not m_path.is_file():
        raise FileNotFoundError(f"Model file not found: {m_path}")
    if not t_path.is_file():
        raise FileNotFoundError(f"Template 3MF not found: {t_path}")

    with zipfile.ZipFile(t_path, "r") as ztpl:
        entries: dict[str, bytes] = {}
        for name in ztpl.namelist():
            if not _is_safe_zip_member(name):
                raise ValueError(f"Unsafe ZIP entry path in template archive: {name!r}")
            entries[name] = ztpl.read(name)

    # Strip stale geometry, OPC production rels, and stale post-slice artifacts from template
    for key in list(entries.keys()):
        low = key.lower()
        if (
            (low.startswith("3d/objects/") and low.endswith(".model"))
            or low == "3d/_rels/3dmodel.model.rels"
            or low == "metadata/slice_info.config"
            or (low.startswith("metadata/plate_") and (".gcode" in low or low.endswith(".json")))
        ):
            del entries[key]

    suffix = m_path.suffix.lower()
    if suffix == ".3mf":
        with zipfile.ZipFile(m_path, "r") as zmod:
            mod_names = zmod.namelist()
            for name in mod_names:
                if not _is_safe_zip_member(name):
                    raise ValueError(f"Unsafe ZIP entry path in model archive: {name!r}")
            has_production_objects = any(
                n.lower().startswith("3d/objects/") and n.lower().endswith(".model")
                for n in mod_names
            )
            has_model_settings = any(
                n.lower() == "metadata/model_settings.config" for n in mod_names
            )
            if not has_model_settings:
                for key in list(entries.keys()):
                    if key.lower() == "metadata/model_settings.config":
                        del entries[key]
            for name in mod_names:
                low = name.lower()
                if (
                    low == "3d/3dmodel.model"
                    or (low.startswith("3d/objects/") and low.endswith(".model"))
                    or low == "metadata/model_settings.config"
                    or (has_production_objects and low == "3d/_rels/3dmodel.model.rels")
                ):
                    entries[name] = zmod.read(name)
    elif suffix == ".stl":
        for key in list(entries.keys()):
            if key.lower() == "metadata/model_settings.config":
                del entries[key]
        entries["3D/3dmodel.model"] = _stl_to_3mf_model_xml(m_path)
        entries["Metadata/model_settings.config"] = _minimal_stl_model_settings(m_path.stem)
    else:
        raise ValueError(
            f"Unsupported model format for template injection: {m_path.suffix} "
            "(expected .3mf or .stl; never feed raw .step to headless Bambu CLI)"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, payload in entries.items():
            zout.writestr(name, payload)
    return out_path


def _parse_slice_info_xml(
    xml_bytes: bytes,
) -> tuple[str | None, int, float, list[FilamentUsage], list[SlicerWarning], bool]:
    """Parse ``Metadata/slice_info.config`` into structured slicer stats and warnings."""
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

    plates = root.findall("plate")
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
            elif not key:
                # Variant nested XML (<metadata><print_time>...</print_time>...</metadata>)
                pt_el = meta.find("print_time")
                if pt_el is not None and pt_el.text:
                    estimated_time_s += _parse_int(pt_el.text, 0)
                w_el = meta.find("weight")
                if w_el is not None and w_el.text:
                    weight_meta_g += _parse_float(w_el.text, 0.0)

        # Handle <filament .../> directly under <plate> or nested inside <metadata>
        for fil_el in plate.findall(".//filament"):
            slot = _parse_int(
                fil_el.attrib.get("id")
                or (fil_el.findtext("id") if fil_el.find("id") is not None else None),
                0,
            )
            if slot < 1:
                slot = len(filament_map) + 1
            raw_mat = (
                fil_el.attrib.get("type")
                or (fil_el.findtext("type") if fil_el.find("type") is not None else "")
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
                filament_map[slot] = FilamentUsage(
                    slot=slot,
                    material=prev.material or mat,
                    color_hex=prev.color_hex or _normalize_hex_color(color_raw),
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
    return (slicer_version, estimated_time_s, weight_meta_g, filaments, warnings, has_floating)


def _parse_gcode_lines(
    lines: io.TextIOBase | list[str],
) -> tuple[str | None, int, int, float, float, list[str]]:
    """Stream-extract version, layer count, fallback time/weights, and ``M620`` toolchanges."""
    version: str | None = None
    layer_count = 0
    time_s = 0
    weight_g = 0.0
    flush_g = 0.0
    toolchanges: list[str] = []
    bytes_seen = 0

    for line in lines:
        bytes_seen += len(line)
        if bytes_seen > _MAX_GCODE_BYTES:
            raise ValueError(f"G-code stream exceeds safety limit ({_MAX_GCODE_BYTES} bytes)")
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(";"):
            if version is None:
                m_ver = _GCODE_VERSION_RE.match(stripped)
                if m_ver:
                    version = m_ver.group(1)
            if layer_count == 0:
                m_lay = _LAYER_COUNT_RE.match(stripped)
                if m_lay:
                    layer_count = int(m_lay.group(1))
            m_wt = _GCODE_WEIGHT_RE.match(stripped)
            if m_wt:
                weight_g = float(m_wt.group(1))
            m_fl = _GCODE_FLUSH_RE.match(stripped)
            if m_fl:
                flush_g = float(m_fl.group(1))
            if time_s == 0:
                m_tm = _GCODE_TIME_RE.match(stripped)
                if m_tm:
                    time_s = _parse_duration_text(m_tm.group(1))
            continue

        # Strip inline comment before inspecting G-code command
        code_part = stripped.split(";", 1)[0].strip()
        if not code_part:
            continue
        m_tc = _M620_TOOLCHANGE_RE.search(code_part)
        if m_tc:
            slot_idx = int(m_tc.group(1))
            # Exclude 255 (unload-to-idle command, not an AMS material swap)
            if slot_idx != 255:
                toolchanges.append(f"M620 S{slot_idx}A")

    return (version, layer_count, time_s, weight_g, flush_g, toolchanges)


def _parse_gcode_metadata(
    gcode_text: str,
) -> tuple[str | None, int, int, float, float, list[str]]:
    """Extract version, layer count, fallback time/weights, and ``M620`` toolchanges."""
    return _parse_gcode_lines(gcode_text.splitlines())


def parse_sliced_3mf(
    plate_path: Path | str,
    *,
    model_sha256: str | None = None,
) -> SlicerQAReport:
    """Parse a sliced Bambu ``.gcode.3mf`` archive into a validated ``SlicerQAReport``."""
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
            for name in names:
                if not _is_safe_zip_member(name):
                    raise ValueError(f"Unsafe ZIP entry path in archive: {name!r}")

            slice_info_name = next(
                (n for n in names if n.lower() == "metadata/slice_info.config"),
                None,
            )
            project_settings_name = next(
                (n for n in names if n.lower() == "metadata/project_settings.config"),
                None,
            )
            gcode_names = sorted(
                n
                for n in names
                if n.lower().startswith("metadata/plate_") and n.lower().endswith(".gcode")
            )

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

            if slice_info_name is not None:
                info = zf.getinfo(slice_info_name)
                if info.file_size > _MAX_XML_BYTES:
                    raise ValueError(
                        f"Metadata/slice_info.config exceeds size cap ({info.file_size} bytes)"
                    )
                (
                    slicer_version,
                    estimated_time_s,
                    weight_meta_g,
                    filaments,
                    warnings,
                    has_floating,
                ) = _parse_slice_info_xml(zf.read(slice_info_name))

            if project_settings_name is not None:
                ps_info = zf.getinfo(project_settings_name)
                if ps_info.file_size > _MAX_XML_BYTES:
                    raise ValueError(
                        "Metadata/project_settings.config exceeds size cap "
                        f"({ps_info.file_size} bytes)"
                    )
                warnings.extend(_parse_project_settings_warnings(zf.read(project_settings_name)))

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

            for gcode_name in gcode_names:
                g_info = zf.getinfo(gcode_name)
                if g_info.file_size > _MAX_GCODE_BYTES:
                    raise ValueError(
                        f"{gcode_name} exceeds G-code size cap ({g_info.file_size} bytes)"
                    )
                with zf.open(gcode_name, "r") as raw_stream:
                    text_stream = io.TextIOWrapper(raw_stream, encoding="utf-8", errors="replace")
                    g_ver, g_layers, g_time, g_weight, g_flush, g_tcs = _parse_gcode_lines(
                        text_stream
                    )
                if slicer_version is None and g_ver is not None:
                    slicer_version = g_ver
                layer_count += g_layers
                gcode_time_s += g_time
                gcode_weight_g += g_weight
                gcode_flush_g += g_flush
                toolchanges.extend(g_tcs)
    except (ET.ParseError, zipfile.BadZipFile, zlib.error, ValueError) as exc:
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
    total_flush_g = round(sum_flush_g if sum_flush_g > 0.0 else gcode_flush_g, 4)

    if weight_meta_g > 0.0:
        total_weight_g = round(weight_meta_g, 4)
    elif sum_used_g > 0.0:
        total_weight_g = round(sum_used_g + (sum_flush_g if sum_flush_g > 0.0 else 0.0), 4)
    else:
        total_weight_g = round(gcode_weight_g, 4)

    flush_ratio = round(total_flush_g / total_weight_g, 4) if total_weight_g > 0.0 else 0.0
    flush_warning = flush_ratio > AMS_FLUSH_WARN_RATIO

    if flush_warning:
        warnings.append(
            SlicerWarning(
                code="AMS_FLUSH_HIGH",
                message=(
                    f"AMS purge waste is {flush_ratio * 100:.1f}% of total print weight "
                    f"({total_flush_g:.1f} g / {total_weight_g:.1f} g), exceeding the "
                    f"{AMS_FLUSH_WARN_RATIO * 100:.0f}% threshold. Consider splitting by color "
                    "or batching multiple copies on the plate."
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
        filament_usage=filaments,
        toolchanges=toolchanges,
        toolchange_count=len(toolchanges),
        has_floating_region_warning=has_floating,
        warnings=warnings,
        message=summary,
    )


def run_slicer_qa(
    model_path: Path | str,
    *,
    out_plate_path: Path | str | None = None,
    template_path: Path | str | None = None,
    cli_path: Path | str | None = None,
    timeout_s: int = 180,
) -> SlicerQAReport:
    """Run headless Bambu Studio CLI slicing and return a validated ``SlicerQAReport``.

    Returns an honest ``status="slicer_unavailable"`` (``ok=False``) when
    ``BambuStudio.app`` is not installed on the host.
    """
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
                "Install BambuStudio.app (and save workshop/p2s_base_template.3mf) "
                "to enable Tier 2 headless slicing, or slice manually in Bambu Studio GUI."
            ),
        )

    plate_out = (
        Path(out_plate_path)
        if out_plate_path is not None
        else m_path.parent / IterationFiles.PLATE_GCODE_3MF
    )
    plate_out.parent.mkdir(parents=True, exist_ok=True)

    tpl = Path(template_path) if template_path is not None else get_p2s_template_path()

    with tempfile.TemporaryDirectory(prefix="harness_slice_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        if tpl.is_file():
            slice_input = inject_model_into_template(m_path, tpl, tmp_root / "working.3mf")
        else:
            slice_input = m_path

        cmd = [
            str(cli),
            "--slice",
            "0",
            "--arrange",
            "0",
            "--ensure-on-bed",
            "--export-3mf",
            str(plate_out),
            str(slice_input),
        ]
        try:
            proc = subprocess.run(
                cmd,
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
                message=f"Bambu Studio CLI timed out after {timeout_s} s slicing {m_path.name}.",
            )
        except OSError as exc:
            return SlicerQAReport(
                ok=False,
                status="fail",
                model_sha256=model_sha256,
                message=f"Failed to launch Bambu Studio CLI ({cli}): {exc}",
            )

        if proc.returncode != 0 or not plate_out.is_file():
            stderr_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
            return SlicerQAReport(
                ok=False,
                status="fail",
                model_sha256=model_sha256,
                message=(
                    f"Bambu Studio CLI failed (exit={proc.returncode}) while slicing "
                    f"{m_path.name}: {stderr_tail}"
                ),
            )

    return parse_sliced_3mf(plate_out, model_sha256=model_sha256)


__all__ = [
    "detect_bambu_studio_cli",
    "inject_model_into_template",
    "parse_sliced_3mf",
    "run_slicer_qa",
]

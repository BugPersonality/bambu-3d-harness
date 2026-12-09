"""Hardened 3MF ZIP/XML helpers, Bambu Studio metadata injection, and template repackaging.

Enforces ZIP-slip containment and XXE/DOCTYPE/size-cap XML guards uniformly
across Track A export and Tier 2 headless Bambu Studio slicing.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Final

from harness.contracts import CalibrationProfile, normalize_material_id

THREEMF_CORE_NS: Final[str] = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
MAX_XML_BYTES: Final[int] = 16 * 1024 * 1024  # 16 MiB cap against XML/ZIP bombs
MAX_ZIP_ENTRY_BYTES: Final[int] = 128 * 1024 * 1024  # 128 MiB cap per 3MF member
MAX_ZIP_ARCHIVE_BYTES: Final[int] = 256 * 1024 * 1024  # 256 MiB total decompressed cap
_DISALLOWED_XML_RE: Final[re.Pattern[bytes]] = re.compile(
    rb"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE
)
_DISALLOWED_XML_TEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE
)


def is_safe_zip_member(name: str) -> bool:
    """Return True iff ``name`` is a safe relative ZIP archive path (no zip slip)."""
    if not name or "\x00" in name or name.startswith("/") or "\\" in name:
        return False
    if ":" in name.split("/", 1)[0]:
        return False
    raw_segments = name.rstrip("/").split("/")
    if any(seg in ("", ".", "..") for seg in raw_segments):
        return False
    parts = PurePosixPath(name).parts
    return bool(parts) and not any(p in ("", ".", "..", "/") for p in parts)


def read_zip_member_bounded(zf: zipfile.ZipFile, name: str, max_bytes: int) -> bytes:
    """Stream-read a ZIP entry up to ``max_bytes``, failing closed against ZIP bombs."""
    info = zf.getinfo(name)
    if info.file_size > max_bytes:
        raise ValueError(
            f"ZIP entry {name!r} exceeds size cap ({info.file_size} > {max_bytes} bytes)"
        )
    chunks: list[bytes] = []
    total = 0
    with zf.open(info, "r") as stream:
        while True:
            chunk = stream.read(min(65536, max_bytes - total + 1))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(
                    f"ZIP entry {name!r} decompressed size exceeds safety cap ({max_bytes} bytes)"
                )
            chunks.append(chunk)
    return b"".join(chunks)


def _read_safe_zip_entries(
    zf: zipfile.ZipFile,
    *,
    label: str,
    max_entry_bytes: int = MAX_ZIP_ENTRY_BYTES,
    max_total_bytes: int = MAX_ZIP_ARCHIVE_BYTES,
) -> dict[str, bytes]:
    """Validate member paths and stream-read all ZIP entries within strict size caps."""
    entries: dict[str, bytes] = {}
    total_bytes = 0
    for name in zf.namelist():
        if not is_safe_zip_member(name):
            raise ValueError(f"Unsafe ZIP entry path in {label}: {name!r}")
        remaining = max_total_bytes - total_bytes
        cap = min(max_entry_bytes, remaining)
        data = read_zip_member_bounded(zf, name, cap)
        total_bytes += len(data)
        entries[name] = data
    return entries


def _contains_disallowed_xml_decl(xml_bytes: bytes) -> bool:
    """Check raw bytes and decoded UTF-8/UTF-16/UTF-32 text for DOCTYPE/ENTITY declarations."""
    if _DISALLOWED_XML_RE.search(xml_bytes):
        return True
    encodings: list[str] = []
    if xml_bytes.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        encodings.append("utf-32")
    elif xml_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings.append("utf-16")
    elif b"\x00" in xml_bytes[:64]:
        encodings.extend(["utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be"])
    else:
        encodings.append("utf-8")
    for enc in encodings:
        try:
            decoded = xml_bytes.decode(enc, errors="ignore")
        except LookupError:
            continue
        if _DISALLOWED_XML_TEXT_RE.search(decoded):
            return True
    return False


def safe_xml_fromstring(xml_bytes: bytes) -> ET.Element:
    """Parse XML bytes while rejecting oversized payloads and DOCTYPE/ENTITY declarations."""
    if len(xml_bytes) > MAX_XML_BYTES:
        raise ValueError(f"XML payload exceeds safety limit ({len(xml_bytes)} > {MAX_XML_BYTES})")
    if _contains_disallowed_xml_decl(xml_bytes):
        raise ValueError("Disallowed XML DOCTYPE/ENTITY declaration detected")
    return ET.fromstring(xml_bytes)


def build_model_settings_xml(
    object_ids: Sequence[str],
    part_names: Sequence[str],
    part_slots: Sequence[int],
    *,
    include_plate: bool = True,
) -> bytes:
    """Generate Bambu Studio ``Metadata/model_settings.config`` XML payload."""
    cfg_root = ET.Element("config")
    for idx, obj_id in enumerate(object_ids):
        name = part_names[idx] if idx < len(part_names) else f"part_{idx}"
        slot = part_slots[idx] if idx < len(part_slots) else 1
        obj_el = ET.SubElement(cfg_root, "object", {"id": str(obj_id)})
        ET.SubElement(obj_el, "metadata", {"key": "name", "value": name})
        ET.SubElement(obj_el, "metadata", {"key": "extruder", "value": str(slot)})
        part_el = ET.SubElement(obj_el, "part", {"id": str(obj_id), "subtype": "normal_part"})
        ET.SubElement(part_el, "metadata", {"key": "name", "value": name})
        ET.SubElement(part_el, "metadata", {"key": "extruder", "value": str(slot)})

    if include_plate:
        plate_el = ET.SubElement(cfg_root, "plate")
        ET.SubElement(plate_el, "metadata", {"key": "plater_id", "value": "1"})
        ET.SubElement(plate_el, "metadata", {"key": "plater_name", "value": "plate_1"})
        for idx, obj_id in enumerate(object_ids):
            inst_el = ET.SubElement(plate_el, "model_instance")
            ET.SubElement(inst_el, "metadata", {"key": "object_id", "value": str(obj_id)})
            ET.SubElement(inst_el, "metadata", {"key": "instance_id", "value": str(idx)})

    ET.indent(cfg_root, space="  ")
    body: bytes = ET.tostring(cfg_root, encoding="utf-8")
    return b'<?xml version="1.0" encoding="UTF-8"?>\n' + body


def _bambu_filament_label(material_id: str) -> str:
    """Map canonical or user material ID to Bambu Studio ``filament_type`` token."""
    norm = normalize_material_id(material_id)
    if norm == "petg_cf" or ("petg" in norm and "cf" in norm):
        return "PETG-CF"
    if "petg" in norm:
        return "PETG"
    if "tpu" in norm:
        return "TPU"
    if "pla" in norm and "cf" in norm:
        return "PLA-CF"
    if "pla" in norm:
        return "PLA"
    if "pva" in norm:
        return "PVA"
    if "bvoh" in norm:
        return "BVOH"
    if "abs" in norm:
        return "ABS"
    if "asa" in norm:
        return "ASA"
    return norm.upper().replace("_", "-") if norm else "PLA"


def inject_bambu_3mf_metadata(
    threemf_path: Path,
    part_names: list[str],
    part_slots: list[int],
    profile: CalibrationProfile,
) -> None:
    """Inject Bambu Studio ``Metadata/model_settings.config`` & ``project_settings.config``."""
    with zipfile.ZipFile(threemf_path, "r") as zin:
        entries = _read_safe_zip_entries(zin, label="3MF archive")

    model_key = next((k for k in entries if k.lower() == "3d/3dmodel.model"), None)
    if model_key is None:
        return
    model_xml = entries[model_key]

    root = safe_xml_fromstring(model_xml)
    ns = {"m": THREEMF_CORE_NS}
    build_items = root.findall(".//m:build/m:item", ns)
    object_ids = [item.attrib["objectid"] for item in build_items if "objectid" in item.attrib]
    if not object_ids:
        mesh_objects = [
            obj.attrib["id"]
            for obj in root.findall(".//m:resources/m:object", ns)
            if obj.find("m:mesh", ns) is not None and "id" in obj.attrib
        ]
        object_ids = mesh_objects

    model_settings_bytes = build_model_settings_xml(
        object_ids, part_names, part_slots, include_plate=True
    )

    slot_types: list[str] = []
    slot_colors: list[str] = []
    for slot_cfg in sorted(profile.ams_slots, key=lambda s: s.slot):
        slot_types.append(_bambu_filament_label(slot_cfg.material_id))
        slot_colors.append(slot_cfg.color_hex)

    project_settings = {
        "printer_model": profile.printer_model,
        "nozzle_diameter": [f"{profile.nozzle_diameter_mm:.1f}"],
        "curr_bed_type": "Textured PEI Plate",
        "xy_hole_compensation": f"{profile.xy_hole_compensation_mm:.2f}",
        "xy_contour_compensation": f"{profile.xy_contour_compensation_mm:.2f}",
        "elefant_foot_compensation": f"{profile.elefant_foot_compensation_mm:.2f}",
        "sparse_infill_pattern": profile.default_infill_pattern,
        "sparse_infill_density": f"{profile.default_infill_density_pct}%",
        "flush_multiplier": f"{profile.flush_multiplier:.2f}",
        "filament_type": slot_types or ["PLA"],
        "filament_colour": slot_colors or ["#F4D03F"],
    }
    project_settings_bytes = json.dumps(project_settings, indent=2).encode("utf-8")

    for key in list(entries.keys()):
        if key.lower() in {
            "metadata/model_settings.config",
            "metadata/project_settings.config",
        }:
            del entries[key]
    entries["Metadata/model_settings.config"] = model_settings_bytes
    entries["Metadata/project_settings.config"] = project_settings_bytes

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{threemf_path.name}.", suffix=".tmp", dir=str(threemf_path.parent)
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for name, data in entries.items():
                zout.writestr(name, data)
        os.replace(tmp_path, threemf_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def stl_to_3mf_model_xml(stl_path: Path) -> bytes:
    """Convert a binary/ASCII STL mesh into a valid ``3D/3dmodel.model`` XML payload."""
    import numpy as np

    from harness.mesh.io import load_mesh_file

    mesh = load_mesh_file(stl_path, process=False)
    if len(mesh.faces) == 0:
        raise ValueError(f"Failed to load triangle mesh from {stl_path}")
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if not np.all(np.isfinite(verts)):
        raise ValueError(f"STL mesh contains non-finite (NaN/Inf) vertices: {stl_path}")

    ET.register_namespace("", THREEMF_CORE_NS)
    model_el = ET.Element(
        f"{{{THREEMF_CORE_NS}}}model", {"unit": "millimeter", "xml:lang": "en-US"}
    )
    resources_el = ET.SubElement(model_el, f"{{{THREEMF_CORE_NS}}}resources")
    obj_el = ET.SubElement(
        resources_el,
        f"{{{THREEMF_CORE_NS}}}object",
        {"id": "1", "type": "model", "name": stl_path.stem},
    )
    mesh_el = ET.SubElement(obj_el, f"{{{THREEMF_CORE_NS}}}mesh")
    verts_el = ET.SubElement(mesh_el, f"{{{THREEMF_CORE_NS}}}vertices")
    for vx, vy, vz in mesh.vertices:
        ET.SubElement(
            verts_el,
            f"{{{THREEMF_CORE_NS}}}vertex",
            {"x": f"{float(vx):.6f}", "y": f"{float(vy):.6f}", "z": f"{float(vz):.6f}"},
        )
    tris_el = ET.SubElement(mesh_el, f"{{{THREEMF_CORE_NS}}}triangles")
    for v1, v2, v3 in mesh.faces:
        ET.SubElement(
            tris_el,
            f"{{{THREEMF_CORE_NS}}}triangle",
            {"v1": str(int(v1)), "v2": str(int(v2)), "v3": str(int(v3))},
        )
    build_el = ET.SubElement(model_el, f"{{{THREEMF_CORE_NS}}}build")
    ET.SubElement(build_el, f"{{{THREEMF_CORE_NS}}}item", {"objectid": "1"})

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
        entries = _read_safe_zip_entries(ztpl, label="template archive")

    # Strip stale geometry, OPC production rels, and stale post-slice artifacts from template
    for key in list(entries.keys()):
        low = key.lower()
        if (
            low == "3d/3dmodel.model"
            or (low.startswith("3d/objects/") and low.endswith(".model"))
            or low == "3d/_rels/3dmodel.model.rels"
            or low == "metadata/slice_info.config"
            or (low.startswith("metadata/plate_") and (".gcode" in low or low.endswith(".json")))
        ):
            del entries[key]

    def _set_entry_case_insensitive(canonical_name: str, payload: bytes) -> None:
        target_low = canonical_name.lower()
        for existing_key in list(entries.keys()):
            if existing_key.lower() == target_low:
                del entries[existing_key]
        entries[canonical_name] = payload

    suffix = m_path.suffix.lower()
    if suffix == ".3mf":
        with zipfile.ZipFile(m_path, "r") as zmod:
            mod_names = zmod.namelist()
            for name in mod_names:
                if not is_safe_zip_member(name):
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
            copied_model_geometry = False
            mod_bytes_total = sum(len(v) for v in entries.values())
            for name in mod_names:
                low = name.lower()
                if (
                    low == "3d/3dmodel.model"
                    or (low.startswith("3d/objects/") and low.endswith(".model"))
                    or low == "metadata/model_settings.config"
                    or (has_production_objects and low == "3d/_rels/3dmodel.model.rels")
                ):
                    remaining = MAX_ZIP_ARCHIVE_BYTES - mod_bytes_total
                    payload = read_zip_member_bounded(
                        zmod, name, min(MAX_ZIP_ENTRY_BYTES, remaining)
                    )
                    mod_bytes_total += len(payload)
                    if low == "3d/3dmodel.model":
                        _set_entry_case_insensitive("3D/3dmodel.model", payload)
                        copied_model_geometry = True
                    elif low == "metadata/model_settings.config":
                        _set_entry_case_insensitive("Metadata/model_settings.config", payload)
                    elif low == "3d/_rels/3dmodel.model.rels":
                        _set_entry_case_insensitive("3D/_rels/3dmodel.model.rels", payload)
                    else:
                        _set_entry_case_insensitive(name, payload)
                        copied_model_geometry = True
            if not copied_model_geometry:
                raise ValueError(
                    f"Model 3MF archive contains no 3D/3dmodel.model geometry: {m_path}"
                )
    elif suffix == ".stl":
        for key in list(entries.keys()):
            if key.lower() == "metadata/model_settings.config":
                del entries[key]
        _set_entry_case_insensitive("3D/3dmodel.model", stl_to_3mf_model_xml(m_path))
        _set_entry_case_insensitive(
            "Metadata/model_settings.config",
            build_model_settings_xml(["1"], [m_path.stem], [1], include_plate=False),
        )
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


__all__ = [
    "MAX_XML_BYTES",
    "MAX_ZIP_ARCHIVE_BYTES",
    "MAX_ZIP_ENTRY_BYTES",
    "THREEMF_CORE_NS",
    "build_model_settings_xml",
    "inject_bambu_3mf_metadata",
    "inject_model_into_template",
    "is_safe_zip_member",
    "read_zip_member_bounded",
    "safe_xml_fromstring",
    "stl_to_3mf_model_xml",
]

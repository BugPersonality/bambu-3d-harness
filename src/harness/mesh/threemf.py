"""Hardened 3MF ZIP/XML helpers, Bambu Studio OPC 3MF writer, and template repackaging.

Enforces ZIP-slip containment, XXE/DOCTYPE/size-cap XML guards, monolithic
material-compatibility fail-closed interlocks, and canonical centered ``[-128, +128]``
to Bambu ``[0, 256]`` bed-frame translation uniformly across CAD export and slicing.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Final, Literal
from xml.sax.saxutils import quoteattr

from harness.contracts import (
    CalibrationProfile,
    has_incompatible_monolithic_materials,
    normalize_material_id,
)

if TYPE_CHECKING:
    import manifold3d
    import numpy as np
    import trimesh

THREEMF_CORE_NS: Final[str] = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
THREEMF_PRODUCTION_NS: Final[str] = (
    "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
)
THREEMF_BAMBU_NS: Final[str] = "http://schemas.bambulab.com/package/2021"
THREEMF_RELS_NS: Final[str] = "http://schemas.openxmlformats.org/package/2006/relationships"
THREEMF_MODEL_REL_TYPE: Final[str] = (
    "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
)
HARNESS_AMS_OVERRIDES_ENTRY: Final[str] = "Metadata/harness_ams_overrides.json"
MAX_AMS_SLOT: Final[int] = 16
VT_TRAY_SLOT: Final[int] = 254


def is_valid_ams_slot(slot: int) -> bool:
    """Return True iff ``slot`` is a valid multi-AMS slot (``1..16``) or ``vt_tray`` (``254``)."""
    if isinstance(slot, bool):
        return False
    s = int(slot)
    return (1 <= s <= MAX_AMS_SLOT) or s == VT_TRAY_SLOT

MAX_XML_BYTES: Final[int] = 16 * 1024 * 1024  # 16 MiB cap against XML/ZIP bombs
MAX_ZIP_ENTRY_BYTES: Final[int] = 128 * 1024 * 1024  # 128 MiB cap per 3MF member
MAX_ZIP_ARCHIVE_BYTES: Final[int] = 256 * 1024 * 1024  # 256 MiB total decompressed cap
_DISALLOWED_XML_RE: Final[re.Pattern[bytes]] = re.compile(
    rb"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE
)
_DISALLOWED_XML_TEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE
)
_XMLNS_DECL_RE: Final[re.Pattern[str]] = re.compile(
    r'\bxmlns(?::([A-Za-z_][A-Za-z0-9_.-]*))?\s*=\s*"([^"]+)"'
)
_HEX_COLOR_RE: Final[re.Pattern[str]] = re.compile(r"^#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?$")

_OPC_CONTENT_TYPES_XML: Final[bytes] = (
    b'<?xml version="1.0" encoding="UTF-8"?>\n'
    b'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
    b'  <Default Extension="rels" '
    b'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
    b'  <Default Extension="model" '
    b'ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
    b"</Types>\n"
)

_OPC_ROOT_RELS_XML: Final[bytes] = (
    b'<?xml version="1.0" encoding="UTF-8"?>\n'
    b'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
    b'  <Relationship Target="/3D/3dmodel.model" Id="rel-1" '
    b'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n'
    b"</Relationships>\n"
)


@dataclass(frozen=True)
class AmsSlotOverride:
    """Per-slot AMS filament override for project-specific 3MF/GLB export and slicing."""

    material_id: str | None = None
    color_hex: str | None = None
    color_name: str | None = None
    nozzle_temp_c: int | None = None
    bed_temp_c: int | None = None
    filament_settings_id: str | None = None

    def __post_init__(self) -> None:
        if self.color_hex is not None and not _HEX_COLOR_RE.match(self.color_hex):
            raise ValueError(f"Invalid hex color {self.color_hex!r} (expected #RRGGBB)")


@dataclass(frozen=True)
class ZColorBand:
    """Horizontal Z-height color/extruder swap band (Z-up mm)."""

    z_min_mm: float
    z_max_mm: float
    slot: int = 1
    color_hex: str | None = None
    material_id: str | None = None

    def __post_init__(self) -> None:
        if self.z_max_mm <= self.z_min_mm:
            raise ValueError(
                f"ZColorBand requires z_max_mm > z_min_mm, got [{self.z_min_mm}, {self.z_max_mm}]"
            )
        if not is_valid_ams_slot(self.slot):
            raise ValueError(f"ZColorBand slot must be in 1..16 or 254 (vt_tray), got {self.slot}")
        if self.color_hex is not None and not _HEX_COLOR_RE.match(self.color_hex):
            raise ValueError(f"Invalid ZColorBand color_hex {self.color_hex!r}")


@dataclass(frozen=True)
class ThreeMFPartSpec:
    """Single sub-part mesh inside a :class:`ThreeMFObjectSpec` (Z-up mm)."""

    name: str
    mesh: trimesh.Trimesh | manifold3d.Manifold
    extruder: int = 1
    color_hex: str | None = None
    material_id: str | None = None

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("ThreeMFPartSpec.name must not be empty")
        if not is_valid_ams_slot(self.extruder):
            raise ValueError(
                f"ThreeMFPartSpec.extruder must be in 1..16 or 254 (vt_tray), got {self.extruder}"
            )
        if self.color_hex is not None and not _HEX_COLOR_RE.match(self.color_hex):
            raise ValueError(f"Invalid ThreeMFPartSpec.color_hex {self.color_hex!r}")


@dataclass(frozen=True)
class ThreeMFObjectSpec:
    """Top-level printable object (1 part = simple, >1 parts = composite ``<components>``)."""

    name: str
    parts: Sequence[ThreeMFPartSpec]
    transform_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("ThreeMFObjectSpec.name must not be empty")
        if not self.parts:
            raise ValueError(f"ThreeMFObjectSpec {self.name!r} must contain at least one part")
        if len(self.transform_mm) != 3:
            raise ValueError("ThreeMFObjectSpec.transform_mm must be a 3-tuple (tx, ty, tz)")


@dataclass
class PlateSpec:
    """Declarative specification for one printable build plate inside ``build_bundle()``."""

    name: str
    objects: Sequence[Any]
    print_sequence: Literal["by_layer", "by_object"] = "by_layer"
    z_color_swaps: Sequence[ZColorBand] = ()
    center_xy: bool = True
    seat_on_bed: bool = True
    material: str | None = None
    part_slots: Sequence[int] | None = None
    part_materials: Sequence[str] | None = None
    part_colors_hex: Sequence[str | None] | None = None
    crease_angle_deg: float | None = 35.0
    ams_overrides: dict[int, AmsSlotOverride] | None = None


@dataclass
class IterationExportBundle:
    """Declarative multi-plate / assembly return value for ``build_bundle()`` CAD scripts."""

    primary_plate: PlateSpec
    assembly: Sequence[Any] | None = None
    plates: Sequence[PlateSpec] = ()
    ams_overrides: dict[int, AmsSlotOverride] | None = None
    non_design_step_path: Path | str | None = None
    non_design_step_bytes: bytes | None = None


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


_FILAMENT_PROFILES: Final = {
    "pla_basic": ("PLA", "Bambu PLA Basic @BBL P2S"),
    "pla_cf": ("PLA-CF", "Bambu PLA-CF @BBL P2S 0.4 nozzle"),
    "petg": ("PETG", "Bambu PETG Basic @BBL P2S 0.4 nozzle"),
    "petg_cf": ("PETG-CF", "Bambu PETG-CF @BBL P2S 0.4 nozzle"),
    "tpu": ("TPU", "Bambu TPU 95A HF @BBL P2S"),
}


def _filament_profile(material_id: str, settings_id: str | None = None) -> tuple[str, str]:
    """Keep the 3MF filament type and preset in sync without guessing polymer families."""
    key = "petg" if material_id == "petg_basic" else material_id
    if key not in _FILAMENT_PROFILES:
        raise ValueError(f"Unsupported P2S filament material: {material_id!r}")
    label, preset = _FILAMENT_PROFILES[key]
    if settings_id is not None and settings_id != preset:
        if key == "tpu" and settings_id == "Bambu TPU 95A @BBL P2S":
            return label, settings_id
        raise ValueError(f"Unsupported P2S filament profile {settings_id!r} for {material_id}")
    return label, preset


def _default_temps_for_material(
    material_id: str, profile: CalibrationProfile | None = None
) -> tuple[int, int]:
    """Return ``(nozzle_temp_c, bed_temp_c)`` for ``material_id``."""
    norm = normalize_material_id(material_id)
    if profile is not None and norm in profile.materials:
        mat = profile.materials[norm]
        return int(mat.nozzle_temp_c), int(mat.bed_temp_c)
    if "petg" in norm:
        return 260, 70
    if "tpu" in norm:
        return 230, 35
    return 220, 55


def _resolve_slot_info(
    slot: int,
    profile: CalibrationProfile,
    ams_overrides: dict[int, AmsSlotOverride] | None = None,
) -> tuple[str, str, int, int, str]:
    """Resolve ``(material_id, color_hex, nozzle_temp_c, bed_temp_c, settings_id)`` for ``slot``."""
    base_mat = "pla_basic"
    base_hex = "#F4D03F"
    for slot_cfg in profile.ams_slots:
        if slot_cfg.slot == slot:
            base_mat = normalize_material_id(slot_cfg.material_id)
            base_hex = slot_cfg.color_hex
            break

    ov = ams_overrides.get(slot) if ams_overrides else None
    mat_id = normalize_material_id(ov.material_id) if ov and ov.material_id else base_mat
    color_hex = ov.color_hex if ov and ov.color_hex else base_hex
    def_noz, def_bed = _default_temps_for_material(mat_id, profile)
    noz = int(ov.nozzle_temp_c) if ov and ov.nozzle_temp_c is not None else def_noz
    bed = int(ov.bed_temp_c) if ov and ov.bed_temp_c is not None else def_bed
    _, settings_id = _filament_profile(mat_id, ov.filament_settings_id if ov else None)
    return mat_id, color_hex, noz, bed, settings_id


def resolve_part_material(
    slot: int,
    profile: CalibrationProfile,
    ams_overrides: dict[int, AmsSlotOverride] | None,
    *declared: str | None,
) -> str:
    """Validate part declarations against the exact slot used by project_settings.config."""
    actual = _resolve_slot_info(slot, profile, ams_overrides)[0]
    for material in declared:
        if material is not None and normalize_material_id(material) != actual:
            raise ValueError(
                f"Slot {slot}: incompatible materials, part requires {material!r}, "
                f"3MF slot uses {actual!r}"
            )
    return actual


def _build_project_settings_dict(
    profile: CalibrationProfile,
    *,
    ams_overrides: dict[int, AmsSlotOverride] | None = None,
    slot_color_hints: dict[int, str] | None = None,
    print_sequence: str | None = None,
    max_slot: int | None = None,
    used_slots: set[int],
) -> dict[str, Any]:
    """Construct Bambu Studio ``Metadata/project_settings.config`` JSON dictionary."""
    if VT_TRAY_SLOT in used_slots:
        if len(used_slots) > 1:
            raise ValueError("External spool and AMS slots cannot share a 3MF filament table")
        slots = [VT_TRAY_SLOT]
    elif max_slot is not None:
        resolved_max_slot = max(1, min(MAX_AMS_SLOT, int(max_slot)))
        slots = list(range(1, resolved_max_slot + 1))
    else:
        configured_slots = sorted(
            s
            for s in ({cfg.slot for cfg in profile.ams_slots} | set(ams_overrides or ()))
            if 1 <= int(s) <= MAX_AMS_SLOT
        )
        resolved_max_slot = max(configured_slots) if configured_slots else 1
        slots = list(range(1, resolved_max_slot + 1))

    slot_types: list[str] = []
    slot_colors: list[str] = []
    slot_settings_ids: list[str] = []
    slot_noz_temps: list[str] = []
    slot_bed_temps: list[str] = []

    for slot in slots:
        mat_id, color_hex, noz, bed, settings_id = _resolve_slot_info(slot, profile, ams_overrides)
        if (
            slot_color_hints
            and slot in slot_color_hints
            and not (ams_overrides and slot in ams_overrides and ams_overrides[slot].color_hex)
        ):
            color_hex = slot_color_hints[slot]
        slot_types.append(_filament_profile(mat_id)[0])
        slot_colors.append(color_hex)
        slot_settings_ids.append(settings_id)
        slot_noz_temps.append(str(noz))
        slot_bed_temps.append(str(bed))

    cfg: dict[str, Any] = {
        "printer_model": profile.printer_model,
        "printer_settings_id": "Bambu Lab P2S 0.4 nozzle",
        "print_settings_id": "0.20mm Standard @BBL P2S",
        "printable_height": str(round(profile.build_volume_mm[2])),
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
        "filament_settings_id": slot_settings_ids or ["Bambu PLA Basic @BBL P2S"],
        "filament_extruder_variant": ["Direct Drive Standard"] * max(1, len(slot_types)),
        "nozzle_temperature": slot_noz_temps or ["220"],
        "nozzle_temperature_initial_layer": slot_noz_temps or ["220"],
        "textured_plate_temp": slot_bed_temps or ["55"],
        "textured_plate_temp_initial_layer": slot_bed_temps or ["55"],
    }
    if print_sequence is not None:
        seq_norm = print_sequence.strip().lower().replace("_", " ")
        cfg["print_sequence"] = "by object" if seq_norm == "by object" else "by layer"
    return cfg


def _serialize_ams_overrides_json(ams_overrides: dict[int, AmsSlotOverride]) -> bytes:
    """Serialize ``ams_overrides`` into a compact JSON sidecar for template reconciliation."""
    payload: dict[str, dict[str, Any]] = {}
    for slot, ov in sorted(ams_overrides.items()):
        payload[str(int(slot))] = {
            "material_id": ov.material_id,
            "color_hex": ov.color_hex,
            "color_name": ov.color_name,
            "nozzle_temp_c": ov.nozzle_temp_c,
            "bed_temp_c": ov.bed_temp_c,
            "filament_settings_id": ov.filament_settings_id,
        }
    return json.dumps(payload, indent=2).encode("utf-8")


def _deserialize_ams_overrides_json(raw_bytes: bytes) -> dict[int, AmsSlotOverride]:
    """Parse ``Metadata/harness_ams_overrides.json`` safely."""
    parsed = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        return {}
    out: dict[int, AmsSlotOverride] = {}
    for key, val in parsed.items():
        if not isinstance(val, dict):
            continue
        slot = int(key)
        if not is_valid_ams_slot(slot):
            continue
        out[slot] = AmsSlotOverride(
            material_id=val.get("material_id"),
            color_hex=val.get("color_hex"),
            color_name=val.get("color_name"),
            nozzle_temp_c=val.get("nozzle_temp_c"),
            bed_temp_c=val.get("bed_temp_c"),
            filament_settings_id=val.get("filament_settings_id"),
        )
    return out


def _patch_template_project_settings(
    template_cfg_bytes: bytes,
    ams_overrides: dict[int, AmsSlotOverride],
) -> bytes:
    """Patch filament arrays in template ``Metadata/project_settings.config`` for overridden slots.

    Preserves all template P2S machine/process keys (including ``printer_model``,
    ``xy_hole_compensation``, etc.) while reconciling slot filament type, color,
    settings ID, and nozzle/bed temperatures to eliminate Bambu CLI ``rc=156`` mismatches.
    """
    if not ams_overrides:
        return template_cfg_bytes
    try:
        cfg = json.loads(template_cfg_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return template_cfg_bytes
    if not isinstance(cfg, dict):
        return template_cfg_bytes

    ams_slot_overrides = {
        slot: ov for slot, ov in ams_overrides.items() if 1 <= int(slot) <= MAX_AMS_SLOT
    }
    vt_override = ams_overrides.get(VT_TRAY_SLOT)
    if not ams_slot_overrides and vt_override is not None:
        # External-spool-only override maps onto single filament entry 0 without sizing to 254.
        ams_slot_overrides = {1: vt_override}
    if not ams_slot_overrides:
        return template_cfg_bytes

    existing_len = 1
    for key in ("filament_type", "filament_colour", "filament_settings_id", "nozzle_temperature"):
        val = cfg.get(key)
        if isinstance(val, list) and len(val) > existing_len:
            existing_len = len(val)
    target_len = max(existing_len, max(ams_slot_overrides.keys()))

    def _ensure_list(key: str, default_val: str) -> list[Any]:
        cur = cfg.get(key)
        if isinstance(cur, list):
            lst = list(cur)
        elif cur is not None:
            lst = [cur]
        else:
            lst = []
        while len(lst) < target_len:
            lst.append(lst[0] if lst else default_val)
        cfg[key] = lst
        return lst

    # Resize ALL per-filament list settings present in Bambu Studio project_settings.config
    # so filament array lengths stay consistent across slots!
    if target_len > existing_len:
        for k, v in list(cfg.items()):
            if isinstance(v, list) and len(v) == existing_len and (
                k.startswith("filament_")
                or k.startswith("nozzle_temperature")
                or k.startswith("textured_plate_temp")
                or k.startswith("hot_plate_temp")
                or k.startswith("cool_plate_temp")
                or k.startswith("eng_plate_temp")
                or k.startswith("pressure_advance")
                or k.startswith("fan_")
                or k.startswith("overhang_fan_")
                or k.startswith("close_fan_")
                or k.startswith("slow_down_")
                or k.startswith("activate_air_filtration")
                or k.startswith("complete_print_exhaust")
                or k.startswith("during_print_exhaust")
                or k.startswith("temperature_vitrification")
            ):
                lst = list(v)
                while len(lst) < target_len:
                    lst.append(lst[0])
                cfg[k] = lst

    f_types = _ensure_list("filament_type", "PLA")
    f_colors = _ensure_list("filament_colour", "#F8F9FA")
    f_ids = _ensure_list("filament_settings_id", "Bambu PLA Basic @BBL P2S")
    f_noz = _ensure_list("nozzle_temperature", "220")
    f_noz_init = _ensure_list("nozzle_temperature_initial_layer", "220")
    f_bed = _ensure_list("textured_plate_temp", "55")
    f_bed_init = _ensure_list("textured_plate_temp_initial_layer", "55")

    for slot, ov in sorted(ams_slot_overrides.items()):
        idx = slot - 1
        if ov.material_id:
            mat_norm = normalize_material_id(ov.material_id)
            f_types[idx], f_ids[idx] = _filament_profile(mat_norm, ov.filament_settings_id)
            def_noz, def_bed = _default_temps_for_material(mat_norm)
            noz_val = str(ov.nozzle_temp_c if ov.nozzle_temp_c is not None else def_noz)
            bed_val = str(ov.bed_temp_c if ov.bed_temp_c is not None else def_bed)
            f_noz[idx] = noz_val
            f_noz_init[idx] = noz_val
            f_bed[idx] = bed_val
            f_bed_init[idx] = bed_val
        else:
            if ov.filament_settings_id:
                f_ids[idx] = ov.filament_settings_id
            if ov.nozzle_temp_c is not None:
                f_noz[idx] = str(ov.nozzle_temp_c)
                f_noz_init[idx] = str(ov.nozzle_temp_c)
            if ov.bed_temp_c is not None:
                f_bed[idx] = str(ov.bed_temp_c)
                f_bed_init[idx] = str(ov.bed_temp_c)
        if ov.color_hex:
            f_colors[idx] = ov.color_hex

    return json.dumps(cfg, indent=2).encode("utf-8")


def _extract_mesh_arrays(
    mesh: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract finite ``(vertices_f64, faces_i64)`` from a Trimesh or Manifold."""
    import numpy as np

    mod = getattr(type(mesh), "__module__", "")
    cls_name = type(mesh).__name__
    if mod.startswith("manifold3d") and cls_name == "Manifold":
        if mesh.is_empty():
            raise ValueError("Cannot serialize empty manifold3d.Manifold to 3MF")
        md = mesh.to_mesh()
        verts = np.asarray(md.vert_properties[:, :3], dtype=np.float64)
        faces = np.asarray(md.tri_verts, dtype=np.int64)
    else:
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)

    if len(verts) == 0 or len(faces) == 0:
        raise ValueError("Cannot serialize empty mesh to 3MF")
    if not np.all(np.isfinite(verts)):
        raise ValueError("Mesh contains non-finite (NaN/Inf) vertices")
    return verts, faces


def _split_part_by_z_bands(
    part: ThreeMFPartSpec,
    z_bands: Sequence[ZColorBand],
    *,
    tz_offset: float = 0.0,
) -> list[ThreeMFPartSpec]:
    """Split a single ``ThreeMFPartSpec`` along horizontal ``ZColorBand`` boundaries."""
    if not z_bands:
        return [part]

    import numpy as np
    import trimesh as tm_mod

    verts, faces = _extract_mesh_arrays(part.mesh)
    z_min = float(verts[:, 2].min()) + tz_offset
    z_max = float(verts[:, 2].max()) + tz_offset
    if z_max - z_min <= 1e-6:
        return [part]

    # Collect sorted cut planes and assign each Z interval to its matching band (or original part)
    sorted_bands = sorted(z_bands, key=lambda b: (b.z_min_mm, b.z_max_mm))
    cuts: set[float] = {z_min, z_max}
    for b in sorted_bands:
        if z_min + 1e-5 < b.z_min_mm < z_max - 1e-5:
            cuts.add(float(b.z_min_mm))
        if z_min + 1e-5 < b.z_max_mm < z_max - 1e-5:
            cuts.add(float(b.z_max_mm))
    sorted_cuts = sorted(cuts)

    raw_intervals: list[tuple[float, float, int, str | None, str | None]] = []
    for lo, hi in pairwise(sorted_cuts):
        if hi - lo <= 1e-5:
            continue
        mid = 0.5 * (lo + hi)
        matched_band: ZColorBand | None = None
        for b in sorted_bands:
            if b.z_min_mm - 1e-6 <= mid <= b.z_max_mm + 1e-6:
                matched_band = b
        if matched_band is not None:
            raw_intervals.append(
                (
                    lo,
                    hi,
                    matched_band.slot,
                    matched_band.color_hex or part.color_hex,
                    matched_band.material_id or part.material_id,
                )
            )
        else:
            raw_intervals.append((lo, hi, part.extruder, part.color_hex, part.material_id))

    # Merge contiguous intervals that share the exact same (slot, color_hex, material_id)
    merged_intervals: list[tuple[float, float, int, str | None, str | None]] = []
    for iv in raw_intervals:
        if (
            merged_intervals
            and abs(merged_intervals[-1][1] - iv[0]) <= 1e-5
            and merged_intervals[-1][2:] == iv[2:]
        ):
            prev = merged_intervals[-1]
            merged_intervals[-1] = (prev[0], iv[1], prev[2], prev[3], prev[4])
        else:
            merged_intervals.append(iv)

    if len(merged_intervals) == 1:
        _, _, slot, col, mat = merged_intervals[0]
        return [
            ThreeMFPartSpec(
                name=part.name,
                mesh=tm_mod.Trimesh(vertices=verts, faces=faces, process=False),
                extruder=slot,
                color_hex=col,
                material_id=mat,
            )
        ]

    # Prefer watertight manifold plane-trimming so every Z-band sub-part is closed & sliceable
    base_tm = tm_mod.Trimesh(vertices=verts, faces=faces, process=False)
    mf: manifold3d.Manifold | None = None
    try:
        import manifold3d as mf_mod

        if isinstance(part.mesh, mf_mod.Manifold) and not part.mesh.is_empty():
            mf = part.mesh
        else:
            from harness.mesh.slicing import build_manifold_with_repair

            _, cand_mf, _, is_mf, _ = build_manifold_with_repair(base_tm)
            if cand_mf is not None and is_mf and not cand_mf.is_empty():
                mf = cand_mf
    except Exception:
        mf = None

    split_parts: list[ThreeMFPartSpec] = []
    if mf is not None:
        up_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        dn_n = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        for idx, (lo, hi, slot, col, mat) in enumerate(merged_intervals):
            local_lo = lo - tz_offset
            local_hi = hi - tz_offset
            sub_mf = mf
            if local_lo > float(verts[:, 2].min()) + 1e-5:
                sub_mf = sub_mf.trim_by_plane(up_n, local_lo)
            if not sub_mf.is_empty() and local_hi < float(verts[:, 2].max()) - 1e-5:
                sub_mf = sub_mf.trim_by_plane(dn_n, -local_hi)
            if sub_mf.is_empty():
                continue
            md = sub_mf.to_mesh()
            sv = np.asarray(md.vert_properties[:, :3], dtype=np.float64)
            sf = np.asarray(md.tri_verts, dtype=np.int64)
            if len(sv) == 0 or len(sf) == 0:
                continue
            split_parts.append(
                ThreeMFPartSpec(
                    name=f"{part.name}_zband_{idx}",
                    mesh=tm_mod.Trimesh(vertices=sv, faces=sf, process=False),
                    extruder=slot,
                    color_hex=col,
                    material_id=mat,
                )
            )
    else:
        # Fallback: partition triangles by centroid Z when input mesh is non-manifold
        tri_cz = np.mean(verts[faces, 2], axis=1) + tz_offset
        for idx, (lo, hi, slot, col, mat) in enumerate(merged_intervals):
            is_top = idx == len(merged_intervals) - 1
            mask = (
                (tri_cz >= lo - 1e-6) & (tri_cz <= hi + 1e-6)
                if is_top
                else (tri_cz >= lo - 1e-6) & (tri_cz < hi - 1e-6)
            )
            sub_faces = faces[mask]
            if len(sub_faces) == 0:
                continue
            used_v, inv = np.unique(sub_faces.reshape(-1), return_inverse=True)
            sv = verts[used_v]
            sf = inv.reshape(-1, 3)
            split_parts.append(
                ThreeMFPartSpec(
                    name=f"{part.name}_zband_{idx}",
                    mesh=tm_mod.Trimesh(vertices=sv, faces=sf, process=False),
                    extruder=slot,
                    color_hex=col,
                    material_id=mat,
                )
            )

    return split_parts or [part]


def _render_object_part_model_xml(
    part_entries: Sequence[tuple[int, str, np.ndarray, np.ndarray]],
) -> bytes:
    """Serialize one ``3D/Objects/object_K.model`` file (Bambu OPC production format)."""
    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<model unit="millimeter" xml:lang="en-US" '
            f'xmlns="{THREEMF_CORE_NS}" '
            f'xmlns:BambuStudio="{THREEMF_BAMBU_NS}" '
            f'xmlns:p="{THREEMF_PRODUCTION_NS}" '
            f'requiredextensions="p">'
        ),
        '  <metadata name="BambuStudio:3mfVersion">1</metadata>',
        "  <resources>",
    ]
    for part_id, part_uuid, verts, faces in part_entries:
        lines.append(f'    <object id="{part_id}" p:UUID="{part_uuid}" type="model">')
        lines.append("      <mesh>")
        lines.append("        <vertices>")
        lines.extend(
            f'          <vertex x="{float(vx):.6f}" y="{float(vy):.6f}" z="{float(vz):.6f}"/>'
            for vx, vy, vz in verts
        )
        lines.append("        </vertices>")
        lines.append("        <triangles>")
        lines.extend(
            f'          <triangle v1="{int(v1)}" v2="{int(v2)}" v3="{int(v3)}"/>'
            for v1, v2, v3 in faces
        )
        lines.append("        </triangles>")
        lines.append("      </mesh>")
        lines.append("    </object>")
    lines.append("  </resources>")
    lines.append("  <build/>")
    lines.append("</model>")
    return ("\n".join(lines) + "\n").encode("utf-8")


def write_bambu_3mf(
    objects: Sequence[ThreeMFObjectSpec],
    out_path: Path | str,
    *,
    z_color_swaps: Sequence[ZColorBand] = (),
    profile: CalibrationProfile | None = None,
    ams_overrides: dict[int, AmsSlotOverride] | None = None,
    part_colors_hex: Sequence[str | None] | None = None,
    print_sequence: str | None = None,
) -> Path:
    """Write a Bambu Studio OPC production ``.3mf`` supporting composite multi-extruder objects.

    Features:
    - Composite multi-extruder ``<components>`` objects (1 ``ThreeMFObjectSpec`` with >1 parts).
    - Print-by-Object grouping (group accessories into 1 ``ThreeMFObjectSpec``).
    - Horizontal Z-band height coloring via ``z_color_swaps`` (watertight Z-sliced sub-parts
      assigned to exact per-band AMS extruders inside the composite object).
    - Project-scoped AMS filament overrides (``ams_overrides``) & ``part_colors_hex`` hints.
    - **Fail-closed safety guard:** raises ``ValueError`` if any single monolithic
      ``ThreeMFObjectSpec`` mixes incompatible materials (e.g. ``pla_basic`` + ``petg_cf``).
    """
    if not objects:
        raise ValueError("write_bambu_3mf requires at least one ThreeMFObjectSpec")

    from harness.cad_lib.profiles import load_calibration_profile

    cal = profile or load_calibration_profile()
    target_path = Path(out_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # Expand Z-bands, apply part_colors_hex hints, and fail-closed on monolithic incompatibilities
    expanded_objects: list[tuple[ThreeMFObjectSpec, list[ThreeMFPartSpec]]] = []
    slot_color_hints: dict[int, str] = {}
    flat_part_cursor = 0

    for obj in objects:
        tx, ty, tz = obj.transform_mm
        expanded_parts: list[ThreeMFPartSpec] = []
        for raw_part in obj.parts:
            part_hint_hex = (
                part_colors_hex[flat_part_cursor]
                if part_colors_hex is not None and flat_part_cursor < len(part_colors_hex)
                else None
            )
            flat_part_cursor += 1
            effective_part = (
                ThreeMFPartSpec(
                    name=raw_part.name,
                    mesh=raw_part.mesh,
                    extruder=raw_part.extruder,
                    color_hex=part_hint_hex or raw_part.color_hex,
                    material_id=raw_part.material_id,
                )
                if part_hint_hex is not None and raw_part.color_hex is None
                else raw_part
            )
            if z_color_swaps:
                expanded_parts.extend(
                    _split_part_by_z_bands(effective_part, z_color_swaps, tz_offset=float(tz))
                )
            else:
                expanded_parts.append(effective_part)

        # Fail-closed check: single monolithic ThreeMFObjectSpec cannot mix PLA + PETG/PETG-CF
        obj_materials: list[str] = []
        for p in expanded_parts:
            obj_materials.append(
                resolve_part_material(p.extruder, cal, ams_overrides, p.material_id)
            )
            if p.color_hex and p.extruder not in slot_color_hints:
                slot_color_hints[p.extruder] = p.color_hex

        if has_incompatible_monolithic_materials(obj_materials):
            raise ValueError(
                f"Monolithic 3MF object {obj.name!r} mixes incompatible materials "
                f"({sorted(set(obj_materials))}); PLA and PETG/PETG-CF must never be "
                "fused in a single printable body."
            )
        expanded_objects.append((obj, expanded_parts))

    for band in z_color_swaps:
        if band.color_hex and band.slot not in slot_color_hints:
            slot_color_hints[band.slot] = band.color_hex

    # Assign unique integer IDs across all mesh sub-parts and assembly objects
    next_id = 1
    obj_file_entries: dict[str, bytes] = {}
    rel_lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<Relationships xmlns="{THREEMF_RELS_NS}">',
    ]
    main_res_lines: list[str] = []
    main_build_lines: list[str] = []
    cfg_root = ET.Element("config")
    plate_object_ids: list[int] = []

    for obj_idx, (obj, parts) in enumerate(expanded_objects, start=1):
        rel_target = f"/3D/Objects/object_{obj_idx}.model"
        zip_entry_name = f"3D/Objects/object_{obj_idx}.model"
        rel_lines.append(
            f'  <Relationship Target="{rel_target}" Id="rel-{obj_idx}" '
            f'Type="{THREEMF_MODEL_REL_TYPE}"/>'
        )

        mesh_entries: list[tuple[int, str, np.ndarray, np.ndarray]] = []
        comp_specs: list[tuple[int, ThreeMFPartSpec]] = []
        for part in parts:
            pid = next_id
            next_id += 1
            verts, faces = _extract_mesh_arrays(part.mesh)
            mesh_entries.append((pid, str(uuid.uuid4()), verts, faces))
            comp_specs.append((pid, part))

        obj_file_entries[zip_entry_name] = _render_object_part_model_xml(mesh_entries)

        asm_id = next_id
        next_id += 1
        plate_object_ids.append(asm_id)

        main_res_lines.append(
            f'    <object id="{asm_id}" p:UUID="{uuid.uuid4()}" type="model">'
        )
        main_res_lines.append("      <components>")
        for pid, _ in comp_specs:
            main_res_lines.append(
                f'        <component p:path="{rel_target}" objectid="{pid}" '
                f'p:UUID="{uuid.uuid4()}" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>'
            )
        main_res_lines.append("      </components>")
        main_res_lines.append("    </object>")

        tx, ty, tz = obj.transform_mm
        main_build_lines.append(
            f'    <item objectid="{asm_id}" p:UUID="{uuid.uuid4()}" '
            f'transform="1 0 0 0 1 0 0 0 1 {float(tx):.6f} {float(ty):.6f} {float(tz):.6f}" '
            f'printable="1"/>'
        )

        # Metadata/model_settings.config entries matching Bambu Studio OPC convention
        first_extruder = comp_specs[0][1].extruder
        obj_el = ET.SubElement(cfg_root, "object", {"id": str(asm_id)})
        ET.SubElement(obj_el, "metadata", {"key": "name", "value": obj.name})
        ET.SubElement(obj_el, "metadata", {"key": "extruder", "value": str(first_extruder)})
        for pid, part in comp_specs:
            part_el = ET.SubElement(
                obj_el,
                "part",
                {"id": str(pid), "subtype": "normal_part"},
            )
            ET.SubElement(part_el, "metadata", {"key": "name", "value": part.name})
            ET.SubElement(part_el, "metadata", {"key": "extruder", "value": str(part.extruder)})
            ET.SubElement(
                part_el,
                "metadata",
                {"key": "matrix", "value": "1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"},
            )

    rel_lines.append("</Relationships>")
    model_rels_xml = ("\n".join(rel_lines) + "\n").encode("utf-8")

    main_model_lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<model unit="millimeter" xml:lang="en-US" '
            f'xmlns="{THREEMF_CORE_NS}" '
            f'xmlns:BambuStudio="{THREEMF_BAMBU_NS}" '
            f'xmlns:p="{THREEMF_PRODUCTION_NS}" '
            f'requiredextensions="p">'
        ),
        '  <metadata name="Application">BambuStudio-02.09.02.62</metadata>',
        '  <metadata name="BambuStudio:3mfVersion">1</metadata>',
        "  <resources>",
        *main_res_lines,
        "  </resources>",
        f'  <build p:UUID="{uuid.uuid4()}">',
        *main_build_lines,
        "  </build>",
        "</model>",
    ]
    main_model_xml = ("\n".join(main_model_lines) + "\n").encode("utf-8")

    plate_el = ET.SubElement(cfg_root, "plate")
    ET.SubElement(plate_el, "metadata", {"key": "plater_id", "value": "1"})
    ET.SubElement(plate_el, "metadata", {"key": "plater_name", "value": "plate_1"})
    for idx, asm_id in enumerate(plate_object_ids):
        inst_el = ET.SubElement(plate_el, "model_instance")
        ET.SubElement(inst_el, "metadata", {"key": "object_id", "value": str(asm_id)})
        ET.SubElement(inst_el, "metadata", {"key": "instance_id", "value": str(idx)})
    ET.indent(cfg_root, space="  ")
    model_settings_bytes = (
        b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(cfg_root, encoding="utf-8")
    )

    # Effective AMS overrides including slot color hints from parts/Z-bands if not overridden
    effective_overrides: dict[int, AmsSlotOverride] = dict(ams_overrides or {})
    for s_idx, c_hex in slot_color_hints.items():
        if s_idx not in effective_overrides:
            effective_overrides[s_idx] = AmsSlotOverride(color_hex=c_hex)
        elif effective_overrides[s_idx].color_hex is None:
            cur = effective_overrides[s_idx]
            effective_overrides[s_idx] = AmsSlotOverride(
                material_id=cur.material_id,
                color_hex=c_hex,
                color_name=cur.color_name,
                nozzle_temp_c=cur.nozzle_temp_c,
                bed_temp_c=cur.bed_temp_c,
                filament_settings_id=cur.filament_settings_id,
            )

    used_slots = {part.extruder for _, parts in expanded_objects for part in parts}
    configured = used_slots | set(ams_overrides or ())
    active_max_slot = max((s for s in configured if 1 <= s <= MAX_AMS_SLOT), default=1)

    project_settings = _build_project_settings_dict(
        cal,
        ams_overrides=ams_overrides,
        slot_color_hints=slot_color_hints,
        print_sequence=print_sequence,
        max_slot=active_max_slot,
        used_slots=used_slots,
    )
    project_settings_bytes = json.dumps(project_settings, indent=2).encode("utf-8")

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.", suffix=".tmp", dir=str(target_path.parent)
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            zout.writestr("[Content_Types].xml", _OPC_CONTENT_TYPES_XML)
            zout.writestr("_rels/.rels", _OPC_ROOT_RELS_XML)
            zout.writestr("3D/_rels/3dmodel.model.rels", model_rels_xml)
            for name, payload in obj_file_entries.items():
                zout.writestr(name, payload)
            zout.writestr("3D/3dmodel.model", main_model_xml)
            zout.writestr("Metadata/model_settings.config", model_settings_bytes)
            zout.writestr("Metadata/project_settings.config", project_settings_bytes)
            if effective_overrides:
                zout.writestr(
                    HARNESS_AMS_OVERRIDES_ENTRY,
                    _serialize_ams_overrides_json(effective_overrides),
                )
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target_path


def inject_bambu_3mf_metadata(
    threemf_path: Path,
    part_names: list[str],
    part_slots: list[int],
    profile: CalibrationProfile,
    *,
    ams_overrides: dict[int, AmsSlotOverride] | None = None,
    part_colors_hex: Sequence[str | None] | None = None,
    print_sequence: str | None = None,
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

    slot_color_hints: dict[int, str] = {}
    if part_colors_hex:
        for slot, c_hex in zip(part_slots, part_colors_hex, strict=False):
            if c_hex and slot not in slot_color_hints:
                slot_color_hints[slot] = c_hex

    ams_part_slots = {int(s) for s in part_slots if 1 <= int(s) <= MAX_AMS_SLOT}
    configured_ams_slots = {
        int(s)
        for s in ({cfg.slot for cfg in profile.ams_slots} | set(ams_overrides or ()))
        if 1 <= int(s) <= MAX_AMS_SLOT
    }
    resolved_max_slot: int | None = None
    if ams_part_slots or configured_ams_slots:
        resolved_max_slot = max(ams_part_slots | configured_ams_slots)

    project_settings = _build_project_settings_dict(
        profile,
        ams_overrides=ams_overrides,
        slot_color_hints=slot_color_hints or None,
        print_sequence=print_sequence,
        max_slot=resolved_max_slot,
        used_slots=set(part_slots),
    )
    project_settings_bytes = json.dumps(project_settings, indent=2).encode("utf-8")

    for key in list(entries.keys()):
        if key.lower() in {
            "metadata/model_settings.config",
            "metadata/project_settings.config",
            HARNESS_AMS_OVERRIDES_ENTRY.lower(),
        }:
            del entries[key]
    entries["Metadata/model_settings.config"] = model_settings_bytes
    entries["Metadata/project_settings.config"] = project_settings_bytes
    if ams_overrides:
        entries[HARNESS_AMS_OVERRIDES_ENTRY] = _serialize_ams_overrides_json(ams_overrides)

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

    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<model xmlns="{THREEMF_CORE_NS}" unit="millimeter" xml:lang="en-US">',
        "  <resources>",
        f'    <object id="1" type="model" name={quoteattr(stl_path.stem)}>',
        "      <mesh>",
        "        <vertices>",
        *(
            f'          <vertex x="{float(vx):.6f}" y="{float(vy):.6f}" z="{float(vz):.6f}"/>'
            for vx, vy, vz in verts
        ),
        "        </vertices>",
        "        <triangles>",
        *(
            f'          <triangle v1="{int(v1)}" v2="{int(v2)}" v3="{int(v3)}"/>'
            for v1, v2, v3 in mesh.faces
        ),
        "        </triangles>",
        "      </mesh>",
        "    </object>",
        "  </resources>",
        "  <build>",
        '    <item objectid="1"/>',
        "  </build>",
        "</model>",
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


# ---------------------------------------------------------------------------
# Pure-stdlib 3MF XY bounds & centered-to-plate-frame translation
# ---------------------------------------------------------------------------
def _parse_3mf_transform_matrix(raw: str | None) -> tuple[float, ...]:
    """Parse a 12-float 3MF row-vector affine matrix (defaults to identity)."""
    if not raw or not raw.strip():
        return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    parts = raw.strip().split()
    if len(parts) != 12:
        raise ValueError(f"Invalid 3MF transform matrix (expected 12 floats): {raw!r}")
    return tuple(float(p) for p in parts)


def _compose_3mf_matrices(
    local_m: tuple[float, ...], parent_m: tuple[float, ...]
) -> tuple[float, ...]:
    """Compose row-vector 3MF affine matrices ``local_m @ parent_m``."""
    a = local_m
    b = parent_m
    # 4x3 row-vector matrix: row 0..2 linear, row 3 translation
    r00 = a[0] * b[0] + a[1] * b[3] + a[2] * b[6]
    r01 = a[0] * b[1] + a[1] * b[4] + a[2] * b[7]
    r02 = a[0] * b[2] + a[1] * b[5] + a[2] * b[8]

    r10 = a[3] * b[0] + a[4] * b[3] + a[5] * b[6]
    r11 = a[3] * b[1] + a[4] * b[4] + a[5] * b[7]
    r12 = a[3] * b[2] + a[4] * b[5] + a[5] * b[8]

    r20 = a[6] * b[0] + a[7] * b[3] + a[8] * b[6]
    r21 = a[6] * b[1] + a[7] * b[4] + a[8] * b[7]
    r22 = a[6] * b[2] + a[7] * b[5] + a[8] * b[8]

    t0 = a[9] * b[0] + a[10] * b[3] + a[11] * b[6] + b[9]
    t1 = a[9] * b[1] + a[10] * b[4] + a[11] * b[7] + b[10]
    t2 = a[9] * b[2] + a[10] * b[5] + a[11] * b[8] + b[11]
    return (r00, r01, r02, r10, r11, r12, r20, r21, r22, t0, t1, t2)


def _apply_3mf_matrix(
    x: float, y: float, z: float, m: tuple[float, ...]
) -> tuple[float, float, float]:
    return (
        x * m[0] + y * m[3] + z * m[6] + m[9],
        x * m[1] + y * m[4] + z * m[7] + m[10],
        x * m[2] + y * m[5] + z * m[8] + m[11],
    )


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _compute_3mf_entries_xy_bounds(
    entries: dict[str, bytes],
) -> tuple[float, float, float, float] | None:
    """Compute world ``(min_x, min_y, max_x, max_y)`` across all build items in 3MF entries."""
    lower_map = {k.lower(): k for k in entries}
    main_key = lower_map.get("3d/3dmodel.model")
    if main_key is None:
        return None

    parsed_cache: dict[str, ET.Element] = {}

    def _get_root(entry_low: str) -> ET.Element | None:
        real_key = lower_map.get(entry_low)
        if real_key is None:
            return None
        if entry_low not in parsed_cache:
            parsed_cache[entry_low] = safe_xml_fromstring(entries[real_key])
        return parsed_cache[entry_low]

    def _index_objects(root: ET.Element) -> dict[str, ET.Element]:
        objs: dict[str, ET.Element] = {}
        for child in root:
            if _local_tag(child.tag) == "resources":
                for obj in child:
                    if _local_tag(obj.tag) == "object" and "id" in obj.attrib:
                        objs[obj.attrib["id"]] = obj
        return objs

    obj_index_cache: dict[str, dict[str, ET.Element]] = {}

    def _get_objects(entry_low: str) -> dict[str, ET.Element]:
        if entry_low not in obj_index_cache:
            root = _get_root(entry_low)
            obj_index_cache[entry_low] = _index_objects(root) if root is not None else {}
        return obj_index_cache[entry_low]

    main_root = _get_root("3d/3dmodel.model")
    if main_root is None:
        return None

    min_x = float("inf")
    min_y = float("inf")
    max_x = float("-inf")
    max_y = float("-inf")
    found_any = False

    def _visit_object(
        entry_low: str, obj_id: str, mat: tuple[float, ...], depth: int = 0
    ) -> None:
        nonlocal min_x, min_y, max_x, max_y, found_any
        if depth > 32:
            return
        obj = _get_objects(entry_low).get(obj_id)
        if obj is None:
            return
        for child in obj:
            tag = _local_tag(child.tag)
            if tag == "mesh":
                for sub in child:
                    if _local_tag(sub.tag) == "vertices":
                        for v_el in sub:
                            if _local_tag(v_el.tag) != "vertex":
                                continue
                            vx = float(v_el.attrib["x"])
                            vy = float(v_el.attrib["y"])
                            vz = float(v_el.attrib["z"])
                            wx, wy, _ = _apply_3mf_matrix(vx, vy, vz, mat)
                            if wx < min_x:
                                min_x = wx
                            if wy < min_y:
                                min_y = wy
                            if wx > max_x:
                                max_x = wx
                            if wy > max_y:
                                max_y = wy
                            found_any = True
            elif tag == "components":
                for comp in child:
                    if _local_tag(comp.tag) != "component":
                        continue
                    cid = comp.attrib.get("objectid")
                    if not cid:
                        continue
                    c_mat = _parse_3mf_transform_matrix(comp.attrib.get("transform"))
                    combined = _compose_3mf_matrices(c_mat, mat)
                    target_path = (
                        comp.attrib.get(f"{{{THREEMF_PRODUCTION_NS}}}path")
                        or comp.attrib.get("path")
                    )
                    next_entry = (
                        target_path.lstrip("/").lower() if target_path else entry_low
                    )
                    _visit_object(next_entry, cid, combined, depth + 1)

    build_items: list[ET.Element] = []
    for child in main_root:
        if _local_tag(child.tag) == "build":
            for item in child:
                if _local_tag(item.tag) == "item":
                    build_items.append(item)

    if build_items:
        for item in build_items:
            oid = item.attrib.get("objectid")
            if not oid:
                continue
            item_mat = _parse_3mf_transform_matrix(item.attrib.get("transform"))
            _visit_object("3d/3dmodel.model", oid, item_mat)
    else:
        identity = _parse_3mf_transform_matrix(None)
        for oid in _get_objects("3d/3dmodel.model"):
            _visit_object("3d/3dmodel.model", oid, identity)

    if not found_any:
        return None
    return (min_x, min_y, max_x, max_y)


def _register_xml_namespaces_from_bytes(xml_bytes: bytes) -> None:
    """Register standard 3MF prefixes plus any ``xmlns:prefix`` found in ``xml_bytes``."""
    ET.register_namespace("", THREEMF_CORE_NS)
    ET.register_namespace("p", THREEMF_PRODUCTION_NS)
    ET.register_namespace("BambuStudio", THREEMF_BAMBU_NS)
    header_text = xml_bytes[:4096].decode("utf-8", errors="ignore")
    for prefix, uri in _XMLNS_DECL_RE.findall(header_text):
        ET.register_namespace(prefix or "", uri)


def _translate_3mf_entries_to_plate_frame(
    entries: dict[str, bytes],
    *,
    plate_center_xy_mm: tuple[float, float] = (128.0, 128.0),
    build_volume_xy_mm: tuple[float, float] | None = None,
) -> tuple[float, float, float]:
    """Translate centered ``[-128, +128]`` ``3D/3dmodel.model`` build items into ``[0, 256]`` bed.

    Mutates ``entries`` in memory ONLY when a non-zero translation is required.
    Returns the applied ``(dx, dy, 0.0)`` shift in mm.
    """
    bounds = _compute_3mf_entries_xy_bounds(entries)
    if bounds is None:
        return (0.0, 0.0, 0.0)
    min_x, min_y, max_x, max_y = bounds
    if min_x >= -0.5 and min_y >= -0.5:
        return (0.0, 0.0, 0.0)

    cx, cy = float(plate_center_xy_mm[0]), float(plate_center_xy_mm[1])
    bx, by = (
        (float(build_volume_xy_mm[0]), float(build_volume_xy_mm[1]))
        if build_volume_xy_mm is not None
        else (2.0 * cx, 2.0 * cy)
    )

    if (
        min_x + cx >= -0.5
        and max_x + cx <= bx + 0.5
        and min_y + cy >= -0.5
        and max_y + cy <= by + 0.5
    ):
        dx, dy = cx, cy
    else:
        dx = cx if min_x < -0.5 else 0.0
        dy = cy if min_y < -0.5 else 0.0

    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return (0.0, 0.0, 0.0)

    main_key = next((k for k in entries if k.lower() == "3d/3dmodel.model"), None)
    if main_key is None:
        return (0.0, 0.0, 0.0)

    raw_xml = entries[main_key]
    _register_xml_namespaces_from_bytes(raw_xml)
    root = safe_xml_fromstring(raw_xml)

    shifted_any = False
    for child in root:
        if _local_tag(child.tag) == "build":
            for item in child:
                if _local_tag(item.tag) != "item":
                    continue
                m = list(_parse_3mf_transform_matrix(item.attrib.get("transform")))
                m[9] += dx
                m[10] += dy
                item.attrib["transform"] = " ".join(f"{val:.6f}" for val in m)
                shifted_any = True

    if not shifted_any:
        return (0.0, 0.0, 0.0)

    body = ET.tostring(root, encoding="utf-8")
    entries[main_key] = b'<?xml version="1.0" encoding="UTF-8"?>\n' + body
    return (dx, dy, 0.0)


def translate_3mf_to_plate_frame(
    src_3mf: Path | str,
    out_3mf: Path | str,
    *,
    plate_center_xy_mm: tuple[float, float] = (128.0, 128.0),
    build_volume_xy_mm: tuple[float, float] | None = None,
) -> tuple[float, float, float]:
    """Write a copy of ``src_3mf`` translated from centered ``[-128, +128]`` to ``[0, 256]`` bed.

    Never mutates ``src_3mf`` (unless ``out_3mf`` resolves to the same path, in which case
    it updates atomically). Returns the applied ``(dx, dy, 0.0)`` shift in millimeters.
    """
    src_path = Path(src_3mf)
    out_path = Path(out_3mf)
    if not src_path.is_file():
        raise FileNotFoundError(f"3MF file not found: {src_path}")

    with zipfile.ZipFile(src_path, "r") as zin:
        entries = _read_safe_zip_entries(zin, label="3MF archive")

    shift = _translate_3mf_entries_to_plate_frame(
        entries,
        plate_center_xy_mm=plate_center_xy_mm,
        build_volume_xy_mm=build_volume_xy_mm,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent)
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for name, payload in entries.items():
                zout.writestr(name, payload)
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return shift


def inject_model_into_template(
    model_path: Path | str,
    template_path: Path | str,
    out_working_3mf: Path | str,
    *,
    plate_center_xy_mm: tuple[float, float] = (128.0, 128.0),
    translate_centered_to_plate: bool = True,
    ams_overrides: dict[int, AmsSlotOverride] | None = None,
) -> Path:
    """Inject ``model.3mf`` or ``model.stl`` geometry into a copy of ``p2s_base_template.3mf``.

    Preserves the template's verified Bambu P2S ``Metadata/project_settings.config``
    (avoiding the CLI ``inherits`` profile resolution bug) while replacing 3D geometry,
    automatically shifting canonical centered ``[-128, +128]`` geometry by
    ``(+128, +128, 0)`` into Bambu Studio's ``[0, 256]`` bed frame (never mutating
    source ``model.3mf``), and reconciling per-slot AMS filament overrides when provided.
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
            or low == HARNESS_AMS_OVERRIDES_ENTRY.lower()
            or (low.startswith("metadata/plate_") and (".gcode" in low or low.endswith(".json")))
        ):
            del entries[key]

    def _set_entry_case_insensitive(canonical_name: str, payload: bytes) -> None:
        target_low = canonical_name.lower()
        for existing_key in list(entries.keys()):
            if existing_key.lower() == target_low:
                del entries[existing_key]
        entries[canonical_name] = payload

    merged_overrides: dict[int, AmsSlotOverride] = {}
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
                    or low == HARNESS_AMS_OVERRIDES_ENTRY.lower()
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
                    elif low == HARNESS_AMS_OVERRIDES_ENTRY.lower():
                        merged_overrides.update(_deserialize_ams_overrides_json(payload))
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

    if ams_overrides:
        merged_overrides.update(ams_overrides)

    if merged_overrides:
        proj_key = next(
            (k for k in entries if k.lower() == "metadata/project_settings.config"), None
        )
        if proj_key is not None:
            entries[proj_key] = _patch_template_project_settings(
                entries[proj_key], merged_overrides
            )

    if translate_centered_to_plate:
        _translate_3mf_entries_to_plate_frame(
            entries,
            plate_center_xy_mm=plate_center_xy_mm,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, payload in entries.items():
            zout.writestr(name, payload)
    return out_path


__all__ = [
    "HARNESS_AMS_OVERRIDES_ENTRY",
    "MAX_AMS_SLOT",
    "MAX_XML_BYTES",
    "MAX_ZIP_ARCHIVE_BYTES",
    "MAX_ZIP_ENTRY_BYTES",
    "THREEMF_BAMBU_NS",
    "THREEMF_CORE_NS",
    "THREEMF_PRODUCTION_NS",
    "VT_TRAY_SLOT",
    "AmsSlotOverride",
    "IterationExportBundle",
    "PlateSpec",
    "ThreeMFObjectSpec",
    "ThreeMFPartSpec",
    "ZColorBand",
    "build_model_settings_xml",
    "inject_bambu_3mf_metadata",
    "inject_model_into_template",
    "is_safe_zip_member",
    "is_valid_ams_slot",
    "read_zip_member_bounded",
    "resolve_part_material",
    "safe_xml_fromstring",
    "stl_to_3mf_model_xml",
    "translate_3mf_to_plate_frame",
    "write_bambu_3mf",
]

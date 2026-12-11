"""Bambu Studio BBL profile indexer, flattener, and P2S override pipeline.

Clean-room implementation indexing all bundled Bambu Studio JSON profiles across
``machine/``, ``process/``, and ``filament/`` recursively by JSON ``"name"`` with
filename ``stem`` fallback (fixing ``/`` filament names and ``name != stem``
mismatches), preserving Bambu Studio ``02.09.02.62`` SIGSEGV guards and 3-element
P2S extruder-variant arrays.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

from harness.config import (
    BUILD_VOLUME_MM,
    DEFAULT_PLATE_TYPE,
    EXTRUDER_CLEARANCE_DIST_TO_ROD_MM,
    EXTRUDER_CLEARANCE_HEIGHT_TO_ROD_MM,
    EXTRUDER_CLEARANCE_RADIUS_MM,
)
from harness.contracts import (
    MAX_AMS_SLOT,
    CalibrationProfile,
    MaterialCalibration,
    is_valid_ams_slot,
    normalize_material_id,
)
from harness.mesh.threemf import MAX_XML_BYTES as _MAX_XML_BYTES
from harness.mesh.threemf import is_safe_zip_member as _is_safe_zip_member
from harness.mesh.threemf import read_zip_member_bounded as _read_zip_member_bounded
from harness.mesh.threemf import safe_xml_fromstring as _safe_xml_fromstring

SlicerPreset = Literal["standard", "fit_coupon_rd"]
VALID_SLICER_PRESETS: Final[frozenset[str]] = frozenset({"standard", "fit_coupon_rd"})

# Fit-Test Coupon budget caps (AGENTS.md §7: fast coupon <= 15 min / <= 15 g)
FIT_COUPON_MAX_TIME_S: Final[int] = 900
FIT_COUPON_MAX_WEIGHT_G: Final[float] = 15.0

P2S_MACHINE_PROFILE: Final[str] = "Bambu Lab P2S 0.4 nozzle"
P2S_PROCESS_PROFILE: Final[str] = "0.20mm Standard @BBL P2S"
P2S_FILAMENT_PLA_PROFILE: Final[str] = "Bambu PLA Basic @BBL P2S"
P2S_FILAMENT_PETG_CF_PROFILE: Final[str] = "Bambu PETG-CF @BBL P2S 0.4 nozzle"
P2S_FILAMENT_PETG_PROFILE: Final[str] = "Bambu PETG Basic @BBL P2S 0.4 nozzle"
P2S_FILAMENT_TPU_PROFILE: Final[str] = "Bambu TPU 95A HF @BBL P2S"
P2S_FILAMENT_PLA_CF_PROFILE: Final[str] = "Bambu PLA-CF @BBL P2S 0.4 nozzle"

P2S_EXTRUDER_VARIANTS: Final[tuple[str, ...]] = (
    "Direct Drive Standard",
    "Direct Drive High Flow",
    "Direct Drive E3D High Flow",
)

DEFAULT_AMS_SLOTS: Final[tuple[tuple[str, str], ...]] = (
    ("PLA", "#F4D03F"),
    ("PLA", "#F8F9FA"),
    ("PLA", "#DC2626"),
    ("PETG-CF", "#1F2937"),
)

FIT_COUPON_RD_PROCESS_SETTINGS: Final[dict[str, str]] = {
    "layer_height": "0.20",
    "xy_hole_compensation": "0",
    "wall_loops": "2",
    "sparse_infill_density": "10%",
    "sparse_infill_pattern": "gyroid",
    "top_shell_layers": "3",
    "bottom_shell_layers": "2",
}

_PROFILE_CATEGORIES: Final[tuple[str, ...]] = ("machine", "process", "filament")
_PROFILE_META_KEYS: Final[frozenset[str]] = frozenset(
    {"name", "type", "from", "inherits", "include", "instantiation"}
)
_P2S_VARIANT_LIST_FILAMENT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "nozzle_temperature",
        "nozzle_temperature_initial_layer",
        "filament_flow_ratio",
    }
)
_HEX_COLOR_RE: Final[re.Pattern[str]] = re.compile(r"^#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?$")
_M900_K_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?im)^([ \t]*M900\b[^;\r\n]*?\bK)"
    r"(?:[+-]?(?:\d+(?:\.\d*)?|\.\d+)|\[[^\]]+\]|\{[^}]+\})"
)

_M620_SLOT_RE: Final[re.Pattern[str]] = re.compile(r"\bM620\s+S(\d+)A\b", re.IGNORECASE)
_PROJECT_SETTINGS_EXCLUDED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "type",
        "name",
        "from",
        "instantiation",
        "inherits",
        "include",
        "setting_id",
        "compatible_printers",
        "compatible_printers_condition",
        "description",
        "filament_id",
    }
)
_FILAMENT_SLOT_FILE_RE: Final[re.Pattern[str]] = re.compile(r"^p2s_filament_slot_(\d+)\.json$")
# Cache indexed bundled BBL profile roots (only used for large directories > 100 files
# so small unit-test temp directories always reflect in-place file mutations immediately).
_PROFILE_INDEX_CACHE: dict[tuple[Path, tuple[int, ...]], BambuProfileIndex] = {}
_CACHE_MIN_FILES: Final[int] = 100
_CACHE_MAX_ENTRIES: Final[int] = 8


@dataclass(frozen=True)
class SlicerProfileOverrides:
    """Optional process & filament overrides layered on top of P2S preset and calibration."""

    # Process settings
    layer_height_mm: float | None = None
    initial_layer_height_mm: float | None = None
    wall_loops: int | None = None
    sparse_infill_density_pct: int | None = None
    sparse_infill_pattern: str | None = None
    top_shell_layers: int | None = None
    bottom_shell_layers: int | None = None
    xy_hole_compensation_mm: float | None = None
    xy_contour_compensation_mm: float | None = None
    elefant_foot_compensation_mm: float | None = None
    brim_type: str | None = None
    enable_support: bool | None = None
    # Filament / thermal / extrusion settings
    nozzle_temp_c: int | None = None
    nozzle_temp_initial_layer_c: int | None = None
    bed_temp_c: int | None = None
    bed_temp_initial_layer_c: int | None = None
    flow_ratio: float | None = None
    pressure_advance_k: float | None = None
    # Arbitrary extra settings (still routed through _set_profile_value)
    extra_process: dict[str, Any] = field(default_factory=dict)
    extra_filament: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.layer_height_mm is not None and (
            not math.isfinite(self.layer_height_mm) or self.layer_height_mm <= 0.0
        ):
            raise ValueError(f"layer_height_mm must be finite and > 0; got {self.layer_height_mm}")
        if self.initial_layer_height_mm is not None and (
            not math.isfinite(self.initial_layer_height_mm) or self.initial_layer_height_mm <= 0.0
        ):
            raise ValueError(
                f"initial_layer_height_mm must be finite and > 0; got "
                f"{self.initial_layer_height_mm}"
            )
        if self.wall_loops is not None and self.wall_loops < 1:
            raise ValueError(f"wall_loops must be >= 1; got {self.wall_loops}")
        if self.sparse_infill_density_pct is not None and not (
            0 <= self.sparse_infill_density_pct <= 100
        ):
            raise ValueError(
                f"sparse_infill_density_pct must be in [0, 100]; got "
                f"{self.sparse_infill_density_pct}"
            )
        if self.top_shell_layers is not None and self.top_shell_layers < 0:
            raise ValueError(f"top_shell_layers must be >= 0; got {self.top_shell_layers}")
        if self.bottom_shell_layers is not None and self.bottom_shell_layers < 0:
            raise ValueError(f"bottom_shell_layers must be >= 0; got {self.bottom_shell_layers}")
        for attr in (
            "xy_hole_compensation_mm",
            "xy_contour_compensation_mm",
            "elefant_foot_compensation_mm",
        ):
            val = getattr(self, attr)
            if val is not None and not math.isfinite(val):
                raise ValueError(f"{attr} must be finite; got {val}")
        if self.nozzle_temp_c is not None and not (100 <= self.nozzle_temp_c <= 350):
            raise ValueError(f"nozzle_temp_c out of range [100, 350]: {self.nozzle_temp_c}")
        if self.nozzle_temp_initial_layer_c is not None and not (
            100 <= self.nozzle_temp_initial_layer_c <= 350
        ):
            raise ValueError(
                f"nozzle_temp_initial_layer_c out of range [100, 350]: "
                f"{self.nozzle_temp_initial_layer_c}"
            )
        if self.bed_temp_c is not None and not (0 <= self.bed_temp_c <= 130):
            raise ValueError(f"bed_temp_c out of range [0, 130]: {self.bed_temp_c}")
        if self.bed_temp_initial_layer_c is not None and not (
            0 <= self.bed_temp_initial_layer_c <= 130
        ):
            raise ValueError(
                f"bed_temp_initial_layer_c out of range [0, 130]: {self.bed_temp_initial_layer_c}"
            )
        if self.flow_ratio is not None and (
            not math.isfinite(self.flow_ratio) or not (0.5 <= self.flow_ratio <= 1.5)
        ):
            raise ValueError(f"flow_ratio must be finite in [0.5, 1.5]; got {self.flow_ratio}")
        if self.pressure_advance_k is not None and (
            not math.isfinite(self.pressure_advance_k)
            or not (0.0 <= self.pressure_advance_k <= 1.0)
        ):
            raise ValueError(
                f"pressure_advance_k must be finite in [0.0, 1.0]; got {self.pressure_advance_k}"
            )


@dataclass(frozen=True)
class BambuCategoryIndex:
    """Lookup tables for one BBL profile category (``machine``, ``process``, or ``filament``)."""

    by_name: dict[str, Path]
    by_stem: dict[str, Path]
    by_relpath: dict[str, Path]
    file_count: int

    def resolve(self, key: str) -> Path | None:
        """Resolve a profile by JSON ``"name"``, relative path, or filename stem."""
        cleaned = key.strip()
        if not cleaned:
            return None
        # 1. Exact JSON "name" lookup (handles all "/" names and name != stem profiles)
        if cleaned in self.by_name:
            return self.by_name[cleaned]
        stripped_json = cleaned[:-5] if cleaned.lower().endswith(".json") else cleaned
        if stripped_json in self.by_name:
            return self.by_name[stripped_json]

        # 2. Exact relative path or filename match (POSIX-normalized)
        norm_rel = cleaned.replace("\\", "/").lstrip("/")
        if norm_rel in self.by_relpath:
            return self.by_relpath[norm_rel]
        if not norm_rel.lower().endswith(".json"):
            with_ext = f"{norm_rel}.json"
            if with_ext in self.by_relpath:
                return self.by_relpath[with_ext]

        # 3. Stem fallback (top-level or nested JSON filename without .json)
        if stripped_json in self.by_stem:
            return self.by_stem[stripped_json]
        stem_tail = Path(stripped_json).name
        if stem_tail in self.by_stem:
            return self.by_stem[stem_tail]
        return None


@dataclass(frozen=True)
class BambuProfileIndex:
    """Recursive index of all JSON profiles under ``Resources/profiles/BBL``."""

    root: Path
    categories: dict[str, BambuCategoryIndex]
    total_files: int

    def resolve(self, category: str, key: str) -> Path | None:
        """Resolve ``key`` inside ``category`` (``machine``, ``process``, or ``filament``)."""
        cat_idx = self.categories.get(category)
        if cat_idx is None:
            return None
        return cat_idx.resolve(key)

    def contains(self, category: str, key: str) -> bool:
        """Return True if ``key`` resolves to a JSON profile in ``category``."""
        return self.resolve(category, key) is not None


def clear_bambu_profile_index_cache() -> None:
    """Clear the module-level bundled BBL profile index cache."""
    _PROFILE_INDEX_CACHE.clear()


def find_bambu_profiles_dir(cli: Path) -> Path | None:
    """Locate bundled ``Resources/profiles/BBL`` relative to the detected Bambu Studio CLI."""
    candidates = [
        cli.parent.parent / "Resources" / "profiles" / "BBL",
        cli.parent / "resources" / "profiles" / "BBL",
        cli.parent.parent / "resources" / "profiles" / "BBL",
    ]
    for cand in candidates:
        if (
            (cand / "machine").is_dir()
            and (cand / "process").is_dir()
            and (cand / "filament").is_dir()
        ):
            return cand.resolve()
    return None


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    """Read a JSON object from ``path``, returning ``None`` on unreadable or non-dict JSON."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def index_bambu_profiles(
    profiles_root: Path,
    *,
    use_cache: bool = True,
) -> BambuProfileIndex:
    """Recursively index all ``*.json`` profiles across ``machine/``, ``process/``, ``filament/``.

    Primary lookup is by each JSON's ``"name"`` field (fixing all ``/`` filament names
    such as ``Bambu Support For PA/PET @BBL ...`` and all ``name != stem`` files),
    with deterministic relative-path and filename ``stem`` fallbacks.
    """
    resolved_root = Path(profiles_root).resolve()
    mtime_sig: tuple[int, ...] = tuple(
        (resolved_root / cat).stat().st_mtime_ns if (resolved_root / cat).is_dir() else 0
        for cat in _PROFILE_CATEGORIES
    )
    cache_key = (resolved_root, mtime_sig)
    if use_cache and cache_key in _PROFILE_INDEX_CACHE:
        return _PROFILE_INDEX_CACHE[cache_key]

    categories: dict[str, BambuCategoryIndex] = {}
    total_files = 0
    for cat in _PROFILE_CATEGORIES:
        cat_dir = resolved_root / cat
        by_name: dict[str, Path] = {}
        by_stem: dict[str, Path] = {}
        by_relpath: dict[str, Path] = {}
        file_count = 0

        if cat_dir.is_dir():
            for json_path in sorted(cat_dir.rglob("*.json")):
                if not json_path.is_file():
                    continue
                file_count += 1
                rel_posix = json_path.relative_to(cat_dir).as_posix()
                by_relpath[rel_posix] = json_path
                # Prefer top-level stem over nested subdirectory stem on collision
                if json_path.stem not in by_stem or "/" not in rel_posix:
                    by_stem[json_path.stem] = json_path

                data = _read_json_dict(json_path)
                if data is not None:
                    raw_name = data.get("name")
                    if isinstance(raw_name, str) and raw_name.strip():
                        name_clean = raw_name.strip()
                        if name_clean not in by_name or "/" not in rel_posix:
                            by_name[name_clean] = json_path

        categories[cat] = BambuCategoryIndex(
            by_name=by_name,
            by_stem=by_stem,
            by_relpath=by_relpath,
            file_count=file_count,
        )
        total_files += file_count

    built = BambuProfileIndex(
        root=resolved_root,
        categories=categories,
        total_files=total_files,
    )
    if use_cache and total_files >= _CACHE_MIN_FILES:
        if len(_PROFILE_INDEX_CACHE) >= _CACHE_MAX_ENTRIES:
            _PROFILE_INDEX_CACHE.clear()
        _PROFILE_INDEX_CACHE[cache_key] = built
    return built


def _deep_merge_profile_dicts(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Merge Bambu profile JSON dictionaries (deep-merging nested dicts, replacing lists)."""
    merged = dict(base)
    for key, val in overlay.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_profile_dicts(merged[key], val)
        elif isinstance(val, list):
            merged[key] = list(val)
        else:
            merged[key] = val
    return merged


def _format_profile_scalar(val: Any) -> str:
    """Format a scalar profile value cleanly as a Bambu JSON string without scientific notation."""
    if isinstance(val, str):
        return val
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Cannot format non-finite profile value: {val!r}")
        cleaned = 0.0 if abs(val) < 1e-12 else val
        formatted = f"{cleaned:.6f}".rstrip("0").rstrip(".")
        return formatted if formatted and formatted != "-0" else "0"
    return str(val)


def _set_profile_value(
    cfg: dict[str, Any],
    key: str,
    val: Any,
    *,
    as_list: bool = False,
) -> None:
    """Set ``cfg[key]`` while preserving Bambu Studio P2S multi-element variant lists.

    Bambu Lab P2S profiles store per-extruder-variant settings (such as
    ``filament_extruder_variant``, ``nozzle_temperature``, ``filament_flow_ratio``,
    and process speed arrays) as 3-element lists corresponding to:
    ``["Direct Drive Standard", "Direct Drive High Flow", "Direct Drive E3D High Flow"]``.
    Replacing such a key with a scalar or 1-element list must broadcast across the
    existing list length instead of collapsing it.
    """
    existing = cfg.get(key)
    if isinstance(existing, list):
        target_len = len(existing)
        if isinstance(val, (list, tuple)):
            items = [_format_profile_scalar(v) for v in val]
            if len(items) == 1 and target_len > 1:
                cfg[key] = [items[0]] * target_len
            else:
                cfg[key] = items
        else:
            scalar = _format_profile_scalar(val)
            cfg[key] = [scalar] * (target_len if target_len > 0 else 1)
        return

    if isinstance(val, (list, tuple)):
        cfg[key] = [_format_profile_scalar(v) for v in val]
        return

    scalar = _format_profile_scalar(val)
    if as_list:
        variant_list = cfg.get("filament_extruder_variant")
        if (
            key in _P2S_VARIANT_LIST_FILAMENT_KEYS
            and isinstance(variant_list, list)
            and len(variant_list) > 1
        ):
            cfg[key] = [scalar] * len(variant_list)
        else:
            cfg[key] = [scalar]
    else:
        cfg[key] = scalar


def _format_pa_k(k_value: float) -> str:
    """Format a Pressure Advance K value cleanly (e.g. ``0.025`` -> ``'0.025'``)."""
    if not math.isfinite(k_value) or k_value < 0.0:
        raise ValueError(f"pressure_advance_k must be finite and >= 0; got {k_value!r}")
    text = f"{k_value:.4f}".rstrip("0")
    if text.endswith("."):
        text += "0"
    return text


def inject_pressure_advance_gcode(start_gcode: str, k_value: float) -> str:
    """Inject or replace active ``M900 K...`` in ``start_gcode`` using ``re.subn``.

    Never silently skips when the profile already defines an active ``M900 K...`` line:
    every non-comment ``M900 ... K<val>`` occurrence is updated in-place. Commented-out
    ``; M900 K...`` lines are ignored and a fresh active command is appended when none
    exist.
    """
    k_str = _format_pa_k(k_value)
    replaced, count = _M900_K_LINE_RE.subn(rf"\g<1>{k_str}", start_gcode)
    if count > 0:
        return replaced
    suffix = f"M900 K{k_str} L1000 M10 ; calibrated pressure advance\n"
    if not start_gcode:
        return suffix
    if not start_gcode.endswith("\n"):
        return f"{start_gcode}\n{suffix}"
    return f"{start_gcode}{suffix}"


def apply_pressure_advance_to_filament(fil_cfg: dict[str, Any], k_value: float) -> None:
    """Inject or replace ``M900 K...`` in ``fil_cfg['filament_start_gcode']``."""
    raw = fil_cfg.get("filament_start_gcode")
    if isinstance(raw, list) and raw:
        fil_cfg["filament_start_gcode"] = [
            inject_pressure_advance_gcode(str(entry), k_value) for entry in raw
        ]
    elif isinstance(raw, str):
        fil_cfg["filament_start_gcode"] = [inject_pressure_advance_gcode(raw, k_value)]
    else:
        fil_cfg["filament_start_gcode"] = [
            inject_pressure_advance_gcode("; filament start gcode\n", k_value)
        ]


def _resolve_profile_dict(
    prof_index: BambuProfileIndex,
    category: str,
    profile_name_or_filename: str,
    *,
    visiting: frozenset[Path] = frozenset(),
) -> dict[str, Any]:
    """Internal recursive resolver for ``inherits`` + ``include`` with cycle protection."""
    chain: list[tuple[Path, dict[str, Any]]] = []
    cur: str | None = profile_name_or_filename
    seen_paths: set[Path] = set(visiting)

    while cur and len(chain) < 24:
        prof_path = prof_index.resolve(category, cur)
        if prof_path is None:
            if not chain:
                raise FileNotFoundError(
                    f"Bundled Bambu profile not found in {category!r}: {cur!r} "
                    f"(root={prof_index.root})"
                )
            break
        resolved_path = prof_path.resolve()
        if resolved_path in seen_paths:
            break
        seen_paths.add(resolved_path)

        raw_data = json.loads(resolved_path.read_text(encoding="utf-8"))
        if not isinstance(raw_data, dict):
            raise ValueError(f"Bambu profile root must be a JSON object: {resolved_path}")
        chain.append((resolved_path, raw_data))
        parent = raw_data.get("inherits")
        cur = parent.strip() if isinstance(parent, str) and parent.strip() else None

    flattened: dict[str, Any] = {}
    for layer_path, layer in reversed(chain):
        includes = layer.get("include")
        inc_items: list[str] = []
        if isinstance(includes, list):
            inc_items = [x.strip() for x in includes if isinstance(x, str) and x.strip()]
        elif isinstance(includes, str) and includes.strip():
            inc_items = [includes.strip()]

        for inc_name in inc_items:
            inc_path = prof_index.resolve(category, inc_name)
            if inc_path is None:
                continue
            inc_resolved = inc_path.resolve()
            if inc_resolved in seen_paths:
                continue
            inc_data = _resolve_profile_dict(
                prof_index,
                category,
                inc_name,
                visiting=frozenset(seen_paths | {layer_path}),
            )
            filtered_inc = {k: v for k, v in inc_data.items() if k not in _PROFILE_META_KEYS}
            flattened = _deep_merge_profile_dicts(flattened, filtered_inc)

        own_clean = {k: v for k, v in layer.items() if k not in {"inherits", "include"}}
        flattened = _deep_merge_profile_dicts(flattened, own_clean)

    return flattened


def resolve_bambu_profile_chain(
    profiles_root: Path,
    category: str,
    profile_name_or_filename: str,
    *,
    index: BambuProfileIndex | None = None,
) -> dict[str, Any]:
    """Recursively flatten a Bambu profile's ``inherits`` and ``include`` chains."""
    prof_index = index if index is not None else index_bambu_profiles(profiles_root)
    flattened = _resolve_profile_dict(prof_index, category, profile_name_or_filename)
    # Preserve "from": "system" and "instantiation": "true" (prevents CLI rc=251 / rc=239)
    flattened["from"] = "system"
    flattened["instantiation"] = "true"
    return flattened


def select_bambu_filament_profile(
    profiles_root: Path,
    material_label: str,
    *,
    index: BambuProfileIndex | None = None,
) -> str:
    """Choose the matching bundled P2S filament profile name for ``material_label``."""
    prof_index = index if index is not None else index_bambu_profiles(profiles_root)
    norm = normalize_material_id(material_label)
    candidates = {
        "pla_basic": (P2S_FILAMENT_PLA_PROFILE,),
        "pla_cf": (P2S_FILAMENT_PLA_CF_PROFILE,),
        "petg": (P2S_FILAMENT_PETG_PROFILE,),
        "petg_basic": (P2S_FILAMENT_PETG_PROFILE,),
        "petg_cf": (P2S_FILAMENT_PETG_CF_PROFILE,),
        "tpu": (P2S_FILAMENT_TPU_PROFILE, "Bambu TPU 95A @BBL P2S"),
    }.get(norm)
    if not candidates:
        raise ValueError(f"Unsupported P2S filament material: {material_label!r}")
    for cand in candidates:
        if prof_index.contains("filament", cand):
            return cand
    raise FileNotFoundError(f"No matching P2S filament profile for {material_label!r}")


def resolve_bambu_bed_type(plate_type: str | None) -> tuple[str, str, str]:
    """Map harness ``plate_type`` to ``(curr_bed_type, temp_key, initial_temp_key)``."""
    low = (plate_type or DEFAULT_PLATE_TYPE).strip().lower()
    if "smooth" in low or low in {"hot_plate", "high_temp", "high_temp_plate"}:
        return ("High Temp Plate", "hot_plate_temp", "hot_plate_temp_initial_layer")
    if "eng" in low:
        return ("Engineering Plate", "eng_plate_temp", "eng_plate_temp_initial_layer")
    if "cool" in low:
        return ("Cool Plate", "cool_plate_temp", "cool_plate_temp_initial_layer")
    return ("Textured PEI Plate", "textured_plate_temp", "textured_plate_temp_initial_layer")


def normalize_hex_color(raw: str | None) -> str | None:
    """Validate and normalize a 6- or 8-digit hex RGB(A) color token."""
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


def inspect_3mf_filament_hints(threemf_path: Path) -> tuple[int, list[str], list[str]]:
    """Inspect ``model_settings.config`` & ``project_settings.config`` for AMS slot hints."""
    if not threemf_path.is_file() or not zipfile.is_zipfile(threemf_path):
        raise ValueError(f"Invalid 3MF input: {threemf_path.name}")
    max_slot = 1
    fil_types: list[str] = []
    fil_colors: list[str] = []
    try:
        with zipfile.ZipFile(threemf_path, "r") as zf:
            names = zf.namelist()
            if any(not _is_safe_zip_member(n) for n in names) or len(
                {name.lower() for name in names}
            ) != len(names):
                raise ValueError("Unsafe or duplicate 3MF member")
            ms_name = next(
                (n for n in names if n.lower() == "metadata/model_settings.config"), None
            )
            ps_name = next(
                (n for n in names if n.lower() == "metadata/project_settings.config"), None
            )
            if ms_name is not None:
                ms_root = _safe_xml_fromstring(
                    _read_zip_member_bounded(zf, ms_name, _MAX_XML_BYTES)
                )
                for meta in ms_root.iter("metadata"):
                    if (meta.attrib.get("key") or "").strip().lower() == "extruder":
                        raw_val = meta.attrib.get("value")
                        slot = int(raw_val or "0")
                        if not is_valid_ams_slot(slot):
                            raise ValueError(f"Invalid extruder index {raw_val!r}")
                        # Only multi-AMS slots 1..16 expand filament profile counts;
                        # external vt_tray=254 maps onto filament index 1 inside Bambu Studio.
                        if 1 <= slot <= MAX_AMS_SLOT and slot > max_slot:
                            max_slot = slot
            cg_name = next(
                (n for n in names if n.lower() == "metadata/custom_gcode_per_layer.xml"), None
            )
            if cg_name is not None:
                cg_text = _read_zip_member_bounded(zf, cg_name, _MAX_XML_BYTES).decode(
                    "utf-8", errors="ignore"
                )
                for match in _M620_SLOT_RE.finditer(cg_text):
                    slot_zero = int(match.group(1))
                    if 0 <= slot_zero < MAX_AMS_SLOT and (slot_zero + 1) > max_slot:
                        max_slot = slot_zero + 1
            if ps_name is not None:
                ps_data = json.loads(
                    _read_zip_member_bounded(zf, ps_name, _MAX_XML_BYTES).decode("utf-8")
                )
                if not isinstance(ps_data, dict):
                    raise ValueError("Invalid 3MF project settings")
                if "filament_type" in ps_data:
                    raw_types = ps_data["filament_type"]
                    if not isinstance(raw_types, list) or not (
                        max_slot <= len(raw_types) <= MAX_AMS_SLOT
                    ):
                        raise ValueError("Missing or invalid filament_type assignment")
                    # Preserve indices even when a slot is empty.
                    fil_types = [str(v or "").strip() for v in raw_types]
                raw_colors = ps_data.get("filament_colour")
                if isinstance(raw_colors, list):
                    fil_colors = [str(v or "").strip() for v in raw_colors[:MAX_AMS_SLOT]]
    except (ET.ParseError, zipfile.BadZipFile, zlib.error) as exc:
        raise ValueError(f"Invalid 3MF material settings: {exc}") from exc
    return max_slot, fil_types, fil_colors


def _lookup_material_calibration(
    profile: CalibrationProfile | None,
    material_label: str,
) -> MaterialCalibration | None:
    """Return matching ``MaterialCalibration`` from ``profile`` without raising on unknown."""
    if profile is None:
        return None
    norm = normalize_material_id(material_label)
    if norm in profile.materials:
        return profile.materials[norm]
    return None


def _optional_positive_float_attr(obj: Any, attr: str) -> float | None:
    """Safely read an optional positive float attribute (mypy-clean for future schema fields)."""
    raw: Any = getattr(obj, attr, None)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if math.isfinite(val) and val > 0.0:
            return val
    return None


def _optional_nonneg_float_attr(obj: Any, attr: str) -> float | None:
    """Safely read an optional non-negative float attribute (mypy-clean for future fields)."""
    raw: Any = getattr(obj, attr, None)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if math.isfinite(val) and val >= 0.0:
            return val
    return None


def _enforce_bambu_sigsegv_guards(
    machine_cfg: dict[str, Any],
    process_cfg: dict[str, Any],
    filament_cfgs: list[dict[str, Any]],
    *,
    build_height_mm: float = BUILD_VOLUME_MM[2],
) -> None:
    """Enforce Bambu Studio ``02.09.02.62`` SIGSEGV guard invariants on flattened JSONs.

    Ensures ``printer_settings_id``, ``print_settings_id``, ``printable_height``,
    ``filament_extruder_variant``, variant-indexed array lengths, ``from="system"``,
    ``instantiation="true"``, and distinct per-slot filament names are always populated.
    """
    machine_cfg["from"] = "system"
    machine_cfg["instantiation"] = "true"
    if not str(machine_cfg.get("printer_settings_id") or "").strip():
        machine_cfg["printer_settings_id"] = str(machine_cfg.get("name") or P2S_MACHINE_PROFILE)
    if not str(machine_cfg.get("printable_height") or "").strip():
        machine_cfg["printable_height"] = str(round(build_height_mm))

    process_cfg["from"] = "system"
    process_cfg["instantiation"] = "true"
    if not str(process_cfg.get("print_settings_id") or "").strip():
        process_cfg["print_settings_id"] = str(process_cfg.get("name") or P2S_PROCESS_PROFILE)

    seen_names: set[str] = set()
    for slot_idx, fil_cfg in enumerate(filament_cfgs, start=1):
        fil_cfg["from"] = "system"
        fil_cfg["instantiation"] = "true"

        raw_variants = fil_cfg.get("filament_extruder_variant")
        if not isinstance(raw_variants, list) or not raw_variants:
            fil_cfg["filament_extruder_variant"] = ["Direct Drive Standard"]
        variant_len = len(fil_cfg["filament_extruder_variant"])

        # Keep P2S multi-variant filament arrays aligned with filament_extruder_variant length
        if variant_len > 1:
            for key in _P2S_VARIANT_LIST_FILAMENT_KEYS:
                cur = fil_cfg.get(key)
                if isinstance(cur, list) and len(cur) == 1:
                    fil_cfg[key] = [cur[0]] * variant_len
                elif isinstance(cur, (str, int, float)) and not isinstance(cur, bool):
                    fil_cfg[key] = [_format_profile_scalar(cur)] * variant_len

        name = str(fil_cfg.get("name") or f"Harness Filament [Slot {slot_idx}]")
        if name in seen_names:
            name = f"{name} [Slot {slot_idx}]"
            fil_cfg["name"] = name
        seen_names.add(name)


def prepare_bambu_p2s_profile_args(
    profiles_root: Path,
    out_dir: Path,
    *,
    model_3mf: Path | None,
    profile: CalibrationProfile | None,
    print_sequence: str,
    preset: SlicerPreset = "standard",
    overrides: SlicerProfileOverrides | None = None,
    index: BambuProfileIndex | None = None,
) -> list[str]:
    """Generate flattened P2S machine, process, and distinct-named filament JSON profiles."""
    if preset not in VALID_SLICER_PRESETS:
        raise ValueError(
            f"Invalid slicer preset {preset!r}; expected one of {sorted(VALID_SLICER_PRESETS)}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    prof_index = index if index is not None else index_bambu_profiles(profiles_root)

    plate_type = profile.plate_type if profile is not None else DEFAULT_PLATE_TYPE
    bed_type_str, bed_temp_key, bed_init_temp_key = resolve_bambu_bed_type(plate_type)
    build_height_mm = profile.build_volume_mm[2] if profile is not None else BUILD_VOLUME_MM[2]

    xy_hole_comp = profile.xy_hole_compensation_mm if profile is not None else 0.0
    xy_contour_comp = profile.xy_contour_compensation_mm if profile is not None else 0.0
    elefant_foot = profile.elefant_foot_compensation_mm if profile is not None else 0.15
    infill_pattern = profile.default_infill_pattern if profile is not None else "gyroid"
    infill_density_pct = profile.default_infill_density_pct if profile is not None else 20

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

    process_cfg = resolve_bambu_profile_chain(
        profiles_root, "process", P2S_PROCESS_PROFILE, index=prof_index
    )
    _set_profile_value(process_cfg, "xy_hole_compensation", xy_hole_comp)
    _set_profile_value(process_cfg, "xy_contour_compensation", xy_contour_comp)
    _set_profile_value(process_cfg, "elefant_foot_compensation", elefant_foot)
    _set_profile_value(process_cfg, "curr_bed_type", bed_type_str)
    _set_profile_value(process_cfg, "print_sequence", print_sequence)

    if preset == "fit_coupon_rd":
        for p_key, p_val in FIT_COUPON_RD_PROCESS_SETTINGS.items():
            _set_profile_value(process_cfg, p_key, p_val)
    else:
        _set_profile_value(process_cfg, "sparse_infill_pattern", infill_pattern)
        _set_profile_value(process_cfg, "sparse_infill_density", f"{infill_density_pct}%")
        _set_profile_value(process_cfg, "wall_loops", "3")

    if overrides is not None:
        if overrides.layer_height_mm is not None:
            _set_profile_value(process_cfg, "layer_height", f"{overrides.layer_height_mm:.2f}")
        if overrides.initial_layer_height_mm is not None:
            _set_profile_value(
                process_cfg,
                "initial_layer_print_height",
                f"{overrides.initial_layer_height_mm:.2f}",
            )
        if overrides.wall_loops is not None:
            _set_profile_value(process_cfg, "wall_loops", overrides.wall_loops)
        if overrides.sparse_infill_density_pct is not None:
            _set_profile_value(
                process_cfg, "sparse_infill_density", f"{overrides.sparse_infill_density_pct}%"
            )
        if overrides.sparse_infill_pattern is not None:
            _set_profile_value(
                process_cfg, "sparse_infill_pattern", overrides.sparse_infill_pattern
            )
        if overrides.top_shell_layers is not None:
            _set_profile_value(process_cfg, "top_shell_layers", overrides.top_shell_layers)
        if overrides.bottom_shell_layers is not None:
            _set_profile_value(process_cfg, "bottom_shell_layers", overrides.bottom_shell_layers)
        if overrides.xy_hole_compensation_mm is not None:
            _set_profile_value(
                process_cfg, "xy_hole_compensation", overrides.xy_hole_compensation_mm
            )
        if overrides.xy_contour_compensation_mm is not None:
            _set_profile_value(
                process_cfg, "xy_contour_compensation", overrides.xy_contour_compensation_mm
            )
        if overrides.elefant_foot_compensation_mm is not None:
            _set_profile_value(
                process_cfg, "elefant_foot_compensation", overrides.elefant_foot_compensation_mm
            )
        if overrides.brim_type is not None:
            _set_profile_value(process_cfg, "brim_type", overrides.brim_type)
        if overrides.enable_support is not None:
            _set_profile_value(process_cfg, "enable_support", overrides.enable_support)
        for extra_k, extra_v in overrides.extra_process.items():
            _set_profile_value(process_cfg, extra_k, extra_v)

    max_slot = 1
    model_types: list[str] = []
    model_colors: list[str] = []
    if model_3mf is not None and model_3mf.suffix.lower() == ".3mf":
        max_slot, model_types, model_colors = inspect_3mf_filament_hints(model_3mf)

    profile_slots = (
        {s.slot: (s.material_id, s.color_hex) for s in profile.ams_slots}
        if profile is not None and profile.ams_slots
        else {i + 1: pair for i, pair in enumerate(DEFAULT_AMS_SLOTS)}
    )
    max_profile_slot = max((s for s in profile_slots if 1 <= s <= MAX_AMS_SLOT), default=1)
    slot_count = min(MAX_AMS_SLOT, max(max_slot, len(model_types), max_profile_slot, 1))

    filament_cfgs: list[dict[str, Any]] = []
    for slot_idx in range(1, slot_count + 1):
        default_mat, default_col = profile_slots.get(slot_idx, ("", "#94A3B8"))
        mat_label = model_types[slot_idx - 1] if slot_idx - 1 < len(model_types) else default_mat
        raw_col = (
            model_colors[slot_idx - 1]
            if slot_idx - 1 < len(model_colors) and model_colors[slot_idx - 1]
            else default_col
        )
        norm_col = normalize_hex_color(raw_col) or default_col

        fil_profile_name = select_bambu_filament_profile(
            profiles_root, mat_label, index=prof_index
        )
        fil_cfg = resolve_bambu_profile_chain(
            profiles_root, "filament", fil_profile_name, index=prof_index
        )
        base_name = str(fil_cfg.get("name") or Path(fil_profile_name).stem)
        # Distinct name per slot prevents Bambu Studio CLI rc=156 duplicate-preset error
        fil_cfg["name"] = f"{base_name} [Slot {slot_idx}]"
        _set_profile_value(fil_cfg, "filament_colour", norm_col, as_list=True)
        _set_profile_value(fil_cfg, "default_filament_colour", norm_col, as_list=True)

        # CalibrationProfile thermal, flow, and pressure-advance injection (overrides win)
        mat_cal = _lookup_material_calibration(profile, mat_label)
        noz_temp = (
            overrides.nozzle_temp_c
            if (overrides is not None and overrides.nozzle_temp_c is not None)
            else (mat_cal.nozzle_temp_c if mat_cal is not None else None)
        )
        noz_init_temp = (
            overrides.nozzle_temp_initial_layer_c
            if (overrides is not None and overrides.nozzle_temp_initial_layer_c is not None)
            else noz_temp
        )
        bed_temp = (
            overrides.bed_temp_c
            if (overrides is not None and overrides.bed_temp_c is not None)
            else (mat_cal.bed_temp_c if mat_cal is not None else None)
        )
        bed_init_temp = (
            overrides.bed_temp_initial_layer_c
            if (overrides is not None and overrides.bed_temp_initial_layer_c is not None)
            else bed_temp
        )
        flow_ratio = (
            overrides.flow_ratio
            if (overrides is not None and overrides.flow_ratio is not None)
            else (_optional_positive_float_attr(mat_cal, "flow_ratio") if mat_cal else None)
        )
        pa_k = (
            overrides.pressure_advance_k
            if (overrides is not None and overrides.pressure_advance_k is not None)
            else (
                _optional_nonneg_float_attr(mat_cal, "pressure_advance_k")
                if mat_cal is not None
                else None
            )
        )

        if noz_temp is not None:
            _set_profile_value(fil_cfg, "nozzle_temperature", noz_temp, as_list=True)
        if noz_init_temp is not None:
            _set_profile_value(
                fil_cfg, "nozzle_temperature_initial_layer", noz_init_temp, as_list=True
            )
        if bed_temp is not None:
            _set_profile_value(fil_cfg, bed_temp_key, bed_temp, as_list=True)
        if bed_init_temp is not None:
            _set_profile_value(fil_cfg, bed_init_temp_key, bed_init_temp, as_list=True)
        if flow_ratio is not None:
            _set_profile_value(fil_cfg, "filament_flow_ratio", flow_ratio, as_list=True)
        if pa_k is not None:
            apply_pressure_advance_to_filament(fil_cfg, pa_k)

        if overrides is not None:
            for extra_k, extra_v in overrides.extra_filament.items():
                _set_profile_value(fil_cfg, extra_k, extra_v, as_list=True)

        expected = normalize_material_id(mat_label).removesuffix("_basic")
        raw_types = fil_cfg.get("filament_type")
        actual = raw_types if isinstance(raw_types, list) else [raw_types]
        if not actual or any(
            normalize_material_id(str(token)).removesuffix("_basic") != expected for token in actual
        ):
            raise ValueError(
                f"Slot {slot_idx}: expected {mat_label!r}, profile {fil_profile_name!r} "
                f"declares {raw_types!r}."
            )

        filament_cfgs.append(fil_cfg)

    _enforce_bambu_sigsegv_guards(
        machine_cfg,
        process_cfg,
        filament_cfgs,
        build_height_mm=build_height_mm,
    )

    machine_path = out_dir / "p2s_machine.json"
    machine_path.write_text(json.dumps(machine_cfg, indent=2), encoding="utf-8")

    process_path = out_dir / "p2s_process.json"
    process_path.write_text(json.dumps(process_cfg, indent=2), encoding="utf-8")

    filament_paths: list[str] = []
    for slot_idx, fil_cfg in enumerate(filament_cfgs, start=1):
        fil_path = out_dir / f"p2s_filament_slot_{slot_idx}.json"
        fil_path.write_text(json.dumps(fil_cfg, indent=2), encoding="utf-8")
        filament_paths.append(str(fil_path))

    return [
        "--load-settings",
        f"{machine_path};{process_path}",
        "--load-filaments",
        ";".join(filament_paths),
    ]


def merge_bambu_project_settings(
    machine_cfg: dict[str, Any],
    process_cfg: dict[str, Any],
    filament_cfgs: list[dict[str, Any]],
    *,
    build_height_mm: float = BUILD_VOLUME_MM[2],
) -> dict[str, Any]:
    """Merge flattened machine, process, and filament JSONs into a complete BBS project config.

    Guarantees non-null ``printer_settings_id``, ``print_settings_id``, ``printable_height``,
    and per-slot filament arrays (collapsing P2S multi-variant lists to index 0) so Bambu
    Studio ``02.09.02.62`` ``load_bbs_3mf`` never hits a NULL-pointer SIGSEGV on BBS 3MFs.
    """
    merged: dict[str, Any] = {}
    for src in (machine_cfg, process_cfg):
        for key, val in src.items():
            if key in _PROJECT_SETTINGS_EXCLUDED_KEYS:
                continue
            merged[key] = val

    if filament_cfgs:
        fil_keys: set[str] = set()
        for fcfg in filament_cfgs:
            fil_keys.update(k for k in fcfg if k not in _PROJECT_SETTINGS_EXCLUDED_KEYS)

        for key in sorted(fil_keys):
            fallback_val: Any = ""
            for fcfg in filament_cfgs:
                raw_fb = fcfg.get(key)
                if isinstance(raw_fb, list) and raw_fb:
                    fallback_val = raw_fb[0]
                    break
                if raw_fb is not None and not isinstance(raw_fb, list):
                    fallback_val = str(raw_fb)
                    break

            slot_vals: list[Any] = []
            for fcfg in filament_cfgs:
                raw_v = fcfg.get(key)
                if isinstance(raw_v, list):
                    slot_vals.append(raw_v[0] if raw_v else fallback_val)
                elif raw_v is None:
                    slot_vals.append(fallback_val)
                else:
                    slot_vals.append(str(raw_v))
            merged[key] = slot_vals

        merged["filament_settings_id"] = [
            str(fcfg.get("name") or f"Bambu PLA Basic @BBL P2S [Slot {idx}]")
            for idx, fcfg in enumerate(filament_cfgs, start=1)
        ]
        merged["filament_ids"] = [
            str(fcfg.get("filament_id") or "GFA00") for fcfg in filament_cfgs
        ]
        merged["filament_extruder_variant"] = [
            str(fcfg["filament_extruder_variant"][0])
            if isinstance(fcfg.get("filament_extruder_variant"), list)
            and fcfg["filament_extruder_variant"]
            else "Direct Drive Standard"
            for fcfg in filament_cfgs
        ]
        merged["filament_colour"] = [
            str(fcfg["filament_colour"][0])
            if isinstance(fcfg.get("filament_colour"), list) and fcfg["filament_colour"]
            else "#D9DEE6"
            for fcfg in filament_cfgs
        ]

    merged["from"] = "project"
    merged["name"] = "project_settings"
    merged["printer_settings_id"] = str(
        machine_cfg.get("printer_settings_id") or machine_cfg.get("name") or P2S_MACHINE_PROFILE
    )
    merged["print_settings_id"] = str(
        process_cfg.get("print_settings_id") or process_cfg.get("name") or P2S_PROCESS_PROFILE
    )
    merged["printable_height"] = str(
        machine_cfg.get("printable_height") or round(build_height_mm)
    )
    return merged


def build_merged_project_settings_config(
    profiles_dir: Path,
    *,
    build_height_mm: float = BUILD_VOLUME_MM[2],
) -> bytes | None:
    """Build complete UTF-8 ``Metadata/project_settings.config`` bytes from ``profiles_dir``."""
    machine_path = profiles_dir / "p2s_machine.json"
    process_path = profiles_dir / "p2s_process.json"
    if not machine_path.is_file() or not process_path.is_file():
        return None
    try:
        machine_cfg = json.loads(machine_path.read_text(encoding="utf-8"))
        process_cfg = json.loads(process_path.read_text(encoding="utf-8"))
        numbered: list[tuple[int, Path]] = []
        for cand in profiles_dir.iterdir():
            match = _FILAMENT_SLOT_FILE_RE.match(cand.name)
            if match and cand.is_file():
                numbered.append((int(match.group(1)), cand))
        numbered.sort(key=lambda item: item[0])
        filament_cfgs = [
            json.loads(path.read_text(encoding="utf-8")) for _, path in numbered
        ]
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(machine_cfg, dict) or not isinstance(process_cfg, dict):
        return None
    merged = merge_bambu_project_settings(
        machine_cfg,
        process_cfg,
        [fc for fc in filament_cfgs if isinstance(fc, dict)],
        build_height_mm=build_height_mm,
    )
    return (json.dumps(merged, indent=2) + "\n").encode("utf-8")


# Backwards-compatible internal aliases
_find_bambu_profiles_dir = find_bambu_profiles_dir
_resolve_bambu_profile_chain = resolve_bambu_profile_chain
_select_bambu_filament_profile = select_bambu_filament_profile
_inspect_3mf_filament_hints = inspect_3mf_filament_hints
_prepare_bambu_p2s_profile_args = prepare_bambu_p2s_profile_args

__all__ = [
    "DEFAULT_AMS_SLOTS",
    "FIT_COUPON_MAX_TIME_S",
    "FIT_COUPON_MAX_WEIGHT_G",
    "FIT_COUPON_RD_PROCESS_SETTINGS",
    "P2S_EXTRUDER_VARIANTS",
    "P2S_FILAMENT_PETG_CF_PROFILE",
    "P2S_FILAMENT_PETG_PROFILE",
    "P2S_FILAMENT_PLA_CF_PROFILE",
    "P2S_FILAMENT_PLA_PROFILE",
    "P2S_FILAMENT_TPU_PROFILE",
    "P2S_MACHINE_PROFILE",
    "P2S_PROCESS_PROFILE",
    "VALID_SLICER_PRESETS",
    "BambuCategoryIndex",
    "BambuProfileIndex",
    "SlicerPreset",
    "SlicerProfileOverrides",
    "_set_profile_value",
    "apply_pressure_advance_to_filament",
    "build_merged_project_settings_config",
    "clear_bambu_profile_index_cache",
    "find_bambu_profiles_dir",
    "index_bambu_profiles",
    "inject_pressure_advance_gcode",
    "inspect_3mf_filament_hints",
    "merge_bambu_project_settings",
    "normalize_hex_color",
    "prepare_bambu_p2s_profile_args",
    "resolve_bambu_bed_type",
    "resolve_bambu_profile_chain",
    "select_bambu_filament_profile",
]

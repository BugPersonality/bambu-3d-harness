"""Global paths, hardware constants, and safety thresholds for 3d-harness.

All numerical thresholds here are frozen cross-stage contracts shared across
M1 (CAD/QA/Slicer), M2 (Core/Memory/Guards/Hardware), M3 (Studio/MCP/Render),
and M4 (Plugin/Agents/Hooks).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Final, Literal

# ---------------------------------------------------------------------------
# Environment variable overrides
# ---------------------------------------------------------------------------
ENV_REPO_ROOT: Final[str] = "HARNESS_REPO_ROOT"
ENV_STUDIO_HTML: Final[str] = "HARNESS_STUDIO_HTML"
ENV_BAMBU_STUDIO_CLI: Final[str] = "HARNESS_BAMBU_STUDIO_CLI"
ENV_BAMBU_STUDIO_APP: Final[str] = "HARNESS_BAMBU_STUDIO_APP"
ENV_FTPS_UPLOAD_DIR: Final[str] = "HARNESS_FTPS_UPLOAD_DIR"
ENV_WATCHDOG_ADVISORY_ONLY: Final[str] = "HARNESS_WATCHDOG_ADVISORY_ONLY"

# ---------------------------------------------------------------------------
# Canonical identifier regexes
# ---------------------------------------------------------------------------
VERSION_RE: Final[re.Pattern[str]] = re.compile(r"\Av(\d{3})\Z")
PRINT_ID_RE: Final[re.Pattern[str]] = re.compile(r"\Ap(\d{3})\Z")

# ---------------------------------------------------------------------------
# Bambu Lab P2S Combo (EU) + AMS 2 Pro hardware & room constants
# ---------------------------------------------------------------------------
PRINTER_MODEL: Final[str] = "Bambu Lab P2S Combo (EU)"
AMS_MODEL: Final[str] = "AMS 2 Pro"
NOZZLE_DIAMETER_MM: Final[float] = 0.4
NOZZLE_MATERIAL: Final[str] = "hardened_steel"
DEFAULT_PLATE_TYPE: Final[str] = "textured_pei"
ROOM_AREA_M2: Final[float] = 15.0

# Build volume & keep-out zones (Z-up, mm)
BUILD_VOLUME_X_MM: Final[float] = 256.0
BUILD_VOLUME_Y_MM: Final[float] = 256.0
BUILD_VOLUME_Z_MM: Final[float] = 256.0
BUILD_VOLUME_MM: Final[tuple[float, float, float]] = (
    BUILD_VOLUME_X_MM,
    BUILD_VOLUME_Y_MM,
    BUILD_VOLUME_Z_MM,
)

# Safe AMS placement envelope (mm)
SAFE_AMS_ENVELOPE_X_MM: Final[float] = 245.0
SAFE_AMS_ENVELOPE_Y_MM: Final[float] = 245.0
SAFE_AMS_ENVELOPE_Z_MM: Final[float] = 250.0
SAFE_AMS_ENVELOPE_MM: Final[tuple[float, float, float]] = (
    SAFE_AMS_ENVELOPE_X_MM,
    SAFE_AMS_ENVELOPE_Y_MM,
    SAFE_AMS_ENVELOPE_Z_MM,
)

# Front-left filament cutter exclusion zone (x <= 18 mm && y <= 28 mm)
CUTTER_EXCLUSION_X_MM: Final[float] = 18.0
CUTTER_EXCLUSION_Y_MM: Final[float] = 28.0
CUTTER_EXCLUSION_ZONE_MM: Final[tuple[float, float]] = (
    CUTTER_EXCLUSION_X_MM,
    CUTTER_EXCLUSION_Y_MM,
)

# Front purge / nozzle load line strip (bed Y in [0, 12] mm; centered Y in [-128, -116] mm)
PURGE_EXCLUSION_Y_MM: Final[float] = 12.0

# Rear-right P2S wrapping_exclude_area (bed [x0, y0, x1, y1] = [153, 235, 216, 256] mm)
WRAPPING_EXCLUDE_RECT_MM: Final[tuple[float, float, float, float]] = (
    153.0,
    235.0,
    216.0,
    256.0,
)

# Print-by-object toolhead clearance envelope from Bambu Lab P2S 0.4 nozzle profile (mm)
EXTRUDER_CLEARANCE_RADIUS_MM: Final[float] = 72.0
EXTRUDER_CLEARANCE_HEIGHT_TO_ROD_MM: Final[float] = 32.5
EXTRUDER_CLEARANCE_DIST_TO_ROD_MM: Final[float] = 36.5
EXTRUDER_CLEARANCE_HEIGHT_TO_LID_MM: Final[float] = 141.5

# ---------------------------------------------------------------------------
# Tier 1 FDM geometry QA thresholds (0.4 mm hardened nozzle)
# ---------------------------------------------------------------------------
WALL_HARD_FAIL_MM: Final[float] = 0.45
WALL_WARN_MM: Final[float] = 0.84
WALL_TARGET_PLA_MM: Final[float] = 1.2
WALL_TARGET_PETG_CF_MM: Final[float] = 1.6

BED_FOOTPRINT_Z_MAX_MM: Final[float] = 0.15

OVERHANG_PLA_SAFE_DEG: Final[float] = 45.0
OVERHANG_PLA_WARN_MAX_DEG: Final[float] = 55.0
OVERHANG_PETG_CF_OFFSET_DEG: Final[float] = 5.0
OVERHANG_PETG_CF_SAFE_DEG: Final[float] = OVERHANG_PLA_SAFE_DEG - OVERHANG_PETG_CF_OFFSET_DEG
OVERHANG_PETG_CF_WARN_MAX_DEG: Final[float] = (
    OVERHANG_PLA_WARN_MAX_DEG - OVERHANG_PETG_CF_OFFSET_DEG
)

BRIDGE_MAX_PLA_MM: Final[float] = 25.0
BRIDGE_MAX_PETG_CF_MM: Final[float] = 20.0
CANTILEVER_MAX_MM: Final[float] = 3.0

AUTO_BRIM_MIN_FOOTPRINT_MM2: Final[float] = 400.0
AUTO_BRIM_MAX_ASPECT_RATIO: Final[float] = 4.0

# ---------------------------------------------------------------------------
# AMS 2 Pro & material thermal / compatibility interlocks
# ---------------------------------------------------------------------------
AMS_SLOT_COUNT: Final[int] = 4
AMS_PLA_DRYING_MAX_TEMP_C: Final[float] = 48.0
PLA_VICAT_SOFTENING_TEMP_C: Final[float] = 57.0
PETG_CF_DRYING_TEMP_C: Final[float] = 65.0
PETG_CF_DRYING_HOURS_MIN: Final[float] = 8.0
AMS_FLUSH_WARN_RATIO: Final[float] = 0.25

# Normalized lowercase identifiers treated as low-softening-point PLA/TPU spools
PLA_SENSITIVE_MATERIALS: Final[frozenset[str]] = frozenset(
    {
        "pla",
        "pla_basic",
        "pla basic",
        "pla+",
        "pla_plus",
        "pla plus",
        "pla_matte",
        "pla matte",
        "pla_silk",
        "pla silk",
        "pla-cf",
        "pla_cf",
        "tpu",
        "tpu_95a",
        "tpu 95a",
        "tpu_hf",
    }
)

# Material pairs that must never be fused in one monolithic body
INCOMPATIBLE_MONOLITHIC_PAIRS: Final[frozenset[frozenset[str]]] = frozenset(
    {
        frozenset({"pla_basic", "petg_cf"}),
        frozenset({"pla", "petg_cf"}),
        frozenset({"pla_plus", "petg_cf"}),
        frozenset({"pla_basic", "petg"}),
        frozenset({"pla", "petg"}),
        frozenset({"pla_plus", "petg"}),
    }
)

# ---------------------------------------------------------------------------
# Coordinate & mesh export contracts
# ---------------------------------------------------------------------------
CAD_UP_AXIS: Final[Literal["Z"]] = "Z"
CAD_UNITS: Final[Literal["mm"]] = "mm"
GLB_UP_AXIS: Final[Literal["Y"]] = "Y"
GLB_UNITS: Final[Literal["m"]] = "m"
MESH_DEFLECTION_MM: Final[float] = 0.015
GLB_BBOX_TOLERANCE_MM: Final[float] = 0.5

# ---------------------------------------------------------------------------
# Circuit breaker, hardware networking, security, MCP App & doc budgets
# ---------------------------------------------------------------------------
CIRCUIT_BREAKER_MAX_ATTEMPTS: Final[int] = 3
CIRCUIT_BREAKER_MONOTONIC_WORSEN_LIMIT: Final[int] = 2
CIRCUIT_BREAKER_PROJECT_FAILURE_CAP: Final[int] = 6

KEYCHAIN_SERVICE_NAME: Final[str] = "com.3d-harness.bambu-p2s"
P2S_MQTT_PORT: Final[int] = 8883
P2S_FTPS_PORT: Final[int] = 990
P2S_RTSPS_PORT: Final[int] = 322
WATCHDOG_ADVISORY_ONLY_DEFAULT: Final[bool] = True

MCP_STUDIO_RESOURCE_URI: Final[str] = "ui://3d-harness/studio.html"
MCP_APP_MIME_TYPE: Final[str] = "text/html;profile=mcp-app"
STUDIO_BUNDLE_TARGET_MAX_BYTES: Final[int] = 8 * 1024 * 1024  # 8 MiB build target
STUDIO_HTML_HARD_CAP_BYTES: Final[int] = 10 * 1024 * 1024  # 10 MiB Antigravity resource hard cap
STUDIO_LOOPBACK_HOST: Final[str] = "127.0.0.1"
STAGED_AMS_DRY_FILENAME: Final[str] = "staged_ams_dry.json"

DEFAULT_BAMBU_STUDIO_CLI: Final[Path] = Path(
    "/Applications/BambuStudio.app/Contents/MacOS/BambuStudio"
)

# Markdown line budgets enforced in tests & instruction_qa.py
MAKER_MD_MAX_LINES: Final[int] = 60
PRINTER_PROFILE_MD_MAX_LINES: Final[int] = 120
AGENTS_MD_MAX_LINES: Final[int] = 100
SKILL_MD_MAX_LINES: Final[int] = 300


# ---------------------------------------------------------------------------
# Canonical filenames inside projects/<YYYY-MM-DD>-<slug>/
# ---------------------------------------------------------------------------
class ProjectFiles:
    """Canonical project-root file and directory names."""

    BRIEF: Final[str] = "brief.md"
    STATE: Final[str] = "state.json"
    DESIGN_LOG: Final[str] = "design-log.md"
    DESIGN_ACTIVE: Final[str] = "design-active.md"
    DECISIONS: Final[str] = "decisions.jsonl"
    LEDGER: Final[str] = "ledger.jsonl"
    CONCEPTS_DIR: Final[str] = "concepts"
    CONCEPT_SELECTION: Final[str] = "selection.json"
    INTERVENTIONS_DIR: Final[str] = "interventions"
    ITERATIONS_DIR: Final[str] = "iterations"
    PRINTS_DIR: Final[str] = "prints"


class IterationFiles:
    """Canonical file and directory names inside iterations/vNNN/."""

    MODEL_PY: Final[str] = "model.py"
    PARAMS_JSON: Final[str] = "params.json"
    MODEL_STEP: Final[str] = "model.step"
    MODEL_3MF: Final[str] = "model.3mf"
    MODEL_STL: Final[str] = "model.stl"
    PREVIEW_GLB: Final[str] = "preview.glb"
    QA_GEOMETRY: Final[str] = "qa-geometry.json"
    QA_SLICE: Final[str] = "qa-slice.json"
    PLATE_GCODE_3MF: Final[str] = "plate.gcode.3mf"
    RENDERS_DIR: Final[str] = "renders"
    REVIEW_JSON: Final[str] = "review.json"
    SHEET1_ISO: Final[str] = "sheet1_iso.png"
    SHEET2_ORTHO_DIMS: Final[str] = "sheet2_ortho_dims.png"
    SHEET3_SECTIONS: Final[str] = "sheet3_sections.png"
    SHEET4_PRINTABILITY: Final[str] = "sheet4_printability.png"
    SHEET4_FOOTPRINT: Final[str] = "sheet4_footprint.png"


class PrintFiles:
    """Canonical file and directory names inside prints/pNNN/."""

    STAGED_JSON: Final[str] = "staged.json"
    STAGED_AMS_DRY: Final[str] = STAGED_AMS_DRY_FILENAME
    TELEMETRY_JSON: Final[str] = "telemetry.json"
    SNAPSHOTS_DIR: Final[str] = "snapshots"
    POSTMORTEM_DIR: Final[str] = "postmortem"


# ---------------------------------------------------------------------------
# Path resolution helpers
# ---------------------------------------------------------------------------
def resolve_repo_root(start: Path | None = None) -> Path:
    """Resolve the repository root directory.

    Priority:
    1. Explicit ``start`` directory walk (if passed) looking for ``pyproject.toml``.
    2. ``HARNESS_REPO_ROOT`` environment variable.
    3. Upward walk from this module's location looking for ``pyproject.toml``.
    4. Current working directory fallback.
    """
    if start is None:
        env_root = os.environ.get(ENV_REPO_ROOT)
        if env_root:
            return Path(env_root).expanduser().resolve()

    probe = (start if start is not None else Path(__file__)).resolve()
    if probe.is_file():
        probe = probe.parent

    for candidate in (probe, *probe.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate

    return Path.cwd().resolve()


def get_workshop_dir(repo_root: Path | None = None) -> Path:
    """Return the path to the persistent ``workshop/`` directory."""
    return (repo_root or resolve_repo_root()) / "workshop"


def get_projects_dir(repo_root: Path | None = None) -> Path:
    """Return the path to the ``projects/`` directory."""
    return (repo_root or resolve_repo_root()) / "projects"


def get_library_dir(repo_root: Path | None = None) -> Path:
    """Return the path to the ``library/`` directory."""
    return (repo_root or resolve_repo_root()) / "library"


def get_cache_dir(repo_root: Path | None = None) -> Path:
    """Return the path to the local cache directory (e.g., SQLite FTS5 index)."""
    return (repo_root or resolve_repo_root()) / ".harness_cache"


def get_calibration_path(repo_root: Path | None = None) -> Path:
    """Return the path to ``workshop/printer-calibration.json``."""
    return get_workshop_dir(repo_root) / "printer-calibration.json"


def get_p2s_template_path(repo_root: Path | None = None) -> Path:
    """Return the path to ``workshop/p2s_base_template.3mf``."""
    return get_workshop_dir(repo_root) / "p2s_base_template.3mf"


def get_studio_html_path(repo_root: Path | None = None) -> Path:
    """Return the path to the single-file 3D Studio HTML bundle."""
    env_html = os.environ.get(ENV_STUDIO_HTML)
    if env_html:
        return Path(env_html).expanduser().resolve()
    return (repo_root or resolve_repo_root()) / "studio" / "dist" / "index.html"


def get_bambu_studio_cli_path() -> Path:
    """Return the Bambu Studio macOS CLI executable path."""
    env_cli = os.environ.get(ENV_BAMBU_STUDIO_CLI)
    if env_cli:
        return Path(env_cli).expanduser().resolve()
    return DEFAULT_BAMBU_STUDIO_CLI


def get_ftps_upload_dir_override() -> str | None:
    """Return normalized FTPS upload dir override from ``HARNESS_FTPS_UPLOAD_DIR`` if set."""
    raw = os.environ.get(ENV_FTPS_UPLOAD_DIR, "").strip()
    if not raw:
        return None
    if any(ch in raw for ch in ("\r", "\n", "\x00")):
        raise ValueError(f"Invalid {ENV_FTPS_UPLOAD_DIR} value: contains control characters")
    stripped = raw.strip("/")
    return "/" if not stripped else f"/{stripped}"


def get_watchdog_advisory_only() -> bool:
    """Return whether Phase P5 ``PrintWatchdog`` runs in advisory-only mode (default True)."""
    raw = os.environ.get(ENV_WATCHDOG_ADVISORY_ONLY)
    if raw is None or not raw.strip():
        return WATCHDOG_ADVISORY_ONLY_DEFAULT
    cleaned = raw.strip().lower()
    if cleaned in {"0", "false", "no", "off"}:
        return False
    if cleaned in {"1", "true", "yes", "on"}:
        return True
    return WATCHDOG_ADVISORY_ONLY_DEFAULT

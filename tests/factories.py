"""Centralized test factories, artifact builders, and async MCP session helpers."""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import re
import shutil
import struct
import subprocess
import sys
import zipfile
from collections.abc import AsyncIterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import anyio
import numpy as np
from mcp import types
from mcp.client.session import ClientSession
from mcp.shared.memory import create_client_server_memory_streams
from mcp.shared.session import ProgressFnT
from PIL import Image

from harness.cad_lib.coupons import build_p2s_calibration_coupon
from harness.cad_lib.export import export_iteration_artifacts
from harness.config import (
    MCP_APP_MIME_TYPE,
    MCP_STUDIO_RESOURCE_URI,
    IterationFiles,
    resolve_repo_root,
)
from harness.contracts import (
    CeremonyTier,
    CriticReviewRecord,
    FilamentUsage,
    GeometryQAReport,
    MaterialId,
    PrintChecklistAck,
    PrinterConnectionMode,
    PrinterRunState,
    PrinterTelemetrySnapshot,
    ReviewEvidenceHashes,
    ReviewVerdict,
    SlicerQAReport,
    VqaCheckItem,
)
from harness.guards.review_guard import CANONICAL_RENDER_SHEETS, log_review
from harness.mcp.runtime import (
    APP_ONLY_TOOL_NAME_SET,
    MCP_UI_EXTENSION_ID,
    UI_TOKEN_ARG_KEY,
    UI_TOKEN_META_NAME,
    HarnessFastMCP,
)
from harness.printer import default_p2s_ams_trays
from harness.project import create_project, next_iteration, sha256_file
from harness.render.render_pack import generate_render_pack
from harness.selection import view_revision
from harness.validators.geometry_qa import run_geometry_qa
from harness.validators.slicer_qa import parse_sliced_3mf

REPO_ROOT = resolve_repo_root()
STUDIO_DIR = REPO_ROOT / "studio"
STUDIO_DIST_HTML = STUDIO_DIR / "dist" / "index.html"
STUDIO_E2E_SCRIPT = STUDIO_DIR / "scripts" / "e2e_verify.mjs"
HOOK_SCRIPT = REPO_ROOT / "plugin" / "hooks" / "pre_tool_guard.py"
TESTS_DIR = Path(__file__).resolve().parent
FIXTURE_NORMAL_PLATE = TESTS_DIR / "fixtures" / "slicer" / "normal_pla_p2s.gcode.3mf"
DESK_CLIP_CAD_PATH = TESTS_DIR / "fixtures" / "desk_clip_cad.py"


def setup_isolated_workspace(tmp_path: Path) -> Path:
    """Create a self-contained temp repo with workshop truth files copied from the live repo."""
    repo_root = tmp_path / "repo"
    (repo_root / "projects").mkdir(parents=True)
    ws_dst = repo_root / "workshop"
    ws_dst.mkdir(parents=True)
    real_ws = REPO_ROOT / "workshop"
    for fname in (
        "maker.md",
        "printer-profile.md",
        "printer-calibration.json",
        "evolution-log.md",
    ):
        shutil.copy2(real_ws / fname, ws_dst / fname)
    return repo_root


def valid_png_bytes(width: int = 128, height: int = 96) -> bytes:
    """Create a valid non-blank PNG image in memory for snapshots and render checks."""
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=(22, 32, 48))
    arr = np.asarray(img, dtype=np.uint8).copy()
    if width >= 32 and height >= 32:
        y0, y1 = height // 5, (height * 4) // 5
        x0, x1 = width // 5, (width * 4) // 5
        arr[y0:y1, x0:x1] = (232, 238, 245)
        iy0, iy1 = height // 3, (height * 2) // 3
        ix0, ix1 = width // 3, (width * 2) // 3
        arr[iy0:iy1, ix0:ix1] = (56, 189, 248)
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def write_real_png(path: Path, width: int = 32, height: int = 32) -> str:
    """Write a real PNG image to ``path`` and return its SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(valid_png_bytes(width=width, height=height))
    return sha256_file(path)


def verify_png_non_blank(
    png_path: Path,
    *,
    expected_size: tuple[int, int] | None = None,
    min_bytes: int = 8_000,
    min_std: float = 8.0,
    min_unique_colors: int = 15,
) -> np.ndarray[Any, Any]:
    """Verify PNG header, full pixel decode, dimensions, byte size, and non-blank contrast."""
    assert png_path.is_file(), f"Missing PNG: {png_path}"
    assert png_path.stat().st_size >= min_bytes, (
        f"PNG {png_path.name} unexpectedly small ({png_path.stat().st_size} B)"
    )
    with Image.open(png_path) as img_check:
        assert img_check.format == "PNG"
        if expected_size is not None:
            assert img_check.size == expected_size, (
                f"{png_path.name}: expected {expected_size}, got {img_check.size}"
            )
        img_check.verify()
    with Image.open(png_path) as img_load:
        arr: np.ndarray[Any, Any] = np.asarray(img_load.convert("RGB"), dtype=np.float32)
    assert float(arr.std()) > min_std, f"PNG {png_path.name} appears blank (std={arr.std():.2f})"
    unique_samples = np.unique(arr[::8, ::8].reshape(-1, 3), axis=0)
    assert len(unique_samples) >= min_unique_colors, (
        f"PNG {png_path.name} has too few distinct colors ({len(unique_samples)})"
    )
    return arr


def write_dummy_studio_html(path: Path, body: str = "Studio Ready") -> Path:
    """Write a minimal valid HTML bundle for MCP Studio resource tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"<!doctype html><html><body>{body}</body></html>", encoding="utf-8")
    return path


def full_checklist_ack() -> PrintChecklistAck:
    """Return a fully checked 4-item Pre-Flight ``PrintChecklistAck``."""
    return PrintChecklistAck(
        bed_clear_confirmed=True,
        plate_clean_and_correct=True,
        material_and_ventilation_ok=True,
        nozzle_and_preview_verified=True,
    )


def full_checklist_ack_dict() -> dict[str, bool]:
    """Return a fully checked 4-item Pre-Flight checklist dict for MCP payloads."""
    return {
        "bed_clear_confirmed": True,
        "plate_clean_and_correct": True,
        "material_and_ventilation_ok": True,
        "nozzle_and_preview_verified": True,
    }


def idle_telemetry(**overrides: Any) -> PrinterTelemetrySnapshot:
    """Build a healthy IDLE P2S + AMS 2 Pro telemetry snapshot with optional field overrides."""
    base: dict[str, Any] = {
        "mode": PrinterConnectionMode.MOCK,
        "online": True,
        "state": PrinterRunState.IDLE,
        "nozzle_diameter_mm": 0.4,
        "nozzle_temp_c": 26.0,
        "plate_type": "textured_pei",
        "chamber_light_on": True,
        "ams_humidity_pct": 22,
        "ams_trays": default_p2s_ams_trays(),
        "has_external_24v_adapter": False,
    }
    base.update(overrides)
    return PrinterTelemetrySnapshot(**base)


def populate_valid_iteration(
    project_dir: Path,
    iter_dir: Path,
    *,
    include_slice: bool = True,
    material: str = MaterialId.PLA_BASIC,
) -> dict[str, Any]:
    """Create a complete valid set of Tier 1, Tier 2, and Render artifacts for ``iter_dir``."""
    del project_dir  # Kept in signature for ergonomic call sites
    model_path = iter_dir / IterationFiles.MODEL_3MF
    model_path.write_bytes(b"PK\x03\x04valid-3mf-payload-v1")
    model_sha = sha256_file(model_path)

    geom = GeometryQAReport(
        ok=True,
        status="pass",
        material=material,
        part_materials=[material],
        model_path=f"iterations/{iter_dir.name}/{IterationFiles.MODEL_3MF}",
        model_sha256=model_sha,
        bbox_mm=(40.0, 30.0, 20.0),
        volume_cm3=10.5,
        triangle_count=512,
    )
    geom_path = iter_dir / IterationFiles.QA_GEOMETRY
    geom_path.write_text(geom.model_dump_json(indent=2), encoding="utf-8")
    geom_sha = sha256_file(geom_path)

    render_path = iter_dir / IterationFiles.RENDERS_DIR / IterationFiles.SHEET1_ISO
    render_sha = write_real_png(render_path)

    plate_sha: str | None = None
    slice_sha: str | None = None
    plate_path = iter_dir / IterationFiles.PLATE_GCODE_3MF
    if include_slice:
        with zipfile.ZipFile(plate_path, "w") as archive:
            archive.writestr("Metadata/plate_1.gcode", "; isolated mock plate\n")
        plate_sha = sha256_file(plate_path)
        slice_report = SlicerQAReport(
            source="bambu_cli",  # Mock the CLI boundary in positive guard tests only.
            ok=True,
            status="pass",
            slicer_version="02.09.02.62",
            plate_path=f"iterations/{iter_dir.name}/{IterationFiles.PLATE_GCODE_3MF}",
            plate_sha256=plate_sha,
            model_sha256=model_sha,
            estimated_time_s=1800,
            layer_count=100,
            total_weight_g=16.0,
            total_flush_g=1.0,
            flush_ratio=0.0625,
            filament_usage=[
                FilamentUsage(
                    slot=1 if material == MaterialId.PLA_BASIC else 4,
                    material="PLA" if material == MaterialId.PLA_BASIC else str(material),
                    used_g=16.0,
                )
            ],
        )
        slice_path = iter_dir / IterationFiles.QA_SLICE
        slice_path.write_text(slice_report.model_dump_json(indent=2), encoding="utf-8")
        slice_sha = sha256_file(slice_path)

    return {
        "model_path": model_path,
        "model_sha": model_sha,
        "geom_path": geom_path,
        "geom_sha": geom_sha,
        "render_path": render_path,
        "render_sha": render_sha,
        "plate_path": plate_path,
        "plate_sha": plate_sha,
        "slice_sha": slice_sha,
    }


def mock_cli_report(report: SlicerQAReport, plate: Path, project: Path) -> SlicerQAReport:
    """Simulate the CLI trust boundary for tests of downstream consumers only."""
    return report.model_copy(update={
        "plate_path": str(plate.relative_to(project)),
        "source": "bambu_cli",
        "slicer_version": "02.09.02.62",
    })


def setup_staged_print_project(
    repo_root: Path,
    *,
    slug: str = "test-bracket",
    tier: CeremonyTier = CeremonyTier.T1_EXPRESS,
) -> tuple[str, Path, Path]:
    """Create a complete project with Tier 1/2/3 proofs ready for staging & print start."""
    proj_dir = create_project(
        slug=slug,
        goal="Verify physical print safety gate",
        tier=tier,
        repo_root=repo_root,
        date_str="2026-12-09",
    )
    iter_dir = next_iteration(proj_dir, summary="Initial test build", repo_root=repo_root)
    part = build_p2s_calibration_coupon("pla_basic", include_pin=False, engrave_labels=False)
    export_iteration_artifacts(part, iter_dir, material="pla_basic")

    model_3mf = iter_dir / IterationFiles.MODEL_3MF
    step_path = iter_dir / IterationFiles.MODEL_STEP
    geom_report = run_geometry_qa(model_3mf, step_path=step_path, material="pla_basic")
    geom_report = geom_report.model_copy(
        update={
            "model_path": str(model_3mf.relative_to(proj_dir)),
            "step_path": str(step_path.relative_to(proj_dir)),
        }
    )
    (iter_dir / IterationFiles.QA_GEOMETRY).write_text(
        geom_report.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    plate_dst = iter_dir / IterationFiles.PLATE_GCODE_3MF
    shutil.copyfile(FIXTURE_NORMAL_PLATE, plate_dst)
    slice_report = parse_sliced_3mf(plate_dst, model_sha256=sha256_file(model_3mf))
    slice_report = mock_cli_report(slice_report, plate_dst, proj_dir)
    (iter_dir / IterationFiles.QA_SLICE).write_text(
        slice_report.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    generate_render_pack(proj_dir, "v001", repo_root=repo_root, backend="python")
    return proj_dir.name, proj_dir, iter_dir


def log_valid_pass_review(proj_dir: Path, iter_dir: Path) -> CriticReviewRecord:
    """Log a valid fail-closed Tier 3 PASS review matching on-disk QA/render hashes."""
    renders_dir = iter_dir / IterationFiles.RENDERS_DIR
    render_shas = {
        name: sha256_file(renders_dir / name)
        if (renders_dir / name).is_file()
        else write_real_png(renders_dir / name)
        for name in CANONICAL_RENDER_SHEETS
    }
    plate_path = iter_dir / IterationFiles.PLATE_GCODE_3MF
    slice_path = iter_dir / IterationFiles.QA_SLICE
    record = CriticReviewRecord(
        iteration=iter_dir.name,
        view_revision=view_revision(iter_dir, "default"),
        verdict=ReviewVerdict.PASS,
        summary="All Tier 1/2 QA and 4 canonical diagnostic render sheets verified clean.",
        blind_read_description=(
            "Parametric PLA calibration part resting flat at Z=0 with crisp bores, clean "
            "45-degree bottom chamfer, uniform perimeter walls, and zero unsupported overhangs."
        ),
        vqa_checks=[
            VqaCheckItem(
                question="Are all outer walls >= 1.2 mm across Sheet 3 cross-sections?",
                expected=">= 1.2 mm walls with zero thin-wall defects",
                observed="Verified clean across Sheet 3 Z-slices and Tier 1 QA.",
                status="PASS",
            ),
            VqaCheckItem(
                question="Is the bottom footprint seated flat at Z=0 on Sheet 4 printability?",
                expected="Full flat emerald bed contact with zero floating islands",
                observed="Confirmed flat bed contact on Sheet 4.",
                status="PASS",
            ),
            VqaCheckItem(
                question="Do overall outer dimensions match Sheet 2 orthographic callouts?",
                expected="Envelope within P2S build volume and safe cutter margins",
                observed="Verified on Sheet 2 ortho projections.",
                status="PASS",
            ),
        ],
        evidence=ReviewEvidenceHashes(
            model_sha256=sha256_file(iter_dir / IterationFiles.MODEL_3MF),
            qa_geometry_sha256=sha256_file(iter_dir / IterationFiles.QA_GEOMETRY),
            qa_slice_sha256=sha256_file(slice_path) if slice_path.is_file() else None,
            plate_sha256=sha256_file(plate_path) if plate_path.is_file() else None,
            render_sha256=render_shas,
        ),
        slicer_unavailable_acknowledged=not slice_path.is_file(),
    )
    return log_review(proj_dir, record, slicer_available=slice_path.is_file())


def invoke_pre_tool_hook(
    payload: dict[str, Any] | str,
    *,
    process_cwd: Path | None = None,
) -> dict[str, Any]:
    """Invoke ``plugin/hooks/pre_tool_guard.py`` over stdin/stdout with strict JSON validation."""
    stdin_text = payload if isinstance(payload, str) else json.dumps(payload)
    proc = subprocess.run(
        [sys.executable, str(HOOK_SCRIPT)],
        input=stdin_text,
        text=True,
        encoding="utf-8",
        capture_output=True,
        cwd=str(process_cwd or (REPO_ROOT / "plugin")),
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"Hook exited {proc.returncode}: stderr={proc.stderr!r}"
    data = json.loads(proc.stdout)
    assert isinstance(data, dict)
    assert data.get("decision") in {"allow", "deny", "ask", "force_ask"}
    return data


def raw_http_get(
    host: str,
    port: int,
    raw_target: str,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Send an un-normalized raw HTTP GET target so client libraries do not collapse ``..``."""
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        has_custom_host = any(k.lower() == "host" for k in (headers or {}))
        conn.putrequest(
            "GET", raw_target, skip_host=has_custom_host, skip_accept_encoding=True
        )
        for k, v in (headers or {}).items():
            conn.putheader(k, v)
        conn.endheaders()
        resp = conn.getresponse()
        body = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, body
    finally:
        conn.close()


def read_glb_json_chunk(glb_path: Path) -> dict[str, Any]:
    """Parse and return the glTF 2.0 JSON chunk directly from a binary ``.glb`` file."""
    raw = glb_path.read_bytes()
    magic, version, _total_len = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF"
    assert version == 2
    chunk_len, chunk_type = struct.unpack_from("<I4s", raw, 12)
    assert chunk_type == b"JSON"
    payload = json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))
    assert isinstance(payload, dict)
    return payload


def render_desk_clip_script(
    *,
    desk_thickness_mm: float = 25.0,
    clip_width_mm: float = 22.0,
    cable_slot_dia_mm: float = 5.5,
    comb_height_mm: float = 11.5,
) -> str:
    """Load ``tests/fixtures/desk_clip_cad.py`` with parameterized desk-clip dimensions."""
    source = DESK_CLIP_CAD_PATH.read_text(encoding="utf-8")
    replacements = {
        "DESK_THICKNESS_MM = 25.0": f"DESK_THICKNESS_MM = {desk_thickness_mm!r}",
        "CLIP_WIDTH_MM = 22.0": f"CLIP_WIDTH_MM = {clip_width_mm!r}",
        "CABLE_SLOT_DIA_MM = 5.5": f"CABLE_SLOT_DIA_MM = {cable_slot_dia_mm!r}",
        "COMB_HEIGHT_MM = 11.5": f"COMB_HEIGHT_MM = {comb_height_mm!r}",
    }
    for old, new in replacements.items():
        if old not in source:
            raise AssertionError(f"Expected constant assignment {old!r} in {DESK_CLIP_CAD_PATH}")
        source = source.replace(old, new, 1)
    return source


def build_desk_clip_gcode_3mf(out_path: Path, *, layer_count: int = 44) -> Path:
    """Generate a realistic Bambu P2S ``.gcode.3mf`` archive with C-clamp toolpaths and M620 swaps.

    Centered on the 256x256 mm P2S Textured PEI plate (around X=128, Y=128) with:
    - Layers 1..36 in AMS Slot 2 (``M620 S1A`` — PLA Basic White)
    - Layers 37..44 in AMS Slot 1 (``M620 S0A`` — PLA Basic Yellow top identification stripe)
    - Safe flush ratio (< 10%, well below 25% warning threshold) and ``xy_hole_compensation = "0"``.
    """
    cx, cy = 128.0, 128.0
    c_outline: list[tuple[float, float]] = [
        (cx - 19.2, cy - 23.4),
        (cx + 19.2, cy - 23.4),
        (cx + 19.2, cy + 24.2),
        (cx + 9.0, cy + 24.2),
        (cx + 9.0, cy + 16.0),
        (cx + 3.5, cy + 16.0),
        (cx + 3.5, cy + 24.2),
        (cx - 5.5, cy + 24.2),
        (cx - 5.5, cy + 16.0),
        (cx - 11.0, cy + 16.0),
        (cx - 11.0, cy + 24.2),
        (cx - 19.2, cy + 24.2),
        (cx - 19.2, cy + 12.7),
        (cx + 10.8, cy + 12.7),
        (cx + 10.8, cy - 12.7),
        (cx - 19.2, cy - 12.7),
        (cx - 19.2, cy - 23.4),
    ]
    spine_loop: list[tuple[float, float]] = [
        (cx + 12.8, cy - 21.0),
        (cx + 17.2, cy - 21.0),
        (cx + 17.2, cy + 14.0),
        (cx + 12.8, cy + 14.0),
        (cx + 12.8, cy - 21.0),
    ]

    gcode_lines: list[str] = [
        "; HEADER_BLOCK_START",
        "; generated by BambuStudio 02.08.03.66",
        f"; total layer number: {layer_count}",
        "; total filament weight [g] : 16.40",
        "; flush weight [g] = 1.20",
        "; estimated printing time (normal mode) = 23m 0s",
        "; HEADER_BLOCK_END",
        "G90",
        "M83",
        "G28",
        "M620 S1A ; load AMS slot 2 (PLA Basic White)",
    ]

    swap_layer = max(2, int(layer_count * 0.82))
    for layer_idx in range(1, layer_count + 1):
        z_mm = round(0.20 + (layer_idx - 1) * 0.50, 2)
        gcode_lines.append(f"; LAYER: {layer_idx}")
        if layer_idx == swap_layer:
            gcode_lines.append("M620 S0A ; load AMS slot 1 (PLA Basic Yellow accent stripe)")
        gcode_lines.append(f"G1 Z{z_mm:.2f} F1200")
        for loop in (c_outline, spine_loop):
            x0, y0 = loop[0]
            gcode_lines.append(f"G0 X{x0:.2f} Y{y0:.2f} F6000")
            for px, py in loop[1:]:
                gcode_lines.append(f"G1 X{px:.2f} Y{py:.2f} E0.85 F2400")

    gcode_lines.extend(["M620 S255 ; unload filament at print completion", "M84"])
    gcode_text = "\n".join(gcode_lines) + "\n"

    project_settings = {
        "printer_model": "Bambu Lab P2S",
        "nozzle_diameter": ["0.4"],
        "curr_bed_type": "Textured PEI Plate",
        "xy_hole_compensation": "0",
        "elefant_foot_compensation": "0.15",
        "sparse_infill_pattern": "gyroid",
        "filament_type": ["PLA", "PLA", "PLA", "PETG-CF"],
        "filament_colour": ["#F4D03F", "#F8F9FA", "#DC2626", "#1F2937"],
    }

    slice_info_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<config>\n"
        "  <header>\n"
        '    <header_item key="X-BBL-Client-Type" value="slicer"/>\n'
        '    <header_item key="X-BBL-Client-Version" value="02.08.03.66"/>\n'
        "  </header>\n"
        "  <plate>\n"
        '    <metadata key="index" value="1"/>\n'
        '    <metadata key="printer_model_id" value="P2S"/>\n'
        '    <metadata key="nozzle_diameters" value="0.4"/>\n'
        '    <metadata key="prediction" value="1380"/>\n'
        '    <metadata key="weight" value="16.40"/>\n'
        '    <metadata key="support_used" value="false"/>\n'
        '    <filament id="2" tray_info_idx="GFA00" type="PLA" color="#F8F9FA" '
        'used_m="4.50" used_g="13.20" flush_g="0.60"/>\n'
        '    <filament id="1" tray_info_idx="GFA00" type="PLA" color="#F4D03F" '
        'used_m="0.70" used_g="2.00" flush_g="0.60"/>\n'
        "  </plate>\n"
        "</config>\n"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("_rels/.rels", "<Relationships/>")
        zf.writestr("3D/3dmodel.model", "<model/>")
        zf.writestr("Metadata/project_settings.config", json.dumps(project_settings, indent=2))
        zf.writestr("Metadata/slice_info.config", slice_info_xml)
        zf.writestr("Metadata/plate_1.gcode", gcode_text)
    return out_path


_UI_TOKEN_META_RE = re.compile(
    rf'<meta\s+name="{re.escape(UI_TOKEN_META_NAME)}"\s+content="([^"]+)"\s*/?>',
    re.IGNORECASE,
)


def extract_ui_session_token_from_html(html_text: str) -> str | None:
    """Parse ``<meta name="harness-ui-token" content="...">`` from Studio HTML."""
    m = _UI_TOKEN_META_RE.search(html_text)
    return m.group(1) if m is not None else None


class HarnessTestClientSession(ClientSession):
    """In-memory MCP ``ClientSession`` supporting UI-capable and non-UI capability handshakes."""

    def __init__(
        self,
        read_stream: Any,
        write_stream: Any,
        *,
        ui_capable: bool = True,
        auto_ui_token: bool = True,
        use_meta_token: bool = False,
        ui_extension_in_experimental: bool = False,
    ) -> None:
        super().__init__(read_stream=read_stream, write_stream=write_stream)
        self._ui_capable = ui_capable
        self._auto_ui_token = auto_ui_token
        self._use_meta_token = use_meta_token
        self._ui_extension_in_experimental = ui_extension_in_experimental
        self._cached_ui_token: str | None = None

    async def initialize(self) -> types.InitializeResult:
        if not self._ui_capable:
            return await super().initialize()

        if self._ui_extension_in_experimental:
            caps = types.ClientCapabilities(
                experimental={MCP_UI_EXTENSION_ID: {"mimeTypes": [MCP_APP_MIME_TYPE]}}
            )
        else:
            caps = types.ClientCapabilities.model_validate(
                {"extensions": {MCP_UI_EXTENSION_ID: {"mimeTypes": [MCP_APP_MIME_TYPE]}}}
            )

        result = await self.send_request(
            types.ClientRequest(
                types.InitializeRequest(
                    params=types.InitializeRequestParams(
                        protocolVersion=types.LATEST_PROTOCOL_VERSION,
                        capabilities=caps,
                        clientInfo=types.Implementation(
                            name="antigravity-studio-test",
                            version="0.1.0",
                        ),
                    ),
                )
            ),
            types.InitializeResult,
        )
        self._server_capabilities = result.capabilities
        await self.send_notification(types.ClientNotification(types.InitializedNotification()))
        return result

    async def fetch_ui_session_token(self) -> str | None:
        """Read ``ui://3d-harness/studio.html`` and extract the per-session UI token."""
        res = await self.read_resource(types.AnyUrl(MCP_STUDIO_RESOURCE_URI))
        dumped = res.model_dump(mode="json", by_alias=True, exclude_none=True)
        html_text = str(dumped["contents"][0].get("text", ""))
        token = extract_ui_session_token_from_html(html_text)
        if token is not None:
            self._cached_ui_token = token
        return token

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        read_timeout_seconds: timedelta | None = None,
        progress_callback: ProgressFnT | None = None,
        *,
        meta: dict[str, Any] | None = None,
    ) -> types.CallToolResult:
        out_args = dict(arguments) if arguments is not None else {}
        out_meta = dict(meta) if meta is not None else None

        if self._ui_capable and self._auto_ui_token and name in APP_ONLY_TOOL_NAME_SET:
            has_explicit_tok = UI_TOKEN_ARG_KEY in out_args or (
                out_meta is not None
                and any(
                    k in out_meta
                    for k in ("harness_ui_token", UI_TOKEN_ARG_KEY, "ui_session_token")
                )
            )
            if not has_explicit_tok:
                if self._cached_ui_token is None:
                    await self.fetch_ui_session_token()
                if self._cached_ui_token is not None:
                    if self._use_meta_token:
                        out_meta = {**(out_meta or {}), "harness_ui_token": self._cached_ui_token}
                    else:
                        out_args[UI_TOKEN_ARG_KEY] = self._cached_ui_token

        return await super().call_tool(
            name,
            out_args,
            read_timeout_seconds=read_timeout_seconds,
            progress_callback=progress_callback,
            meta=out_meta,
        )


@contextlib.asynccontextmanager
async def mcp_session(
    server: HarnessFastMCP,
    *,
    ui_capable: bool = True,
    auto_ui_token: bool = True,
    use_meta_token: bool = False,
    ui_extension_in_experimental: bool = False,
) -> AsyncIterator[HarnessTestClientSession]:
    """Open an in-memory MCP client session bound to public ``server.mcp_server``."""
    lowlevel = server.mcp_server
    async with create_client_server_memory_streams() as (client_streams, server_streams):
        client_read, client_write = client_streams
        server_read, server_write = server_streams
        async with anyio.create_task_group() as tg:
            tg.start_soon(
                lambda: lowlevel.run(
                    server_read,
                    server_write,
                    lowlevel.create_initialization_options(),
                    raise_exceptions=False,
                )
            )
            try:
                async with HarnessTestClientSession(
                    read_stream=client_read,
                    write_stream=client_write,
                    ui_capable=ui_capable,
                    auto_ui_token=auto_ui_token,
                    use_meta_token=use_meta_token,
                    ui_extension_in_experimental=ui_extension_in_experimental,
                ) as session:
                    await session.initialize()
                    yield session
            finally:
                tg.cancel_scope.cancel()

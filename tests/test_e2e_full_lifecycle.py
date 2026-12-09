"""Stage M5 full-lifecycle E2E test: 25 mm desk-edge cable clip + 10-min P2S coupon.

Exercises all 11 end-to-end lifecycle stages in an isolated ``tmp_path`` workspace
(zero repo pollution), covering:
1. MCP ``create_project`` scaffolding & wire-level ``visibility: ["app"]`` check.
2. Zero-token ``design-log.md`` -> ``design-active.md`` compiler (``Supersedes``) + FTS5 search.
3. Track A parametric CAD (``build123d`` + ``cad_lib`` profiles/chamfers/fillets) + 10-min coupon.
4. Tier 1 ``run_geometry_qa`` (watertight, Z_min=0, walls, stability, footprint PNG).
5. 4-sheet Diagnostic Render Pack (``generate_render_pack``) + Pillow pixel-variance checks.
6. Tier 2 ``run_slicer_qa`` honest ``slicer_unavailable`` + realistic ``.gcode.3mf`` ``M620`` parse.
7. Decision Cards (``log_decision``) + fail-closed ``log_critic_review``.
8. App-only ``app_save_feedback_pin``, immutable ``LOCKED`` ``v001`` (guard/MCP/hook), ``v002``.
9. ``stage_print_job`` -> ``MockP2SAdapter`` physical gates (SHA-256, checklist, >48 C PLA-melt).
10. Real Playwright Chromium Metal WebGL E2E on built ``studio/dist/index.html``.
11. P6 ``retro_harvest`` caliper postmortem -> recommendations (zero ``workshop/`` mutation).
"""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import trimesh
from mcp.shared.memory import create_connected_server_and_client_session
from PIL import Image

from harness.cad_lib.coupons import build_p2s_calibration_coupon
from harness.cad_lib.export import export_iteration_artifacts
from harness.config import (
    IterationFiles,
    PrintFiles,
    ProjectFiles,
    resolve_repo_root,
)
from harness.contracts import (
    FitClass,
    GeometryQAReport,
    MaterialId,
    PrinterRunState,
    SlicerQAReport,
    StagedPrintTicket,
)
from harness.guards.lock_guard import LockViolationError, assert_path_unlocked
from harness.mcp_server import (
    APP_ONLY_TOOL_NAMES,
    MODEL_VISIBLE_TOOL_NAMES,
    create_mcp_server,
)
from harness.memory import (
    PostmortemMeasurement,
    PrintPostmortemRecord,
    compile_design_log,
    harvest_retro,
    search_memory,
    verify_design_active_sync,
)
from harness.printer.p2s_adapter import MockP2SAdapter, default_p2s_ams_trays
from harness.project import (
    load_project_state,
    lock_iteration,
    next_iteration,
    read_decisions,
    read_ledger,
    sha256_file,
)
from harness.render.render_pack import RENDER_SHEET_NAMES
from harness.validators.geometry_qa import run_geometry_qa
from harness.validators.slicer_qa import parse_sliced_3mf

REPO_ROOT = resolve_repo_root()
STUDIO_DIR = REPO_ROOT / "studio"
STUDIO_DIST_HTML = STUDIO_DIR / "dist" / "index.html"
HOOK_SCRIPT = REPO_ROOT / "plugin" / "hooks" / "pre_tool_guard.py"

# ---------------------------------------------------------------------------
# Parametric Track A Desk-Edge Cable Organizer Clip CAD Script Template
# ---------------------------------------------------------------------------
_DESK_CLIP_SCRIPT_TEMPLATE = '''"""25 mm desk-edge C-clamp cable clip (PLA Basic, white)."""

from __future__ import annotations

import build123d as bd

from harness.cad_lib.joints import apply_bottom_chamfer
from harness.cad_lib.profiles import get_clearance, get_min_wall_mm
from harness.contracts import FitClass

DESK_THICKNESS_MM = {desk_thickness_mm!r}
CLIP_WIDTH_MM = {clip_width_mm!r}
CABLE_SLOT_DIA_MM = {cable_slot_dia_mm!r}
COMB_HEIGHT_MM = {comb_height_mm!r}
ANCHOR_HOLE_DIA_MM = 4.0


def build_part(material: str = "pla_basic") -> bd.Part:
    """Build a support-free side-lying 25 mm desk-edge C-clamp cable organizer clip.

    Laid flat on its side in XY (extruded along Z) so all walls are 0-degree vertical
    and continuous XY filament loops carry C-clamp clamping flexure without Z-layer shear.
    """
    snug = get_clearance(material, FitClass.SNUG)
    sliding = get_clearance(material, FitClass.SLIDING)
    min_wall = get_min_wall_mm(material)

    jaw_gap = DESK_THICKNESS_MM + 2.0 * snug
    wall = max(5.0, min_wall * 4.0)
    spine = max(8.4, min_wall * 7.0)
    jaw_depth = 30.0
    total_x = jaw_depth + spine
    half_gap = jaw_gap / 2.0
    y_bot = -(half_gap + wall)
    y_jaw_top = half_gap + wall
    y_top = y_jaw_top + COMB_HEIGHT_MM

    slot_r = (CABLE_SLOT_DIA_MM + 2.0 * sliding) / 2.0
    throat_w = CABLE_SLOT_DIA_MM * 0.78
    slot_y = y_jaw_top + COMB_HEIGHT_MM - slot_r - 2.2
    slot_xs = (10.5, 25.5)

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XY):
            # Main outer envelope (C-clamp body + top cable comb)
            with bd.Locations((total_x / 2.0, (y_bot + y_top) / 2.0)):
                bd.Rectangle(total_x, y_top - y_bot)
            # 25 mm desk-edge opening on -X side
            with bd.Locations((jaw_depth / 2.0 - 2.0, 0.0)):
                bd.Rectangle(jaw_depth + 4.0, jaw_gap, mode=bd.Mode.SUBTRACT)
            # Two snap-in circular cable pockets with upper retention throats
            for sx in slot_xs:
                with bd.Locations((sx, slot_y)):
                    bd.Circle(radius=slot_r, mode=bd.Mode.SUBTRACT)
                with bd.Locations((sx, (slot_y + y_top + 2.0) / 2.0)):
                    bd.Rectangle(throat_w, (y_top + 2.0) - slot_y, mode=bd.Mode.SUBTRACT)
            # Nominal 4.0 mm zip-tie / strain-relief anchor hole through spine
            with bd.Locations((jaw_depth + spine / 2.0, 0.0)):
                bd.Circle(radius=ANCHOR_HOLE_DIA_MM / 2.0, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=CLIP_WIDTH_MM)

        # Apply 3D fillets LAST after all boolean subtractions and extrusion
        vert_edges = bp.edges().filter_by(bd.Axis.Z)
        outer_and_inner = vert_edges.filter_by(
            lambda e: (
                e.center().Y <= y_jaw_top + 0.5
                or abs(e.center().X) < 0.5
                or abs(e.center().X - total_x) < 0.5
            )
        )
        throat_vert = vert_edges.filter_by(
            lambda e: 5.0 < e.center().X < (total_x - 5.0) and e.center().Y > slot_y + 0.5
        )
        if outer_and_inner:
            bd.fillet(outer_and_inner, radius=2.0)
        if throat_vert:
            bd.fillet(throat_vert, radius=0.8)

    part = bp.part
    assert part is not None
    bb = part.bounding_box()
    part = bd.Pos(
        -0.5 * (bb.min.X + bb.max.X),
        -0.5 * (bb.min.Y + bb.max.Y),
        -bb.min.Z,
    ) * part
    # 45-degree bottom bed-contact chamfer (elephant-foot relief)
    part = apply_bottom_chamfer(part, chamfer_mm=0.5)
    part.label = "desk_edge_cable_clip"
    return part
'''

# ---------------------------------------------------------------------------
# Headless Playwright Verification Script for Real studio/dist/index.html
# ---------------------------------------------------------------------------
_PLAYWRIGHT_E2E_SCRIPT = r"""
import fs from "node:fs";
import path from "node:path";
import { chromium } from "playwright";

const studioUrl = process.env.E2E_STUDIO_URL;
const outDir = process.env.E2E_OUT_DIR;
const expectedDecisionId = process.env.E2E_DECISION_ID || "D-001";

if (!studioUrl || !outDir) {
  throw new Error("Missing E2E_STUDIO_URL or E2E_OUT_DIR");
}
fs.mkdirSync(outDir, { recursive: true });

const consoleErrors = [];
const pageErrors = [];
const webglErrors = [];
const externalRequests = [];

const browser = await chromium.launch({
  headless: true,
  args: ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"],
});

try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  page.on("console", (msg) => {
    const text = msg.text();
    if (msg.type() === "error") consoleErrors.push(text);
    if (/webgl.*error|shader.*error|gl_invalid|context lost/i.test(text)) {
      webglErrors.push(text);
    }
  });
  page.on("pageerror", (err) => pageErrors.push(err.message));
  page.on("request", (req) => {
    const u = req.url();
    if (!u.startsWith("http://127.0.0.1") && !u.startsWith("data:") && !u.startsWith("blob:")) {
      externalRequests.push(u);
    }
  });

  await page.goto(studioUrl, { waitUntil: "domcontentloaded", timeout: 20000 });
  await page.waitForFunction(() => window.__HARNESS_STUDIO_READY__ === true, null, {
    timeout: 20000,
  });
  await page.waitForTimeout(300);

  const metrics = await page.evaluate(() => window.__HARNESS_STUDIO__?.getMetrics());
  if (!metrics || !metrics.loaded || metrics.triangles < 5000) {
    throw new Error(`Invalid loaded Studio metrics: ${JSON.stringify(metrics)}`);
  }

  // Verify WebGL2 context active and zero GL errors on canvas
  const glStatus = await page.evaluate(() => {
    const c = document.querySelector("canvas");
    if (!c) return { ok: false, reason: "missing canvas" };
    return { ok: c.width > 100 && c.height > 100, width: c.width, height: c.height };
  });
  if (!glStatus.ok) {
    throw new Error(`Invalid WebGL canvas state: ${JSON.stringify(glStatus)}`);
  }

  // Verify Dimension HUD, virtual P2S Build Plate toggle active, and Decision Card rendered
  const dimText = await page.locator('[data-testid="dimension-hud-pill"]').innerText();
  const decisionCard = page.locator(`[data-testid="decision-card-${expectedDecisionId}"]`);
  await decisionCard.waitFor({ state: "visible", timeout: 10000 });
  const plateBtnClass = await page.locator('button[title*="256"]').first().getAttribute("class");
  const plateActive = Boolean(plateBtnClass && plateBtnClass.includes("bg-slate-800"));

  // Select PLA Basic White spool preview + €1 coin scale prop off for clean overview hero
  const spoolSelect = page.locator('select[aria-label="Filament spool preview"]');
  if ((await spoolSelect.count()) > 0) {
    await spoolSelect.selectOption("pla_white");
    await page.waitForTimeout(250);
  }
  await page.screenshot({ path: path.join(outDir, "e2e_studio_overview.png") });

  // Toggle Bed-Aware Overhang Heatmap
  await page.click('[data-testid="toggle-overhang"]');
  await page.waitForSelector('[data-testid="overhang-legend"]', { timeout: 10000 });
  await page.waitForTimeout(300);
  await page.screenshot({ path: path.join(outDir, "e2e_studio_overhang.png") });
  await page.click('[data-testid="toggle-overhang"]');
  await page.waitForTimeout(150);

  // Synchronized v001 vs v002 Diff View
  await page.click('button:has-text("Diff")');
  await page.waitForTimeout(450);
  await page.screenshot({ path: path.join(outDir, "e2e_studio_diff.png") });

  // G-code Layer Scrubber (.gcode.3mf with Bambu M620 -> T<n> swaps)
  await page.click('button:has-text("G-code")');
  await page.waitForSelector('text=/\\d+ layers/', { timeout: 10000 });
  await page.waitForSelector('text=/M620 swaps: 2/', { timeout: 10000 });
  await page.waitForTimeout(450);
  const gcodeHudText = await page.locator('text=/M620 swaps:/').first().locator("..").innerText();
  await page.screenshot({ path: path.join(outDir, "e2e_studio_gcode.png") });

  // Return to 3D Inspect & verify Pre-Flight Safety Gate + AMS >48 C PLA-Melt Hard Disable
  await page.click('button:has-text("3D")');
  await page.waitForTimeout(300);
  await page.click('[data-testid="tab-preflight"]');
  await page.waitForSelector('[data-testid="preflight-panel"]', { timeout: 10000 });
  await page.waitForSelector('[data-testid="air-quality-banner"]', { timeout: 10000 });

  const startPrintDisabledInitially = await page.isDisabled(
    '[data-testid="confirm-start-print-btn"]'
  );
  if (!startPrintDisabledInitially) {
    throw new Error("Confirm & Start Print button must be disabled before 4/4 checklist ack");
  }

  // Activate 65 C PETG-CF preset while 3x PLA spools are in AMS -> MUST hard-disable dry button
  await page.click('[data-testid="preset-petg-dry-65"]');
  await page.waitForSelector('[data-testid="ams-dry-block-reason"]', { timeout: 10000 });
  const dryDisabledNoConfirm = await page.isDisabled('[data-testid="start-ams-drying-btn"]');
  await page.check('[data-testid="confirm-pla-removed-checkbox"]');
  const dryDisabledWithPlaLoaded = await page.isDisabled('[data-testid="start-ams-drying-btn"]');
  const blockReasonText = await page.locator('[data-testid="ams-dry-block-reason"]').innerText();
  if (!dryDisabledNoConfirm || !dryDisabledWithPlaLoaded) {
    throw new Error("AMS 65 C drying button MUST stay hard-disabled while PLA is loaded!");
  }

  // Scroll AMS drying card into view so screenshot captures the red PLA-melt interlock cleanly
  await page.locator('[data-testid="ams-drying-card"]').scrollIntoViewIfNeeded();
  await page.waitForTimeout(250);
  await page.screenshot({ path: path.join(outDir, "e2e_studio_preflight.png") });

  await page.close();

  const summary = {
    ok:
      consoleErrors.length === 0 &&
      pageErrors.length === 0 &&
      webglErrors.length === 0 &&
      externalRequests.length === 0,
    metrics,
    glStatus,
    dimText,
    plateActive,
    gcodeHudText,
    blockReasonText,
    startPrintDisabledInitially,
    dryDisabledNoConfirm,
    dryDisabledWithPlaLoaded,
    consoleErrors,
    pageErrors,
    webglErrors,
    externalRequests,
  };
  console.log(JSON.stringify(summary));
  if (!summary.ok) {
    process.exitCode = 1;
  }
} finally {
  await browser.close();
}
"""


def _setup_isolated_workspace(tmp_path: Path) -> Path:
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


def _make_valid_png_bytes(width: int = 128, height: int = 96) -> bytes:
    """Create a valid non-blank PNG image in memory for feedback pin snapshots."""
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=(22, 32, 48))
    arr = np.asarray(img, dtype=np.uint8).copy()
    arr[20:76, 28:100] = (232, 238, 245)
    arr[32:64, 48:80] = (56, 189, 248)
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _read_glb_json_chunk(glb_path: Path) -> dict[str, Any]:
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


def _verify_png_non_blank(
    png_path: Path,
    *,
    expected_size: tuple[int, int] | None = None,
    min_bytes: int = 8_000,
    min_std: float = 8.0,
) -> np.ndarray:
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
        arr = np.asarray(img_load.convert("RGB"), dtype=np.float32)
    assert float(arr.std()) > min_std, f"PNG {png_path.name} appears blank (std={arr.std():.2f})"
    unique_samples = np.unique(arr[::8, ::8].reshape(-1, 3), axis=0)
    assert len(unique_samples) >= 15, (
        f"PNG {png_path.name} has too few distinct colors ({len(unique_samples)})"
    )
    return arr


def _build_desk_clip_gcode_3mf(out_path: Path, *, layer_count: int = 44) -> Path:
    """Generate a realistic Bambu P2S ``.gcode.3mf`` archive with C-clamp toolpaths and M620 swaps.

    Centered on the 256x256 mm P2S Textured PEI plate (around X=128, Y=128) with:
    - Layers 1..36 in AMS Slot 2 (``M620 S1A`` — PLA Basic White)
    - Layers 37..44 in AMS Slot 1 (``M620 S0A`` — PLA Basic Yellow top identification stripe)
    - Safe flush ratio (< 10%, well below 25% warning threshold) and ``xy_hole_compensation = "0"``.
    """
    cx, cy = 128.0, 128.0
    # C-clamp outer perimeter loop (clockwise around the desk-edge clip footprint)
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
    # Inner infill spine rib loop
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


def _invoke_pre_tool_hook(payload: dict[str, Any]) -> dict[str, Any]:
    """Invoke ``plugin/hooks/pre_tool_guard.py`` over stdin/stdout camelCase JSON."""
    proc = subprocess.run(
        [sys.executable, str(HOOK_SCRIPT)],
        input=json.dumps(payload),
        text=True,
        encoding="utf-8",
        capture_output=True,
        cwd=str(REPO_ROOT / "plugin"),
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"Hook exited {proc.returncode}: stderr={proc.stderr!r}"
    data = json.loads(proc.stdout)
    assert isinstance(data, dict)
    return data


async def test_e2e_full_lifecycle_desk_cable_clip_and_p2s_coupon(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Complete 11-step lifecycle test from P0 intake through 3D Studio Playwright & P6 retro."""
    # Deterministically test absent BambuStudio.app path without touching host machine
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_CLI", str(tmp_path / "NoBambuStudio"))
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_APP", str(tmp_path / "NoBambuStudio.app"))

    assert STUDIO_DIST_HTML.is_file(), (
        f"Missing built 3D Studio bundle at {STUDIO_DIST_HTML}; run `pnpm --dir studio build`."
    )
    assert STUDIO_DIST_HTML.stat().st_size < 8 * 1024 * 1024

    repo_root = _setup_isolated_workspace(tmp_path)
    adapter = MockP2SAdapter()

    # Optional external directory to persist visual verification PNGs outside git repo
    env_shot_dir = os.environ.get("HARNESS_E2E_SCREENSHOT_DIR", "").strip()
    screenshot_dir = Path(env_shot_dir).resolve() if env_shot_dir else (tmp_path / "screenshots")
    screenshot_dir.mkdir(parents=True, exist_ok=True)

    with create_mcp_server(
        repo_root=repo_root,
        adapter=adapter,
        studio_html_path=STUDIO_DIST_HTML,
    ) as server:
        async with create_connected_server_and_client_session(server._mcp_server) as session:
            # -----------------------------------------------------------------
            # STEP 1: MCP wire visibility audit + create_project
            # -----------------------------------------------------------------
            tools_dumped = (await session.list_tools()).model_dump(
                mode="json", by_alias=True, exclude_none=True
            )
            tools_by_name = {t["name"]: t for t in tools_dumped["tools"]}
            assert set(tools_by_name) == set(MODEL_VISIBLE_TOOL_NAMES) | set(APP_ONLY_TOOL_NAMES)
            for app_tool in APP_ONLY_TOOL_NAMES:
                assert tools_by_name[app_tool]["_meta"]["ui"]["visibility"] == ["app"]

            cr_res = await session.call_tool(
                "create_project",
                {
                    "slug": "desk-cable-clip",
                    "goal": (
                        "25 mm desk-edge C-clamp cable organizer clip in white PLA Basic "
                        "with dual snap-in cable cradles and 4 mm zip-tie anchor hole."
                    ),
                    "track": "parametric_cad",
                    "tier": "T2_studio",
                    "title": "25 mm Desk-Edge Cable Organizer Clip",
                    "date_str": "2026-12-09",
                },
            )
            assert not cr_res.isError
            assert cr_res.structuredContent is not None
            pid = str(cr_res.structuredContent["project_id"])
            assert pid == "2026-12-09-desk-cable-clip"
            proj_dir = repo_root / "projects" / pid

            for req_file in (
                ProjectFiles.BRIEF,
                ProjectFiles.STATE,
                ProjectFiles.DESIGN_LOG,
                ProjectFiles.DESIGN_ACTIVE,
                ProjectFiles.DECISIONS,
                ProjectFiles.LEDGER,
            ):
                assert (proj_dir / req_file).is_file(), f"Missing scaffolded file: {req_file}"

            # -----------------------------------------------------------------
            # STEP 2: Design Log (DL-01 -> DL-02 Supersedes) + 0-token Compiler + FTS5
            # -----------------------------------------------------------------
            design_log_path = proj_dir / ProjectFiles.DESIGN_LOG
            design_log_path.write_text(
                design_log_path.read_text(encoding="utf-8").rstrip()
                + "\n\n"
                + "## [DL-01] Initial 25 mm desk clip baseline\n"
                + "- Category: Constraint\n"
                + "- Date: 2026-12-09\n"
                + "Single narrow 4.5 mm slot on 25 mm desk edge, sharp unchamfered bottom.\n\n"
                + "## [DL-02] Ergonomic dual-slot white PLA Basic desk cable organizer\n"
                + "- Category: Approved / LOCKED\n"
                + "- Date: 2026-12-09\n"
                + "- Supersedes: DL-01\n"
                + "Print side-lying in PLA Basic White (AMS slot 2) for 25 mm desk edge, "
                + "45-degree bottom chamfer, dual rounded cable cradles, and 4.0 mm zip-tie "
                + "strain-relief anchor hole in spine.\n",
                encoding="utf-8",
            )
            compile_res = compile_design_log(proj_dir)
            assert compile_res.total_entries == 2
            assert compile_res.superseded_ids == ["DL-01"]
            assert [e.entry_id for e in compile_res.active_entries] == ["DL-02"]

            active_md = (proj_dir / ProjectFiles.DESIGN_ACTIVE).read_text(encoding="utf-8")
            assert "### [DL-02]" in active_md
            assert "### [DL-01]" not in active_md
            assert "zip-tie strain-relief anchor" in active_md
            assert f"source_hash: sha256:{compile_res.source_hash}" in active_md

            in_sync, sync_msg = verify_design_active_sync(proj_dir)
            assert in_sync is True, sync_msg
            assert load_project_state(proj_dir).design_active_source_hash == compile_res.source_hash

            fts_hits = search_memory(
                "zip-tie anchor PLA Basic",
                repo_root=repo_root,
                project_id=pid,
            )
            assert any(h.source_type == "design_active" and h.project_id == pid for h in fts_hits)

            # -----------------------------------------------------------------
            # STEP 3: Track A Parametric CAD (v001) + 10-min P2S Calibration Coupon
            # -----------------------------------------------------------------
            v1_script = _DESK_CLIP_SCRIPT_TEMPLATE.format(
                desk_thickness_mm=25.0,
                clip_width_mm=22.0,
                cable_slot_dia_mm=5.5,
                comb_height_mm=11.5,
            )
            build_v1 = await session.call_tool(
                "build_cad_iteration",
                {
                    "project_id": pid,
                    "script_code": v1_script,
                    "material": "pla_basic",
                    "part_slots": [2],
                    "summary": "v001: 25 mm desk-edge C-clamp cable clip (5.5 mm dual slots)",
                    "parameters": {
                        "desk_thickness_mm": 25.0,
                        "clip_width_mm": 22.0,
                        "cable_slot_dia_mm": 5.5,
                        "anchor_hole_dia_mm": 4.0,
                        "ams_slot": 2,
                    },
                },
            )
            assert not build_v1.isError, build_v1.content
            assert build_v1.structuredContent is not None
            assert build_v1.structuredContent["iteration"] == "v001"

            v1_dir = proj_dir / ProjectFiles.ITERATIONS_DIR / "v001"
            for art_name in (
                IterationFiles.MODEL_PY,
                IterationFiles.MODEL_STEP,
                IterationFiles.MODEL_3MF,
                IterationFiles.MODEL_STL,
                IterationFiles.PREVIEW_GLB,
            ):
                assert (v1_dir / art_name).is_file(), f"Missing v001 artifact: {art_name}"

            # Verify glTF 2.0 preview.glb metadata, brep_faces, Z_min == 0.0, and bbox ±0.1 mm
            glb_v1 = _read_glb_json_chunk(v1_dir / IterationFiles.PREVIEW_GLB)
            extras_v1 = glb_v1["asset"]["extras"]
            assert extras_v1["harness_up_axis"] == "Y"
            assert extras_v1["harness_units"] == "m"
            assert len(extras_v1["brep_faces"]) >= 30
            expected_v1_bbox = (38.40, 46.86, 22.00)
            for actual_dim, exp_dim in zip(
                extras_v1["source_bbox_mm"], expected_v1_bbox, strict=True
            ):
                assert actual_dim == pytest.approx(exp_dim, abs=0.1)

            stl_v1 = trimesh.load(str(v1_dir / IterationFiles.MODEL_STL), force="mesh")
            assert isinstance(stl_v1, trimesh.Trimesh)
            assert float(stl_v1.bounds[0][2]) == pytest.approx(0.0, abs=1e-3)

            # Build & verify the 10-min Day-1 P2S calibration coupon alongside the project
            coupon_dir = tmp_path / "p2s_coupon_check"
            coupon_part = build_p2s_calibration_coupon(
                MaterialId.PLA_BASIC, include_pin=True, engrave_labels=True
            )
            coupon_export = export_iteration_artifacts(
                coupon_part, coupon_dir, material=MaterialId.PLA_BASIC
            )
            assert len(coupon_export.glb_extras.brep_faces) > 50
            coupon_qa = run_geometry_qa(
                coupon_export.threemf_path,
                step_path=coupon_export.step_path,
                material=MaterialId.PLA_BASIC,
            )
            assert coupon_qa.ok is True
            assert coupon_qa.z_min_mm == pytest.approx(0.0, abs=1e-3)
            assert coupon_qa.walls is not None and coupon_qa.walls.hard_fail_count == 0
            assert coupon_qa.floating_islands == []

            # -----------------------------------------------------------------
            # STEP 4: Tier 1 run_geometry_qa on v001
            # -----------------------------------------------------------------
            qa_v1_res = await session.call_tool(
                "run_geometry_qa", {"project_id": pid, "iteration": "v001"}
            )
            assert not qa_v1_res.isError, qa_v1_res.content
            assert qa_v1_res.structuredContent is not None
            assert qa_v1_res.structuredContent["ok"] is True
            assert qa_v1_res.structuredContent["status"] == "pass"

            qa_v1_path = v1_dir / IterationFiles.QA_GEOMETRY
            assert qa_v1_path.is_file()
            qa_v1 = GeometryQAReport.model_validate_json(qa_v1_path.read_text(encoding="utf-8"))
            assert qa_v1.ok is True
            assert qa_v1.is_watertight is True
            assert qa_v1.brep_valid is True
            assert qa_v1.z_min_mm == pytest.approx(0.0, abs=1e-3)
            assert qa_v1.walls is not None
            assert qa_v1.walls.hard_fail_count == 0
            assert qa_v1.walls.warn_count == 0
            assert qa_v1.floating_islands == []
            assert qa_v1.stability is not None
            assert qa_v1.stability.com_inside_support_hull is True
            assert qa_v1.findings == []

            footprint_v1 = v1_dir / IterationFiles.RENDERS_DIR / IterationFiles.SHEET4_FOOTPRINT
            _verify_png_non_blank(footprint_v1, min_bytes=4_000, min_std=4.0)

            # -----------------------------------------------------------------
            # STEP 5: 4-Sheet Diagnostic Render Pack on v001
            # -----------------------------------------------------------------
            rp_v1_res = await session.call_tool(
                "generate_render_pack",
                {"project_id": pid, "iteration": "v001", "backend": "auto"},
            )
            assert not rp_v1_res.isError, rp_v1_res.content
            assert rp_v1_res.structuredContent is not None
            rp_v1_hashes = rp_v1_res.structuredContent["render_sha256"]
            assert set(rp_v1_hashes.keys()) == set(RENDER_SHEET_NAMES)
            v1_renders_dir = v1_dir / IterationFiles.RENDERS_DIR
            for sheet_name in RENDER_SHEET_NAMES:
                sheet_file = v1_renders_dir / sheet_name
                _verify_png_non_blank(sheet_file, expected_size=(1600, 1000))
                assert sha256_file(sheet_file) == rp_v1_hashes[sheet_name]

            # -----------------------------------------------------------------
            # STEP 6: Tier 2 run_slicer_qa (honest unavailable) + realistic .gcode.3mf M620
            # -----------------------------------------------------------------
            slicer_unavail = await session.call_tool(
                "run_slicer_qa", {"project_id": pid, "iteration": "v001"}
            )
            assert not slicer_unavail.isError
            assert slicer_unavail.structuredContent is not None
            assert slicer_unavail.structuredContent["ok"] is False
            assert slicer_unavail.structuredContent["status"] == "slicer_unavailable"

            v1_plate = _build_desk_clip_gcode_3mf(v1_dir / IterationFiles.PLATE_GCODE_3MF)
            v1_model_sha = sha256_file(v1_dir / IterationFiles.MODEL_3MF)
            v1_slice = parse_sliced_3mf(v1_plate, model_sha256=v1_model_sha)
            assert v1_slice.ok is True
            assert v1_slice.status == "pass"
            assert v1_slice.layer_count == 44
            assert v1_slice.toolchanges == ["M620 S1A", "M620 S0A"]
            assert v1_slice.toolchange_count == 2
            assert v1_slice.flush_warning is False
            v1_slice = v1_slice.model_copy(
                update={"plate_path": str(v1_plate.relative_to(proj_dir))}
            )
            v1_slice_path = v1_dir / IterationFiles.QA_SLICE
            v1_slice_path.write_text(v1_slice.model_dump_json(indent=2) + "\n", encoding="utf-8")

            # -----------------------------------------------------------------
            # STEP 7: Decision Cards & Fail-Closed log_critic_review on v001
            # -----------------------------------------------------------------
            dec1_res = await session.call_tool(
                "log_decision",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "category": "orientation",
                    "title": "Print 25 mm desk clip side-lying in XY for 0-deg overhangs",
                    "rationale": (
                        "Orienting the C-clamp profile flat in XY eliminates all horizontal "
                        "overhangs and aligns continuous filament paths with clamping stress."
                    ),
                    "alternatives": [
                        "Upright C-clamp: requires supports under top jaw and fails along Z layers."
                    ],
                    "focus": {
                        "position_cad_mm": [58.0, -52.0, 44.0],
                        "target_cad_mm": [0.0, 2.0, 11.0],
                        "overlay": "overhang",
                    },
                },
            )
            assert not dec1_res.isError
            assert len(read_decisions(proj_dir)) == 1

            v1_evidence = {
                "model_sha256": v1_model_sha,
                "qa_geometry_sha256": sha256_file(qa_v1_path),
                "qa_slice_sha256": sha256_file(v1_slice_path),
                "plate_sha256": sha256_file(v1_plate),
                "render_sha256": rp_v1_hashes,
            }

            # Adversarial A: mismatched model SHA-256 -> STRICT REJECTION
            bad_hash_rev = await session.call_tool(
                "log_critic_review",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "verdict": "PASS",
                    "summary": "Should fail closed on tampered model hash",
                    "evidence": {**v1_evidence, "model_sha256": "0" * 64},
                },
            )
            assert bad_hash_rev.isError

            # Adversarial B: missing render proof -> STRICT REJECTION
            missing_render_rev = await session.call_tool(
                "log_critic_review",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "verdict": "PASS",
                    "summary": "Should fail closed when renders are omitted",
                    "evidence": {**v1_evidence, "render_sha256": {}},
                },
            )
            assert missing_render_rev.isError

            # Valid PASS review bound to all real SHA-256 digests
            good_rev_v1 = await session.call_tool(
                "log_critic_review",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "verdict": "PASS",
                    "summary": (
                        "v001 desk-edge cable clip verified watertight, 0-deg overhangs, "
                        "clean 45-deg bottom chamfer, and valid dual-slot PLA Basic White slicing."
                    ),
                    "blind_read_description": (
                        "Side-lying 38.4x46.9x22 mm C-clamp bracket with 25.36 mm desk opening, "
                        "two rounded snap-in cable pockets on top jaw, and 4 mm spine hole."
                    ),
                    "vqa_checks": [
                        {
                            "question": (
                                "Does the C-clamp jaw gap fit a 25 mm desk with PLA clearance?"
                            ),
                            "expected": "25.36 mm clear gap with rounded inner corners",
                            "observed": (
                                "Verified on Sheet 2 ortho dimensions and Sheet 3 Z-slices."
                            ),
                            "status": "PASS",
                        },
                        {
                            "question": (
                                "Are all overhangs within PLA Basic 45-degree safe threshold?"
                            ),
                            "expected": "0 high-risk faces above bed Z<=0.15 mm band",
                            "observed": (
                                "Sheet 4 overhang heatmap shows emerald bed and safe walls."
                            ),
                            "status": "PASS",
                        },
                    ],
                    "evidence": v1_evidence,
                },
            )
            assert not good_rev_v1.isError, good_rev_v1.content
            assert (v1_dir / IterationFiles.REVIEW_JSON).is_file()

            # -----------------------------------------------------------------
            # STEP 8: 3D Spatial Feedback Pin + Immutable LOCKED v001 -> v002
            # -----------------------------------------------------------------
            pin_png_b64 = base64.b64encode(_make_valid_png_bytes()).decode("ascii")
            pin_res = await session.call_tool(
                "app_save_feedback_pin",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "pin": {
                        "pin_number": 1,
                        "cad_mm": [6.3, 18.0, 22.0],
                        "normal_cad": [0.0, 0.0, 1.0],
                        "brep_face_index": 0,
                        "comment": (
                            "Widen cable retention slots from 5.5 mm to 7.2 mm for braided "
                            "USB-C power cables."
                        ),
                        "severity": "change",
                    },
                    "screenshot_png_b64": f"data:image/png;base64,{pin_png_b64}",
                    "summary": "Braided power cord slot widening",
                },
            )
            assert not pin_res.isError, pin_res.content
            assert pin_res.structuredContent is not None
            fb_id = str(pin_res.structuredContent["feedback_id"])
            interv_dir = proj_dir / ProjectFiles.INTERVENTIONS_DIR
            assert (interv_dir / f"feedback_{fb_id}.json").is_file()
            assert (interv_dir / f"feedback_{fb_id}.png").is_file()

            # Lock v001 permanently and verify 3-layer immutability enforcement
            lock_iteration(proj_dir, "v001", reason="Baseline v001 frozen after feedback pin #1")
            v1_sha_before = sha256_file(v1_dir / IterationFiles.MODEL_3MF)

            # Layer A: Python lock_guard
            with pytest.raises(LockViolationError):
                assert_path_unlocked(v1_dir / IterationFiles.MODEL_PY, project_dir=proj_dir)

            # Layer B: MCP build_cad_iteration blocked on LOCKED v001
            blocked_build = await session.call_tool(
                "build_cad_iteration",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "script_code": v1_script,
                },
            )
            assert blocked_build.isError
            assert blocked_build.structuredContent is not None
            assert blocked_build.structuredContent["error"] == "cad_prepare_failed"

            # Layer C: Antigravity PreToolUse hook (pre_tool_guard.py) denies write to LOCKED v001
            hook_resp = _invoke_pre_tool_hook(
                {
                    "hookEventName": "PreToolUse",
                    "cwd": str(proj_dir),
                    "workspacePaths": [str(repo_root)],
                    "toolCall": {
                        "id": "e2e-lock-check-1",
                        "name": "write_file",
                        "args": {"Path": "iterations/v001/model.py"},
                    },
                }
            )
            assert hook_resp["decision"] == "deny"
            assert "LOCKED" in str(hook_resp.get("reason", "")).upper()

            # Advance cleanly via next_iteration -> v002 with refined 7.2 mm cable slots
            v2_dir = next_iteration(
                proj_dir,
                summary="v002: Widen cable slots to 7.2 mm per feedback pin #1",
                material=MaterialId.PLA_BASIC,
                parameters={
                    "desk_thickness_mm": 25.0,
                    "clip_width_mm": 22.0,
                    "cable_slot_dia_mm": 7.2,
                    "comb_height_mm": 13.0,
                    "anchor_hole_dia_mm": 4.0,
                    "ams_slot": 2,
                },
                repo_root=repo_root,
                actor="e2e-demo",
            )
            assert v2_dir.name == "v002"

            v2_script = _DESK_CLIP_SCRIPT_TEMPLATE.format(
                desk_thickness_mm=25.0,
                clip_width_mm=22.0,
                cable_slot_dia_mm=7.2,
                comb_height_mm=13.0,
            )
            build_v2 = await session.call_tool(
                "build_cad_iteration",
                {
                    "project_id": pid,
                    "iteration": "v002",
                    "script_code": v2_script,
                    "material": "pla_basic",
                    "part_slots": [2],
                    "summary": "v002: Widened 7.2 mm cable retention cradles",
                },
            )
            assert not build_v2.isError, build_v2.content
            assert sha256_file(v1_dir / IterationFiles.MODEL_3MF) == v1_sha_before

            # Verify v002 bbox reflects the +1.5 mm taller comb (48.36 mm) within ±0.1 mm
            glb_v2 = _read_glb_json_chunk(v2_dir / IterationFiles.PREVIEW_GLB)
            for actual_dim, exp_dim in zip(
                glb_v2["asset"]["extras"]["source_bbox_mm"], (38.40, 48.36, 22.00), strict=True
            ):
                assert actual_dim == pytest.approx(exp_dim, abs=0.1)

            # Tier 1 QA, 4-sheet Render Pack, Tier 2 slice, Decision Card & PASS Review on v002
            qa_v2_res = await session.call_tool(
                "run_geometry_qa", {"project_id": pid, "iteration": "v002"}
            )
            assert not qa_v2_res.isError
            assert qa_v2_res.structuredContent is not None
            assert qa_v2_res.structuredContent["ok"] is True

            rp_v2_res = await session.call_tool(
                "generate_render_pack",
                {"project_id": pid, "iteration": "v002", "backend": "auto"},
            )
            assert not rp_v2_res.isError, rp_v2_res.content
            assert rp_v2_res.structuredContent is not None
            rp_v2_hashes = rp_v2_res.structuredContent["render_sha256"]
            v2_renders_dir = v2_dir / IterationFiles.RENDERS_DIR
            for sheet_name in RENDER_SHEET_NAMES:
                sheet_file = v2_renders_dir / sheet_name
                _verify_png_non_blank(sheet_file, expected_size=(1600, 1000))
                assert sha256_file(sheet_file) == rp_v2_hashes[sheet_name]
                # Copy v002 diagnostic render sheets into screenshot_dir for visual audit
                shutil.copy2(sheet_file, screenshot_dir / f"e2e_{sheet_name}")

            v2_plate = _build_desk_clip_gcode_3mf(v2_dir / IterationFiles.PLATE_GCODE_3MF)
            v2_model_sha = sha256_file(v2_dir / IterationFiles.MODEL_3MF)
            v2_slice = parse_sliced_3mf(v2_plate, model_sha256=v2_model_sha)
            assert isinstance(v2_slice, SlicerQAReport)
            assert v2_slice.ok is True and v2_slice.status == "pass"
            v2_slice = v2_slice.model_copy(
                update={"plate_path": str(v2_plate.relative_to(proj_dir))}
            )
            v2_slice_path = v2_dir / IterationFiles.QA_SLICE
            v2_slice_path.write_text(v2_slice.model_dump_json(indent=2) + "\n", encoding="utf-8")

            dec2_res = await session.call_tool(
                "log_decision",
                {
                    "project_id": pid,
                    "iteration": "v002",
                    "category": "tolerance",
                    "title": "Widen dual cable slots to 7.2 mm + 0.28 mm PLA sliding clearance",
                    "rationale": (
                        "Accommodates braided 60W/100W USB-C power cords per feedback pin #1 "
                        "while maintaining >=6.6 mm structural webs between cradles."
                    ),
                    "focus": {
                        "position_cad_mm": [48.0, 48.0, 38.0],
                        "target_cad_mm": [0.0, 14.0, 11.0],
                        "overlay": "none",
                    },
                },
            )
            assert not dec2_res.isError

            v2_rev = await session.call_tool(
                "log_critic_review",
                {
                    "project_id": pid,
                    "iteration": "v002",
                    "verdict": "PASS",
                    "summary": (
                        "v002 widened 7.2 mm cable cradles verified clean across all 4 sheets."
                    ),
                    "blind_read_description": (
                        "38.4x48.4x22 mm white PLA C-clamp desk clip with two wider braided-cable "
                        "cradles, 45-deg bottom chamfer, and 4.0 mm spine anchor hole."
                    ),
                    "evidence": {
                        "model_sha256": v2_model_sha,
                        "qa_geometry_sha256": sha256_file(v2_dir / IterationFiles.QA_GEOMETRY),
                        "qa_slice_sha256": sha256_file(v2_slice_path),
                        "plate_sha256": sha256_file(v2_plate),
                        "render_sha256": rp_v2_hashes,
                    },
                },
            )
            assert not v2_rev.isError, v2_rev.content

            # -----------------------------------------------------------------
            # STEP 9: stage_print_job -> MockP2SAdapter Physical Safety Gates
            # -----------------------------------------------------------------
            stage_res = await session.call_tool(
                "stage_print_job", {"project_id": pid, "iteration": "v002"}
            )
            assert not stage_res.isError, stage_res.content
            assert stage_res.structuredContent is not None
            ticket_dict = stage_res.structuredContent["ticket"]
            print_id = str(ticket_dict["ticket_id"])
            assert print_id == "p001"
            staged_json_path = (
                proj_dir / ProjectFiles.PRINTS_DIR / print_id / PrintFiles.STAGED_JSON
            )
            assert staged_json_path.is_file()
            staged_ticket = StagedPrintTicket.model_validate_json(
                staged_json_path.read_text(encoding="utf-8")
            )
            assert staged_ticket.plate_sha256 == sha256_file(v2_plate)
            assert "15 m²" in staged_ticket.air_quality_advisory
            assert adapter.get_telemetry().state is PrinterRunState.IDLE

            full_ack = {
                "bed_clear_confirmed": True,
                "plate_clean_and_correct": True,
                "material_and_ventilation_ok": True,
                "nozzle_and_preview_verified": True,
            }

            # Tamper 1 byte in plate.gcode.3mf -> app_start_print MUST REJECT (SHA-256 mismatch)
            original_plate_bytes = v2_plate.read_bytes()
            tampered_bytes = bytearray(original_plate_bytes)
            tampered_bytes[-1] ^= 0x01
            v2_plate.write_bytes(bytes(tampered_bytes))

            tamper_res = await session.call_tool(
                "app_start_print",
                {"project_id": pid, "print_id": print_id, "checklist_ack": full_ack},
            )
            assert tamper_res.isError
            assert tamper_res.structuredContent is not None
            assert tamper_res.structuredContent["allowed"] is False
            assert any("SHA-256" in r for r in tamper_res.structuredContent["reasons"])
            assert adapter.get_telemetry().state is PrinterRunState.IDLE

            # Restore untampered plate -> app_start_print SUCCEEDS with full 4-box checklist
            v2_plate.write_bytes(original_plate_bytes)
            start_res = await session.call_tool(
                "app_start_print",
                {"project_id": pid, "print_id": print_id, "checklist_ack": full_ack},
            )
            assert not start_res.isError, start_res.content
            assert start_res.structuredContent is not None
            assert start_res.structuredContent["allowed"] is True
            assert start_res.structuredContent["started"] is True
            assert adapter.get_telemetry().state is PrinterRunState.RUNNING

            # Reset mock printer to IDLE -> test AMS 2 Pro >48 C PLA-melt hardware interlocks
            adapter.set_state(PrinterRunState.IDLE)

            # 65 C HARD BLOCKS while PLA Basic spools are loaded in AMS slots 1-3
            dry_block_pla = await session.call_tool(
                "app_start_ams_drying",
                {
                    "temp_c": 65.0,
                    "duration_h": 8.0,
                    "human_pla_removed_confirmed": True,
                    "project_id": pid,
                },
            )
            assert dry_block_pla.isError
            assert dry_block_pla.structuredContent is not None
            assert dry_block_pla.structuredContent["allowed"] is False
            assert any("PLA" in r for r in dry_block_pla.structuredContent["reasons"])

            # 45 C PLA-safe drying SUCCEEDS on IDLE
            dry_ok_45 = await session.call_tool(
                "app_start_ams_drying",
                {"temp_c": 45.0, "duration_h": 4.0, "project_id": pid},
            )
            assert not dry_ok_45.isError, dry_ok_45.content
            assert dry_ok_45.structuredContent is not None
            assert dry_ok_45.structuredContent["allowed"] is True
            assert dry_ok_45.structuredContent["started"] is True
            assert adapter.get_telemetry().ams_temp_c == pytest.approx(45.0)

            # Remove all PLA spools: 65 C still HARD BLOCKS if human_pla_removed_confirmed=False
            adapter.stop_ams_drying()
            adapter.remove_pla_spools()
            dry_block_unconfirmed = await session.call_tool(
                "app_start_ams_drying",
                {
                    "temp_c": 65.0,
                    "duration_h": 8.0,
                    "human_pla_removed_confirmed": False,
                    "project_id": pid,
                },
            )
            assert dry_block_unconfirmed.isError
            assert dry_block_unconfirmed.structuredContent is not None
            assert dry_block_unconfirmed.structuredContent["allowed"] is False
            assert any(
                "human_pla_removed_confirmed" in r
                for r in dry_block_unconfirmed.structuredContent["reasons"]
            )

            # 65 C SUCCEEDS only when all PLA removed AND human_pla_removed_confirmed=True
            dry_ok_65 = await session.call_tool(
                "app_start_ams_drying",
                {
                    "temp_c": 65.0,
                    "duration_h": 8.0,
                    "human_pla_removed_confirmed": True,
                    "project_id": pid,
                },
            )
            assert not dry_ok_65.isError, dry_ok_65.content
            assert dry_ok_65.structuredContent is not None
            assert dry_ok_65.structuredContent["allowed"] is True
            assert dry_ok_65.structuredContent["started"] is True
            assert adapter.get_telemetry().ams_temp_c == pytest.approx(65.0)

            # -----------------------------------------------------------------
            # STEP 10: Real Playwright E2E on Built studio/dist/index.html
            # -----------------------------------------------------------------
            # Restore realistic workshop telemetry (IDLE + cooled temps + 3x PLA + 1x PETG-CF)
            adapter.stop_ams_drying()
            adapter.set_state(PrinterRunState.IDLE)
            adapter.set_temperatures(nozzle_temp_c=32.0, bed_temp_c=26.0)
            adapter.set_ams_trays(default_p2s_ams_trays())
            stage_p2 = await session.call_tool(
                "stage_print_job", {"project_id": pid, "iteration": "v002"}
            )
            assert not stage_p2.isError
            snap_res = await session.call_tool(
                "app_capture_bed_snapshot", {"project_id": pid, "print_id": "p002"}
            )
            assert not snap_res.isError

            node_bin = shutil.which("node")
            assert node_bin is not None, "Node.js is required for Playwright 3D Studio verification"
            assert (STUDIO_DIR / "node_modules" / "playwright").exists(), (
                "Playwright must be installed in studio/node_modules"
            )

            studio_url = (
                f"{server.asset_server.base_url}/studio?project={pid}&iteration=v002"
            )
            pw_env = dict(os.environ)
            pw_env["E2E_STUDIO_URL"] = studio_url
            pw_env["E2E_OUT_DIR"] = str(screenshot_dir)
            pw_env["E2E_DECISION_ID"] = "D-001"

            pw_proc = subprocess.run(
                [node_bin, "--input-type=module", "-e", _PLAYWRIGHT_E2E_SCRIPT],
                cwd=str(STUDIO_DIR),
                env=pw_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=90,
                check=False,
            )
            assert pw_proc.returncode == 0, (
                f"Playwright 3D Studio E2E failed (rc={pw_proc.returncode}):\n"
                f"STDOUT:\n{pw_proc.stdout}\nSTDERR:\n{pw_proc.stderr}"
            )
            pw_lines = [ln.strip() for ln in pw_proc.stdout.splitlines() if ln.strip()]
            pw_summary = json.loads(pw_lines[-1])
            assert pw_summary["ok"] is True, pw_summary
            assert pw_summary["consoleErrors"] == []
            assert pw_summary["pageErrors"] == []
            assert pw_summary["webglErrors"] == []
            assert pw_summary["externalRequests"] == []
            assert pw_summary["plateActive"] is True
            assert pw_summary["startPrintDisabledInitially"] is True
            assert pw_summary["dryDisabledNoConfirm"] is True
            assert pw_summary["dryDisabledWithPlaLoaded"] is True
            assert "M620 swaps: 2" in pw_summary["gcodeHudText"]
            assert "PLA" in pw_summary["blockReasonText"]

            for shot_name in (
                "e2e_studio_overview.png",
                "e2e_studio_overhang.png",
                "e2e_studio_diff.png",
                "e2e_studio_gcode.png",
                "e2e_studio_preflight.png",
            ):
                _verify_png_non_blank(
                    screenshot_dir / shot_name,
                    expected_size=(1280, 800),
                    min_bytes=15_000,
                )

            # -----------------------------------------------------------------
            # STEP 11: P6 retro_harvest with caliper measurements (no workshop auto-mutation)
            # -----------------------------------------------------------------
            ws_dir = repo_root / "workshop"
            ws_hashes_before = {
                p.name: sha256_file(p) for p in sorted(ws_dir.iterdir()) if p.is_file()
            }

            pm_dir = proj_dir / ProjectFiles.PRINTS_DIR / print_id / PrintFiles.POSTMORTEM_DIR
            pm_dir.mkdir(parents=True, exist_ok=True)
            postmortem = PrintPostmortemRecord(
                print_id=print_id,
                iteration="v002",
                material_id=MaterialId.PLA_BASIC,
                outcome="success",
                defects=[],
                measurements=[
                    PostmortemMeasurement(
                        feature="spine_anchor_hole_4mm",
                        expected_mm=4.0,
                        measured_mm=3.85,
                        fit_class=FitClass.SNUG,
                        fit_result="too_tight",
                    ),
                    PostmortemMeasurement(
                        feature="desk_25mm_jaw_gap",
                        expected_mm=25.36,
                        measured_mm=25.34,
                        fit_class=FitClass.SNUG,
                        fit_result="perfect",
                    ),
                ],
                notes=(
                    "Clip snaps onto 25 mm desk cleanly and braided USB-C cords seat smoothly, "
                    "but nominal 4.0 mm spine anchor hole measured 3.85 mm (0.15 mm undersize)."
                ),
            )
            (pm_dir / "postmortem_01.json").write_text(
                postmortem.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )

            retro = harvest_retro(proj_dir, repo_root=repo_root, verified_date="2026-12-09")
            assert retro.project_id == pid
            assert retro.postmortems_analyzed == 1
            assert retro.recurring_defects.get("fit_too_tight", 0) >= 1

            # Verify structured calibration patch proposal for PLA Basic snug clearance
            snug_patches = [
                p
                for p in retro.calibration_proposals
                if p.material_id == MaterialId.PLA_BASIC and p.fit_class is FitClass.SNUG
            ]
            assert len(snug_patches) == 1
            patch = snug_patches[0]
            assert patch.field_path == "materials.pla_basic.clearances.snug_mm"
            assert patch.current_value_mm == pytest.approx(0.18)
            assert patch.proposed_value_mm > patch.current_value_mm
            assert patch.delta_mm > 0.0
            assert "xy_hole_compensation_mm=0.0" in patch.rationale

            # Verify ACE playbook update proposal targeting [CAL-04]
            assert any(prop.rule_id == "CAL-04" for prop in retro.ace_proposals)
            assert "materials.pla_basic.clearances.snug_mm" in retro.summary_markdown

            # Verify workshop/ was NEVER auto-mutated (human-gated invariant!)
            ws_hashes_after = {
                p.name: sha256_file(p) for p in sorted(ws_dir.iterdir()) if p.is_file()
            }
            assert ws_hashes_after == ws_hashes_before

            # Final ledger integrity check across full lifecycle
            ledger_events = {e.event_type for e in read_ledger(proj_dir)}
            for expected_evt in (
                "project_created",
                "cad_built",
                "geometry_qa",
                "render_pack",
                "slicer_qa",
                "decision_logged",
                "critic_review",
                "feedback_pin",
                "iteration_locked",
                "print_staged",
                "print_blocked",
                "print_started",
                "ams_dry_blocked",
                "ams_dry_started",
            ):
                assert expected_evt in ledger_events, f"Missing lifecycle event: {expected_evt}"

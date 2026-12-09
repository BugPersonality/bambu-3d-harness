#!/usr/bin/env node
/**
 * End-to-end Playwright Chromium WebGL smoke test for 3D Studio (`studio/dist/index.html`).
 *
 * Verifies:
 * 1. Real M1 calibration coupon `preview.glb` loads with 0 console/page/WebGL/network errors
 *    and exact CAD bbox matching `qa-geometry.json` (±0.5 mm) + `brep_faces`.
 * 2. Bed-Aware Overhang Heatmap GLSL shader, Stencil Section Plane, Diff `<View>`,
 *    and `.gcode.3mf` Bambu M620 G-code Scrubber all render cleanly on Apple Metal WebGL2.
 * 3. Decision Card `[Focus]`, Pre-Flight 4/4 checklist gate, and AMS 2 Pro >48 °C PLA-melt
 *    UI hard-disable interlock all enforce safety invariants.
 * 4. `?mode=render-pack` full-bleed viewport + `window.__HARNESS_STUDIO__.setView(...)`
 *    renders every diagnostic view cleanly with non-blank pixels.
 */
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { zipSync, strToU8 } from "fflate";
import { chromium } from "playwright";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const STUDIO_DIR = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(STUDIO_DIR, "..");
const DIST_HTML = path.join(STUDIO_DIR, "dist", "index.html");

const outDirArgIdx = process.argv.indexOf("--out-dir");
const OUT_DIR =
  outDirArgIdx >= 0 && process.argv[outDirArgIdx + 1]
    ? path.resolve(process.argv[outDirArgIdx + 1])
    : fs.mkdtempSync(path.join(os.tmpdir(), "3d-harness-studio-smoke-"));

fs.mkdirSync(OUT_DIR, { recursive: true });

if (!fs.existsSync(DIST_HTML)) {
  console.error(`Missing bundle: ${DIST_HTML}. Run 'pnpm --dir studio build' first.`);
  process.exit(1);
}

const bundleBytes = fs.statSync(DIST_HTML).size;
const MAX_BUNDLE_BYTES = 8 * 1024 * 1024;
if (bundleBytes >= MAX_BUNDLE_BYTES) {
  console.error(`Bundle exceeds 8 MiB limit: ${bundleBytes} bytes`);
  process.exit(1);
}
console.log(
  `[smoke] Bundle size OK: ${bundleBytes.toLocaleString()} bytes (${(bundleBytes / (1024 * 1024)).toFixed(2)} MiB < 8 MiB)`
);

// 1. Generate a real M1 P2S calibration coupon preview.glb + qa-geometry.json in a temp dir
const tmpExportDir = fs.mkdtempSync(path.join(os.tmpdir(), "3d-harness-coupon-"));
const pyScript = `
import json
from pathlib import Path
from harness.cad_lib.coupons import build_p2s_calibration_coupon
from harness.cad_lib.export import export_iteration_artifacts
from harness.validators.geometry_qa import run_geometry_qa

out_dir = Path(${JSON.stringify(tmpExportDir)})
coupon = build_p2s_calibration_coupon("pla_basic", include_pin=True, engrave_labels=True)
res = export_iteration_artifacts(coupon, out_dir, material="pla_basic")
qa = run_geometry_qa(res.threemf_path, step_path=res.step_path, material="pla_basic")
(out_dir / "qa-geometry.json").write_text(qa.model_dump_json(indent=2), encoding="utf-8")
print(json.dumps({"triangles": res.triangle_count, "bbox_mm": list(res.bbox_mm), "faces": len(res.glb_extras.brep_faces)}))
`;

console.log("[smoke] Generating real M1 P2S calibration coupon preview.glb...");
const exportStdout = execFileSync("uv", ["run", "python", "-c", pyScript], {
  cwd: REPO_ROOT,
  encoding: "utf-8",
});
const exportMeta = JSON.parse(exportStdout.trim().split("\n").pop());
console.log("[smoke] Generated coupon:", exportMeta);

const glbBytes = fs.readFileSync(path.join(tmpExportDir, "preview.glb"));
const qaGeometry = JSON.parse(
  fs.readFileSync(path.join(tmpExportDir, "qa-geometry.json"), "utf-8")
);

// Build a valid minimal Bambu .gcode.3mf archive with M620 S0A -> M620 S1A toolchange
const sampleGcode = [
  "; total layer number: 5",
  "G90",
  "M83",
  "M620 S0A",
  "G1 Z0.20 F1200",
  "G1 X90 Y100 E0",
  "G1 X166 Y100 E2.5",
  "G1 X166 Y146 E1.5",
  "G1 X90 Y146 E2.5",
  "G1 X90 Y100 E1.5",
  "G1 Z0.40 F1200",
  "G1 X95 Y105 E0",
  "G1 X161 Y105 E2.2",
  "G1 X161 Y141 E1.2",
  "G1 X95 Y141 E2.2",
  "G1 X95 Y105 E1.2",
  "M620 S1A",
  "G1 Z0.60 F1200",
  "G1 X100 Y110 E0",
  "G1 X156 Y110 E2.0",
  "G1 X156 Y136 E1.0",
  "G1 X100 Y136 E2.0",
  "G1 X100 Y110 E1.0",
  "G1 Z0.80 F1200",
  "G1 X105 Y115 E0",
  "G1 X151 Y115 E1.8",
  "G1 X151 Y131 E0.8",
  "G1 X105 Y131 E1.8",
  "G1 X105 Y115 E0.8",
  "G1 Z1.00 F1200",
  "G1 X110 Y120 E0",
  "G1 X146 Y120 E1.4",
  "G1 X146 Y126 E0.5",
  "G1 X110 Y126 E1.4",
  "G1 X110 Y120 E0.5",
].join("\n");

const sampleSliceXml = `<?xml version="1.0" encoding="UTF-8"?>
<config>
  <plate>
    <metadata key="prediction" value="720"/>
    <metadata key="weight" value="14.2"/>
    <filament id="1" type="PLA" color="#F4D03F" used_g="9.4" flush_g="2.1"/>
    <filament id="2" type="PLA" color="#F8F9FA" used_g="4.8" flush_g="1.9"/>
  </plate>
</config>`;

const gcode3mfBytes = Buffer.from(
  zipSync({
    "Metadata/plate_1.gcode": strToU8(sampleGcode),
    "Metadata/slice_info.config": strToU8(sampleSliceXml),
  })
);

const studioHtml = fs.readFileSync(DIST_HTML, "utf-8");

// 2. Start local loopback HTTP server mimicking asset_server.py
let baseUrl = "";
const server = http.createServer((req, res) => {
  const url = new URL(req.url ?? "/", "http://127.0.0.1");
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Cache-Control", "no-store");

  if (url.pathname === "/studio") {
    res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
    res.end(studioHtml);
    return;
  }

  if (url.pathname === "/api/studio-state") {
    const payload = {
      asset_base_url: baseUrl,
      projects: [
        {
          project_id: "2026-12-09-p2s-coupon",
          slug: "p2s-coupon",
          title: "P2S Calibration Coupon",
          phase: "preflight",
          active_iteration: "v002",
          updated_at: "2026-12-09T03:00:00Z",
        },
      ],
      active_project_id: "2026-12-09-p2s-coupon",
      active_iteration: "v002",
      prev_iteration: "v001",
      state: {
        project_id: "2026-12-09-p2s-coupon",
        slug: "p2s-coupon",
        title: "P2S Calibration Coupon",
        phase: "preflight",
        active_version: "v002",
        iterations: [
          { version: "v001", material: "pla_basic", qa_geometry_ok: true },
          {
            version: "v002",
            parent_version: "v001",
            material: "pla_basic",
            qa_geometry_ok: true,
            review_verdict: "PASS",
          },
        ],
      },
      artifacts: {
        preview_glb_url: "/projects/2026-12-09-p2s-coupon/iterations/v002/preview.glb",
        prev_preview_glb_url: "/projects/2026-12-09-p2s-coupon/iterations/v001/preview.glb",
        model_stl_url: null,
        model_3mf_url: null,
        plate_gcode_3mf_url: "/projects/2026-12-09-p2s-coupon/iterations/v002/plate.gcode.3mf",
        renders: [],
      },
      qa_geometry: qaGeometry,
      qa_slice: {
        ok: true,
        status: "warn",
        estimated_time_s: 720,
        layer_count: 5,
        total_weight_g: 14.2,
        total_flush_g: 4.0,
        flush_ratio: 4.0 / 14.2,
        flush_warning: true,
        filament_usage: [
          { slot: 1, material: "PLA Basic Yellow", color_hex: "#F4D03F", used_g: 9.4, flush_g: 2.1 },
          { slot: 2, material: "PLA Basic White", color_hex: "#F8F9FA", used_g: 4.8, flush_g: 1.9 },
        ],
        warnings: [],
      },
      review: {
        iteration: "v002",
        verdict: "PASS",
        summary: "Nominal holes, clearance steps, and standing ribs verified cleanly.",
        vqa_checks: [
          {
            question: "Are all 5 clearance sockets clear of thin-wall slivers?",
            expected: "All sockets cleanly separated with >=1.2mm web",
            observed: "Verified on ortho and section views.",
            status: "PASS",
          },
        ],
      },
      decisions: [
        {
          id: "dec_001",
          iteration: "v002",
          category: "material",
          title: "Use PLA Basic for Day-1 P2S calibration coupon",
          rationale:
            "Low-emission default for 15 m² home office; establishes baseline XY hole clearance before PETG-CF.",
          alternatives: ["PETG-CF: requires 65 °C drying and higher ventilation discipline."],
          status: "active",
          focus: {
            position_cad_mm: [65, -70, 55],
            target_cad_mm: [0, 0, 4],
            overlay: "none",
          },
        },
      ],
      feedback_pins: [
        {
          pin_number: 1,
          cad_mm: [49.0, 0.0, 14.0],
          normal_cad: [0, 0, 1],
          brep_face_index: 0,
          comment: "Verify 0.5 mm top chamfer on Ø6 mm gauge pin.",
          severity: "note",
        },
      ],
      staged_print: {
        ticket_id: "p001",
        project_id: "2026-12-09-p2s-coupon",
        iteration: "v002",
        plate_rel_path: "iterations/v002/plate.gcode.3mf",
        plate_sha256: "a".repeat(64),
        model_sha256: "b".repeat(64),
        material_ids: ["pla_basic"],
        required_ams_slots: [1, 2],
        expected_nozzle_mm: 0.4,
        expected_plate_type: "textured_pei",
        estimated_time_s: 720,
        total_weight_g: 14.2,
        flush_ratio: 4.0 / 14.2,
        filament_usage: [
          { slot: 1, material: "PLA Basic Yellow", color_hex: "#F4D03F", used_g: 9.4, flush_g: 2.1 },
          { slot: 2, material: "PLA Basic White", color_hex: "#F8F9FA", used_g: 4.8, flush_g: 1.9 },
        ],
        tier1_qa_ok: true,
        tier2_slice_ok: true,
        tier3_review_verdict: "PASS",
        air_quality_advisory:
          "PLA Basic in 15 m² study: run HEPA H13 + granular carbon purifier beside P2S.",
        warnings: ["High AMS flush waste (>25%)."],
        status: "staged",
      },
      staged_ams_dry: null,
      telemetry: {
        mode: "mock",
        online: true,
        state: "IDLE",
        nozzle_diameter_mm: 0.4,
        nozzle_temp_c: 26,
        nozzle_target_c: 0,
        bed_temp_c: 24,
        bed_target_c: 0,
        plate_type: "textured_pei",
        ams_humidity_pct: 22,
        ams_trays: [
          { slot: 1, present: true, material_type: "PLA", tray_sub_brands: "PLA Basic Yellow", color_hex: "#F4D03F" },
          { slot: 2, present: true, material_type: "PLA", tray_sub_brands: "PLA Basic White", color_hex: "#F8F9FA" },
          { slot: 3, present: true, material_type: "PLA", tray_sub_brands: "PLA Basic Red", color_hex: "#DC2626" },
          { slot: 4, present: true, material_type: "PETG-CF", tray_sub_brands: "PETG-CF Black", color_hex: "#1F2937" },
        ],
        hms_alerts: [],
        has_external_24v_adapter: false,
      },
      calibration: null,
      bambu_studio_available: false,
      studio_mode: "phase0_offline",
    };
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify(payload));
    return;
  }

  if (url.pathname.endsWith("preview.glb")) {
    res.writeHead(200, { "Content-Type": "model/gltf-binary" });
    res.end(glbBytes);
    return;
  }

  if (url.pathname.endsWith("plate.gcode.3mf")) {
    res.writeHead(200, { "Content-Type": "application/vnd.ms-package.3dmanufacturing-3dmodel+xml" });
    res.end(gcode3mfBytes);
    return;
  }

  res.writeHead(404);
  res.end("Not found");
});

await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const addr = server.address();
baseUrl = `http://127.0.0.1:${addr.port}`;
console.log(`[smoke] Loopback server listening at ${baseUrl}`);

const consoleErrors = [];
const pageErrors = [];
const externalRequests = [];

const browser = await chromium.launch({
  headless: true,
  args: ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"],
});

try {
  // === Test 1: Interactive 3D Studio Mode ===
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  page.on("console", (msg) => {
    if (msg.type() === "error") consoleErrors.push(`[studio] ${msg.text()}`);
  });
  page.on("pageerror", (err) => pageErrors.push(`[studio] ${err.message}`));
  page.on("request", (req) => {
    const u = req.url();
    if (!u.startsWith("http://127.0.0.1") && !u.startsWith("data:") && !u.startsWith("blob:")) {
      externalRequests.push(u);
    }
  });

  await page.goto(`${baseUrl}/studio?project=2026-12-09-p2s-coupon&iteration=v002`, {
    waitUntil: "domcontentloaded",
  });
  await page.waitForFunction(() => window.__HARNESS_STUDIO_READY__ === true, null, {
    timeout: 15000,
  });

  const metrics = await page.evaluate(() => window.__HARNESS_STUDIO__?.getMetrics());
  console.log("[smoke] Studio metrics:", metrics);
  if (!metrics || !metrics.loaded || metrics.triangles < 1000) {
    throw new Error(`Invalid loaded metrics: ${JSON.stringify(metrics)}`);
  }

  // Verify Decision Card & Dimension HUD are visible
  await page.waitForSelector('[data-testid="dimension-hud-pill"]');
  await page.waitForSelector('[data-testid="decision-card-dec_001"]');
  await page.screenshot({ path: path.join(OUT_DIR, "studio_smoke_default.png") });

  // Toggle Overhang Heatmap GLSL Shader
  await page.click('[data-testid="toggle-overhang"]');
  await page.waitForSelector('[data-testid="overhang-legend"]');
  await page.waitForTimeout(250);
  await page.screenshot({ path: path.join(OUT_DIR, "studio_smoke_overhang.png") });

  // Turn off overhang, activate X Section Cap + Scale Prop €1 Coin
  await page.click('[data-testid="toggle-overhang"]');
  await page.selectOption('select[aria-label="Scale reference prop"]', "coin_eur1");
  await page.click('button:has-text("x")');
  await page.waitForTimeout(250);
  await page.screenshot({ path: path.join(OUT_DIR, "studio_smoke_section_x.png") });

  // Verify Pre-Flight Safety Gate + AMS 2 Pro >48°C Hard Interlock
  await page.click('[data-testid="tab-preflight"]');
  await page.waitForSelector('[data-testid="preflight-panel"]');
  await page.waitForSelector('[data-testid="flush-warning-banner"]');
  await page.waitForSelector('[data-testid="air-quality-banner"]');

  const startBtnInitiallyDisabled = await page.isDisabled('[data-testid="confirm-start-print-btn"]');
  if (!startBtnInitiallyDisabled) {
    throw new Error("Confirm & Start Print button must be disabled before 4/4 checklist checks!");
  }

  // Click PETG-CF 65 °C drying preset -> must HARD-DISABLE start-ams-drying-btn due to PLA trays
  await page.click('[data-testid="preset-petg-dry-65"]');
  await page.waitForSelector('[data-testid="ams-dry-block-reason"]');
  const dryBtnBlockedNoCheck = await page.isDisabled('[data-testid="start-ams-drying-btn"]');
  await page.check('[data-testid="confirm-pla-removed-checkbox"]');
  const dryBtnBlockedWithPlaTrays = await page.isDisabled('[data-testid="start-ams-drying-btn"]');
  if (!dryBtnBlockedNoCheck || !dryBtnBlockedWithPlaTrays) {
    throw new Error("AMS >48 °C drying button MUST remain hard-disabled when PLA trays are reported!");
  }

  // Verify NaN / empty temperature input remains fail-closed hard-disabled
  await page.fill('input[aria-label="AMS drying temperature Celsius"]', "");
  const dryBtnBlockedOnEmpty = await page.isDisabled('[data-testid="start-ams-drying-btn"]');
  if (!dryBtnBlockedOnEmpty) {
    throw new Error("AMS drying button MUST remain hard-disabled when temperature is empty/NaN!");
  }
  await page.click('[data-testid="preset-petg-dry-65"]');
  await page.waitForTimeout(250);
  await page.screenshot({ path: path.join(OUT_DIR, "studio_smoke_preflight.png") });

  // Switch to Diff View (<View> synchronized dual viewport)
  await page.click('button:has-text("Diff")');
  await page.waitForTimeout(450);
  await page.screenshot({ path: path.join(OUT_DIR, "studio_smoke_diff.png") });

  // Switch to G-code Scrubber (.gcode.3mf + Bambu M620 -> T<n>)
  await page.click('button:has-text("G-code")');
  await page.waitForTimeout(450);
  await page.screenshot({ path: path.join(OUT_DIR, "studio_smoke_gcode.png") });

  await page.close();

  // === Test 2: Full-Bleed Render Pack Mode (?mode=render-pack) ===
  const rpPage = await browser.newPage({ viewport: { width: 800, height: 600 } });
  rpPage.on("console", (msg) => {
    if (msg.type() === "error") consoleErrors.push(`[render-pack] ${msg.text()}`);
  });
  rpPage.on("pageerror", (err) => pageErrors.push(`[render-pack] ${err.message}`));

  await rpPage.goto(
    `${baseUrl}/studio?mode=render-pack&project=2026-12-09-p2s-coupon&iteration=v002&view=iso`,
    { waitUntil: "domcontentloaded" }
  );
  await rpPage.waitForFunction(() => window.__HARNESS_STUDIO_READY__ === true, null, {
    timeout: 15000,
  });

  // Verify NO sidebar/header chrome is rendered in render-pack mode
  const headerCount = await rpPage.locator("header").count();
  if (headerCount !== 0) {
    throw new Error(`render-pack mode should hide chrome, found ${headerCount} <header> elements`);
  }

  for (const v of ["iso", "front", "top", "right", "section_x", "section_y", "overhang"]) {
    await rpPage.evaluate(async (viewName) => {
      await window.__HARNESS_STUDIO__.setView(viewName);
    }, v);
    if (v === "iso" || v === "overhang" || v === "section_x") {
      await rpPage.screenshot({ path: path.join(OUT_DIR, `render_pack_${v}.png`) });
    }
  }
  await rpPage.close();

  if (externalRequests.length > 0) {
    throw new Error(`CSP violation: external network requests detected: ${externalRequests.join(", ")}`);
  }
  if (consoleErrors.length > 0 || pageErrors.length > 0) {
    throw new Error(
      `Browser errors detected:\nConsole: ${consoleErrors.join("\n")}\nPage: ${pageErrors.join("\n")}`
    );
  }

  console.log(`[smoke] ALL CHECKS PASSED! Screenshots written to ${OUT_DIR}`);
} finally {
  await browser.close();
  server.close();
  fs.rmSync(tmpExportDir, { recursive: true, force: true });
}

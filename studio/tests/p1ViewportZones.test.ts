import test from "node:test";
import assert from "node:assert/strict";
import {
  buildRectHatchPositions,
  computeP2sZoneBoxesThreeMm,
  extractPassiveSolidFraction,
  hasQaFindingCode,
  P2S_PURGE_EXCLUSION_Y_MM,
  P2S_WRAPPING_EXCLUDE_RECT_MM,
  PASSIVE_SOLID_WARN_THRESHOLD,
  resolvePurgeExclusionYMm,
  resolveStage1TopOptPreview,
  resolveWrappingExcludeRectMm,
} from "../src/components/viewport/plateZones.ts";
import type { CalibrationProfile, StudioStatePayload } from "../src/types/studio.ts";

test("computeP2sZoneBoxesThreeMm maps cutter, front purge strip, and rear-right wrapping zone accurately", () => {
  const zones = computeP2sZoneBoxesThreeMm(null);

  assert.ok(zones.cutter);
  assert.equal(zones.cutter.x0, -128);
  assert.equal(zones.cutter.x1, -110);
  assert.equal(zones.cutter.z0, 100);
  assert.equal(zones.cutter.z1, 128);
  assert.equal(zones.cutter.width, 18);
  assert.equal(zones.cutter.depth, 28);

  // Front purge strip: bed Y in [0, 12] -> centered CAD Y in [-128, -116] -> Three Z in [116, 128]
  assert.ok(zones.purge);
  assert.equal(zones.purge.x0, -128);
  assert.equal(zones.purge.x1, 128);
  assert.equal(zones.purge.z0, 116);
  assert.equal(zones.purge.z1, 128);
  assert.equal(zones.purge.width, 256);
  assert.equal(zones.purge.depth, P2S_PURGE_EXCLUSION_Y_MM);
  assert.equal(zones.purge.centerX, 0);
  assert.equal(zones.purge.centerZ, 122);

  // Rear-right wrapping_exclude_area: bed [153..216] x [235..256]
  // Centered CAD: X in [25, 88], Y in [107, 128] -> Three X in [25, 88], Z in [-128, -107]
  assert.ok(zones.wrapping);
  assert.equal(zones.wrapping.x0, 25);
  assert.equal(zones.wrapping.x1, 88);
  assert.equal(zones.wrapping.z0, -128);
  assert.equal(zones.wrapping.z1, -107);
  assert.equal(zones.wrapping.width, 63);
  assert.equal(zones.wrapping.depth, 21);
  assert.equal(zones.wrapping.centerX, 56.5);
  assert.equal(zones.wrapping.centerZ, -117.5);
});

test("resolvePurgeExclusionYMm and resolveWrappingExcludeRectMm honor custom calibration overrides and disablement", () => {
  assert.equal(resolvePurgeExclusionYMm(null), P2S_PURGE_EXCLUSION_Y_MM);
  assert.deepEqual(resolveWrappingExcludeRectMm(null), P2S_WRAPPING_EXCLUDE_RECT_MM);

  const customCal = {
    purge_exclusion_y_mm: 15,
    wrapping_exclude_rect_mm: [140, 230, 210, 256],
  } as unknown as Partial<CalibrationProfile>;

  assert.equal(resolvePurgeExclusionYMm(customCal), 15);
  assert.deepEqual(resolveWrappingExcludeRectMm(customCal), [140, 230, 210, 256]);

  const disabledCal = {
    purge_exclusion_y_mm: 0,
    wrapping_exclude_rect_mm: null,
  } as unknown as Partial<CalibrationProfile>;
  const disabledZones = computeP2sZoneBoxesThreeMm(disabledCal);
  assert.equal(disabledZones.purge, null);
  assert.equal(disabledZones.wrapping, null);
});

test("buildRectHatchPositions generates bounded finite 3D line segments", () => {
  const zones = computeP2sZoneBoxesThreeMm(null);
  assert.ok(zones.wrapping);
  const pts = buildRectHatchPositions(zones.wrapping, 0.06, 5);
  assert.equal(pts.length % 6, 0, "Positions must consist of 3D segment pairs");
  assert.ok(pts.length >= 24, "Expected rectangle border plus diagonal hatch stripes");

  for (let i = 0; i < pts.length; i += 3) {
    const x = pts[i];
    const y = pts[i + 1];
    const z = pts[i + 2];
    assert.ok(Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z));
    assert.ok(x >= zones.wrapping.x0 - 1e-6 && x <= zones.wrapping.x1 + 1e-6);
    assert.equal(y, 0.06);
    assert.ok(z >= zones.wrapping.z0 - 1e-6 && z <= zones.wrapping.z1 + 1e-6);
  }
});

test("hasQaFindingCode detects PURGE_EXCLUSION_ZONE and WRAPPING_EXCLUSION_ZONE findings", () => {
  const qa = {
    findings: [
      {
        code: "PURGE_EXCLUSION_ZONE",
        severity: "warn" as const,
        message: "Hits front purge strip",
        location_cad_mm: null,
        metric_value: 4.0,
        threshold_value: 12.0,
        suggestion: "Shift +Y",
      },
    ],
  };
  assert.equal(hasQaFindingCode(qa, "PURGE_EXCLUSION_ZONE"), true);
  assert.equal(hasQaFindingCode(qa, "WRAPPING_EXCLUSION_ZONE"), false);
  assert.equal(hasQaFindingCode(null, "PURGE_EXCLUSION_ZONE"), false);
});

test("resolveStage1TopOptPreview resolves bc_preview.png and flags passive_solid_fraction > 30%", () => {
  const basePayload = {
    asset_base_url: "http://127.0.0.1:41234",
    active_project_id: "2026-12-10-bracket",
    active_iteration: "v001",
    artifacts: {
      preview_glb_url: null,
      prev_preview_glb_url: null,
      model_stl_url: null,
      model_3mf_url: null,
      plate_gcode_3mf_url: null,
      renders: [
        {
          name: "bc_preview.png",
          url: "/projects/2026-12-10-bracket/iterations/v001/renders/bc_preview.png",
        },
        {
          name: "topopt_preview.png",
          url: "/projects/2026-12-10-bracket/iterations/v001/renders/topopt_preview.png",
        },
      ],
      view_assets: [],
    },
    state: { metadata: {} },
    decisions: [],
  } as unknown as StudioStatePayload;

  const resolveUrl = (rel: string | null | undefined) =>
    rel ? `http://127.0.0.1:41234${rel}` : null;

  // Safe keep-in fraction (24% <= 30%)
  const safePreview = resolveStage1TopOptPreview(basePayload, resolveUrl, {
    mode: "preview",
    grid: { passive_solid_fraction: 0.24 },
  });
  assert.ok(safePreview);
  assert.equal(safePreview.primaryKind, "bc_preview");
  assert.equal(
    safePreview.primaryUrl,
    "http://127.0.0.1:41234/projects/2026-12-10-bracket/iterations/v001/renders/bc_preview.png"
  );
  assert.equal(
    safePreview.reportUrl,
    "http://127.0.0.1:41234/projects/2026-12-10-bracket/iterations/v001/topopt_report.json"
  );
  assert.equal(safePreview.passiveSolidFraction, 0.24);
  assert.equal(safePreview.passiveSolidHighWarning, false);

  // Boundary 30.0% is not warned; > 30% triggers warning badge highlight!
  const boundary = resolveStage1TopOptPreview(basePayload, resolveUrl, {
    grid: { passive_solid_fraction: PASSIVE_SOLID_WARN_THRESHOLD },
  });
  assert.equal(boundary?.passiveSolidHighWarning, false);

  const high = resolveStage1TopOptPreview(basePayload, resolveUrl, {
    grid: { passive_solid_fraction: 0.42 },
  });
  assert.equal(high?.passiveSolidFraction, 0.42);
  assert.equal(high?.passiveSolidHighWarning, true);

  // Metadata / decision fallback when topopt_report.json not yet fetched
  const payloadWithDecision = {
    ...basePayload,
    decisions: [
      {
        iteration: "v001",
        metrics: { passive_solid_fraction: 0.36 },
      },
    ],
  } as unknown as StudioStatePayload;
  assert.equal(extractPassiveSolidFraction(payloadWithDecision, null), 0.36);

  // Empty renders returns null (normal empty state)
  const emptyPayload = {
    ...basePayload,
    artifacts: { ...basePayload.artifacts, renders: [] },
  } as unknown as StudioStatePayload;
  assert.equal(resolveStage1TopOptPreview(emptyPayload, resolveUrl), null);
});

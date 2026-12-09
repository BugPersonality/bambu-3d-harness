import test from "node:test";
import assert from "node:assert/strict";
import * as THREE from "three";
import { createOverhangShaderMaterial } from "../src/components/viewport/OverhangMaterial.ts";
import {
  applySectionToPlane,
  cadToThreeMm,
  computePresetCameraPose,
  computeSectionPlaneCoeffs,
  findBrepFaceByTriangle,
  formatDuration,
  formatMm,
  normalThreeToCad,
  OVERHANG_HIGH_RISK_AREA_MM2,
  OVERHANG_WARN_AREA_MM2,
  P2S_BUILD_VOLUME_MM,
  P2S_CUTTER_EXCLUSION_MM,
  P2S_SAFE_AMS_ENVELOPE_MM,
  resolveBuildVolumeMm,
  resolveCutterExclusionMm,
  resolveModelTransform,
  resolveOverhangThresholdsDeg,
  resolveSafeAmsEnvelopeMm,
  threeToCadMm,
  verifyBboxAgainstQa,
} from "../src/lib/coords.ts";

test("cadToThreeMm and threeToCadMm round-trip accurately", () => {
  const cad: [number, number, number] = [12.5, -34.2, 18.75];
  const three = cadToThreeMm(cad);
  assert.deepEqual(three, [12.5, 18.75, 34.2]);
  assert.deepEqual(threeToCadMm(three), cad);
  assert.deepEqual(threeToCadMm(new THREE.Vector3(...three)), cad);
});

test("normalThreeToCad maps Y-up normals to Z-up unit vectors with safe zero fallback", () => {
  const up = normalThreeToCad([0, 2, 0]);
  assert.deepEqual(up, [0, 0, 1]);

  const front = normalThreeToCad(new THREE.Vector3(0, 0, -5));
  assert.deepEqual(front, [0, 1, 0]);

  assert.deepEqual(normalThreeToCad([0, 0, 0]), [0, 0, 1]);
});

test("resolveModelTransform selects correct scale and rotation per format and extras", () => {
  assert.deepEqual(resolveModelTransform("glb", null), { scale: 1000, rotation: [0, 0, 0] });
  assert.deepEqual(
    resolveModelTransform("glb", { harness_up_axis: "Z", harness_units: "mm" }),
    { scale: 1, rotation: [-Math.PI / 2, 0, 0] }
  );
  assert.deepEqual(resolveModelTransform("stl", null), { scale: 1, rotation: [-Math.PI / 2, 0, 0] });
  assert.deepEqual(resolveModelTransform("3mf", null), { scale: 1, rotation: [-Math.PI / 2, 0, 0] });
});

test("verifyBboxAgainstQa passes within ±0.5 mm and flags drift beyond tolerance", () => {
  const qa = {
    ok: true,
    status: "pass" as const,
    material: "pla_basic",
    bbox_mm: [40, 30, 20] as [number, number, number],
    volume_cm3: 10,
    triangle_count: 100,
  };
  assert.equal(verifyBboxAgainstQa([40.3, 29.6, 20.4], qa, null), null);

  const warn = verifyBboxAgainstQa([41.2, 30, 20], qa, null);
  assert.ok(warn && warn.includes("BBox mismatch vs QA"));

  // Falls back to extras.source_bbox_mm when qa_geometry is absent
  assert.equal(
    verifyBboxAgainstQa([40, 30, 20], null, { source_bbox_mm: [40, 30, 20] }),
    null
  );
  assert.ok(verifyBboxAgainstQa([45, 30, 20], null, { source_bbox_mm: [40, 30, 20] }));

  // Non-finite rendered or expected bbox values MUST return a mismatch warning (never silently pass)
  assert.match(verifyBboxAgainstQa([Number.NaN, 30, 20], qa, null) ?? "", /non-finite/i);
  assert.match(verifyBboxAgainstQa([Number.POSITIVE_INFINITY, 30, 20], null, null) ?? "", /non-finite/i);
  assert.match(
    verifyBboxAgainstQa([40, 30, 20], { ...qa, bbox_mm: [40, Number.NaN, 20] }, null) ?? "",
    /non-finite/i
  );
  assert.match(
    verifyBboxAgainstQa([40, 30, 20], null, { source_bbox_mm: [40, 30, Number.NEGATIVE_INFINITY] }) ?? "",
    /non-finite/i
  );
});

test("calibration resolvers read valid overrides and fall back safely to P2S defaults", () => {
  assert.deepEqual(resolveBuildVolumeMm(null), P2S_BUILD_VOLUME_MM);
  assert.deepEqual(resolveSafeAmsEnvelopeMm(null), P2S_SAFE_AMS_ENVELOPE_MM);
  assert.deepEqual(resolveCutterExclusionMm(null), P2S_CUTTER_EXCLUSION_MM);
  assert.deepEqual(resolveOverhangThresholdsDeg("pla_basic", null), { safeDeg: 45, warnMaxDeg: 55 });
  assert.deepEqual(resolveOverhangThresholdsDeg("petg_cf", null), { safeDeg: 40, warnMaxDeg: 50 });

  // Malformed/non-finite values fall back safely
  assert.deepEqual(resolveBuildVolumeMm({ build_volume_mm: [Number.NaN, 256, 256] }), P2S_BUILD_VOLUME_MM);
  assert.deepEqual(resolveSafeAmsEnvelopeMm({ safe_ams_envelope_mm: [-1, 200, 200] }), P2S_SAFE_AMS_ENVELOPE_MM);
  assert.deepEqual(resolveCutterExclusionMm({ cutter_exclusion_zone_mm: [0, 28] }), P2S_CUTTER_EXCLUSION_MM);

  // Valid custom overrides are respected
  const customCal = {
    build_volume_mm: [300, 300, 320] as [number, number, number],
    safe_ams_envelope_mm: [280, 280, 300] as [number, number, number],
    cutter_exclusion_zone_mm: [20, 30] as [number, number],
    materials: {
      pla_basic: { overhang_safe_deg: 42, overhang_warn_max_deg: 52 },
      petg_cf: { overhang_safe_deg: 38, overhang_warn_max_deg: 48 },
    },
  };
  assert.deepEqual(resolveBuildVolumeMm(customCal), [300, 300, 320]);
  assert.deepEqual(resolveSafeAmsEnvelopeMm(customCal), [280, 280, 300]);
  assert.deepEqual(resolveCutterExclusionMm(customCal), [20, 30]);
  assert.deepEqual(resolveOverhangThresholdsDeg("pla_basic", customCal), { safeDeg: 42, warnMaxDeg: 52 });
  assert.deepEqual(resolveOverhangThresholdsDeg("petg_cf", customCal), { safeDeg: 38, warnMaxDeg: 48 });

  // Overhang area thresholds match backend geometry_checks.py
  assert.equal(OVERHANG_HIGH_RISK_AREA_MM2, 5.0);
  assert.equal(OVERHANG_WARN_AREA_MM2, 25.0);

  // Overhang shader material reads calibration thresholds and falls back to defaults
  const defaultPlaMat = createOverhangShaderMaterial({ materialId: "pla_basic" });
  assert.equal(defaultPlaMat.uniforms.uSafeDeg.value, 45);
  assert.equal(defaultPlaMat.uniforms.uWarnMaxDeg.value, 55);
  defaultPlaMat.dispose();

  const customPetgMat = createOverhangShaderMaterial({
    materialId: "petg_cf",
    calibration: customCal,
  });
  assert.equal(customPetgMat.uniforms.uSafeDeg.value, 38);
  assert.equal(customPetgMat.uniforms.uWarnMaxDeg.value, 48);
  customPetgMat.dispose();
});

test("findBrepFaceByTriangle resolves sorted and unsorted inclusive triangle ranges", () => {
  const faces = [
    {
      face_id: 0,
      first_tri: 0,
      last_tri: 9,
      geom_type: "plane",
      area_mm2: 100,
      center_cad_mm: [0, 0, 0] as [number, number, number],
      normal_cad: [0, 0, -1] as [number, number, number],
    },
    {
      face_id: 1,
      first_tri: 10,
      last_tri: 24,
      geom_type: "cylinder",
      area_mm2: 50,
      center_cad_mm: [5, 0, 5] as [number, number, number],
      normal_cad: [1, 0, 0] as [number, number, number],
    },
  ];
  assert.equal(findBrepFaceByTriangle(faces, 0)?.face_id, 0);
  assert.equal(findBrepFaceByTriangle(faces, 10)?.face_id, 1);
  assert.equal(findBrepFaceByTriangle(faces, 24)?.face_id, 1);
  assert.equal(findBrepFaceByTriangle(faces, 25), null);
  assert.equal(findBrepFaceByTriangle(faces, -1), null);
  assert.equal(findBrepFaceByTriangle(faces, null), null);
  // Linear fallback when array is unsorted
  assert.equal(findBrepFaceByTriangle([faces[1], faces[0]], 3)?.face_id, 0);
});

test("formatMm, formatDuration, and computePresetCameraPose", () => {
  assert.equal(formatMm(12.345), "12.3 mm");
  assert.equal(formatMm(12.345, 2), "12.35 mm");
  assert.equal(formatDuration(0), "—");
  assert.equal(formatDuration(Number.NaN), "—");
  assert.equal(formatDuration(900), "15m");
  assert.equal(formatDuration(5400), "1h 30m");

  const pose = computePresetCameraPose("iso", {
    centerCadMm: [0, 0, 10],
    bboxSizeCadMm: [40, 30, 20],
  });
  assert.deepEqual(pose.target, [0, 10, 0]);
  assert.ok(pose.position[0] > 0 && pose.position[1] > 10 && pose.position[2] > 0);
});

test("applySectionToPlane mutates a persistent THREE.Plane in place across slider ticks", () => {
  const plane = new THREE.Plane();
  assert.equal(computeSectionPlaneCoeffs({ axis: "none", offsetMm: 5, invert: false }), null);
  assert.equal(applySectionToPlane(plane, { axis: "none", offsetMm: 5, invert: false }), false);

  // X section normal & constant
  assert.equal(applySectionToPlane(plane, { axis: "x", offsetMm: 10, invert: false }), true);
  assert.deepEqual([plane.normal.x, plane.normal.y, plane.normal.z], [-1, 0, 0]);
  assert.equal(plane.constant, 10);

  // Dragging offset mutates the EXACT same THREE.Plane object (no re-allocation)
  const sameRef = plane;
  applySectionToPlane(plane, { axis: "x", offsetMm: -4.5, invert: true });
  assert.equal(plane, sameRef);
  assert.deepEqual([plane.normal.x, plane.normal.y, plane.normal.z], [1, 0, 0]);
  assert.equal(plane.constant, 4.5);

  // Y section maps CAD +Y -> Three -Z
  applySectionToPlane(plane, { axis: "y", offsetMm: 12, invert: false });
  assert.deepEqual([plane.normal.x, plane.normal.y, plane.normal.z], [0, 0, -1]);
  assert.equal(plane.constant, -12);

  // Z section maps CAD +Z -> Three +Y
  applySectionToPlane(plane, { axis: "z", offsetMm: 8, invert: false });
  assert.deepEqual([plane.normal.x, plane.normal.y, plane.normal.z], [0, -1, 0]);
  assert.equal(plane.constant, 8);
});

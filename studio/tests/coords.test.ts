import test from "node:test";
import assert from "node:assert/strict";
import * as THREE from "three";
import {
  applySectionToPlane,
  cadToThreeMm,
  computePresetCameraPose,
  computeSectionPlaneCoeffs,
  findBrepFaceByTriangle,
  formatDuration,
  formatMm,
  normalThreeToCad,
  resolveModelTransform,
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

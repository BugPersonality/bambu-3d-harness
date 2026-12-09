import * as THREE from "three";
import type { BRepFaceMeta, GeometryQAReport, GlbAssetExtras, Vec3 } from "../types/studio";

export const P2S_BUILD_VOLUME_MM: Vec3 = [256, 256, 256];
export const P2S_SAFE_AMS_ENVELOPE_MM: Vec3 = [245, 245, 250];
export const P2S_CUTTER_EXCLUSION_MM: [number, number] = [18, 28];
export const GLB_BBOX_TOLERANCE_MM = 0.5;
export const BED_FOOTPRINT_Y_MAX_MM = 0.15;

/**
 * CAD Z-up millimeters (x, y, z) -> Three.js Y-up millimeters (X, Y, Z) = (x, z, -y).
 * Matches `cad_to_gltf_points` in `src/harness/cad_lib/export.py` scaled by 1000.
 */
export function cadToThreeMm(cad: Vec3): Vec3 {
  return [cad[0], cad[2], -cad[1]];
}

/**
 * Three.js Y-up millimeters (X, Y, Z) -> CAD Z-up millimeters (x, y, z) = (X, -Z, Y).
 */
export function threeToCadMm(threePos: Vec3 | THREE.Vector3): Vec3 {
  if (Array.isArray(threePos)) {
    return [threePos[0], -threePos[2], threePos[1]];
  }
  return [threePos.x, -threePos.z, threePos.y];
}

/**
 * Unit normal in Three.js Y-up space (Nx, Ny, Nz) -> CAD Z-up normal (Nx, -Nz, Ny).
 */
export function normalThreeToCad(n: Vec3 | THREE.Vector3): Vec3 {
  const vec = Array.isArray(n)
    ? new THREE.Vector3(n[0], -n[2], n[1])
    : new THREE.Vector3(n.x, -n.z, n.y);
  if (vec.lengthSq() > 1e-12) {
    vec.normalize();
  } else {
    vec.set(0, 0, 1);
  }
  return [vec.x, vec.y, vec.z];
}

/**
 * Resolve uniform scale and Euler rotation for loaded geometry so it sits in
 * Three.js Y-up millimeter scene coordinates.
 */
export function resolveModelTransform(
  format: "glb" | "stl" | "3mf",
  extras: GlbAssetExtras | null
): { scale: number; rotation: Vec3 } {
  if (format === "glb") {
    const up = extras?.harness_up_axis ?? "Y";
    const units = extras?.harness_units ?? "m";
    const scale = units === "mm" ? 1 : 1000;
    const rotation: Vec3 = up === "Z" ? [-Math.PI / 2, 0, 0] : [0, 0, 0];
    return { scale, rotation };
  }
  // STL and 3MF follow CAD Z-up millimeters
  return { scale: 1, rotation: [-Math.PI / 2, 0, 0] };
}

/**
 * Compare rendered CAD bounding box dimensions against `qa_geometry.bbox_mm`
 * (or `asset.extras.source_bbox_mm`) within ±0.5 mm tolerance.
 */
export function verifyBboxAgainstQa(
  renderedBboxCadMm: Vec3,
  qaGeometry: GeometryQAReport | null | undefined,
  extras: GlbAssetExtras | null
): string | null {
  const expected = qaGeometry?.bbox_mm ?? extras?.source_bbox_mm ?? null;
  if (!expected || expected.length !== 3) {
    return null;
  }
  const diffs = [
    Math.abs(renderedBboxCadMm[0] - expected[0]),
    Math.abs(renderedBboxCadMm[1] - expected[1]),
    Math.abs(renderedBboxCadMm[2] - expected[2]),
  ];
  const maxDiff = Math.max(...diffs);
  if (maxDiff > GLB_BBOX_TOLERANCE_MM) {
    return (
      `BBox mismatch vs QA (max Δ=${maxDiff.toFixed(2)} mm > ±${GLB_BBOX_TOLERANCE_MM} mm): ` +
      `rendered ${renderedBboxCadMm.map((v) => v.toFixed(1)).join("×")} mm vs ` +
      `expected ${expected.map((v) => v.toFixed(1)).join("×")} mm`
    );
  }
  return null;
}

/**
 * Find the B-Rep face whose inclusive 0-based triangle range `[first_tri, last_tri]`
 * contains `faceIndex`. Uses binary search when faces are sorted, with linear fallback.
 */
export function findBrepFaceByTriangle(
  faces: BRepFaceMeta[],
  faceIndex: number | null | undefined
): BRepFaceMeta | null {
  if (faceIndex == null || faceIndex < 0 || faces.length === 0) {
    return null;
  }
  let lo = 0;
  let hi = faces.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const f = faces[mid];
    if (faceIndex < f.first_tri) {
      hi = mid - 1;
    } else if (faceIndex > f.last_tri) {
      lo = mid + 1;
    } else {
      return f;
    }
  }
  for (const f of faces) {
    if (faceIndex >= f.first_tri && faceIndex <= f.last_tri) {
      return f;
    }
  }
  return null;
}

export function formatMm(value: number, digits = 1): string {
  return `${value.toFixed(digits)} mm`;
}

export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return "—";
  const mins = Math.round(seconds / 60);
  const h = Math.floor(mins / 60);
  const m = mins % 60;
  return h > 0 ? `${h}h ${m}m` : `${m}m`;
}

/**
 * Check if a tray contains low-softening-point PLA/PLA+/TPU/PVA or unknown material.
 * Mirrors `print_guard.py` (`validate_ams_drying`) fail-closed safety interlock.
 */
export function isTrayPlaSensitiveOrUnknown(tray: {
  present: boolean;
  material_type?: string;
  tray_sub_brands?: string;
}): { sensitive: boolean; unknown: boolean; label: string } {
  if (!tray.present) {
    return { sensitive: false, unknown: false, label: "Empty" };
  }
  const mat = (tray.material_type ?? "").trim().toLowerCase();
  const sub = (tray.tray_sub_brands ?? "").trim().toLowerCase();
  const combined = `${mat} ${sub}`.trim();
  const unknownTokens = new Set(["", "unknown", "none", "?", "n/a", "generic", "custom", "other"]);
  if (unknownTokens.has(mat) && unknownTokens.has(sub)) {
    return { sensitive: true, unknown: true, label: "Unknown spool" };
  }
  const lowTempTokens = ["pla", "tpu", "pva", "bvoh"];
  if (lowTempTokens.some((tok) => combined.includes(tok))) {
    return {
      sensitive: true,
      unknown: false,
      label: tray.tray_sub_brands || tray.material_type || "PLA/TPU",
    };
  }
  return {
    sensitive: false,
    unknown: false,
    label: tray.tray_sub_brands || tray.material_type || "High-temp",
  };
}

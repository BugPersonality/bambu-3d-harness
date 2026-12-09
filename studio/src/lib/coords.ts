import * as THREE from "three";
import type {
  BRepFaceMeta,
  CalibrationProfile,
  GeometryQAReport,
  GlbAssetExtras,
  LoadedModelData,
  RenderPackView,
  SectionState,
  Vec3,
} from "../types/studio";

export const P2S_BUILD_VOLUME_MM: Vec3 = [256, 256, 256];
export const P2S_SAFE_AMS_ENVELOPE_MM: Vec3 = [245, 245, 250];
export const P2S_CUTTER_EXCLUSION_MM: [number, number] = [18, 28];
export const GLB_BBOX_TOLERANCE_MM = 0.5;
export const BED_FOOTPRINT_Y_MAX_MM = 0.15;
export const OVERHANG_HIGH_RISK_AREA_MM2 = 5.0;
export const OVERHANG_WARN_AREA_MM2 = 25.0;
export const DEFAULT_PLA_OVERHANG_ANGLES_DEG = { safeDeg: 45, warnMaxDeg: 55 } as const;
export const DEFAULT_PETG_CF_OVERHANG_ANGLES_DEG = { safeDeg: 40, warnMaxDeg: 50 } as const;

function isPositiveFiniteVec3(v: unknown): v is Vec3 {
  return (
    Array.isArray(v) &&
    v.length === 3 &&
    v.every((n) => typeof n === "number" && Number.isFinite(n) && n > 0)
  );
}

function isPositiveFiniteVec2(v: unknown): v is [number, number] {
  return (
    Array.isArray(v) &&
    v.length === 2 &&
    v.every((n) => typeof n === "number" && Number.isFinite(n) && n > 0)
  );
}

/**
 * Resolve build volume `[X, Y, Z]` mm from `CalibrationProfile`, falling back to P2S 256³ mm.
 */
export function resolveBuildVolumeMm(
  calibration: Partial<CalibrationProfile> | null | undefined
): Vec3 {
  const raw = calibration?.build_volume_mm;
  return isPositiveFiniteVec3(raw) ? [raw[0], raw[1], raw[2]] : [...P2S_BUILD_VOLUME_MM];
}

/**
 * Resolve safe AMS envelope `[X, Y, Z]` mm from `CalibrationProfile`, falling back to 245×245×250 mm.
 */
export function resolveSafeAmsEnvelopeMm(
  calibration: Partial<CalibrationProfile> | null | undefined
): Vec3 {
  const raw = calibration?.safe_ams_envelope_mm;
  return isPositiveFiniteVec3(raw) ? [raw[0], raw[1], raw[2]] : [...P2S_SAFE_AMS_ENVELOPE_MM];
}

/**
 * Resolve front-left cutter exclusion zone `[X, Y]` mm from `CalibrationProfile`, falling back to 18×28 mm.
 */
export function resolveCutterExclusionMm(
  calibration: Partial<CalibrationProfile> | null | undefined
): [number, number] {
  const raw = calibration?.cutter_exclusion_zone_mm;
  return isPositiveFiniteVec2(raw) ? [raw[0], raw[1]] : [...P2S_CUTTER_EXCLUSION_MM];
}

/**
 * Resolve material overhang thresholds (`safeDeg`, `warnMaxDeg`) from `CalibrationProfile`,
 * falling back to P2S defaults (PLA 45°/55°, PETG-CF 40°/50°).
 */
export function resolveOverhangThresholdsDeg(
  materialId: string,
  calibration: Partial<CalibrationProfile> | null | undefined
): { safeDeg: number; warnMaxDeg: number } {
  const mat = calibration?.materials?.[materialId];
  const safe = mat?.overhang_safe_deg;
  const warnMax = mat?.overhang_warn_max_deg;
  if (
    typeof safe === "number" &&
    typeof warnMax === "number" &&
    Number.isFinite(safe) &&
    Number.isFinite(warnMax) &&
    safe > 0 &&
    warnMax > safe &&
    warnMax <= 90
  ) {
    return { safeDeg: safe, warnMaxDeg: warnMax };
  }
  return materialId === "petg_cf"
    ? { ...DEFAULT_PETG_CF_OVERHANG_ANGLES_DEG }
    : { ...DEFAULT_PLA_OVERHANG_ANGLES_DEG };
}

function normalizeZero(n: number): number {
  return n === 0 ? 0 : n;
}

/**
 * CAD Z-up millimeters (x, y, z) -> Three.js Y-up millimeters (X, Y, Z) = (x, z, -y).
 * Matches `cad_to_gltf_points` in `src/harness/cad_lib/export.py` scaled by 1000.
 */
export function cadToThreeMm(cad: Vec3): Vec3 {
  return [normalizeZero(cad[0]), normalizeZero(cad[2]), normalizeZero(-cad[1])];
}

/**
 * Three.js Y-up millimeters (X, Y, Z) -> CAD Z-up millimeters (x, y, z) = (X, -Z, Y).
 */
export function threeToCadMm(threePos: Vec3 | THREE.Vector3): Vec3 {
  if (Array.isArray(threePos)) {
    return [normalizeZero(threePos[0]), normalizeZero(-threePos[2]), normalizeZero(threePos[1])];
  }
  return [normalizeZero(threePos.x), normalizeZero(-threePos.z), normalizeZero(threePos.y)];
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
  return [normalizeZero(vec.x), normalizeZero(vec.y), normalizeZero(vec.z)];
}

/**
 * Resolve uniform scale and Euler rotation for loaded geometry so it sits in
 * Three.js Y-up millimeter scene coordinates.
 */
export function resolveModelTransform(
  format: "glb" | "stl" | "3mf",
  extras:
    | (Omit<Partial<GlbAssetExtras>, "harness_up_axis" | "harness_units"> & {
        harness_up_axis?: string;
        harness_units?: string;
      })
    | null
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
  if (
    !Array.isArray(renderedBboxCadMm) ||
    renderedBboxCadMm.length !== 3 ||
    !renderedBboxCadMm.every(Number.isFinite)
  ) {
    return `BBox mismatch vs QA: rendered bounding box contains non-finite values (${renderedBboxCadMm.join("×")} mm)`;
  }
  const expected = qaGeometry?.bbox_mm ?? extras?.source_bbox_mm ?? null;
  if (!expected || expected.length !== 3) {
    return null;
  }
  if (!expected.every(Number.isFinite)) {
    return `BBox mismatch vs QA: expected bounding box contains non-finite values (${expected.join("×")} mm)`;
  }
  const diffs = [
    Math.abs(renderedBboxCadMm[0] - expected[0]),
    Math.abs(renderedBboxCadMm[1] - expected[1]),
    Math.abs(renderedBboxCadMm[2] - expected[2]),
  ];
  const maxDiff = Math.max(...diffs);
  if (!Number.isFinite(maxDiff) || maxDiff > GLB_BBOX_TOLERANCE_MM) {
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
 * Compute deterministic Three.js Y-up camera position & target for standard CAD views
 * (shared by isometric Reset Camera and Render Pack views).
 */
export function computePresetCameraPose(
  view: RenderPackView,
  model: Pick<LoadedModelData, "centerCadMm" | "bboxSizeCadMm"> | null
): { position: Vec3; target: Vec3 } {
  const centerThree = model ? cadToThreeMm(model.centerCadMm) : ([0, 10, 0] as Vec3);
  const maxDim = model ? Math.max(25, ...model.bboxSizeCadMm) : 70;
  const dist = maxDim * 1.9;

  switch (view) {
    case "front":
      return {
        position: [centerThree[0], centerThree[1], centerThree[2] + dist],
        target: centerThree,
      };
    case "top":
      return {
        position: [centerThree[0], centerThree[1] + dist, centerThree[2] + 0.05],
        target: centerThree,
      };
    case "right":
      return {
        position: [centerThree[0] + dist, centerThree[1], centerThree[2]],
        target: centerThree,
      };
    case "section_x":
      return {
        position: [
          centerThree[0] + dist * 0.92,
          centerThree[1] + dist * 0.48,
          centerThree[2] + dist * 0.45,
        ],
        target: centerThree,
      };
    case "section_y":
      return {
        position: [
          centerThree[0] + dist * 0.45,
          centerThree[1] + dist * 0.48,
          centerThree[2] + dist * 0.92,
        ],
        target: centerThree,
      };
    case "overhang":
      return {
        position: [
          centerThree[0] + dist * 0.78,
          centerThree[1] + dist * 0.35,
          centerThree[2] + dist * 0.78,
        ],
        target: centerThree,
      };
    case "iso":
    default:
      return {
        position: [
          centerThree[0] + dist * 0.72,
          centerThree[1] + dist * 0.62,
          centerThree[2] + dist * 0.72,
        ],
        target: centerThree,
      };
  }
}

/**
 * Compute Three.js Y-up clipping plane normal & constant from a CAD Z-up section state.
 */
export function computeSectionPlaneCoeffs(
  section: SectionState
): { normal: Vec3; constant: number } | null {
  if (section.axis === "none") return null;
  const sign = section.invert ? 1 : -1;
  // CAD X -> Three +X
  if (section.axis === "x") {
    return { normal: [sign, 0, 0], constant: -sign * section.offsetMm };
  }
  // CAD Y -> Three -Z (y_cad = -z_three => z_three = -offsetMm).
  // With invert=false (sign=-1), N=(0,0,-1) keeps Z <= -offsetMm (cuts front +Z half open toward camera).
  if (section.axis === "y") {
    return { normal: [0, 0, sign], constant: sign * section.offsetMm };
  }
  // CAD Z -> Three +Y
  return { normal: [0, sign, 0], constant: -sign * section.offsetMm };
}

/**
 * Mutate a persistent `THREE.Plane` instance in place from `SectionState` so materials
 * holding `[plane]` never dispose/recompile shaders while dragging the section slider.
 */
export function applySectionToPlane(plane: THREE.Plane, section: SectionState): boolean {
  const coeffs = computeSectionPlaneCoeffs(section);
  if (!coeffs) return false;
  plane.normal.set(coeffs.normal[0], coeffs.normal[1], coeffs.normal[2]);
  plane.constant = coeffs.constant;
  return true;
}

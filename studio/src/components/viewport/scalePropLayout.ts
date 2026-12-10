import type { CalibrationProfile, ScalePropId, Vec3 } from "../../types/studio";
import { resolveBuildVolumeMm, resolveCutterExclusionMm } from "../../lib/coords";

export interface ScalePropPlacement {
  /** Three.js Y-up millimeter coordinates `[X, Y, Z]` for the prop's ground center. */
  positionThree: Vec3;
  /** Y-axis rotation in radians (`0` default, `Math.PI / 2` landscape for front/back credit card). */
  rotationY: number;
  /** Resulting Three.js XZ half-extents `[halfX, halfZ]` after `rotationY`. */
  halfExtentsXZ: [number, number];
  /** Which side of the model bbox the prop was placed outside of. */
  side: "right" | "front" | "left" | "back";
}

export const SCALE_PROP_CLEARANCE_MM = 12;

interface PropFootprint {
  halfX: number;
  halfZ: number;
  landscapeHalfX: number;
  landscapeHalfZ: number;
  supportsLandscape: boolean;
}

function propFootprint(propId: Exclude<ScalePropId, "none">): PropFootprint {
  if (propId === "coin_eur1") {
    const r = 23.25 / 2;
    return { halfX: r, halfZ: r, landscapeHalfX: r, landscapeHalfZ: r, supportsLandscape: false };
  }
  if (propId === "aa_battery") {
    const r = 14.5 / 2;
    return { halfX: r, halfZ: r, landscapeHalfX: r, landscapeHalfZ: r, supportsLandscape: false };
  }
  // ISO/IEC 7810 ID-1 credit card: default 53.98 (X) x 85.6 (Z); landscape 85.6 (X) x 53.98 (Z)
  return {
    halfX: 53.98 / 2,
    halfZ: 85.6 / 2,
    landscapeHalfX: 85.6 / 2,
    landscapeHalfZ: 53.98 / 2,
    supportsLandscape: true,
  };
}

function clamp(v: number, lo: number, hi: number): number {
  if (lo > hi) return (lo + hi) * 0.5;
  return Math.max(lo, Math.min(hi, v));
}

function boxOverlapsRect(
  cx: number,
  cz: number,
  hx: number,
  hz: number,
  minX: number,
  maxX: number,
  minZ: number,
  maxZ: number
): boolean {
  return cx + hx > minX && cx - hx < maxX && cz + hz > minZ && cz - hz < maxZ;
}

/**
 * Compute a non-overlapping Three.js XZ placement on (or cleanly beside) the build plate for
 * a real-world scale reference prop.
 *
 * Guarantees the prop's XZ bounding box is strictly OUTSIDE the model's XZ bounding box by
 * at least `SCALE_PROP_CLEARANCE_MM`, never clamping inward into wide centered models (e.g.
 * a 216 x 154 mm enclosure).
 */
export function computeScalePropPlacement(
  propId: Exclude<ScalePropId, "none">,
  modelMinCadMm: Vec3 | null,
  modelMaxCadMm: Vec3 | null,
  calibration?: Partial<CalibrationProfile> | null
): ScalePropPlacement {
  const [plateX, plateY] = resolveBuildVolumeMm(calibration);
  const [cutX, cutY] = resolveCutterExclusionMm(calibration);
  const halfPlateX = plateX * 0.5;
  const halfPlateZ = plateY * 0.5;
  const edgeMargin = 2.0;

  // CAD Z-up (x, y, z) -> Three.js Y-up (X, Y, Z) = (x, z, -y)
  const fallbackHalfX = modelMaxCadMm ? Math.max(15, Math.abs(modelMaxCadMm[0])) : 30;
  const fallbackHalfY = modelMaxCadMm ? Math.max(15, Math.abs(modelMaxCadMm[1])) : 30;
  const minCadX = modelMinCadMm ? modelMinCadMm[0] : -fallbackHalfX;
  const maxCadX = modelMaxCadMm ? modelMaxCadMm[0] : fallbackHalfX;
  const minCadY = modelMinCadMm ? modelMinCadMm[1] : -fallbackHalfY;
  const maxCadY = modelMaxCadMm ? modelMaxCadMm[1] : fallbackHalfY;

  const modelMinX = Math.min(minCadX, maxCadX);
  const modelMaxX = Math.max(minCadX, maxCadX);
  const modelMinZ = Math.min(-maxCadY, -minCadY);
  const modelMaxZ = Math.max(-maxCadY, -minCadY);
  const modelMidX = (modelMinX + modelMaxX) * 0.5;
  const modelMidZ = (modelMinZ + modelMaxZ) * 0.5;

  const fp = propFootprint(propId);
  const gap = SCALE_PROP_CLEARANCE_MM;

  // Front-left cutter exclusion zone in Three.js XZ: X in [-halfPlateX, -halfPlateX + cutX], Z in [halfPlateZ - cutY, halfPlateZ]
  const cutterMinX = -halfPlateX;
  const cutterMaxX = -halfPlateX + cutX + 2.0;
  const cutterMinZ = halfPlateZ - cutY - 2.0;
  const cutterMaxZ = halfPlateZ;

  interface Candidate {
    cx: number;
    cz: number;
    hx: number;
    hz: number;
    rotationY: number;
    side: "right" | "front" | "left" | "back";
  }

  const fitsPlate = (c: Candidate): boolean => {
    const inside =
      c.cx - c.hx >= -halfPlateX + edgeMargin &&
      c.cx + c.hx <= halfPlateX - edgeMargin &&
      c.cz - c.hz >= -halfPlateZ + edgeMargin &&
      c.cz + c.hz <= halfPlateZ - edgeMargin;
    if (!inside) return false;
    return !boxOverlapsRect(
      c.cx,
      c.cz,
      c.hx,
      c.hz,
      cutterMinX,
      cutterMaxX,
      cutterMinZ,
      cutterMaxZ
    );
  };

  const overhangScore = (c: Candidate): number => {
    const oxNeg = Math.max(0, -halfPlateX - (c.cx - c.hx));
    const oxPos = Math.max(0, c.cx + c.hx - halfPlateX);
    const ozNeg = Math.max(0, -halfPlateZ - (c.cz - c.hz));
    const ozPos = Math.max(0, c.cz + c.hz - halfPlateZ);
    return oxNeg + oxPos + ozNeg + ozPos;
  };

  const frontHx = fp.supportsLandscape ? fp.landscapeHalfX : fp.halfX;
  const frontHz = fp.supportsLandscape ? fp.landscapeHalfZ : fp.halfZ;
  const frontRotY = fp.supportsLandscape ? Math.PI / 2 : 0;

  // Keep front candidate right of cutter zone and near front-center/front-right
  const preferredFrontX = clamp(
    Math.max(modelMidX + 18, cutterMaxX + frontHx + 4),
    Math.max(-halfPlateX + frontHx + edgeMargin, cutterMaxX + frontHx + 2),
    halfPlateX - frontHx - edgeMargin
  );
  const preferredSideZ = clamp(
    Math.min(modelMidZ, -12),
    -halfPlateZ + fp.halfZ + edgeMargin,
    halfPlateZ - fp.halfZ - edgeMargin
  );
  const preferredLeftZ = clamp(
    Math.min(modelMidZ, -18),
    -halfPlateZ + fp.halfZ + edgeMargin,
    cutterMinZ - fp.halfZ - 2
  );

  const candidates: Candidate[] = [
    // 1. Right (+X) side of model (classic Studio placement when room exists on plate)
    {
      cx: modelMaxX + gap + fp.halfX,
      cz: preferredSideZ,
      hx: fp.halfX,
      hz: fp.halfZ,
      rotationY: 0,
      side: "right",
    },
    // 2. Front (+Z) apron toward P2S door & default isometric camera (ideal for wide parts like 216x154 mm)
    {
      cx: preferredFrontX,
      cz: modelMaxZ + gap + frontHz,
      hx: frontHx,
      hz: frontHz,
      rotationY: frontRotY,
      side: "front",
    },
    // 3. Left (-X) side away from front-left cutter
    {
      cx: modelMinX - gap - fp.halfX,
      cz: preferredLeftZ,
      hx: fp.halfX,
      hz: fp.halfZ,
      rotationY: 0,
      side: "left",
    },
    // 4. Back (-Z) side
    {
      cx: clamp(modelMidX, -halfPlateX + frontHx + edgeMargin, halfPlateX - frontHx - edgeMargin),
      cz: modelMinZ - gap - frontHz,
      hx: frontHx,
      hz: frontHz,
      rotationY: frontRotY,
      side: "back",
    },
  ];

  // Pick the first candidate that fits cleanly on the plate without overlapping cutter or model
  for (const cand of candidates) {
    if (fitsPlate(cand)) {
      return {
        positionThree: [cand.cx, 0, cand.cz],
        rotationY: cand.rotationY,
        halfExtentsXZ: [cand.hx, cand.hz],
        side: cand.side,
      };
    }
  }

  // Fallback for near-full-bed parts: choose the exterior slot (preferring front/right)
  // with minimal overhang past the plate edge while STILL staying strictly outside the model.
  const exteriorPrefs = [candidates[1], candidates[0], candidates[3], candidates[2]];
  let best = exteriorPrefs[0];
  let bestScore = overhangScore(best);
  for (let i = 1; i < exteriorPrefs.length; i += 1) {
    const score = overhangScore(exteriorPrefs[i]);
    if (score < bestScore - 0.5) {
      best = exteriorPrefs[i];
      bestScore = score;
    }
  }
  return {
    positionThree: [best.cx, 0, best.cz],
    rotationY: best.rotationY,
    halfExtentsXZ: [best.hx, best.hz],
    side: best.side,
  };
}

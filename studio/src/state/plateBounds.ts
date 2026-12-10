import type { GeometryQAReport, LoadedModelData, Vec3 } from "../types/studio";

export const PLATE_BOUNDS_TOL_MM = 0.2;

export interface PlateBoundsAssessment {
  outOfBounds: boolean;
  exceedsPlateBounds: boolean;
  exceedsSize: boolean;
  overhangNegXMm: number;
  overhangPosXMm: number;
  overhangNegYMm: number;
  overhangPosYMm: number;
  overhangNegZMm: number;
  overhangPosZMm: number;
  summaryLabel: string | null;
}

export type PlateBoundsModelLike = Pick<
  LoadedModelData,
  "bboxMinCadMm" | "bboxMaxCadMm" | "bboxSizeCadMm"
>;

/**
 * Evaluate whether a model sits inside the canonical centered P2S build volume:
 *   X in [-buildVol[0]/2, +buildVol[0]/2]
 *   Y in [-buildVol[1]/2, +buildVol[1]/2]
 *   Z in [0, buildVol[2]]
 * within +/-0.2 mm tolerance, plus QA geometry overflow flags.
 */
export function evaluatePlateBounds(
  model: PlateBoundsModelLike | null | undefined,
  buildVolMm: Vec3,
  qaGeometry?: Pick<GeometryQAReport, "exceeds_build_volume" | "findings"> | null,
  tolMm: number = PLATE_BOUNDS_TOL_MM
): PlateBoundsAssessment {
  const halfX = buildVolMm[0] * 0.5;
  const halfY = buildVolMm[1] * 0.5;
  const maxZ = buildVolMm[2];

  let overhangNegXMm = 0;
  let overhangPosXMm = 0;
  let overhangNegYMm = 0;
  let overhangPosYMm = 0;
  let overhangNegZMm = 0;
  let overhangPosZMm = 0;
  let exceedsSize = false;

  if (model) {
    const [minX, minY, minZ] = model.bboxMinCadMm;
    const [maxX, maxY, maxZModel] = model.bboxMaxCadMm;
    const [sizeX, sizeY, sizeZ] = model.bboxSizeCadMm;

    overhangNegXMm = Math.max(0, -halfX - minX);
    overhangPosXMm = Math.max(0, maxX - halfX);
    overhangNegYMm = Math.max(0, -halfY - minY);
    overhangPosYMm = Math.max(0, maxY - halfY);
    overhangNegZMm = Math.max(0, -minZ);
    overhangPosZMm = Math.max(0, maxZModel - maxZ);

    exceedsSize =
      sizeX > buildVolMm[0] + tolMm ||
      sizeY > buildVolMm[1] + tolMm ||
      sizeZ > buildVolMm[2] + tolMm;
  }

  const qaOffCenter = Boolean(
    qaGeometry?.findings?.some((f) => f.code === "OFF_CENTER_EXCEEDS_PLATE")
  );
  const qaExceeds = Boolean(qaGeometry?.exceeds_build_volume);

  const exceedsPlateBounds =
    overhangNegXMm > tolMm ||
    overhangPosXMm > tolMm ||
    overhangNegYMm > tolMm ||
    overhangPosYMm > tolMm ||
    overhangNegZMm > tolMm ||
    overhangPosZMm > tolMm ||
    qaOffCenter;

  const outOfBounds = exceedsPlateBounds || exceedsSize || qaExceeds;

  const parts: string[] = [];
  if (overhangNegXMm > tolMm) parts.push(`+${overhangNegXMm.toFixed(1)} mm -X`);
  if (overhangPosXMm > tolMm) parts.push(`+${overhangPosXMm.toFixed(1)} mm +X`);
  if (overhangNegYMm > tolMm) parts.push(`+${overhangNegYMm.toFixed(1)} mm -Y`);
  if (overhangPosYMm > tolMm) parts.push(`+${overhangPosYMm.toFixed(1)} mm +Y`);
  if (overhangNegZMm > tolMm) parts.push(`-${overhangNegZMm.toFixed(1)} mm Z<0`);
  if (overhangPosZMm > tolMm) parts.push(`+${overhangPosZMm.toFixed(1)} mm +Z`);

  let summaryLabel: string | null = null;
  if (outOfBounds) {
    if (parts.length > 0) {
      summaryLabel = `OFF PLATE (${parts.join(", ")})`;
    } else if (exceedsSize || qaExceeds) {
      summaryLabel = `OFF PLATE — exceeds ${buildVolMm[0]}×${buildVolMm[1]}×${buildVolMm[2]} mm build volume`;
    } else {
      summaryLabel = "OFF PLATE — off-center placement exceeds build plate";
    }
  }

  return {
    outOfBounds,
    exceedsPlateBounds,
    exceedsSize,
    overhangNegXMm,
    overhangPosXMm,
    overhangNegYMm,
    overhangPosYMm,
    overhangNegZMm,
    overhangPosZMm,
    summaryLabel,
  };
}

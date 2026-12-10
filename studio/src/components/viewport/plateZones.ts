import type {
  CalibrationProfile,
  GeometryQAReport,
  StudioStatePayload,
} from "../../types/studio";
import { resolveBuildVolumeMm, resolveCutterExclusionMm } from "../../lib/coords";

export const P2S_PURGE_EXCLUSION_Y_MM = 12;
export const P2S_WRAPPING_EXCLUDE_RECT_MM: [number, number, number, number] = [
  153, 235, 216, 256,
];
export const PASSIVE_SOLID_WARN_THRESHOLD = 0.3;

export interface PlateZoneRectThreeMm {
  x0: number;
  x1: number;
  z0: number;
  z1: number;
  width: number;
  depth: number;
  centerX: number;
  centerZ: number;
}

export interface P2sPlateZonesThree {
  cutter: PlateZoneRectThreeMm | null;
  purge: PlateZoneRectThreeMm | null;
  wrapping: PlateZoneRectThreeMm | null;
}

export interface TopOptReportSummaryJson {
  mode?: string;
  material_id?: string;
  build_direction?: string;
  estimated_solve_s?: number;
  warnings?: string[];
  grid?: {
    nx?: number;
    ny?: number;
    nz?: number;
    active_voxels?: number;
    passive_solid_fraction?: number;
    free_design_fraction?: number;
  };
  metrics?: {
    passive_solid_fraction?: number | null;
    free_design_fraction?: number | null;
  } | null;
}

export interface Stage1TopOptPreviewInfo {
  primaryKind: "bc_preview" | "topopt_preview";
  primaryName: string;
  primaryUrl: string;
  bcPreviewUrl: string | null;
  topoptPreviewUrl: string | null;
  reportUrl: string | null;
  passiveSolidFraction: number | null;
  passiveSolidHighWarning: boolean;
}

function asFiniteNumber(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

function normalizeZero(n: number): number {
  return n === 0 ? 0 : n;
}

/**
 * Resolve P2S front purge strip depth ``Y in [0, y_mm]`` in bed coords (default 12 mm).
 */
export function resolvePurgeExclusionYMm(
  calibration: Partial<CalibrationProfile> | null | undefined
): number {
  const raw = (calibration as Record<string, unknown> | null | undefined)?.purge_exclusion_y_mm;
  const num = asFiniteNumber(raw);
  if (num !== null && num >= 0) {
    return num;
  }
  return P2S_PURGE_EXCLUSION_Y_MM;
}

/**
 * Resolve P2S rear-right ``wrapping_exclude_area`` ``[x0, y0, x1, y1]`` in bed coords
 * (default ``[153, 235, 216, 256]`` mm). Returns ``null`` only when explicitly disabled.
 */
export function resolveWrappingExcludeRectMm(
  calibration: Partial<CalibrationProfile> | null | undefined
): [number, number, number, number] | null {
  const calObj = calibration as Record<string, unknown> | null | undefined;
  if (calObj && "wrapping_exclude_rect_mm" in calObj) {
    const raw = calObj.wrapping_exclude_rect_mm;
    if (raw === null) return null;
    if (Array.isArray(raw) && raw.length === 4) {
      const nums = raw.map(asFiniteNumber);
      if (
        nums.every((n): n is number => n !== null) &&
        nums[2] > nums[0] &&
        nums[3] > nums[1]
      ) {
        return [nums[0], nums[1], nums[2], nums[3]];
      }
    }
  }
  return [...P2S_WRAPPING_EXCLUDE_RECT_MM];
}

function makeRectThree(
  x0: number,
  x1: number,
  z0: number,
  z1: number
): PlateZoneRectThreeMm | null {
  const minX = Math.min(x0, x1);
  const maxX = Math.max(x0, x1);
  const minZ = Math.min(z0, z1);
  const maxZ = Math.max(z0, z1);
  const width = maxX - minX;
  const depth = maxZ - minZ;
  if (width <= 0 || depth <= 0) return null;
  return {
    x0: normalizeZero(minX),
    x1: normalizeZero(maxX),
    z0: normalizeZero(minZ),
    z1: normalizeZero(maxZ),
    width: normalizeZero(width),
    depth: normalizeZero(depth),
    centerX: normalizeZero(0.5 * (minX + maxX)),
    centerZ: normalizeZero(0.5 * (minZ + maxZ)),
  };
}

/**
 * Compute Three.js Y-up millimeter boxes (``X = x_cad, Z = -y_cad``) for the three P2S
 * bed keep-out regions: front-left cutter, front purge strip, and rear-right wrapping zone.
 */
export function computeP2sZoneBoxesThreeMm(
  calibration: Partial<CalibrationProfile> | null | undefined
): P2sPlateZonesThree {
  const [sizeX, sizeY] = resolveBuildVolumeMm(calibration);
  const [cutX, cutY] = resolveCutterExclusionMm(calibration);
  const purgeY = resolvePurgeExclusionYMm(calibration);
  const wrapRect = resolveWrappingExcludeRectMm(calibration);

  const halfX = sizeX / 2;
  const halfZ = sizeY / 2;

  // Front-left cutter: bed [0, cutX] x [0, cutY] -> Three X [-halfX, -halfX+cutX], Z [halfZ-cutY, halfZ]
  const cutter =
    cutX > 0 && cutY > 0
      ? makeRectThree(-halfX, -halfX + cutX, halfZ - cutY, halfZ)
      : null;

  // Front purge strip: bed [0, sizeX] x [0, purgeY] -> Three X [-halfX, +halfX], Z [halfZ-purgeY, halfZ]
  const clampedPurgeY = Math.min(sizeY, purgeY);
  const purge =
    clampedPurgeY > 0
      ? makeRectThree(-halfX, halfX, halfZ - clampedPurgeY, halfZ)
      : null;

  // Rear-right wrapping zone: bed [wx0, wx1] x [wy0, wy1]
  // Centered CAD: x in [wx0-halfX, wx1-halfX], y in [wy0-halfZ, wy1-halfZ]
  // Three.js Z = -y_cad => Z in [halfZ - wy1, halfZ - wy0]
  let wrapping: PlateZoneRectThreeMm | null = null;
  if (wrapRect) {
    const [wx0, wy0, wx1, wy1] = wrapRect;
    wrapping = makeRectThree(wx0 - halfX, wx1 - halfX, halfZ - wy1, halfZ - wy0);
  }

  return { cutter, purge, wrapping };
}

/**
 * Build flat ``[x, y, z, ...]`` line-segment positions for a rectangular border + diagonal hatch.
 */
export function buildRectHatchPositions(
  rect: PlateZoneRectThreeMm,
  yLevel: number,
  pitchMm = 4
): number[] {
  const { x0, x1, z0, z1, width, depth } = rect;
  const pts: number[] = [
    x0, yLevel, z0, x1, yLevel, z0,
    x1, yLevel, z0, x1, yLevel, z1,
    x1, yLevel, z1, x0, yLevel, z1,
    x0, yLevel, z1, x0, yLevel, z0,
  ];
  const step = Math.max(1, pitchMm);
  for (let d = -depth; d <= width; d += step) {
    const sx = Math.max(x0, x0 + d);
    const ex = Math.min(x1, x0 + d + depth);
    if (ex > sx) {
      const sz = z0 + (sx - (x0 + d));
      const ez = z0 + (ex - (x0 + d));
      pts.push(sx, yLevel, sz, ex, yLevel, ez);
    }
  }
  return pts;
}

export function hasQaFindingCode(
  qaGeometry: Pick<GeometryQAReport, "findings"> | null | undefined,
  code: string
): boolean {
  if (!qaGeometry || !Array.isArray(qaGeometry.findings)) return false;
  return qaGeometry.findings.some((f) => f.code === code);
}

function clampFraction(v: unknown): number | null {
  const num = asFiniteNumber(v);
  if (num === null || num < 0 || num > 1) return null;
  return num;
}

/**
 * Extract ``passive_solid_fraction`` (0..1) from fetched ``topopt_report.json`` or Studio payload.
 */
export function extractPassiveSolidFraction(
  payload: StudioStatePayload | null | undefined,
  reportJson?: TopOptReportSummaryJson | null
): number | null {
  const fromGrid = clampFraction(reportJson?.grid?.passive_solid_fraction);
  if (fromGrid !== null) return fromGrid;

  const fromMetrics = clampFraction(reportJson?.metrics?.passive_solid_fraction);
  if (fromMetrics !== null) return fromMetrics;

  const meta = payload?.state?.metadata as Record<string, unknown> | undefined;
  if (meta) {
    const direct = clampFraction(meta.passive_solid_fraction);
    if (direct !== null) return direct;
    const nestedTopopt = meta.topopt as Record<string, unknown> | undefined;
    const nestedVal = clampFraction(nestedTopopt?.passive_solid_fraction);
    if (nestedVal !== null) return nestedVal;
  }

  const decisions = payload?.decisions ?? [];
  const activeIter = payload?.active_iteration ?? null;
  for (const d of [...decisions].reverse()) {
    if (activeIter && d.iteration && d.iteration !== activeIter) continue;
    const dm = clampFraction(
      (d.metrics as Record<string, unknown> | undefined)?.passive_solid_fraction
    );
    if (dm !== null) return dm;
  }
  return null;
}

/**
 * Resolve Stage 1 TopOpt preview image card metadata when no 3D mesh is loaded yet.
 */
export function resolveStage1TopOptPreview(
  payload: StudioStatePayload | null | undefined,
  resolveAssetUrl: (relUrl: string | null | undefined) => string | null,
  reportJson?: TopOptReportSummaryJson | null
): Stage1TopOptPreviewInfo | null {
  const renders = payload?.artifacts?.renders ?? [];
  const bcLink = renders.find((r) => r.name.toLowerCase() === "bc_preview.png") ?? null;
  const topoptLink = renders.find((r) => r.name.toLowerCase() === "topopt_preview.png") ?? null;

  const bcPreviewUrl = bcLink ? resolveAssetUrl(bcLink.url) : null;
  const topoptPreviewUrl = topoptLink ? resolveAssetUrl(topoptLink.url) : null;

  if (!bcPreviewUrl && !topoptPreviewUrl) {
    return null;
  }

  const primaryKind: "bc_preview" | "topopt_preview" = bcPreviewUrl
    ? "bc_preview"
    : "topopt_preview";
  const primaryName = bcPreviewUrl ? (bcLink?.name ?? "bc_preview.png") : (topoptLink?.name ?? "topopt_preview.png");
  const primaryUrl = bcPreviewUrl ?? topoptPreviewUrl!;

  const pid = payload?.active_project_id;
  const iter = payload?.active_iteration;
  const reportUrl =
    pid && iter
      ? resolveAssetUrl(`/projects/${pid}/iterations/${iter}/topopt_report.json`)
      : null;

  const passiveSolidFraction = extractPassiveSolidFraction(payload, reportJson);
  const passiveSolidHighWarning =
    passiveSolidFraction !== null && passiveSolidFraction > PASSIVE_SOLID_WARN_THRESHOLD;

  return {
    primaryKind,
    primaryName,
    primaryUrl,
    bcPreviewUrl,
    topoptPreviewUrl,
    reportUrl,
    passiveSolidFraction,
    passiveSolidHighWarning,
  };
}

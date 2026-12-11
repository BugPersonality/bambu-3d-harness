import type {
  AirQualityTimerState,
  AmsTrayInfo,
  HmsAlert,
  PlateObjectInfo,
  PrinterRunState,
  PrinterTelemetrySnapshot,
  PrintMonitorStatus,
  StudioStatePayload,
  WatchdogHealth,
} from "../types/studio";

export const MONITOR_POLL_INTERVAL_MS = 5000;
export const P2S_BED_SIZE_MM = 256;
export const P2S_CUTTER_ZONE_X_MM = 18;
export const P2S_CUTTER_ZONE_Y_MM = 28;
export const PETG_CF_SAFE_BED_TEMP_C = 35;

export const CANONICAL_MILESTONES = [
  "L001",
  "L003",
  "P25",
  "P50",
  "P75",
  "FINAL",
] as const;

const ACTIVE_PRINTER_STATES = new Set<PrinterRunState>([
  "PREPARE",
  "RUNNING",
  "PAUSE",
]);

const HOTEND_CLUMPING_HMS_CODES = new Set<string>([
  "0C00_0300_0002_001C",
  "0C00_0300_0002_000E",
]);

const FALLBACK_STAGE_LABELS: Record<number, string> = {
  [-1]: "Idle",
  0: "Printing",
  1: "Auto bed leveling",
  2: "Preheating heatbed",
  3: "Vibration compensation",
  4: "Changing filament",
  5: "M400 pause",
  6: "Paused (filament runout)",
  7: "Heating hotend",
  8: "Calibrating extrusion",
  9: "Scanning bed surface",
  10: "Inspecting first layer",
  11: "Identifying build plate",
  13: "Homing toolhead",
  14: "Cleaning nozzle tip",
  16: "Paused by user",
  22: "Unloading filament",
  24: "Loading filament",
  30: "Paused by G-code",
  49: "Preparing print",
  255: "Idle",
};

export type MonitorDotColor = "emerald" | "amber" | "red" | "slate";

export interface WatchdogHealthPresentation {
  health: WatchdogHealth;
  label: string;
  shortLabel: string;
  dotColor: MonitorDotColor;
  pulse: boolean;
  badgeClass: string;
}

export interface MonitorTabIndicator {
  showDot: boolean;
  dotColor: MonitorDotColor;
  pulse: boolean;
  alertCount: number;
}

export interface TopHeaderWatchdogPill {
  visible: boolean;
  label: string;
  dotColor: MonitorDotColor;
  pulse: boolean;
  title: string;
}

export interface SpeedProfileDisplay {
  level: number | null;
  label: string;
  pctLabel: string;
}

export interface ActiveAmsTrayDisplay {
  label: string;
  colorHex: string | null;
  slot: number | null;
  amsId: number | null;
}

export interface StageDisplay {
  code: number | null;
  label: string;
  isPrinting: boolean;
}

export type TempHistoryPoint = [number, number, number, number, number];

export interface TempSparklineGeometry {
  nozzlePath: string;
  nozzleTargetPath: string;
  bedPath: string;
  bedTargetPath: string;
  minTempC: number;
  maxTempC: number;
  spanSeconds: number;
  latestNozzleC: number;
  latestBedC: number;
}

export interface SkipObjectsEvaluation {
  alreadySkippedIds: number[];
  activeObjects: PlateObjectInfo[];
  validSelectedIds: number[];
  remainingAfterSkipCount: number;
  wouldSkipAllRemaining: boolean;
  canSubmit: boolean;
  blockReason: string | null;
}

export interface PrintControlGuards {
  canPause: boolean;
  canResumeRaw: boolean;
  canResumeSubmit: boolean;
  blockingResumeHms: HmsAlert[];
  resumeBlockedReason: string | null;
  canStop: boolean;
}

export interface AirQualityCardState {
  materialProfile: "pla_basic" | "petg_cf" | "other";
  materialLabel: string;
  isPetgCf: boolean;
  elapsedPrintLabel: string;
  windowVentilationRequired: boolean;
  pla2hThresholdReached: boolean;
  hepaCarbonRequired: boolean;
  postPrintPurifyActive: boolean;
  postPrintPurifyCountdown: string;
  postPrintPurifyProgressPct: number;
  petgCooldownActive: boolean;
  bedTempC: number;
  bedSafeToRemove: boolean;
  bedCooldownText: string;
  advisoryText: string;
}

export interface SvgRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export function isPrinterStateActive(
  state: PrinterRunState | null | undefined
): boolean {
  return state != null && ACTIVE_PRINTER_STATES.has(state);
}

/**
 * Determine whether visibility-aware 5 s auto-polling should run.
 */
export function shouldAutoPollMonitor(
  payload: StudioStatePayload | null | undefined
): boolean {
  if (!payload) return false;
  if (isPrinterStateActive(payload.telemetry?.state)) return true;
  if (payload.print_monitor?.active === true) return true;
  if (payload.print_monitor?.air_timers?.post_print_purify_active === true) return true;
  if (payload.print_monitor?.air_timers?.petg_cf_cooldown_active === true) return true;
  return false;
}

/**
 * Determine whether the `"monitor"` Inspector tab should be auto-selected for this payload.
 */
export function shouldAutoSelectMonitorTab(
  payload: StudioStatePayload | null | undefined
): boolean {
  if (!payload) return false;
  if (payload.print_monitor?.active === true) return true;
  if (isPrinterStateActive(payload.telemetry?.state)) return true;
  return false;
}

/**
 * Compute a stable print-session key for auto-selecting the `"monitor"` tab once per print
 * without overriding the user if they explicitly switch tabs during the same print.
 */
export function computeMonitorSessionKey(
  payload: StudioStatePayload | null | undefined
): string | null {
  if (!shouldAutoSelectMonitorTab(payload)) return null;
  const projectKey = payload?.active_project_id ?? "none";
  const printKey =
    payload?.print_monitor?.print_id ??
    payload?.telemetry?.active_job_name ??
    "active";
  return `${projectKey}::${printKey}`;
}

export function resolveEffectiveHealth(
  monitor: PrintMonitorStatus | null | undefined,
  telemetry: PrinterTelemetrySnapshot | null | undefined
): WatchdogHealth {
  if (monitor && (monitor.active || (monitor.health !== "idle" && !isPrinterStateActive(telemetry?.state)))) {
    return monitor.health;
  }
  if (!telemetry || !telemetry.online || telemetry.state === "OFFLINE") {
    return "offline";
  }
  switch (telemetry.state) {
    case "PREPARE":
      return "preparing";
    case "RUNNING":
      return "green";
    case "PAUSE":
      return "paused_by_user";
    case "FINISH":
      return "completed";
    case "FAILED":
      return telemetry.print_error_code?.toUpperCase() === "0300_400C"
        ? "cancelled"
        : "failed";
    default:
      return monitor?.health ?? "idle";
  }
}

export function getWatchdogHealthPresentation(
  health: WatchdogHealth
): WatchdogHealthPresentation {
  switch (health) {
    case "green":
      return {
        health,
        label: "Healthy",
        shortLabel: "GREEN",
        dotColor: "emerald",
        pulse: true,
        badgeClass: "bg-emerald-500/15 border-emerald-500/50 text-emerald-300",
      };
    case "preparing":
      return {
        health,
        label: "Preparing",
        shortLabel: "PREP",
        dotColor: "emerald",
        pulse: true,
        badgeClass: "bg-emerald-500/15 border-emerald-500/40 text-emerald-200",
      };
    case "yellow":
      return {
        health,
        label: "Advisory",
        shortLabel: "YELLOW",
        dotColor: "amber",
        pulse: true,
        badgeClass: "bg-amber-500/20 border-amber-500/60 text-amber-200",
      };
    case "paused_by_user":
      return {
        health,
        label: "Paused (User)",
        shortLabel: "PAUSED",
        dotColor: "amber",
        pulse: false,
        badgeClass: "bg-amber-500/15 border-amber-500/50 text-amber-200",
      };
    case "paused_by_printer":
      return {
        health,
        label: "Paused (Printer)",
        shortLabel: "PAUSED",
        dotColor: "amber",
        pulse: true,
        badgeClass: "bg-amber-500/20 border-amber-500/60 text-amber-200",
      };
    case "verifying":
      return {
        health,
        label: "Verifying Defect",
        shortLabel: "VERIFYING",
        dotColor: "red",
        pulse: true,
        badgeClass: "bg-red-500/20 border-red-500/70 text-red-200",
      };
    case "paused_by_watchdog":
      return {
        health,
        label: "Paused (Watchdog)",
        shortLabel: "WD PAUSED",
        dotColor: "red",
        pulse: true,
        badgeClass: "bg-red-500/20 border-red-500/70 text-red-200",
      };
    case "failed":
      return {
        health,
        label: "Print Failed",
        shortLabel: "FAILED",
        dotColor: "red",
        pulse: false,
        badgeClass: "bg-red-500/20 border-red-500/60 text-red-200",
      };
    case "completed":
      return {
        health,
        label: "Completed",
        shortLabel: "DONE",
        dotColor: "emerald",
        pulse: false,
        badgeClass: "bg-emerald-500/15 border-emerald-500/40 text-emerald-300",
      };
    case "cancelled":
      return {
        health,
        label: "Cancelled",
        shortLabel: "CANCELLED",
        dotColor: "slate",
        pulse: false,
        badgeClass: "bg-slate-800 border-slate-700 text-slate-300",
      };
    case "offline":
      return {
        health,
        label: "Offline",
        shortLabel: "OFFLINE",
        dotColor: "slate",
        pulse: false,
        badgeClass: "bg-slate-900 border-slate-700 text-slate-400",
      };
    case "idle":
    default:
      return {
        health: "idle",
        label: "Idle",
        shortLabel: "IDLE",
        dotColor: "slate",
        pulse: false,
        badgeClass: "bg-slate-900 border-slate-700 text-slate-400",
      };
  }
}

export function getMonitorTabIndicator(
  payload: StudioStatePayload | null | undefined
): MonitorTabIndicator {
  const monitor = payload?.print_monitor ?? null;
  const telemetry = payload?.telemetry ?? null;
  const health = resolveEffectiveHealth(monitor, telemetry);
  const pres = getWatchdogHealthPresentation(health);

  const activeAlerts = monitor?.active_alerts ?? [];
  const hmsAlerts = telemetry?.hms_alerts ?? [];
  const alertCount = activeAlerts.length + hmsAlerts.length;

  const hasCriticalHms = hmsAlerts.some(
    (h) => h.severity === "critical" || h.severity === "fail"
  );
  const hasActivePrint =
    Boolean(monitor?.active) || isPrinterStateActive(telemetry?.state);
  const hasPostPrintTimer = Boolean(
    monitor?.air_timers?.post_print_purify_active ||
      monitor?.air_timers?.petg_cf_cooldown_active
  );

  if (
    health === "verifying" ||
    health === "paused_by_watchdog" ||
    health === "failed" ||
    hasCriticalHms
  ) {
    return {
      showDot: true,
      dotColor: "red",
      pulse: health !== "failed",
      alertCount,
    };
  }
  if (
    health === "yellow" ||
    health === "paused_by_printer" ||
    health === "paused_by_user" ||
    alertCount > 0 ||
    hasPostPrintTimer
  ) {
    return {
      showDot: true,
      dotColor: "amber",
      pulse: health !== "paused_by_user",
      alertCount,
    };
  }
  if (hasActivePrint || health === "green" || health === "preparing") {
    return {
      showDot: true,
      dotColor: "emerald",
      pulse: true,
      alertCount,
    };
  }
  if (health === "completed") {
    return {
      showDot: true,
      dotColor: "emerald",
      pulse: false,
      alertCount,
    };
  }
  return {
    showDot: false,
    dotColor: pres.dotColor,
    pulse: false,
    alertCount,
  };
}

export function getTopHeaderWatchdogPill(
  payload: StudioStatePayload | null | undefined
): TopHeaderWatchdogPill {
  const monitor = payload?.print_monitor ?? null;
  const telemetry = payload?.telemetry ?? null;
  const health = resolveEffectiveHealth(monitor, telemetry);
  const pres = getWatchdogHealthPresentation(health);
  const air = monitor?.air_timers ?? null;

  const hasAlerts =
    (monitor?.active_alerts?.length ?? 0) > 0 ||
    (telemetry?.hms_alerts?.length ?? 0) > 0;
  const isActive =
    Boolean(monitor?.active) || isPrinterStateActive(telemetry?.state);

  if (
    health === "verifying" ||
    health === "paused_by_watchdog" ||
    health === "failed"
  ) {
    return {
      visible: true,
      label: pres.shortLabel,
      dotColor: "red",
      pulse: health !== "failed",
      title: `Watchdog: ${pres.label} — click to open Live Print Monitor`,
    };
  }

  if (
    health === "yellow" ||
    health === "paused_by_printer" ||
    health === "paused_by_user"
  ) {
    return {
      visible: true,
      label: pres.shortLabel,
      dotColor: "amber",
      pulse: health !== "paused_by_user",
      title: `Watchdog: ${pres.label} — click to open Live Print Monitor`,
    };
  }

  if (air && air.petg_cf_cooldown_active && !air.bed_safe_to_remove) {
    return {
      visible: true,
      label: `COOL ${Math.round(air.bed_temp_c)}°C`,
      dotColor: "amber",
      pulse: true,
      title: `PETG-CF cooldown gate (${Math.round(air.bed_temp_c)} °C → < 35 °C) — click to open Monitor`,
    };
  }

  if (air && air.post_print_purify_active && air.post_print_purify_remaining_s > 0) {
    const mins = Math.max(1, Math.ceil(air.post_print_purify_remaining_s / 60));
    return {
      visible: true,
      label: `AIR ${mins}m`,
      dotColor: "amber",
      pulse: true,
      title: `Post-print 15 m² HEPA+carbon purification (${mins} min left) — click to open Monitor`,
    };
  }

  if (isActive || health === "green" || health === "preparing") {
    return {
      visible: true,
      label: pres.shortLabel,
      dotColor: hasAlerts ? "amber" : "emerald",
      pulse: true,
      title: `Watchdog: ${pres.label} — click to open Live Print Monitor`,
    };
  }

  if (health === "completed" || health === "cancelled") {
    return {
      visible: true,
      label: pres.shortLabel,
      dotColor: pres.dotColor,
      pulse: false,
      title: `Watchdog: ${pres.label} — click to open Live Print Monitor`,
    };
  }

  return {
    visible: Boolean(payload),
    label: "WD IDLE",
    dotColor: hasAlerts ? "amber" : "slate",
    pulse: hasAlerts,
    title: "Live Print Monitor (Watchdog Idle) — click to open Monitor tab",
  };
}

export function formatSpeedLevel(
  speedLevel: number | null | undefined
): SpeedProfileDisplay {
  switch (speedLevel) {
    case 1:
      return { level: 1, label: "Silent", pctLabel: "50%" };
    case 2:
      return { level: 2, label: "Standard", pctLabel: "100%" };
    case 3:
      return { level: 3, label: "Sport", pctLabel: "124%" };
    case 4:
      return { level: 4, label: "Ludicrous", pctLabel: "166%" };
    default:
      return { level: null, label: "—", pctLabel: "" };
  }
}

export function formatActiveAmsTray(
  trayNow: number | null | undefined,
  amsTrays?: AmsTrayInfo[] | null
): ActiveAmsTrayDisplay {
  if (trayNow == null || !Number.isInteger(trayNow) || trayNow === 255 || trayNow < 0) {
    return { label: "Unloaded", colorHex: null, slot: null, amsId: null };
  }
  if (trayNow === 254) {
    return { label: "External Spool", colorHex: "#94A3B8", slot: null, amsId: null };
  }

  const amsId = Math.floor(trayNow / 4);
  const slot = (trayNow % 4) + 1;
  const trays = amsTrays ?? [];
  const matched =
    trays.find((t) => t.tray_id === trayNow) ??
    trays.find((t) => t.ams_id === amsId && t.slot === slot) ??
    (amsId === 0 ? trays.find((t) => t.slot === slot) : undefined);

  const mat = matched?.tray_sub_brands || matched?.material_type || "";
  const amsPrefix = amsId > 0 ? `AMS ${amsId + 1} · ` : "";
  const label = mat ? `${amsPrefix}Slot ${slot} (${mat})` : `${amsPrefix}Slot ${slot}`;

  return {
    label,
    colorHex: matched?.color_hex ?? null,
    slot,
    amsId,
  };
}

export function formatStageDisplay(
  telemetry: Pick<PrinterTelemetrySnapshot, "stage_code" | "stage_label" | "state"> | null | undefined
): StageDisplay {
  if (!telemetry) {
    return { code: null, label: "No telemetry", isPrinting: false };
  }
  const code = typeof telemetry.stage_code === "number" ? telemetry.stage_code : null;
  const rawLabel = telemetry.stage_label?.trim();
  const label =
    rawLabel ||
    (code != null ? FALLBACK_STAGE_LABELS[code] ?? `Stage ${code}` : telemetry.state);
  return {
    code,
    label,
    isPrinting: code === 0,
  };
}

export function formatEtaMinutes(minutes: number | null | undefined): string {
  if (typeof minutes !== "number" || !Number.isFinite(minutes) || minutes <= 0) {
    return "—";
  }
  const total = Math.round(minutes);
  const h = Math.floor(total / 60);
  const m = total % 60;
  return h > 0 ? `${h}h ${m}m` : `${m}m`;
}

export function formatCountdownMmSs(seconds: number | null | undefined): string {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds <= 0) {
    return "00:00";
  }
  const total = Math.max(0, Math.round(seconds));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const pad = (n: number) => String(n).padStart(2, "0");
  return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
}

export function formatElapsedDuration(seconds: number | null | undefined): string {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds <= 0) {
    return "0m";
  }
  const totalMins = Math.floor(seconds / 60);
  const h = Math.floor(totalMins / 60);
  const m = totalMins % 60;
  if (h > 0) {
    return `${h}h ${String(m).padStart(2, "0")}m`;
  }
  if (totalMins === 0) {
    return `${Math.round(seconds)}s`;
  }
  return `${m}m`;
}

/**
 * Only allow loopback/in-project/data URLs for snapshot rendering so a tampered payload
 * can never trigger an external network request (strict CSP & zero-CDN invariant).
 */
export function resolveSafeSnapshotUrl(
  rawUrl: string | null | undefined,
  cacheBustToken: string | null | undefined,
  resolveAssetUrl: (u: string | null | undefined) => string | null
): string | null {
  if (typeof rawUrl !== "string" || !rawUrl.trim()) return null;
  const trimmed = rawUrl.trim();
  const isSafe =
    trimmed.startsWith("/projects/") ||
    trimmed.startsWith("data:image/") ||
    /^http:\/\/(127\.0\.0\.1|localhost)(:\d+)?\//i.test(trimmed);
  if (!isSafe) return null;

  const resolved = resolveAssetUrl(trimmed);
  if (!resolved) return null;
  if (!cacheBustToken || resolved.startsWith("data:")) {
    return resolved;
  }
  const sep = resolved.includes("?") ? "&" : "?";
  return `${resolved}${sep}t=${encodeURIComponent(cacheBustToken)}`;
}

/**
 * Build inline SVG polylines for nozzle and bed actual/target temperatures from
 * `PrintMonitorStatus.temp_history` (`[elapsed_s, nozzle_c, nozzle_tgt_c, bed_c, bed_tgt_c]`).
 */
export function buildTempSparklinePaths(
  history: TempHistoryPoint[],
  width = 280,
  height = 56,
  padding = 4
): TempSparklineGeometry | null {
  if (!Array.isArray(history) || history.length === 0) {
    return null;
  }
  const valid = history.filter(
    (pt) =>
      Array.isArray(pt) &&
      pt.length === 5 &&
      pt.every((n) => typeof n === "number" && Number.isFinite(n))
  );
  if (valid.length === 0) return null;

  const minT = valid[0][0];
  const maxT = valid[valid.length - 1][0];
  const spanSeconds = Math.max(0, maxT - minT);

  let rawMinTemp = Number.POSITIVE_INFINITY;
  let rawMaxTemp = Number.NEGATIVE_INFINITY;
  for (const [, noz, nozTgt, bed, bedTgt] of valid) {
    for (const v of [noz, nozTgt, bed, bedTgt]) {
      if (v > 0 || rawMinTemp === Number.POSITIVE_INFINITY) {
        if (v < rawMinTemp) rawMinTemp = v;
        if (v > rawMaxTemp) rawMaxTemp = v;
      }
    }
  }
  const minTempC = Math.max(0, Math.floor(Math.min(rawMinTemp, 20) / 10) * 10);
  const maxTempC = Math.max(minTempC + 20, Math.ceil((rawMaxTemp + 10) / 10) * 10);

  const innerW = Math.max(1, width - padding * 2);
  const innerH = Math.max(1, height - padding * 2);

  const toX = (elapsed: number, idx: number): number => {
    if (valid.length === 1) return padding;
    if (spanSeconds > 0) {
      return padding + ((elapsed - minT) / spanSeconds) * innerW;
    }
    return padding + (idx / (valid.length - 1)) * innerW;
  };

  const toY = (temp: number): number => {
    const ratio = (temp - minTempC) / (maxTempC - minTempC);
    const clamped = Math.min(1, Math.max(0, ratio));
    return padding + (1 - clamped) * innerH;
  };

  const makePath = (colIdx: 1 | 2 | 3 | 4): string => {
    if (valid.length === 1) {
      const y = toY(valid[0][colIdx]).toFixed(1);
      return `M ${padding.toFixed(1)} ${y} L ${(width - padding).toFixed(1)} ${y}`;
    }
    return valid
      .map((pt, i) => {
        const x = toX(pt[0], i).toFixed(1);
        const y = toY(pt[colIdx]).toFixed(1);
        return `${i === 0 ? "M" : "L"} ${x} ${y}`;
      })
      .join(" ");
  };

  const latest = valid[valid.length - 1];
  return {
    nozzlePath: makePath(1),
    nozzleTargetPath: makePath(2),
    bedPath: makePath(3),
    bedTargetPath: makePath(4),
    minTempC,
    maxTempC,
    spanSeconds,
    latestNozzleC: latest[1],
    latestBedC: latest[3],
  };
}

/**
 * Convert a bed bounding box `[min_x, min_y, max_x, max_y]` (mm, origin front-left)
 * into top-down SVG coordinates (`0..bedSizeMm`, top = rear Y=256, bottom = front Y=0).
 */
export function plateBboxToSvgRect(
  bboxMm: [number, number, number, number],
  bedSizeMm = P2S_BED_SIZE_MM
): SvgRect {
  const clamp = (v: number) => Math.min(bedSizeMm, Math.max(0, v));
  const minX = clamp(Math.min(bboxMm[0], bboxMm[2]));
  const maxX = clamp(Math.max(bboxMm[0], bboxMm[2]));
  const minY = clamp(Math.min(bboxMm[1], bboxMm[3]));
  const maxY = clamp(Math.max(bboxMm[1], bboxMm[3]));

  const x = minX;
  const y = bedSizeMm - maxY;
  const width = Math.max(4, maxX - minX);
  const height = Math.max(4, maxY - minY);
  return { x, y, width, height };
}

/**
 * Evaluate Skip-Objects safety gates (mirrors backend `verify_skip_objects`),
 * including the hard guard preventing skipping all remaining objects.
 */
export function evaluateSkipObjectsState(params: {
  plateObjects: PlateObjectInfo[];
  telemetrySkippedIds?: number[] | null;
  monitorSkippedIds?: number[] | null;
  selectedIds: number[];
  labelObjectEnabled: boolean;
  printerState: PrinterRunState | null | undefined;
  humanSkipConfirmed: boolean;
}): SkipObjectsEvaluation {
  const {
    plateObjects,
    telemetrySkippedIds,
    monitorSkippedIds,
    selectedIds,
    labelObjectEnabled,
    printerState,
    humanSkipConfirmed,
  } = params;

  const skippedSet = new Set<number>();
  for (const obj of plateObjects) {
    if (obj.skipped) skippedSet.add(obj.identify_id);
  }
  for (const id of telemetrySkippedIds ?? []) {
    if (Number.isInteger(id)) skippedSet.add(id);
  }
  for (const id of monitorSkippedIds ?? []) {
    if (Number.isInteger(id)) skippedSet.add(id);
  }

  const activeObjects = plateObjects.filter((o) => !skippedSet.has(o.identify_id));
  const activeIdSet = new Set(activeObjects.map((o) => o.identify_id));
  const validSelectedIds = Array.from(
    new Set(selectedIds.filter((id) => activeIdSet.has(id)))
  ).sort((a, b) => a - b);

  const remainingAfterSkipCount = activeObjects.length - validSelectedIds.length;
  const wouldSkipAllRemaining =
    validSelectedIds.length > 0 && remainingAfterSkipCount <= 0;

  let blockReason: string | null = null;
  if (plateObjects.length < 2) {
    blockReason = "Skip Objects requires at least 2 sliced objects on the plate.";
  } else if (!labelObjectEnabled) {
    blockReason =
      "Object labeling (label_object_enabled) was not enabled when slicing this plate.";
  } else if (printerState !== "RUNNING" && printerState !== "PAUSE") {
    blockReason = "Skip Objects is available only while printing or paused.";
  } else if (wouldSkipAllRemaining) {
    blockReason =
      "Cannot skip all remaining objects — use Stop Print to cancel the job instead.";
  } else if (validSelectedIds.length === 0) {
    blockReason = "Select at least one failed object to skip.";
  } else if (!humanSkipConfirmed) {
    blockReason = "Check the confirmation box before sending Skip Objects.";
  }

  return {
    alreadySkippedIds: Array.from(skippedSet).sort((a, b) => a - b),
    activeObjects,
    validSelectedIds,
    remainingAfterSkipCount,
    wouldSkipAllRemaining,
    canSubmit: blockReason === null,
    blockReason,
  };
}

/**
 * Evaluate strictly human-only print control enablement (Pause / Resume / Stop).
 */
export function evaluatePrintControlGuards(params: {
  monitor: PrintMonitorStatus | null | undefined;
  telemetry: PrinterTelemetrySnapshot | null | undefined;
  humanIssueResolvedConfirmed: boolean;
}): PrintControlGuards {
  const { monitor, telemetry, humanIssueResolvedConfirmed } = params;
  const hmsAlerts = telemetry?.hms_alerts ?? [];
  const blockingResumeHms = hmsAlerts.filter(
    (h) =>
      h.severity === "critical" ||
      h.severity === "fail" ||
      HOTEND_CLUMPING_HMS_CODES.has(h.code.toUpperCase())
  );

  // Emergency pause targets the machine. All other actions require a bound monitor.
  const canPause = Boolean(telemetry?.online && (telemetry.state === "RUNNING" || telemetry.state === "PREPARE"));
  const bound = Boolean(monitor?.active && monitor.print_id && telemetry?.online && telemetry.active_job_name);
  const canResumeRaw = bound && monitor?.can_resume === true && telemetry?.state === "PAUSE";
  const canStop = bound && monitor?.can_stop === true && isPrinterStateActive(telemetry?.state);

  let resumeBlockedReason: string | null = null;
  if (canResumeRaw) {
    if (blockingResumeHms.length > 0) {
      resumeBlockedReason = `Resume blocked by active critical/clumping HMS: ${blockingResumeHms
        .map((h) => h.code)
        .join(", ")}`;
    } else if (!humanIssueResolvedConfirmed) {
      resumeBlockedReason =
        "Confirm you physically inspected the bed/nozzle and resolved the issue.";
    }
  }

  return {
    canPause,
    canResumeRaw,
    canResumeSubmit:
      canResumeRaw && blockingResumeHms.length === 0 && humanIssueResolvedConfirmed,
    blockingResumeHms,
    resumeBlockedReason,
    canStop,
  };
}

export function evaluateAirQualityCardState(
  airTimers: AirQualityTimerState | null | undefined,
  telemetry: PrinterTelemetrySnapshot | null | undefined,
  fallbackMaterials?: string[] | null
): AirQualityCardState {
  const fallbackIsPetgCf = Boolean(
    fallbackMaterials?.some((m) => /petg|cf/i.test(m))
  );
  const materialProfile: "pla_basic" | "petg_cf" | "other" =
    airTimers?.material_profile ?? (fallbackIsPetgCf ? "petg_cf" : "pla_basic");
  const isPetgCf = materialProfile === "petg_cf";
  const materialLabel =
    materialProfile === "petg_cf"
      ? "PETG-CF"
      : materialProfile === "pla_basic"
        ? "PLA Basic"
        : "Other Filament";

  const bedTempC = telemetry?.online ? telemetry.bed_temp_c : 0;
  const bedSafeToRemove =
    airTimers?.bed_safe_to_remove === true &&
    telemetry?.state === "FINISH" &&
    bedTempC > 0 && bedTempC < PETG_CF_SAFE_BED_TEMP_C &&
    airTimers.bed_temp_c > 0 && airTimers.bed_temp_c < PETG_CF_SAFE_BED_TEMP_C;
  const petgCooldownActive = Boolean(
    airTimers?.petg_cf_cooldown_active || (isPetgCf && !bedSafeToRemove)
  );
  const targetS = airTimers?.post_print_purify_target_s ?? 1200;
  const remainingS = airTimers?.post_print_purify_remaining_s ?? 0;
  const postPrintPurifyActive = Boolean(airTimers?.post_print_purify_active);
  const progressPct =
    targetS > 0
      ? Math.min(100, Math.max(0, ((targetS - remainingS) / targetS) * 100))
      : 100;

  const pla2hThresholdReached = Boolean(airTimers?.pla_2h_threshold_reached);
  const windowVentilationRequired = Boolean(
    airTimers?.window_ventilation_required || isPetgCf || pla2hThresholdReached
  );
  const hepaCarbonRequired = Boolean(
    airTimers?.hepa_carbon_required ?? true
  );

  const bedCooldownText = bedSafeToRemove
    ? `Bed ${bedTempC} °C (< ${PETG_CF_SAFE_BED_TEMP_C} °C) — safe to flex Textured PEI plate.`
    : bedTempC >= PETG_CF_SAFE_BED_TEMP_C
      ? `Wait: Bed ${bedTempC} °C → < ${PETG_CF_SAFE_BED_TEMP_C} °C before flexing Textured PEI plate.`
      : "Wait for confirmed print completion and a bed reading below 35 °C before flexing the plate.";

  const defaultAdvisory = isPetgCf
    ? "Crack window for micro-ventilation, run HEPA H13 + granular carbon purifier on High during print + 20 min after. NEVER dry-sand PETG-CF indoors."
    : pla2hThresholdReached
      ? "PLA session reached >= 2 h in 15 m² office: crack window for micro-ventilation and keep HEPA H13 + carbon purifier running."
      : "Run HEPA H13 + granular carbon purifier beside P2S; crack window if session reaches 2 h.";

  return {
    materialProfile,
    materialLabel,
    isPetgCf,
    elapsedPrintLabel: formatElapsedDuration(airTimers?.elapsed_print_s ?? 0),
    windowVentilationRequired,
    pla2hThresholdReached,
    hepaCarbonRequired,
    postPrintPurifyActive,
    postPrintPurifyCountdown: formatCountdownMmSs(remainingS),
    postPrintPurifyProgressPct: progressPct,
    petgCooldownActive,
    bedTempC,
    bedSafeToRemove,
    bedCooldownText,
    advisoryText: airTimers?.advisory_text?.trim() || defaultAdvisory,
  };
}

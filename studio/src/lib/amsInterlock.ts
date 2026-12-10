import type {
  AmsTrayInfo,
  CalibrationProfile,
  PrinterTelemetrySnapshot,
  StagedPrintTicket,
} from "../types/studio";

export const DEFAULT_AMS_PLA_MAX_TEMP_C = 48;
export const AMS_DRY_MIN_TEMP_C = 30;
export const AMS_DRY_MAX_TEMP_C = 85;
export const AMS_DRY_MIN_DURATION_H = 1;
export const AMS_DRY_MAX_DURATION_H = 24;
export const DEFAULT_AMS_FLUSH_WARN_RATIO = 0.25;

const UNKNOWN_MATERIAL_TOKENS = new Set([
  "",
  "unknown",
  "none",
  "?",
  "n/a",
  "generic",
  "custom",
  "other",
]);

const LOW_TEMP_POLYMER_TOKENS = ["pla", "tpu", "pva", "bvoh"] as const;

export interface TrayPolymerCheck {
  sensitive: boolean;
  unknown: boolean;
  label: string;
}

export interface BlockingAmsTray extends TrayPolymerCheck {
  slot: number;
}

export interface AmsDryingInterlockInput {
  tempC: number;
  durationH: number;
  plaRemovedConfirmed: boolean;
  rotateTray: boolean;
  telemetry: PrinterTelemetrySnapshot | null | undefined;
  calibration: Partial<CalibrationProfile> | null | undefined;
  amsId?: number | null;
}

export interface PrintNozzleStatus {
  reportedMm: number | null;
  expectedMm: number;
  reportedLabel: string;
  unknown: boolean;
  mismatch: boolean;
  blockedReason: string | null;
}

export interface PrintPlateStatus {
  reportedRaw: string | null;
  reportedCanonical: string;
  expectedCanonical: string;
  reportedLabel: string;
  expectedLabel: string;
  unreported: boolean;
  mismatch: boolean;
  warningReason: string | null;
  blockedReason: string | null;
}

export interface AmsDryingInterlockResult {
  plaMaxTempC: number;
  tempValid: boolean;
  durationValid: boolean;
  requiresPlaRemoval: boolean;
  hasExternal24v: boolean;
  printerActive: boolean;
  traysToCheck: AmsTrayInfo[];
  blockingPlaTrays: BlockingAmsTray[];
  hardBlockedReason: string | null;
}

const PLATE_TYPE_ALIASES: Record<string, string> = {
  textured_plate: "textured_pei",
  textured_pei: "textured_pei",
  textured_pei_plate: "textured_pei",
  pei_textured: "textured_pei",
  hot_plate: "smooth_pei",
  smooth_pei: "smooth_pei",
  smooth_pei_plate: "smooth_pei",
  high_temp: "smooth_pei",
  high_temp_plate: "smooth_pei",
  high_temp_pei: "smooth_pei",
  eng_plate: "engineering_plate",
  engineering: "engineering_plate",
  engineering_plate: "engineering_plate",
  cool_plate: "cool_plate",
  cool: "cool_plate",
  supertack: "cool_plate",
  supertack_plate: "cool_plate",
};

const PLATE_TYPE_LABELS: Record<string, string> = {
  textured_pei: "Textured PEI",
  smooth_pei: "Smooth PEI",
  engineering_plate: "Engineering Plate",
  cool_plate: "Cool / SuperTack Plate",
};

/**
 * Normalize Bambu MQTT / Studio build plate identifiers to canonical harness names.
 * Returns `""` for unset / `"auto"` / `"none"` / `"unknown"`.
 */
export function normalizePlateType(raw: string | null | undefined): string {
  if (!raw) {
    return "";
  }
  const cleaned = raw
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "");
  if (!cleaned || cleaned === "auto" || cleaned === "none" || cleaned === "unknown") {
    return "";
  }
  if (cleaned in PLATE_TYPE_ALIASES) {
    return PLATE_TYPE_ALIASES[cleaned];
  }
  const stripped = cleaned.replace(/_plate$/, "");
  return PLATE_TYPE_ALIASES[stripped] ?? stripped;
}

/** Format a canonical or raw build plate name for human Pre-Flight display. */
export function formatPlateTypeLabel(raw: string | null | undefined): string {
  const canonical = normalizePlateType(raw);
  if (!canonical) {
    return "Unreported (IDLE)";
  }
  return PLATE_TYPE_LABELS[canonical] ?? (raw?.trim() || canonical);
}

/**
 * Resolve the discovered primary AMS unit ID from live telemetry, defaulting to `0`.
 */
export function resolvePrimaryAmsId(
  telemetry: PrinterTelemetrySnapshot | null | undefined
): number {
  const raw = telemetry?.primary_ams_id;
  if (typeof raw === "number" && Number.isInteger(raw) && raw >= 0) {
    return raw;
  }
  if (telemetry && telemetry.ams_trays.length > 0) {
    if (telemetry.ams_trays.some((t) => (t as Partial<AmsTrayInfo>).ams_id === 0)) {
      return 0;
    }
    const firstId = (telemetry.ams_trays[0] as Partial<AmsTrayInfo>).ams_id;
    if (typeof firstId === "number" && Number.isInteger(firstId) && firstId >= 0) {
      return firstId;
    }
  }
  return 0;
}

/**
 * Evaluate installed build plate telemetry against the staged ticket / calibration expectation.
 *
 * Mirrors backend `verify_print_execution`:
 * - Hard-blocks ONLY when reported `plate_type` is non-empty (after normalizing `"auto"` -> `""`)
 *   AND explicitly mismatches the expected plate.
 * - Emits a non-blocking amber warning when `plate_type` is unreported in `IDLE` (relying on
 *   human checklist confirmation).
 */
export function evaluatePrintPlateStatus(
  telemetry: PrinterTelemetrySnapshot | null | undefined,
  stagedPrint: Pick<StagedPrintTicket, "expected_plate_type"> | null | undefined,
  calibration: Partial<CalibrationProfile> | null | undefined
): PrintPlateStatus {
  const expectedRaw = stagedPrint?.expected_plate_type ?? calibration?.plate_type ?? "textured_pei";
  const expectedCanonical = normalizePlateType(expectedRaw) || "textured_pei";
  const expectedLabel = formatPlateTypeLabel(expectedCanonical);

  const reportedRaw = telemetry?.plate_type ?? null;
  const reportedCanonical = normalizePlateType(reportedRaw);
  const unreported = telemetry != null && !reportedCanonical;
  const mismatch =
    telemetry != null && Boolean(reportedCanonical) && reportedCanonical !== expectedCanonical;
  const reportedLabel = reportedCanonical
    ? formatPlateTypeLabel(reportedCanonical)
    : "Unreported (IDLE)";

  let warningReason: string | null = null;
  let blockedReason: string | null = null;
  if (mismatch) {
    blockedReason = `Build plate mismatch: printer reports ${reportedLabel} but plate expects ${expectedLabel}.`;
  } else if (unreported) {
    warningReason = `Build plate unreported in ${telemetry.state} telemetry (common before marker scan) — confirm ${expectedLabel} is installed via checklist.`;
  }

  return {
    reportedRaw,
    reportedCanonical,
    expectedCanonical,
    reportedLabel,
    expectedLabel,
    unreported,
    mismatch,
    warningReason,
    blockedReason,
  };
}

/**
 * Resolve the AMS 2 Pro PLA-safe temperature ceiling from `CalibrationProfile`,
 * fail-closed clamped at `<= 48 °C` so missing/invalid calibration can never weaken
 * the PLA Vicat softening interlock.
 */
export function resolveAmsPlaMaxTempC(
  calibration: Partial<CalibrationProfile> | null | undefined
): number {
  const raw = calibration?.ams_pla_max_dry_temp_c;
  if (typeof raw === "number" && Number.isFinite(raw) && raw >= AMS_DRY_MIN_TEMP_C) {
    return Math.min(DEFAULT_AMS_PLA_MAX_TEMP_C, raw);
  }
  return DEFAULT_AMS_PLA_MAX_TEMP_C;
}

/**
 * Resolve the AMS flush waste warning ratio from `CalibrationProfile` (default 25%).
 */
export function resolveFlushWarnRatio(
  calibration: Partial<CalibrationProfile> | null | undefined
): number {
  const raw = calibration?.ams_flush_warn_ratio;
  if (typeof raw === "number" && Number.isFinite(raw) && raw > 0 && raw <= 1) {
    return raw;
  }
  return DEFAULT_AMS_FLUSH_WARN_RATIO;
}

/**
 * Check if an AMS tray contains low-softening-point PLA/PLA+/TPU/PVA/BVOH or unknown
 * material. Mirrors backend `contracts.py` (`AmsTrayInfo`) and `print_guard.py`
 * (`validate_ams_drying`) fail-closed safety interlock.
 */
export function isTrayPlaSensitiveOrUnknown(tray: {
  present: boolean;
  material_type?: string;
  tray_sub_brands?: string;
}): TrayPolymerCheck {
  if (!tray.present) {
    return { sensitive: false, unknown: false, label: "Empty" };
  }
  const mat = (tray.material_type ?? "").trim().toLowerCase();
  const sub = (tray.tray_sub_brands ?? "").trim().toLowerCase();
  const combined = `${mat} ${sub}`.trim();

  if (UNKNOWN_MATERIAL_TOKENS.has(mat) && UNKNOWN_MATERIAL_TOKENS.has(sub)) {
    return { sensitive: true, unknown: true, label: "Unknown spool" };
  }
  if (LOW_TEMP_POLYMER_TOKENS.some((tok) => combined.includes(tok))) {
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

/**
 * Resolve the active AMS trays to inspect, preferring live telemetry and falling back
 * to the workshop calibration slot map when live tray telemetry is absent.
 * When `amsId` is specified, trays carrying `ams_id` are scoped to that AMS unit, while
 * any tray omitting `ams_id` is retained (fail-closed).
 */
export function resolveTraysToCheck(
  telemetry: PrinterTelemetrySnapshot | null | undefined,
  calibration: Partial<CalibrationProfile> | null | undefined,
  amsId?: number | null
): AmsTrayInfo[] {
  const targetAmsId =
    typeof amsId === "number" && Number.isInteger(amsId) && amsId >= 0 ? amsId : null;

  if (telemetry && telemetry.ams_trays.length > 0) {
    if (targetAmsId === null) {
      return telemetry.ams_trays;
    }
    return telemetry.ams_trays.filter((t) => {
      const trayAmsId = (t as Partial<AmsTrayInfo>).ams_id;
      return trayAmsId == null || trayAmsId === targetAmsId;
    });
  }
  if (calibration?.ams_slots && calibration.ams_slots.length > 0) {
    if (targetAmsId !== null && targetAmsId !== 0) {
      return [];
    }
    return calibration.ams_slots.map((s) => ({
      ams_id: 0,
      slot: s.slot,
      tray_id: s.slot - 1,
      present: true,
      material_type: s.material_id,
      tray_sub_brands: `${s.color_name} ${s.material_id}`,
      color_hex: s.color_hex,
      remain_pct: null,
      nozzle_temp_min_c: null,
      nozzle_temp_max_c: null,
      drying_temp_c: null,
      drying_time_h: null,
      tag_uid: null,
      tray_uuid: null,
    }));
  }
  return [];
}

/**
 * Safely inspect `telemetry.nozzle_diameter_mm` (which may be `null` when unreported)
 * against the staged ticket / calibration expectation without throwing.
 */
export function evaluatePrintNozzleStatus(
  telemetry: PrinterTelemetrySnapshot | null | undefined,
  stagedPrint: Pick<StagedPrintTicket, "expected_nozzle_mm"> | null | undefined,
  calibration: Partial<CalibrationProfile> | null | undefined
): PrintNozzleStatus {
  const expectedRaw = stagedPrint?.expected_nozzle_mm ?? calibration?.nozzle_diameter_mm ?? 0.4;
  const expectedMm =
    typeof expectedRaw === "number" && Number.isFinite(expectedRaw) && expectedRaw > 0
      ? expectedRaw
      : 0.4;
  const rawReported = telemetry?.nozzle_diameter_mm ?? null;
  const reportedMm =
    typeof rawReported === "number" && Number.isFinite(rawReported) && rawReported > 0
      ? rawReported
      : null;
  const reportedLabel = reportedMm != null ? `${reportedMm.toFixed(1)} mm` : "Unknown";
  const unknown = telemetry != null && reportedMm == null;
  const mismatch =
    telemetry != null && reportedMm != null && Math.abs(reportedMm - expectedMm) > 0.01;

  let blockedReason: string | null = null;
  if (unknown) {
    blockedReason = `Nozzle diameter Unknown in printer telemetry (expected ${expectedMm.toFixed(1)} mm) — verify installed nozzle before starting print.`;
  } else if (mismatch) {
    blockedReason = `Nozzle diameter mismatch: printer reports ${reportedLabel} but plate expects ${expectedMm.toFixed(1)} mm.`;
  }

  return {
    reportedMm,
    expectedMm,
    reportedLabel,
    unknown,
    mismatch,
    blockedReason,
  };
}

/**
 * Pure fail-closed UI interlock evaluator for AMS 2 Pro active drying.
 * Mirrors backend `validate_ams_drying`:
 * - Hard-blocks missing/offline/unknown printer telemetry
 * - Hard-blocks non-finite or out-of-bounds temperature (30–85 °C) and duration (1–24 h)
 * - Hard-blocks >48 °C (or calibration cap) if any PLA/PLA+/TPU/PVA/BVOH/unknown tray is loaded
 * - Hard-blocks >48 °C unless human explicitly confirms physical PLA removal
 * - Hard-blocks drying during active print without external 24V/4A adapter
 * - Hard-blocks spool rotation during active print
 */
export function evaluateAmsDryingInterlock(
  input: AmsDryingInterlockInput
): AmsDryingInterlockResult {
  const { tempC, durationH, plaRemovedConfirmed, rotateTray, telemetry, calibration, amsId } = input;
  const plaMaxTempC = resolveAmsPlaMaxTempC(calibration);
  const traysToCheck = resolveTraysToCheck(telemetry, calibration, amsId);
  const blockingPlaTrays: BlockingAmsTray[] = traysToCheck
    .map((t) => ({ slot: t.slot, ...isTrayPlaSensitiveOrUnknown(t) }))
    .filter((t) => t.sensitive);

  const tempFinite = typeof tempC === "number" && Number.isFinite(tempC);
  const durationFinite = typeof durationH === "number" && Number.isFinite(durationH);
  const tempValid =
    tempFinite && tempC >= AMS_DRY_MIN_TEMP_C && tempC <= AMS_DRY_MAX_TEMP_C;
  const durationValid =
    durationFinite &&
    durationH >= AMS_DRY_MIN_DURATION_H &&
    durationH <= AMS_DRY_MAX_DURATION_H;
  const requiresPlaRemoval = !tempFinite || tempC > plaMaxTempC;
  const hasExternal24v = Boolean(
    telemetry?.has_external_24v_adapter ?? calibration?.has_external_24v_adapter ?? false
  );
  const printerActive =
    telemetry?.state === "RUNNING" ||
    telemetry?.state === "PREPARE" ||
    telemetry?.state === "PAUSE";

  let hardBlockedReason: string | null = null;

  if (!telemetry) {
    hardBlockedReason =
      "HARD BLOCK: Printer telemetry unavailable — reconnect P2S before starting AMS drying.";
  } else if (
    telemetry.online === false ||
    telemetry.state === "OFFLINE" ||
    telemetry.state === "UNKNOWN"
  ) {
    const stateLabel = telemetry.online === false ? "OFFLINE" : telemetry.state;
    hardBlockedReason = `HARD BLOCK: Printer is ${stateLabel} — reconnect P2S before starting AMS drying.`;
  } else if (!tempValid) {
    hardBlockedReason = `Temperature outside ${AMS_DRY_MIN_TEMP_C}–${AMS_DRY_MAX_TEMP_C} °C bounds`;
  } else if (!durationValid) {
    hardBlockedReason = `Duration outside ${AMS_DRY_MIN_DURATION_H}–${AMS_DRY_MAX_DURATION_H} h bounds`;
  } else if (requiresPlaRemoval && blockingPlaTrays.length > 0) {
    const slots = blockingPlaTrays.map((t) => `Slot ${t.slot} (${t.label})`).join(", ");
    hardBlockedReason = `HARD BLOCK (>${plaMaxTempC} °C): Remove PLA / PLA+ / TPU / PVA / BVOH / unknown spools first — detected in ${slots}.`;
  } else if (requiresPlaRemoval && !plaRemovedConfirmed) {
    hardBlockedReason = `HARD BLOCK (>${plaMaxTempC} °C): Explicit human confirmation of physical PLA / PLA+ / TPU / PVA / BVOH / unknown spool removal required.`;
  } else if (printerActive && !hasExternal24v) {
    hardBlockedReason =
      "HARD BLOCK: P2S Combo requires external 24V/4A adapter to dry while printing.";
  } else if (printerActive && rotateTray) {
    hardBlockedReason = "HARD BLOCK: Cannot rotate AMS tray during active print.";
  }

  return {
    plaMaxTempC,
    tempValid,
    durationValid,
    requiresPlaRemoval,
    hasExternal24v,
    printerActive,
    traysToCheck,
    blockingPlaTrays,
    hardBlockedReason,
  };
}

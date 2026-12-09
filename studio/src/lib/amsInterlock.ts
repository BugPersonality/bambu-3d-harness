import type {
  AmsTrayInfo,
  CalibrationProfile,
  PrinterTelemetrySnapshot,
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
 */
export function resolveTraysToCheck(
  telemetry: PrinterTelemetrySnapshot | null | undefined,
  calibration: Partial<CalibrationProfile> | null | undefined
): AmsTrayInfo[] {
  if (telemetry && telemetry.ams_trays.length > 0) {
    return telemetry.ams_trays;
  }
  if (calibration?.ams_slots && calibration.ams_slots.length > 0) {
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
    }));
  }
  return [];
}

/**
 * Pure fail-closed UI interlock evaluator for AMS 2 Pro active drying.
 * Mirrors backend `validate_ams_drying`:
 * - Hard-blocks offline/unknown printer
 * - Hard-blocks non-finite or out-of-bounds temperature (30–85 °C) and duration (1–24 h)
 * - Hard-blocks >48 °C (or calibration cap) if any PLA/TPU/PVA/BVOH/unknown tray is loaded
 * - Hard-blocks >48 °C unless human explicitly confirms physical PLA removal
 * - Hard-blocks drying during active print without external 24V/4A adapter
 * - Hard-blocks spool rotation during active print
 */
export function evaluateAmsDryingInterlock(
  input: AmsDryingInterlockInput
): AmsDryingInterlockResult {
  const { tempC, durationH, plaRemovedConfirmed, rotateTray, telemetry, calibration } = input;
  const plaMaxTempC = resolveAmsPlaMaxTempC(calibration);
  const traysToCheck = resolveTraysToCheck(telemetry, calibration);
  const blockingPlaTrays: BlockingAmsTray[] = traysToCheck
    .map((t) => ({ slot: t.slot, ...isTrayPlaSensitiveOrUnknown(t) }))
    .filter((t) => t.sensitive);

  const tempValid = Number.isFinite(tempC);
  const durationValid = Number.isFinite(durationH);
  const requiresPlaRemoval = !tempValid || tempC > plaMaxTempC;
  const hasExternal24v = Boolean(
    telemetry?.has_external_24v_adapter ?? calibration?.has_external_24v_adapter ?? false
  );
  const printerActive =
    telemetry?.state === "RUNNING" ||
    telemetry?.state === "PREPARE" ||
    telemetry?.state === "PAUSE";

  let hardBlockedReason: string | null = null;

  if (
    telemetry?.online === false ||
    telemetry?.state === "OFFLINE" ||
    telemetry?.state === "UNKNOWN"
  ) {
    const stateLabel = telemetry?.online === false ? "OFFLINE" : (telemetry?.state ?? "OFFLINE");
    hardBlockedReason = `HARD BLOCK: Printer is ${stateLabel} — reconnect P2S before starting AMS drying.`;
  } else if (!tempValid || tempC < AMS_DRY_MIN_TEMP_C || tempC > AMS_DRY_MAX_TEMP_C) {
    hardBlockedReason = `Temperature outside ${AMS_DRY_MIN_TEMP_C}–${AMS_DRY_MAX_TEMP_C} °C bounds`;
  } else if (
    !durationValid ||
    durationH <= 0 ||
    durationH > AMS_DRY_MAX_DURATION_H
  ) {
    hardBlockedReason = `Duration outside ${AMS_DRY_MIN_DURATION_H}–${AMS_DRY_MAX_DURATION_H} h bounds`;
  } else if (requiresPlaRemoval && blockingPlaTrays.length > 0) {
    const slots = blockingPlaTrays.map((t) => `Slot ${t.slot} (${t.label})`).join(", ");
    hardBlockedReason = `HARD BLOCK (>${plaMaxTempC} °C): Remove PLA/TPU/unknown spools first — detected in ${slots}.`;
  } else if (requiresPlaRemoval && !plaRemovedConfirmed) {
    hardBlockedReason = `HARD BLOCK (>${plaMaxTempC} °C): Explicit human confirmation of physical PLA removal required.`;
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

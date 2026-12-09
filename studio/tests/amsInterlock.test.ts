import test from "node:test";
import assert from "node:assert/strict";
import {
  DEFAULT_AMS_FLUSH_WARN_RATIO,
  DEFAULT_AMS_PLA_MAX_TEMP_C,
  evaluateAmsDryingInterlock,
  isTrayPlaSensitiveOrUnknown,
  resolveAmsPlaMaxTempC,
  resolveFlushWarnRatio,
  resolveTraysToCheck,
} from "../src/lib/amsInterlock.ts";
import type { CalibrationProfile, PrinterTelemetrySnapshot } from "../src/types/studio.ts";

function makeIdleTelemetry(
  overrides: Partial<PrinterTelemetrySnapshot> = {}
): PrinterTelemetrySnapshot {
  return {
    mode: "mock",
    online: true,
    state: "IDLE",
    nozzle_diameter_mm: 0.4,
    nozzle_temp_c: 26,
    nozzle_target_c: 0,
    bed_temp_c: 24,
    bed_target_c: 0,
    ams_trays: [
      { slot: 1, present: true, material_type: "PLA", tray_sub_brands: "PLA Basic Yellow" },
      { slot: 2, present: true, material_type: "PLA", tray_sub_brands: "PLA Basic White" },
      { slot: 3, present: true, material_type: "PLA", tray_sub_brands: "PLA Basic Red" },
      { slot: 4, present: true, material_type: "PETG-CF", tray_sub_brands: "PETG-CF Black" },
    ],
    hms_alerts: [],
    has_external_24v_adapter: false,
    ...overrides,
  };
}

test("resolveAmsPlaMaxTempC reads calibration and clamps fail-closed at <= 48 °C", () => {
  assert.equal(resolveAmsPlaMaxTempC(null), DEFAULT_AMS_PLA_MAX_TEMP_C);
  assert.equal(resolveAmsPlaMaxTempC({ ams_pla_max_dry_temp_c: 46 }), 46);
  // Never weakens the 48 °C PLA Vicat softening ceiling even if bad calibration passes > 48
  assert.equal(resolveAmsPlaMaxTempC({ ams_pla_max_dry_temp_c: 60 }), 48);
  assert.equal(resolveAmsPlaMaxTempC({ ams_pla_max_dry_temp_c: Number.NaN }), 48);
});

test("resolveFlushWarnRatio reads calibration with 0.25 fallback", () => {
  assert.equal(resolveFlushWarnRatio(null), DEFAULT_AMS_FLUSH_WARN_RATIO);
  assert.equal(resolveFlushWarnRatio({ ams_flush_warn_ratio: 0.2 }), 0.2);
  assert.equal(resolveFlushWarnRatio({ ams_flush_warn_ratio: 0 }), 0.25);
});

test("isTrayPlaSensitiveOrUnknown detects low-temp polymers and unknown/generic spools", () => {
  assert.deepEqual(isTrayPlaSensitiveOrUnknown({ present: false, material_type: "PLA" }), {
    sensitive: false,
    unknown: false,
    label: "Empty",
  });

  for (const mat of ["PLA", "PLA Basic", "PLA+", "TPU", "PVA", "BVOH"]) {
    const res = isTrayPlaSensitiveOrUnknown({ present: true, material_type: mat });
    assert.equal(res.sensitive, true, `Expected ${mat} to be sensitive`);
    assert.equal(res.unknown, false);
  }

  for (const unk of ["", "unknown", "NONE", "?", "n/a", "Generic", "custom", "other"]) {
    const res = isTrayPlaSensitiveOrUnknown({
      present: true,
      material_type: unk,
      tray_sub_brands: unk,
    });
    assert.equal(res.sensitive, true, `Expected ${JSON.stringify(unk)} to fail closed`);
    assert.equal(res.unknown, true);
  }

  // Generic PETG identifies as PETG (not unknown)
  assert.equal(
    isTrayPlaSensitiveOrUnknown({
      present: true,
      material_type: "PETG",
      tray_sub_brands: "Generic PETG",
    }).sensitive,
    false
  );
  assert.equal(
    isTrayPlaSensitiveOrUnknown({
      present: true,
      material_type: "PETG-CF",
      tray_sub_brands: "PETG-CF Black",
    }).sensitive,
    false
  );
});

test("resolveTraysToCheck prefers live telemetry and falls back to calibration slots", () => {
  const cal: CalibrationProfile = {
    ams_slots: [
      { slot: 1, material_id: "pla_basic", color_name: "Yellow", color_hex: "#F4D03F", finish: "satin" },
    ],
  };
  const fromCal = resolveTraysToCheck(makeIdleTelemetry({ ams_trays: [] }), cal);
  assert.equal(fromCal.length, 1);
  assert.equal(fromCal[0].material_type, "pla_basic");

  const fromTel = resolveTraysToCheck(makeIdleTelemetry(), cal);
  assert.equal(fromTel.length, 4);
});

test("evaluateAmsDryingInterlock enforces >48 °C PLA-melt, NaN, offline, 24V, and rotation interlocks", () => {
  const defaultTel = makeIdleTelemetry();
  const petgOnlyTel = makeIdleTelemetry({
    ams_trays: [
      { slot: 1, present: false, material_type: "" },
      { slot: 2, present: false, material_type: "" },
      { slot: 3, present: false, material_type: "" },
      { slot: 4, present: true, material_type: "PETG-CF", tray_sub_brands: "PETG-CF Black" },
    ],
  });

  // 1. Offline printer -> HARD BLOCK
  const offline = evaluateAmsDryingInterlock({
    tempC: 45,
    durationH: 6,
    plaRemovedConfirmed: false,
    rotateTray: false,
    telemetry: makeIdleTelemetry({ online: false, state: "OFFLINE" }),
    calibration: null,
  });
  assert.match(offline.hardBlockedReason ?? "", /OFFLINE/);

  // 2. NaN / empty / out-of-bounds temp or duration -> HARD BLOCK
  for (const badTemp of [Number.NaN, 29, 86]) {
    const r = evaluateAmsDryingInterlock({
      tempC: badTemp,
      durationH: 6,
      plaRemovedConfirmed: true,
      rotateTray: false,
      telemetry: petgOnlyTel,
      calibration: null,
    });
    assert.ok(r.hardBlockedReason, `Expected temp ${badTemp} to block`);
  }
  const badDur = evaluateAmsDryingInterlock({
    tempC: 45,
    durationH: Number.NaN,
    plaRemovedConfirmed: false,
    rotateTray: false,
    telemetry: defaultTel,
    calibration: null,
  });
  assert.ok(badDur.hardBlockedReason);

  // 3. 45 °C & 48 °C PLA-safe on IDLE -> ALLOWED
  assert.equal(
    evaluateAmsDryingInterlock({
      tempC: 45,
      durationH: 6,
      plaRemovedConfirmed: false,
      rotateTray: false,
      telemetry: defaultTel,
      calibration: null,
    }).hardBlockedReason,
    null
  );
  assert.equal(
    evaluateAmsDryingInterlock({
      tempC: 48,
      durationH: 6,
      plaRemovedConfirmed: false,
      rotateTray: false,
      telemetry: defaultTel,
      calibration: null,
    }).hardBlockedReason,
    null
  );

  // 4. 65 °C with PLA spools loaded -> HARD BLOCK even when human checkbox checked
  const plaBlocked = evaluateAmsDryingInterlock({
    tempC: 65,
    durationH: 8,
    plaRemovedConfirmed: true,
    rotateTray: false,
    telemetry: defaultTel,
    calibration: null,
  });
  assert.match(plaBlocked.hardBlockedReason ?? "", /HARD BLOCK.*Slot 1/);

  // 5. 65 °C with PETG-CF only, unconfirmed -> HARD BLOCK
  const unconfirmed = evaluateAmsDryingInterlock({
    tempC: 65,
    durationH: 8,
    plaRemovedConfirmed: false,
    rotateTray: false,
    telemetry: petgOnlyTel,
    calibration: null,
  });
  assert.match(unconfirmed.hardBlockedReason ?? "", /Explicit human confirmation/);

  // 6. 65 °C with PETG-CF only AND confirmed on IDLE -> ALLOWED
  assert.equal(
    evaluateAmsDryingInterlock({
      tempC: 65,
      durationH: 8,
      plaRemovedConfirmed: true,
      rotateTray: true,
      telemetry: petgOnlyTel,
      calibration: null,
    }).hardBlockedReason,
    null
  );

  // 7. Calibration tightening cap to 46 °C blocks 47 °C when PLA is present
  const tightened = evaluateAmsDryingInterlock({
    tempC: 47,
    durationH: 4,
    plaRemovedConfirmed: true,
    rotateTray: false,
    telemetry: defaultTel,
    calibration: { ams_pla_max_dry_temp_c: 46 },
  });
  assert.match(tightened.hardBlockedReason ?? "", />46 °C/);

  // 8. Active print without 24V adapter -> HARD BLOCK; with 24V + rotate -> HARD BLOCK; with 24V + no rotate -> ALLOWED
  const runningNo24v = evaluateAmsDryingInterlock({
    tempC: 45,
    durationH: 4,
    plaRemovedConfirmed: false,
    rotateTray: false,
    telemetry: makeIdleTelemetry({ state: "RUNNING", has_external_24v_adapter: false }),
    calibration: null,
  });
  assert.match(runningNo24v.hardBlockedReason ?? "", /24V\/4A/);

  const runningRotate = evaluateAmsDryingInterlock({
    tempC: 45,
    durationH: 4,
    plaRemovedConfirmed: false,
    rotateTray: true,
    telemetry: makeIdleTelemetry({ state: "RUNNING", has_external_24v_adapter: true }),
    calibration: null,
  });
  assert.match(runningRotate.hardBlockedReason ?? "", /rotate/i);

  assert.equal(
    evaluateAmsDryingInterlock({
      tempC: 45,
      durationH: 4,
      plaRemovedConfirmed: false,
      rotateTray: false,
      telemetry: makeIdleTelemetry({ state: "RUNNING", has_external_24v_adapter: true }),
      calibration: null,
    }).hardBlockedReason,
    null
  );
});

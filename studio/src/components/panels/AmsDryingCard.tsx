import { useEffect, useMemo, useState } from "react";
import { Flame, ShieldAlert } from "lucide-react";
import type { StudioStatePayload } from "../../types/studio";
import {
  AMS_DRY_MAX_DURATION_H,
  AMS_DRY_MAX_TEMP_C,
  AMS_DRY_MIN_DURATION_H,
  AMS_DRY_MIN_TEMP_C,
  evaluateAmsDryingInterlock,
  isTrayPlaSensitiveOrUnknown,
  resolvePrimaryAmsId,
} from "../../lib/amsInterlock";

export interface AmsDryingCardProps {
  actionsEnabled: boolean;
  payload: StudioStatePayload | null;
  onStartAmsDrying: (params: {
    temp_c: number;
    duration_h: number;
    human_pla_removed_confirmed: boolean;
    has_external_24v_adapter: boolean;
    rotate_tray: boolean;
    ams_id?: number;
  }) => Promise<void>;
}

export function AmsDryingCard({ payload, actionsEnabled, onStartAmsDrying }: AmsDryingCardProps) {
  const stagedDry = payload?.staged_ams_dry ?? null;
  const telemetry = payload?.telemetry ?? null;
  const calibration = payload?.calibration ?? null;

  const [dryTempC, setDryTempC] = useState<number>(stagedDry?.temp_c ?? 45);
  const [dryDurationH, setDryDurationH] = useState<number>(stagedDry?.duration_h ?? 6);
  const [plaRemovedConfirmed, setPlaRemovedConfirmed] = useState(false);
  const [rotateTray, setRotateTray] = useState(stagedDry?.rotate_tray ?? false);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!stagedDry) return;
    setDryTempC(stagedDry.temp_c);
    setDryDurationH(stagedDry.duration_h);
    setRotateTray(Boolean(stagedDry.rotate_tray));
    setPlaRemovedConfirmed(false);
  }, [stagedDry?.ticket_id, stagedDry?.temp_c, stagedDry?.duration_h, stagedDry?.rotate_tray]);

  useEffect(() => {
    setPlaRemovedConfirmed(false);
  }, [dryTempC, dryDurationH, rotateTray, stagedDry?.status, stagedDry?.ams_id]);

  const targetAmsId = stagedDry?.ams_id ?? resolvePrimaryAmsId(telemetry);

  const interlock = useMemo(
    () =>
      evaluateAmsDryingInterlock({
        tempC: dryTempC,
        durationH: dryDurationH,
        plaRemovedConfirmed,
        rotateTray,
        telemetry,
        calibration,
        amsId: targetAmsId,
      }),
    [dryTempC, dryDurationH, plaRemovedConfirmed, rotateTray, telemetry, calibration, targetAmsId]
  );

  const { plaMaxTempC, requiresPlaRemoval, hasExternal24v, traysToCheck, hardBlockedReason } =
    interlock;
  const blocked = hardBlockedReason || (
    !stagedDry || stagedDry.project_id !== payload?.active_project_id
      ? "Stage a drying ticket for this project first."
      : stagedDry.status !== "staged"
        ? `Drying ticket ${stagedDry.ticket_id} · ${stagedDry.status}. Check the AMS before continuing.`
        : dryTempC !== stagedDry.temp_c || dryDurationH !== stagedDry.duration_h || rotateTray !== stagedDry.rotate_tray
          ? "Parameters changed. Stage a matching ticket before confirming."
          : !actionsEnabled ? "Unlock Studio and refresh before confirming." : null
  );
  const tempDisplay = Number.isFinite(dryTempC) ? `${dryTempC} °C` : "-- °C";
  const durationDisplay = Number.isFinite(dryDurationH) ? `${dryDurationH} h` : "-- h";

  return (
    <section
      data-testid="ams-drying-card"
      className="rounded-xl bg-slate-900/90 border border-slate-700/80 p-3 space-y-2.5"
    >
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1.5 font-semibold text-slate-100">
          <Flame className="w-4 h-4 text-orange-400" />
          <span>AMS 2 Pro Dry</span>
        </div>
        <span className="text-[10px] font-mono text-slate-400">
          AMS {targetAmsId} · {stagedDry?.ticket_id ?? "No ticket"} · ≤{AMS_DRY_MAX_TEMP_C} °C
        </span>
      </div>

      {stagedDry && (
        <p className="text-[11px] text-slate-300">
          Ticket · {stagedDry.temp_c} °C / {stagedDry.duration_h} h · {stagedDry.rotate_tray ? "rotate" : "stationary"}
        </p>
      )}
      {/* Presets */}
      <div className="grid grid-cols-2 gap-1.5">
        <button
          type="button"
          onClick={() => {
            setDryTempC(45);
            setDryDurationH(6);
          }}
          className={`rounded-lg border px-2 py-1.5 text-[11px] font-medium cursor-pointer ${
            Number.isFinite(dryTempC) && dryTempC <= plaMaxTempC
              ? "bg-emerald-500/15 border-emerald-500/50 text-emerald-200"
              : "bg-slate-950 border-slate-800 text-slate-300"
          }`}
        >
          PLA Safe · 45 °C / 6 h
        </button>
        <button
          type="button"
          data-testid="preset-petg-dry-65"
          onClick={() => {
            setDryTempC(65);
            setDryDurationH(8);
          }}
          className={`rounded-lg border px-2 py-1.5 text-[11px] font-medium cursor-pointer ${
            Number.isFinite(dryTempC) && dryTempC > plaMaxTempC
              ? "bg-orange-500/20 border-orange-400/60 text-orange-200"
              : "bg-slate-950 border-slate-800 text-slate-300"
          }`}
        >
          PETG-CF · 65 °C / 8 h
        </button>
      </div>

      <div className="grid grid-cols-2 gap-2 text-[11px]">
        <label className="flex flex-col gap-1">
          <span className="text-slate-400">Target Temp (°C)</span>
          <input
            aria-label="AMS drying temperature Celsius"
            type="number"
            min={AMS_DRY_MIN_TEMP_C}
            max={AMS_DRY_MAX_TEMP_C}
            value={Number.isFinite(dryTempC) ? dryTempC : ""}
            onChange={(e) =>
              setDryTempC(e.target.value === "" ? Number.NaN : Number(e.target.value))
            }
            className="rounded-lg bg-slate-950 border border-slate-700 px-2 py-1 font-mono text-slate-100"
          />
        </label>
        <label className="flex flex-col gap-1">
          <span className="text-slate-400">Duration (hours)</span>
          <input
            aria-label="AMS drying duration hours"
            type="number"
            min={AMS_DRY_MIN_DURATION_H}
            max={AMS_DRY_MAX_DURATION_H}
            value={Number.isFinite(dryDurationH) ? dryDurationH : ""}
            onChange={(e) =>
              setDryDurationH(e.target.value === "" ? Number.NaN : Number(e.target.value))
            }
            className="rounded-lg bg-slate-950 border border-slate-700 px-2 py-1 font-mono text-slate-100"
          />
        </label>
      </div>

      {/* Active AMS Trays Inventory */}
      {traysToCheck.length > 0 && (
        <div className="grid grid-cols-2 gap-1 text-[10px] font-mono">
          {traysToCheck.map((t) => {
            const check = isTrayPlaSensitiveOrUnknown(t);
            const hazard = requiresPlaRemoval && check.sensitive;
            return (
              <div
                key={`dry-tray-${t.ams_id ?? 0}-${t.slot}`}
                className={`rounded px-2 py-1 border flex items-center justify-between gap-2 min-w-0 ${
                  hazard
                    ? "bg-red-950/60 border-red-500/70 text-red-200"
                    : "bg-slate-950/70 border-slate-800 text-slate-300"
                }`}
              >
                <span className="min-w-0 [overflow-wrap:anywhere]">
                  S{t.slot}: {check.label}
                </span>
                {hazard && <span className="shrink-0 text-red-400 font-bold">Remove</span>}
              </div>
            );
          })}
        </div>
      )}

      <label className="flex items-center gap-2 text-[11px] text-slate-300 cursor-pointer">
        <input
          type="checkbox"
          checked={rotateTray}
          onChange={(e) => setRotateTray(e.target.checked)}
          className="accent-sky-400"
        />
        <span>Rotate spool tray during idle drying (prohibited during print)</span>
      </label>

      {/* Mandatory >48 °C Human PLA Removal Checkbox */}
      {requiresPlaRemoval && (
        <div className="rounded-lg bg-red-950/55 border border-red-500/65 p-2.5 space-y-2 text-[11px]">
          <div className="flex items-start gap-2 text-red-200">
            <ShieldAlert className="w-4 h-4 shrink-0 text-red-400 mt-0.5" />
            <div>
              <div className="font-semibold text-red-300">
                &gt;{plaMaxTempC} °C PLA-Melt Hardware Interlock
              </div>
              <p className="text-red-200/90 mt-0.5">
                AMS 2 Pro heats one shared chamber. Bambu PLA softens at 57 °C Vicat — physically
                remove ALL PLA / PLA+ / TPU / PVA / BVOH / unknown spools into sealed desiccant
                bags before drying{" "}
                {Number.isFinite(dryTempC) ? `at ${dryTempC} °C` : "above the safe limit"}.
              </p>
            </div>
          </div>
          <label className="flex items-start gap-2 cursor-pointer text-red-100">
            <input
              data-testid="confirm-pla-removed-checkbox"
              type="checkbox"
              checked={plaRemovedConfirmed}
              onChange={(e) => setPlaRemovedConfirmed(e.target.checked)}
              className="mt-0.5 accent-red-400"
            />
            <span>
              I have physically removed ALL PLA / PLA+ / TPU / PVA / BVOH / unknown spools from the
              AMS 2 Pro chamber
            </span>
          </label>
        </div>
      )}

      {blocked && (
        <div
          data-testid="ams-dry-block-reason"
          className="rounded-lg bg-red-950/40 border border-red-500/40 px-2.5 py-1.5 text-[11px] text-red-300"
        >
          {blocked}
        </div>
      )}

      <button
        type="button"
        data-testid="start-ams-drying-btn"
        disabled={Boolean(blocked) || busy}
        onClick={async () => {
          setBusy(true);
          try {
            await onStartAmsDrying({
              temp_c: dryTempC,
              duration_h: dryDurationH,
              human_pla_removed_confirmed: plaRemovedConfirmed,
              has_external_24v_adapter: hasExternal24v,
              rotate_tray: rotateTray,
              ams_id: targetAmsId,
            });
          } finally {
            setBusy(false);
          }
        }}
        className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg bg-orange-500 hover:bg-orange-400 disabled:bg-slate-800 disabled:text-slate-500 disabled:border disabled:border-slate-700 py-2 text-xs font-semibold text-slate-950 cursor-pointer disabled:cursor-not-allowed transition"
      >
        <Flame className="w-3.5 h-3.5" />
        <span>
          {busy
            ? "Validating Interlock…"
            : `Start AMS 2 Pro Drying (${tempDisplay} / ${durationDisplay})`}
        </span>
      </button>
    </section>
  );
}

import {
  Activity,
  Box,
  CheckCircle2,
  Circle,
  Lock,
  Moon,
  RefreshCw,
  ShieldCheck,
  Sun,
  Wifi,
  WifiOff,
} from "lucide-react";
import { useStudio } from "../../state/StudioContext";
import { getTopHeaderWatchdogPill, type MonitorDotColor } from "../../lib/printMonitor";

function watchdogPillClasses(color: MonitorDotColor): { pill: string; dot: string } {
  switch (color) {
    case "emerald":
      return {
        pill: "bg-emerald-500/15 border-emerald-500/50 text-emerald-200 hover:bg-emerald-500/25",
        dot: "bg-emerald-400",
      };
    case "amber":
      return {
        pill: "bg-amber-500/15 border-amber-500/60 text-amber-200 hover:bg-amber-500/25",
        dot: "bg-amber-400",
      };
    case "red":
      return {
        pill: "bg-red-500/20 border-red-500/70 text-red-200 hover:bg-red-500/30",
        dot: "bg-red-500",
      };
    default:
      return {
        pill: "bg-slate-900 border-slate-700/80 text-slate-300 hover:bg-slate-800 hover:text-slate-100",
        dot: "bg-slate-500",
      };
  }
}

export function TopHeader() {
  const {
    capabilities,
    payload,
    queryConfig,
    loadingState,
    modelLoading,
    model,
    activeViewAsset,
    viewport,
    dispatch,
    refreshState,
    unlockStandalone,
    lockStandalone,
  } = useStudio();

  const selectedProjectId = payload?.active_project_id ?? queryConfig.project;
  const selectedIteration = payload?.active_iteration ?? queryConfig.iteration;
  const darkViewport = viewport.darkViewport;
  const loading = loadingState || modelLoading;

  const projects = payload?.projects ?? [];
  const iterations = payload?.state?.iterations ?? [];
  const checks = [
    { label: "Preview", done: !!model && !model.bboxWarning },
    { label: "Slice", done: payload?.artifacts.slice_verified },
    { label: "Pre-flight", done: payload?.artifacts.preflight_ready },
  ];
  const price = payload?.artifacts.material_cost_rub;
  const telemetry = payload?.telemetry;

  const amsDots =
    telemetry && telemetry.ams_trays.length > 0
      ? telemetry.ams_trays.map((t) => ({
          slot: t.slot,
          name: t.present
            ? `Slot ${t.slot}: ${t.tray_sub_brands || t.material_type || "Loaded"}`
            : `Slot ${t.slot}: Empty`,
          color: t.present ? t.color_hex || "#64748B" : "transparent",
        }))
      : [];

  const printerLabel =
    telemetry?.online
      ? `P2S ${telemetry.state}${telemetry.nozzle_temp_c ? ` · ${Math.round(telemetry.nozzle_temp_c)}°C` : ""}`
      : payload?.studio_mode === "phase1_lan"
        ? "P2S Offline"
        : "P2S Phase 0";

  const watchdogPill = getTopHeaderWatchdogPill(payload);
  const pillStyle = watchdogPillClasses(watchdogPill.dotColor);
  const activeAmsSlot =
    telemetry?.active_ams_tray != null &&
    telemetry.active_ams_tray >= 0 &&
    telemetry.active_ams_tray < 4
      ? telemetry.active_ams_tray + 1
      : null;

  return (
    <header className="shrink-0 border-b border-slate-800/90 bg-[#0D1017] px-3 py-2 flex flex-col gap-1.5">
      {/* Row 1: Brand + Project/Iteration Selectors + Hardware Status */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <div className="flex items-center gap-1.5 text-sky-400 font-semibold text-xs tracking-wide uppercase shrink-0">
            <Box className="w-4 h-4" />
            <span>3D Studio</span>
          </div>

          <span className="text-slate-700">|</span>

          <select
            aria-label="Project"
            value={selectedProjectId ?? ""}
            onChange={(e) => void refreshState(e.target.value, null)}
            className="bg-slate-900 border border-slate-700/80 rounded-md px-2 py-1 text-xs text-slate-100 max-w-[200px] truncate focus:outline-none focus:border-sky-500"
          >
            {projects.length === 0 && <option value="">No project loaded</option>}
            {payload?.unavailable_projects?.map((id) =>
              <option disabled key={id} value={id}>{id} (unavailable)</option>)}
            {projects.map((p) => (
              <option key={p.project_id} value={p.project_id}>
                {p.title || p.slug || p.project_id}
              </option>
            ))}
          </select>

          <select
            aria-label="Iteration"
            value={selectedIteration ?? ""}
            onChange={(e) => void refreshState(selectedProjectId, e.target.value)}
            className="bg-slate-900 border border-slate-700/80 rounded-md px-2 py-1 text-xs font-mono text-sky-300 focus:outline-none focus:border-sky-500"
          >
            {iterations.length === 0 && selectedIteration && (
              <option value={selectedIteration}>{selectedIteration}</option>
            )}
            {iterations.length === 0 && !selectedIteration && <option value="">—</option>}
            {iterations.map((it) => (
              <option key={it.version} value={it.version}>
                {it.version}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => void refreshState(selectedProjectId, selectedIteration)}
            title="Refresh project state"
            className="p-1.5 rounded-md border border-slate-700/80 bg-slate-900 text-slate-300 hover:text-white hover:bg-slate-800 transition cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin text-sky-400" : ""}`} />
          </button>
        </div>

        <div className="flex items-center gap-2 text-xs">
          {/* Standalone Touch ID Session Lock/Unlock Pill (Codex / external browser) */}
          {capabilities.standalone && capabilities.standaloneAuthAvailable && (
            <button
              type="button"
              data-testid="standalone-auth-pill"
              onClick={() =>
                void (capabilities.standaloneUnlocked ? lockStandalone() : unlockStandalone())
              }
              title={
                capabilities.standaloneUnlocked
                  ? "Standalone controls unlocked via Touch ID (click to lock)"
                  : "Unlock standalone 3D Studio actions with macOS Touch ID / password"
              }
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-mono cursor-pointer transition ${
                capabilities.standaloneUnlocked
                  ? "bg-emerald-500/15 border-emerald-500/50 text-emerald-200 hover:bg-emerald-500/25"
                  : "bg-amber-500/15 border-amber-500/60 text-amber-200 hover:bg-amber-500/25"
              }`}
            >
              {capabilities.standaloneUnlocked ? (
                <ShieldCheck className="w-3 h-3 text-emerald-400" />
              ) : (
                <Lock className="w-3 h-3 text-amber-300" />
              )}
              <span>
                {capabilities.standaloneUnlocked ? "Unlocked (Touch ID)" : "Unlock (Touch ID)"}
              </span>
            </button>
          )}

          {/* Compact Watchdog Status Pill -> opens Monitor Tab */}
          {watchdogPill.visible && (
            <button
              type="button"
              data-testid="header-watchdog-pill"
              onClick={() => dispatch({ type: "OPEN_INSPECTOR_TAB", tab: "monitor" })}
              title={watchdogPill.title}
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-mono cursor-pointer transition ${pillStyle.pill}`}
            >
              <span
                className={`w-2 h-2 rounded-full ${pillStyle.dot} ${
                  watchdogPill.pulse ? "animate-pulse" : ""
                }`}
              />
              <Activity className="w-3 h-3 opacity-80" />
              <span>{watchdogPill.label}</span>
            </button>
          )}

          {/* P2S Status Pill */}
          <div className="inline-flex items-center gap-1.5 rounded-full bg-slate-900 border border-slate-700/80 px-2.5 py-0.5 text-[11px] font-mono text-slate-200">
            {telemetry?.online ? (
              <Wifi className="w-3 h-3 text-emerald-400" />
            ) : (
              <WifiOff className="w-3 h-3 text-slate-400" />
            )}
            <span>{printerLabel}</span>
          </div>

          {/* AMS 2 Pro 4-Slot Spool Dots */}
          <div
            className="hidden sm:inline-flex items-center gap-1 rounded-full bg-slate-900 border border-slate-700/80 px-2 py-0.5"
            title="AMS 2 Pro Spools"
          >
            <span className="text-[10px] font-mono text-slate-400 mr-0.5">AMS</span>
            {amsDots.map((dot) => {
              const isActiveTray = activeAmsSlot === dot.slot;
              return (
                <span
                  key={`ams-dot-${dot.slot}`}
                  title={`${dot.name}${isActiveTray ? " (Active)" : ""}`}
                  className={`w-2.5 h-2.5 rounded-full inline-block ${
                    isActiveTray
                      ? "ring-2 ring-sky-400 ring-offset-1 ring-offset-slate-900 border border-white"
                      : "border border-slate-500/70"
                  }`}
                  style={{ backgroundColor: dot.color }}
                />
              );
            })}
          </div>

          {/* Viewport Theme Toggle */}
          <button
            type="button"
            onClick={() => dispatch({ type: "TOGGLE_DARK_VIEWPORT" })}
            title={
              darkViewport ? "Switch viewport to light studio" : "Switch viewport to dark studio"
            }
            className="p-1.5 rounded-md border border-slate-700/80 bg-slate-900 text-slate-300 hover:text-white hover:bg-slate-800 transition cursor-pointer"
          >
            {darkViewport ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>

      <div aria-label="Selected plate" className="flex flex-wrap gap-2 items-center text-[11px]">
        <strong className="text-sky-200">
          {selectedIteration} · {activeViewAsset?.label ?? (queryConfig.glbUrl ? "Preview only" : "Model")}
        </strong>
        {checks.map(({ label, done }) => (
          <span key={label} className={`inline-flex items-center gap-1 ${done ? "text-emerald-300" : "text-slate-400"}`}>
            {done ? <CheckCircle2 aria-label="Verified" className="w-3 h-3" />
              : <Circle aria-label="Unverified" className="w-3 h-3" />}
            {label}
          </span>
        ))}
        <button className="text-sky-300 hover:underline cursor-pointer"
          onClick={() => dispatch({ type: "OPEN_INSPECTOR_TAB", tab: "preflight" })}>
          Material · {price != null ? `${price.toFixed(2)} ₽` : "Unknown"}
        </button>
        <span className="text-slate-300">{payload?.artifacts.readiness_note}</span>
        {viewport.overrideSpoolColor && (
          <span className="text-amber-300">Preview colour only · check the 3MF</span>
        )}
        {payload?.staged_print && (
          <span className="font-mono text-amber-200">
            {payload.staged_print.ticket_id} · {payload.staged_print.status}
          </span>
        )}
      </div>
    </header>
  );
}

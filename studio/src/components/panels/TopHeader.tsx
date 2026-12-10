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

const PIPELINE_STEPS = [
  { id: "explore", label: "Explore", phases: ["intake"] },
  { id: "concept", label: "Concept", phases: ["concept"] },
  { id: "model", label: "Model", phases: ["model"] },
  { id: "qa", label: "QA", phases: ["qa", "review"] },
  { id: "slice", label: "Slice", phases: ["slice"] },
  { id: "preflight", label: "Pre-Flight", phases: ["preflight"] },
  { id: "print", label: "Print", phases: ["print", "retro", "done"] },
] as const;

function resolvePhaseIndex(phase: string | undefined): number {
  const norm = (phase ?? "intake").toLowerCase();
  if (norm === "done" || norm === "retro") return PIPELINE_STEPS.length;
  const idx = PIPELINE_STEPS.findIndex((s) => (s.phases as readonly string[]).includes(norm));
  return idx >= 0 ? idx : 0;
}

const DEFAULT_AMS_DOTS = [
  { slot: 1, name: "PLA Yellow", color: "#F4D03F" },
  { slot: 2, name: "PLA White", color: "#F8F9FA" },
  { slot: 3, name: "PLA Red", color: "#DC2626" },
  { slot: 4, name: "PETG-CF Black", color: "#1F2937" },
];

export function TopHeader() {
  const {
    capabilities,
    payload,
    queryConfig,
    loadingState,
    modelLoading,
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
  const currentPhase = payload?.state?.phase ?? "intake";
  const activePhaseIdx = resolvePhaseIndex(currentPhase);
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
      : payload?.calibration?.ams_slots && payload.calibration.ams_slots.length > 0
        ? payload.calibration.ams_slots.map((s) => ({
            slot: s.slot,
            name: `Slot ${s.slot}: ${s.color_name} (${s.material_id})`,
            color: s.color_hex,
          }))
        : DEFAULT_AMS_DOTS;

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
                {it.review_verdict ? ` (${it.review_verdict})` : ""}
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

      {/* Row 2: Pipeline Phase Progress Bar */}
      <nav
        aria-label="Pipeline phase progress"
        className="flex items-center gap-1 overflow-x-auto pb-0.5 text-[11px]"
      >
        {PIPELINE_STEPS.map((step, idx) => {
          const isDone = idx < activePhaseIdx;
          const isActive = idx === activePhaseIdx;
          return (
            <div key={step.id} className="flex items-center gap-1 shrink-0">
              <div
                className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 font-medium transition ${
                  isActive
                    ? "bg-sky-500/20 border border-sky-400/70 text-sky-200"
                    : isDone
                      ? "bg-emerald-500/10 border border-emerald-500/30 text-emerald-300"
                      : "bg-slate-900/70 border border-slate-800 text-slate-500"
                }`}
              >
                {isDone ? (
                  <CheckCircle2 className="w-3 h-3 text-emerald-400" />
                ) : (
                  <Circle
                    className={`w-2.5 h-2.5 ${
                      isActive ? "fill-sky-400 text-sky-400" : "text-slate-600"
                    }`}
                  />
                )}
                <span>{step.label}</span>
              </div>
              {idx < PIPELINE_STEPS.length - 1 && (
                <span className="text-slate-700 text-[10px]">→</span>
              )}
            </div>
          );
        })}
      </nav>
    </header>
  );
}

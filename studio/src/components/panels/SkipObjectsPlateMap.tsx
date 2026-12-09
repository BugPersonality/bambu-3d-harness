import { useEffect, useMemo, useState } from "react";
import { AlertTriangle, Ban, Grid2X2 } from "lucide-react";
import type { PlateObjectInfo, PrinterRunState } from "../../types/studio";
import {
  evaluateSkipObjectsState,
  P2S_BED_SIZE_MM,
  P2S_CUTTER_ZONE_X_MM,
  P2S_CUTTER_ZONE_Y_MM,
  plateBboxToSvgRect,
} from "../../lib/printMonitor";

export interface SkipObjectsPlateMapProps {
  plateObjects: PlateObjectInfo[];
  telemetrySkippedIds: number[];
  monitorSkippedIds: number[];
  labelObjectEnabled: boolean;
  printerState: PrinterRunState | null | undefined;
  printId: string | null;
  onSkipObjects: (objectIds: number[], humanSkipConfirmed: boolean) => Promise<boolean>;
}

const GRID_TICKS = [32, 64, 96, 128, 160, 192, 224];

export function SkipObjectsPlateMap({
  plateObjects,
  telemetrySkippedIds,
  monitorSkippedIds,
  labelObjectEnabled,
  printerState,
  printId,
  onSkipObjects,
}: SkipObjectsPlateMapProps) {
  const [selectedIds, setSelectedIds] = useState<number[]>([]);
  const [humanSkipConfirmed, setHumanSkipConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    setSelectedIds([]);
    setHumanSkipConfirmed(false);
  }, [printId]);

  const evalState = useMemo(
    () =>
      evaluateSkipObjectsState({
        plateObjects,
        telemetrySkippedIds,
        monitorSkippedIds,
        selectedIds,
        labelObjectEnabled,
        printerState,
        humanSkipConfirmed,
      }),
    [
      plateObjects,
      telemetrySkippedIds,
      monitorSkippedIds,
      selectedIds,
      labelObjectEnabled,
      printerState,
      humanSkipConfirmed,
    ]
  );

  const alreadySkippedSet = useMemo(
    () => new Set(evalState.alreadySkippedIds),
    [evalState.alreadySkippedIds]
  );
  const selectedSet = useMemo(
    () => new Set(evalState.validSelectedIds),
    [evalState.validSelectedIds]
  );

  const objectsWithBbox = useMemo(
    () => plateObjects.filter((o) => o.bbox_mm != null),
    [plateObjects]
  );

  const toggleObject = (id: number) => {
    if (alreadySkippedSet.has(id)) return;
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const handleSubmit = async () => {
    if (!evalState.canSubmit || busy) return;
    setBusy(true);
    try {
      const ok = await onSkipObjects(evalState.validSelectedIds, true);
      if (ok) {
        setSelectedIds([]);
        setHumanSkipConfirmed(false);
      }
    } finally {
      setBusy(false);
    }
  };

  return (
    <section
      data-testid="skip-objects-card"
      className="rounded-xl bg-slate-900/90 border border-slate-700/80 p-3 space-y-2.5"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 font-semibold text-slate-100">
          <Grid2X2 className="w-4 h-4 text-sky-400" />
          <span>Skip Objects ({plateObjects.length} on Plate)</span>
        </div>
        <span className="text-[10px] font-mono text-slate-400">
          {evalState.activeObjects.length} active · {evalState.alreadySkippedIds.length} skipped
        </span>
      </div>

      {/* 256 x 256 mm P2S Textured PEI Bed Map */}
      <div className="rounded-lg bg-slate-950/90 border border-slate-800 p-2 space-y-1.5">
        <div className="flex items-center justify-between text-[10px] font-mono text-slate-400">
          <span>P2S Bed 256 × 256 mm (Top-Down)</span>
          <div className="flex items-center gap-2">
            <span className="inline-flex items-center gap-1">
              <span className="w-2 h-2 rounded-xs bg-emerald-400/80 inline-block" />
              Active
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-2 h-2 rounded-xs bg-amber-400/90 inline-block" />
              Skip
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-2 h-2 rounded-xs bg-slate-600 inline-block" />
              Skipped
            </span>
          </div>
        </div>

        <svg
          data-testid="skip-objects-plate-svg"
          viewBox={`0 0 ${P2S_BED_SIZE_MM} ${P2S_BED_SIZE_MM}`}
          className="w-full max-w-[240px] mx-auto block rounded border border-slate-700/80 bg-[#111520]"
          role="img"
          aria-label="Bambu Lab P2S 256 by 256 mm build plate skip-object map"
        >
          {/* 32 mm grid */}
          {GRID_TICKS.map((pos) => (
            <g key={`grid-${pos}`}>
              <line
                x1={pos}
                y1={0}
                x2={pos}
                y2={P2S_BED_SIZE_MM}
                stroke="#1E293B"
                strokeWidth={0.8}
              />
              <line
                x1={0}
                y1={pos}
                x2={P2S_BED_SIZE_MM}
                y2={pos}
                stroke="#1E293B"
                strokeWidth={0.8}
              />
            </g>
          ))}

          {/* Front-left 18 x 28 mm cutter keep-out zone (x <= 18, y <= 28 -> bottom-left in SVG) */}
          <rect
            data-testid="cutter-keepout-rect"
            x={0}
            y={P2S_BED_SIZE_MM - P2S_CUTTER_ZONE_Y_MM}
            width={P2S_CUTTER_ZONE_X_MM}
            height={P2S_CUTTER_ZONE_Y_MM}
            fill="rgba(239, 68, 68, 0.25)"
            stroke="rgba(248, 113, 113, 0.85)"
            strokeWidth={1.2}
            strokeDasharray="3 2"
          >
            <title>Front-left filament cutter keep-out zone (18 × 28 mm)</title>
          </rect>
          <text
            x={P2S_CUTTER_ZONE_X_MM + 3}
            y={P2S_BED_SIZE_MM - 5}
            fill="#F87171"
            fontSize={7.5}
            fontFamily="monospace"
          >
            Cutter 18×28
          </text>

          {/* Orientation labels */}
          <text
            x={P2S_BED_SIZE_MM / 2}
            y={11}
            textAnchor="middle"
            fill="#64748B"
            fontSize={8}
            fontFamily="monospace"
          >
            REAR (Y=256)
          </text>
          <text
            x={P2S_BED_SIZE_MM - 4}
            y={P2S_BED_SIZE_MM - 5}
            textAnchor="end"
            fill="#64748B"
            fontSize={8}
            fontFamily="monospace"
          >
            FRONT (Y=0)
          </text>

          {/* Clickable Object Bounding Boxes */}
          {objectsWithBbox.map((obj) => {
            if (!obj.bbox_mm) return null;
            const rect = plateBboxToSvgRect(obj.bbox_mm, P2S_BED_SIZE_MM);
            const isSkipped = alreadySkippedSet.has(obj.identify_id);
            const isSelected = selectedSet.has(obj.identify_id);
            const fill = isSkipped
              ? "rgba(71, 85, 105, 0.35)"
              : isSelected
                ? "rgba(245, 158, 11, 0.35)"
                : "rgba(16, 185, 129, 0.22)";
            const stroke = isSkipped ? "#64748B" : isSelected ? "#FBBF24" : "#34D399";
            const textColor = isSkipped ? "#94A3B8" : isSelected ? "#FDE68A" : "#A7F3D0";

            return (
              <g
                key={`plate-obj-svg-${obj.identify_id}`}
                data-testid={`plate-obj-box-${obj.identify_id}`}
                onClick={() => toggleObject(obj.identify_id)}
                className={isSkipped ? "cursor-not-allowed" : "cursor-pointer"}
              >
                <title>
                  {`#${obj.identify_id} ${obj.name}${isSkipped ? " (Skipped)" : isSelected ? " (Selected to skip)" : " (Click to select)"}`}
                </title>
                <rect
                  x={rect.x}
                  y={rect.y}
                  width={rect.width}
                  height={rect.height}
                  rx={2}
                  fill={fill}
                  stroke={stroke}
                  strokeWidth={isSelected ? 2 : 1.3}
                  strokeDasharray={isSkipped ? "4 3" : undefined}
                />
                <text
                  x={rect.x + rect.width / 2}
                  y={rect.y + rect.height / 2 + 3}
                  textAnchor="middle"
                  fill={textColor}
                  fontSize={Math.min(10, Math.max(7, rect.height * 0.35))}
                  fontFamily="monospace"
                  textDecoration={isSkipped ? "line-through" : undefined}
                >
                  #{obj.identify_id}
                </text>
              </g>
            );
          })}
        </svg>

        {objectsWithBbox.length === 0 && (
          <div className="text-[10px] text-slate-400 text-center">
            No plate bounding boxes in metadata — select objects from the list below.
          </div>
        )}
      </div>

      {/* Selectable Object List */}
      <div className="space-y-1 max-h-40 overflow-y-auto" data-testid="skip-objects-list">
        {plateObjects.map((obj) => {
          const isSkipped = alreadySkippedSet.has(obj.identify_id);
          const isSelected = selectedSet.has(obj.identify_id);
          return (
            <label
              key={`plate-obj-row-${obj.identify_id}`}
              className={`flex items-center justify-between gap-2 rounded-lg border px-2 py-1.5 text-[11px] transition ${
                isSkipped
                  ? "bg-slate-950/50 border-slate-800/80 text-slate-500 cursor-not-allowed"
                  : isSelected
                    ? "bg-amber-950/45 border-amber-500/60 text-amber-100 cursor-pointer"
                    : "bg-slate-950/75 border-slate-800 text-slate-200 hover:border-slate-700 cursor-pointer"
              }`}
            >
              <div className="flex items-center gap-2 min-w-0">
                <input
                  type="checkbox"
                  disabled={isSkipped}
                  checked={isSelected}
                  onChange={() => toggleObject(obj.identify_id)}
                  className="accent-amber-400"
                />
                <span className="font-mono text-[10px] text-slate-400 shrink-0">
                  #{obj.identify_id}
                </span>
                <span className={`truncate ${isSkipped ? "line-through" : ""}`}>
                  {obj.name}
                </span>
              </div>
              <span
                className={`shrink-0 rounded px-1.5 py-0.5 text-[9px] font-mono uppercase ${
                  isSkipped
                    ? "bg-slate-800 text-slate-400"
                    : isSelected
                      ? "bg-amber-500/20 text-amber-300"
                      : "bg-emerald-500/15 text-emerald-300"
                }`}
              >
                {isSkipped ? "Skipped" : isSelected ? "Skip" : "Active"}
              </span>
            </label>
          );
        })}
      </div>

      {/* Last-Remaining-Object Guard Warning */}
      {evalState.wouldSkipAllRemaining && (
        <div
          data-testid="skip-all-blocked-warning"
          className="rounded-lg bg-red-950/55 border border-red-500/60 p-2 flex items-start gap-1.5 text-[11px] text-red-200"
        >
          <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-red-400 mt-0.5" />
          <span>
            Cannot skip all remaining objects — use <strong>Stop Print</strong> below to cancel
            the entire job instead.
          </span>
        </div>
      )}

      {!labelObjectEnabled && (
        <div className="rounded-lg bg-amber-950/45 border border-amber-500/50 p-2 text-[11px] text-amber-200">
          Object labeling (<code>label_object_enabled</code>) is off in this sliced plate;
          skipping individual objects is disabled.
        </div>
      )}

      {/* Explicit Confirmation Checkbox */}
      <label className="flex items-start gap-2 rounded-lg bg-slate-950/70 border border-slate-800 px-2.5 py-1.5 cursor-pointer text-[11px] text-slate-200">
        <input
          data-testid="confirm-skip-objects-checkbox"
          type="checkbox"
          checked={humanSkipConfirmed}
          onChange={(e) => setHumanSkipConfirmed(e.target.checked)}
          className="mt-0.5 accent-amber-400"
        />
        <span className="leading-snug">
          Confirm skipping{" "}
          {evalState.validSelectedIds.length > 0
            ? `object(s) #${evalState.validSelectedIds.join(", #")}`
            : "selected failed object(s)"}{" "}
          (irreversible for this print)
        </span>
      </label>

      <button
        type="button"
        data-testid="skip-objects-submit-btn"
        disabled={!evalState.canSubmit || busy}
        onClick={() => void handleSubmit()}
        title={evalState.blockReason ?? "Skip selected objects on Bambu P2S"}
        className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg bg-amber-500 hover:bg-amber-400 disabled:bg-slate-800 disabled:text-slate-500 disabled:border disabled:border-slate-700 py-2 text-xs font-semibold text-slate-950 cursor-pointer disabled:cursor-not-allowed transition"
      >
        <Ban className="w-3.5 h-3.5" />
        <span>
          {busy
            ? "Skipping Selected Object(s)…"
            : evalState.wouldSkipAllRemaining
              ? "Use Stop Print Instead"
              : `Skip Selected Object${evalState.validSelectedIds.length === 1 ? "" : "s"}${
                  evalState.validSelectedIds.length > 0
                    ? ` (${evalState.validSelectedIds.length})`
                    : ""
                }`}
        </span>
      </button>
    </section>
  );
}

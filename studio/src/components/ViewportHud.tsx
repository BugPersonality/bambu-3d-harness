import { AlertTriangle } from "lucide-react";
import { resolveOverhangThresholdsDeg } from "../lib/coords";
import { useStudio } from "../state/StudioContext";

/**
 * Top-left floating Dimension, B-Rep Face, Overhang Legend, and Warning HUD overlay
 * rendered over the primary 3D inspect viewport.
 */
export function ViewportHud() {
  const { payload, model, modelError, activeFilamentSpec, outOfBounds, plateBounds, viewport } =
    useStudio();
  const { viewMode, hoveredFace, selectedFace, showOverhang } = viewport;

  if (viewMode !== "inspect") return null;

  const activeFaceInfo = selectedFace ?? hoveredFace;
  const overhangDeg = resolveOverhangThresholdsDeg(
    activeFilamentSpec.materialId,
    payload?.calibration
  );

  return (
    <div className="pointer-events-none absolute top-3 left-3 z-10 flex flex-col gap-1.5 max-w-[75%]">
      {model && (
        <div
          data-testid="dimension-hud-pill"
          className="inline-flex flex-wrap items-center gap-2 rounded-lg bg-slate-950/88 border border-slate-700/80 px-2.5 py-1 text-[11px] font-mono text-slate-200 backdrop-blur shadow"
        >
          <span className="text-sky-300 font-semibold">
            {model.bboxSizeCadMm.map((v) => v.toFixed(1)).join(" × ")} mm
          </span>
          <span className="text-slate-600">·</span>
          <span>{model.triangleCount.toLocaleString()} tris</span>
          {model.brepFaces.length > 0 && (
            <>
              <span className="text-slate-600">·</span>
              <span>{model.brepFaces.length} B-Rep faces</span>
            </>
          )}
        </div>
      )}

      {outOfBounds && (
        <div
          data-testid="off-plate-warning-pill"
          className="inline-flex items-center gap-1.5 rounded-lg bg-red-600/95 border border-red-300/80 px-2.5 py-1 text-[11px] font-mono font-semibold text-white shadow-lg backdrop-blur"
        >
          <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-white" />
          <span>{plateBounds.summaryLabel ?? "OFF PLATE — exceeds P2S build volume"}</span>
        </div>
      )}

      {activeFaceInfo && (
        <div className="inline-flex items-center gap-2 rounded-lg bg-sky-950/90 border border-sky-400/60 px-2.5 py-1 text-[11px] font-mono text-sky-100 backdrop-blur shadow">
          <span className="font-semibold text-sky-300">Face #{activeFaceInfo.face_id}</span>
          <span>{activeFaceInfo.geom_type}</span>
          <span className="text-sky-400/70">·</span>
          <span>{activeFaceInfo.area_mm2.toFixed(1)} mm²</span>
          <span className="text-sky-400/70">·</span>
          <span>N=[{activeFaceInfo.normal_cad.map((v) => v.toFixed(2)).join(",")}]</span>
        </div>
      )}

      {showOverhang && (
        <div
          data-testid="overhang-legend"
          className="inline-flex flex-wrap items-center gap-2 rounded-lg bg-slate-950/90 border border-amber-500/40 px-2.5 py-1 text-[10px] font-mono text-slate-200 backdrop-blur"
        >
          <span className="text-emerald-400">■ Bed ≤0.15mm</span>
          <span className="text-slate-400">■ Safe ≤{overhangDeg.safeDeg}°</span>
          <span className="text-amber-400">
            ■ Warn {overhangDeg.safeDeg}–{overhangDeg.warnMaxDeg}°
          </span>
          <span className="text-red-400">■ Risk &gt;{overhangDeg.warnMaxDeg}°</span>
        </div>
      )}

      {model?.bboxWarning && (
        <div className="inline-flex items-center gap-1.5 rounded-lg bg-amber-950/90 border border-amber-500/60 px-2.5 py-1 text-[11px] text-amber-200">
          <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-amber-400" />
          <span>{model.bboxWarning}</span>
        </div>
      )}

      {modelError && (
        <div className="inline-flex items-center gap-1.5 rounded-lg bg-red-950/90 border border-red-500/60 px-2.5 py-1 text-[11px] text-red-200">
          <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-red-400" />
          <span>{modelError}</span>
        </div>
      )}
    </div>
  );
}

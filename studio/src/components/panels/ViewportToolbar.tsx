import {
  Box,
  Columns2,
  Download,
  Flame,
  Grid3X3,
  Layers,
  MapPin,
  RotateCcw,
  Ruler,
  Scissors,
  SlidersHorizontal,
} from "lucide-react";
import type {
  FilamentPresetId,
  ScalePropId,
  SectionAxis,
} from "../../types/studio";
import { useStudio } from "../../state/StudioContext";

export function ViewportToolbar() {
  const {
    model,
    hasPrevIteration,
    hasGcode,
    payload,
    viewAssets,
    activeViewAsset,
    filamentPresets,
    activeFilamentSpec,
    viewport,
    dispatch,
    exportUsdz,
    resetCamera,
  } = useStudio();

  const {
    viewMode,
    showPlate,
    scaleProp,
    showOverhang,
    showEdges,
    section,
    caliper,
    pinMode,
    exportingUsdz,
  } = viewport;

  const sectionRange = (() => {
    if (!model) return { min: -60, max: 60 };
    if (section.axis === "x") {
      return {
        min: Math.floor(model.bboxMinCadMm[0]) - 1,
        max: Math.ceil(model.bboxMaxCadMm[0]) + 1,
      };
    }
    if (section.axis === "y") {
      return {
        min: Math.floor(model.bboxMinCadMm[1]) - 1,
        max: Math.ceil(model.bboxMaxCadMm[1]) + 1,
      };
    }
    return {
      min: Math.floor(model.bboxMinCadMm[2]) - 1,
      max: Math.ceil(model.bboxMaxCadMm[2]) + 1,
    };
  })();

  const handleAxisChange = (axis: SectionAxis) => {
    if (axis === "none") {
      dispatch({ type: "SET_SECTION", section: { axis: "none", offsetMm: 0, invert: false } });
      return;
    }
    const centerVal =
      axis === "x"
        ? (model?.centerCadMm[0] ?? 0)
        : axis === "y"
          ? (model?.centerCadMm[1] ?? 0)
          : (model?.centerCadMm[2] ?? 10);
    dispatch({
      type: "SET_SECTION",
      section: { axis, offsetMm: Number(centerVal.toFixed(1)), invert: section.invert },
    });
  };

  return (
    <div className="pointer-events-none absolute bottom-2 left-2 right-2 z-20 flex flex-col items-center gap-1.5">
      {/* Contextual Solid Section Plane Slider */}
      {viewMode === "inspect" && section.axis !== "none" && (
        <div className="pointer-events-auto flex items-center gap-3 rounded-xl bg-slate-950/92 border border-sky-500/50 px-3.5 py-2 text-xs text-slate-200 backdrop-blur shadow-xl">
          <span className="font-mono uppercase text-sky-300 font-semibold">
            Section {section.axis.toUpperCase()}
          </span>
          <input
            aria-label="Section plane offset mm"
            type="range"
            min={sectionRange.min}
            max={sectionRange.max}
            step={0.5}
            value={section.offsetMm}
            onChange={(e) =>
              dispatch({
                type: "SET_SECTION",
                section: { ...section, offsetMm: Number(e.target.value) },
              })
            }
            className="w-40 accent-sky-400"
          />
          <span className="font-mono text-slate-300 w-16 text-right">
            {section.offsetMm.toFixed(1)} mm
          </span>
          <button
            type="button"
            onClick={() =>
              dispatch({
                type: "SET_SECTION",
                section: { ...section, invert: !section.invert },
              })
            }
            className={`rounded px-2 py-0.5 text-[11px] border cursor-pointer ${
              section.invert
                ? "bg-sky-500/20 border-sky-400 text-sky-200"
                : "bg-slate-900 border-slate-700 text-slate-300"
            }`}
          >
            Invert
          </button>
          <button
            type="button"
            onClick={() => handleAxisChange("none")}
            className="text-slate-400 hover:text-white text-[11px] cursor-pointer"
          >
            ✕
          </button>
        </div>
      )}

      {/* Main Floating Inspection Dock */}
      <div className="pointer-events-auto flex flex-wrap items-center justify-center gap-0.5 rounded-xl bg-slate-950/90 border border-slate-700/80 px-1.5 py-1 backdrop-blur shadow-2xl text-xs">
        {/* View Mode Switcher */}
        <div className="flex items-center rounded-lg bg-slate-900 p-0.5 border border-slate-800 mr-1">
          <button
            type="button"
            onClick={() => dispatch({ type: "SET_VIEW_MODE", mode: "inspect" })}
            className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium cursor-pointer transition ${
              viewMode === "inspect"
                ? "bg-sky-500/25 text-sky-200"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Box className="w-3.5 h-3.5" />
            3D
          </button>
          <button
            type="button"
            onClick={() => dispatch({ type: "SET_VIEW_MODE", mode: "diff" })}
            disabled={!hasPrevIteration}
            title={hasPrevIteration ? "Side-by-side synchronized iteration diff" : "No matching previous view"}
            className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium cursor-pointer transition ${
              viewMode === "diff"
                ? "bg-sky-500/25 text-sky-200"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Columns2 className="w-3.5 h-3.5" />
            Diff
          </button>
          <button
            type="button"
            onClick={() => dispatch({ type: "SET_VIEW_MODE", mode: "gcode" })}
            disabled={!hasGcode}
            title={hasGcode ? "Inspect sliced plate.gcode.3mf layers" : "Verify slicing for this plate first"}
            className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium cursor-pointer transition ${
              viewMode === "gcode"
                ? "bg-sky-500/25 text-sky-200"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            G-code
          </button>
        </div>

        {/* Multi-Plate / Assembly View Switcher (hidden on uncluttered single-plate iterations) */}
        {viewAssets.length > 1 && (
          <div
            role="group"
            aria-label="Assembly and plate views"
            data-testid="view-asset-switcher"
            className="flex max-w-full overflow-x-auto whitespace-nowrap items-center rounded-lg bg-slate-900 p-0.5 border border-slate-800 mr-1"
          >
            {viewAssets.map((asset) => {
              const isActive = activeViewAsset?.id === asset.id;
              const status = isActive && payload ? payload.artifacts : asset;
              return (
                <button
                  key={asset.id}
                  title={status.readiness_note}
                  type="button"
                  aria-pressed={isActive}
                  data-testid={`view-asset-${asset.id}`}
                  onClick={() => dispatch({ type: "SET_VIEW_ASSET", assetId: asset.id })}
                  className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium cursor-pointer transition ${
                    isActive
                      ? "bg-emerald-500/25 text-emerald-200"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {asset.label}
                  {asset.kind === "plate" && (
                    <span className="text-[10px]">
                      {status.slice_verified ? "Sliced" : "Preview"}
                      {status.slice_verified && status.material_cost_rub != null ? ` · ${status.material_cost_rub.toFixed(2)} ₽` : ""}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        )}

        {/* Plate Toggle */}
        <button
          type="button"
          onClick={() => dispatch({ type: "TOGGLE_PLATE" })}
          title="Toggle virtual 256³ mm Bambu Lab P2S PEI build plate"
          className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 border cursor-pointer transition ${
            showPlate
              ? "bg-slate-800 border-slate-600 text-slate-100"
              : "bg-transparent border-transparent text-slate-400 hover:text-slate-200"
          }`}
        >
          <Grid3X3 className="w-3.5 h-3.5" />
          <span className="hidden md:inline">Plate</span>
        </button>

        {/* Scale Reference Props Selector */}
        {viewMode === "inspect" && (
          <select
            aria-label="Scale reference prop"
            value={scaleProp}
            onChange={(e) =>
              dispatch({ type: "SET_SCALE_PROP", prop: e.target.value as ScalePropId })
            }
            className="rounded-lg bg-slate-900 border border-slate-700/80 px-2 py-1 text-[11px] text-slate-200 focus:outline-none focus:border-sky-500"
          >
            <option value="none">Scale: Off</option>
            <option value="coin_eur1">€1 Coin (23.25mm)</option>
            <option value="credit_card">Credit Card (85.6mm)</option>
            <option value="aa_battery">AA Battery (50.5mm)</option>
          </select>
        )}

        {/* Filament Material Preset */}
        {viewMode !== "gcode" && (
          <select
            title="Preview colour only. Check material assignments in the 3MF."
            aria-label="Filament spool preview"
            value={activeFilamentSpec.id}
            onChange={(e) =>
              dispatch({
                type: "SET_FILAMENT_PRESET",
                preset: e.target.value as FilamentPresetId,
              })
            }
            className="rounded-lg bg-slate-900 border border-slate-700/80 px-2 py-1 text-[11px] text-slate-200 focus:outline-none focus:border-sky-500"
          >
            {filamentPresets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.shortLabel}
              </option>
            ))}
          </select>
        )}

        {/* Bed-Aware Overhang Heatmap */}
        {viewMode !== "gcode" && (
          <button
            type="button"
            data-testid="toggle-overhang"
            onClick={() => dispatch({ type: "TOGGLE_OVERHANG" })}
            title="Bed-Aware Overhang Heatmap (Emerald bed <=0.15mm; PLA 45°/55°, PETG-CF 40°/50°)"
            className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 border cursor-pointer transition ${
              showOverhang
                ? "bg-amber-500/20 border-amber-400/80 text-amber-200"
                : "bg-transparent border-transparent text-slate-400 hover:text-slate-200"
            }`}
          >
            <Flame className="w-3.5 h-3.5" />
            <span>Overhang</span>
          </button>
        )}

        {/* CAD Silhouette Edges (hidden while Overhang heatmap is active) */}
        {viewMode === "inspect" && (
          <button
            type="button"
            disabled={showOverhang}
            onClick={() => dispatch({ type: "TOGGLE_EDGES" })}
            title={
              showOverhang
                ? "CAD crease edges are hidden while Overhang heatmap is active"
                : "Toggle CAD crease edges"
            }
            className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 border transition ${
              showOverhang
                ? "bg-transparent border-transparent text-slate-600 opacity-50 cursor-not-allowed"
                : showEdges
                  ? "bg-slate-800 border-slate-600 text-slate-100 cursor-pointer"
                  : "bg-transparent border-transparent text-slate-400 hover:text-slate-200 cursor-pointer"
            }`}
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            <span className="hidden lg:inline">Edges</span>
          </button>
        )}

        {/* Solid Section Plane Selector */}
        {viewMode === "inspect" && (
          <div className="inline-flex items-center gap-0.5 rounded-lg bg-slate-900 border border-slate-800 px-1 py-0.5">
            <Scissors className="w-3 h-3 text-slate-400 mx-1" />
            {(["none", "x", "y", "z"] as SectionAxis[]).map((axis) => (
              <button
                key={axis}
                type="button"
                onClick={() => handleAxisChange(axis)}
                className={`rounded px-1.5 py-0.5 text-[10px] font-mono uppercase cursor-pointer ${
                  section.axis === axis
                    ? "bg-sky-500/25 text-sky-200"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {axis === "none" ? "Off" : axis}
              </button>
            ))}
          </div>
        )}

        {/* 3D Caliper */}
        {viewMode === "inspect" && (
          <div className="inline-flex items-center gap-0.5">
            <button
              type="button"
              onClick={() => dispatch({ type: "TOGGLE_CALIPER" })}
              title="3D Caliper (M): click A -> B to measure CAD mm"
              className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 border cursor-pointer transition ${
                caliper.active
                  ? "bg-cyan-500/20 border-cyan-400 text-cyan-200"
                  : "bg-transparent border-transparent text-slate-400 hover:text-slate-200"
              }`}
            >
              <Ruler className="w-3.5 h-3.5" />
              <span className="hidden md:inline">Caliper</span>
            </button>
            {caliper.pointACad && (
              <button
                type="button"
                onClick={() => dispatch({ type: "CLEAR_CALIPER" })}
                title="Clear caliper measurement"
                className="text-[10px] text-cyan-300 hover:text-white px-1 cursor-pointer"
              >
                ✕
              </button>
            )}
          </div>
        )}

        {/* Spatial Pin Comment Mode */}
        {viewMode === "inspect" && (
          <button
            type="button"
            onClick={() => dispatch({ type: "TOGGLE_PIN_MODE" })}
            title="Spatial Pin Mode (or Shift+Click mesh)"
            className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 border cursor-pointer transition ${
              pinMode
                ? "bg-pink-500/20 border-pink-400 text-pink-200"
                : "bg-transparent border-transparent text-slate-400 hover:text-slate-200"
            }`}
          >
            <MapPin className="w-3.5 h-3.5" />
            <span className="hidden md:inline">Pin</span>
          </button>
        )}

        {/* AR Quick Look USDZ Export */}
        {model && (
          <button
            type="button"
            disabled={exportingUsdz}
            onClick={() => void exportUsdz()}
            title="Export Apple AR Quick Look .usdz (true-to-scale meters)"
            className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-slate-300 hover:text-white hover:bg-slate-800 border border-transparent cursor-pointer transition disabled:opacity-50"
          >
            <Download className="w-3.5 h-3.5" />
            <span className="hidden lg:inline">{exportingUsdz ? "USDZ…" : "AR .usdz"}</span>
          </button>
        )}

        {/* Reset Camera */}
        {viewMode === "inspect" && (
          <button
            type="button"
            onClick={resetCamera}
            title="Reset isometric framing"
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer transition"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        )}
      </div>
    </div>
  );
}

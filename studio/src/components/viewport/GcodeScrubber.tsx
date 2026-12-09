import { useEffect, useRef, useState } from "react";
import { init as initGCodePreview, type WebGLPreview } from "gcode-preview";
import { Layers, Route, AlertCircle } from "lucide-react";
import type { CalibrationProfile } from "../../types/studio";
import { extractGcodeFromArchive, type ExtractedGcodePlate } from "../../lib/gcodeLoader";
import { formatDuration, resolveBuildVolumeMm } from "../../lib/coords";

interface GcodeScrubberProps {
  gcodeBuffer: ArrayBuffer | null;
  loading: boolean;
  error: string | null;
  darkViewport: boolean;
  calibration?: Partial<CalibrationProfile> | null;
}

export function GcodeScrubber({
  gcodeBuffer,
  loading,
  error,
  darkViewport,
  calibration = null,
}: GcodeScrubberProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const previewRef = useRef<WebGLPreview | null>(null);
  const [volX, volY, volZ] = resolveBuildVolumeMm(calibration);

  const [parsed, setParsed] = useState<ExtractedGcodePlate | null>(null);
  const [parseError, setParseError] = useState<string | null>(null);
  const [totalLayers, setTotalLayers] = useState(1);
  const [startLayer, setStartLayer] = useState(1);
  const [endLayer, setEndLayer] = useState(1);
  const [renderTravel, setRenderTravel] = useState(false);

  // Extract & normalize .gcode.3mf when buffer changes
  useEffect(() => {
    if (!gcodeBuffer) {
      setParsed(null);
      setParseError(null);
      return;
    }
    try {
      const extracted = extractGcodeFromArchive(gcodeBuffer);
      setParsed(extracted);
      setParseError(null);
    } catch (err) {
      setParsed(null);
      setParseError(err instanceof Error ? err.message : "Failed to parse .gcode.3mf");
    }
  }, [gcodeBuffer]);

  // Initialize gcode-preview WebGL canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !parsed) return;

    let preview: WebGLPreview | null = null;
    try {
      preview = initGCodePreview({
        canvas,
        buildVolume: { x: volX, y: volY, z: volZ },
        backgroundColor: darkViewport ? "#0F1117" : "#F4F5F7",
        extrusionColor: parsed.filamentColors,
        travelColor: "#38BDF8",
        renderExtrusion: true,
        renderTravel,
        renderTubes: false,
        disableGradient: false,
        initialCameraPosition: [180, 210, 240],
      });
      previewRef.current = preview;

      preview.processGCode(parsed.gcode);
      const layerTotal = Math.max(1, preview.layers.length - 1);
      setTotalLayers(layerTotal);
      setStartLayer(1);
      setEndLayer(layerTotal);
    } catch (err) {
      if (preview) {
        try {
          preview.dispose();
        } catch {
          // ignore cleanup failure after init error
        }
      }
      previewRef.current = null;
      setParseError(
        err instanceof Error ? err.message : "Failed to initialize G-code 3D preview"
      );
      return;
    }

    const activePreview = preview;
    const onResize = () => activePreview.resize();
    window.addEventListener("resize", onResize);

    return () => {
      window.removeEventListener("resize", onResize);
      activePreview.dispose();
      previewRef.current = null;
    };
  }, [parsed, darkViewport, volX, volY, volZ]);

  // Re-render on layer range or travel toggle change
  useEffect(() => {
    const preview = previewRef.current;
    if (!preview || !parsed) return;
    try {
      preview.startLayer = Math.max(1, Math.min(startLayer, endLayer));
      preview.endLayer = Math.max(preview.startLayer, Math.min(endLayer, totalLayers));
      preview.renderTravel = renderTravel;
      preview.render();
    } catch (err) {
      setParseError(err instanceof Error ? err.message : "Failed to render G-code layer preview");
    }
  }, [startLayer, endLayer, renderTravel, totalLayers, parsed]);

  if (loading) {
    return (
      <div className="w-full h-full flex items-center justify-center bg-[#0F1117] text-slate-300 text-sm">
        Loading sliced plate.gcode.3mf…
      </div>
    );
  }

  if (error || parseError || !gcodeBuffer) {
    return (
      <div className="w-full h-full flex flex-col items-center justify-center gap-3 bg-[#0F1117] text-slate-300 px-6 text-center">
        <AlertCircle className="w-8 h-8 text-amber-400" />
        <div className="text-sm font-medium text-slate-100">
          {error || parseError || "No sliced plate.gcode.3mf available for this iteration"}
        </div>
        <p className="text-xs text-slate-400 max-w-md">
          Run Tier 2 Bambu Studio CLI slicing (<code>run_slicer_qa</code>) or export a{" "}
          <code>plate.gcode.3mf</code> to scrub toolpaths, AMS M620 toolchanges, and travel moves.
        </p>
      </div>
    );
  }

  return (
    <div className="relative w-full h-full flex flex-col bg-[#0F1117]">
      <canvas ref={canvasRef} className="w-full h-full block" />

      {/* Top G-code metadata HUD */}
      {parsed && (
        <div className="absolute top-3 left-3 z-10 flex flex-wrap items-center gap-2 rounded-lg bg-slate-950/90 border border-slate-700/80 px-3 py-1.5 text-xs font-mono text-slate-200 backdrop-blur">
          <Layers className="w-3.5 h-3.5 text-sky-400" />
          <span>{totalLayers} layers</span>
          <span className="text-slate-600">·</span>
          <span>M620 swaps: {parsed.toolchanges}</span>
          {parsed.estimatedTimeS != null && (
            <>
              <span className="text-slate-600">·</span>
              <span>Est {formatDuration(parsed.estimatedTimeS)}</span>
            </>
          )}
          {parsed.totalWeightG != null && (
            <>
              <span className="text-slate-600">·</span>
              <span>{parsed.totalWeightG.toFixed(1)} g</span>
            </>
          )}
          <div className="flex items-center gap-1 ml-1">
            {parsed.filamentColors.slice(0, 4).map((hex, i) => (
              <span
                key={`slot-${i}`}
                title={`AMS Slot ${i + 1}: ${hex}`}
                className="w-3 h-3 rounded-full border border-white/30 inline-block"
                style={{ backgroundColor: hex }}
              />
            ))}
          </div>
        </div>
      )}

      {/* Dual Layer Scrubber Dock */}
      <div className="absolute bottom-16 left-4 right-4 z-10 rounded-xl bg-slate-950/92 border border-slate-700/80 px-4 py-3 backdrop-blur shadow-xl">
        <div className="flex items-center justify-between gap-4 mb-2 text-xs">
          <div className="font-mono text-slate-200">
            Layers <span className="text-sky-300 font-semibold">{startLayer}</span> –{" "}
            <span className="text-amber-300 font-semibold">{endLayer}</span>{" "}
            <span className="text-slate-400">/ {totalLayers}</span>
          </div>
          <button
            type="button"
            onClick={() => setRenderTravel((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium border transition ${
              renderTravel
                ? "bg-sky-500/20 border-sky-400 text-sky-200"
                : "bg-slate-900 border-slate-700 text-slate-300 hover:bg-slate-800"
            }`}
          >
            <Route className="w-3.5 h-3.5" />
            Travel Moves
          </button>
        </div>

        <div className="grid grid-cols-2 gap-4">
          <label className="flex flex-col gap-1 text-[11px] text-slate-400">
            <span>Bottom Layer ({startLayer})</span>
            <input
              type="range"
              min={1}
              max={totalLayers}
              value={startLayer}
              onChange={(e) => {
                const v = Number(e.target.value);
                setStartLayer(Math.min(v, endLayer));
              }}
              className="w-full accent-sky-400"
            />
          </label>
          <label className="flex flex-col gap-1 text-[11px] text-slate-400">
            <span>Top Layer ({endLayer})</span>
            <input
              type="range"
              min={1}
              max={totalLayers}
              value={endLayer}
              onChange={(e) => {
                const v = Number(e.target.value);
                setEndLayer(Math.max(v, startLayer));
              }}
              className="w-full accent-amber-400"
            />
          </label>
        </div>
      </div>
    </div>
  );
}

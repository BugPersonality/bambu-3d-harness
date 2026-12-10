import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { Canvas } from "@react-three/fiber";
import { ContactShadows, GizmoHelper, OrbitControls } from "@react-three/drei";
import { AlertTriangle, Layers, Maximize2, X } from "lucide-react";
import type { RenderPackView, ScalePropId, Vec3 } from "../../types/studio";
import { applySectionToPlane, cadToThreeMm } from "../../lib/coords";
import { useStudio } from "../../state/StudioContext";
import { BuildPlateP2S } from "./BuildPlateP2S";
import {
  hasQaFindingCode,
  resolveStage1TopOptPreview,
  type TopOptReportSummaryJson,
} from "./plateZones";
import { ScaleProps } from "./ScaleProps";
import { ModelMesh } from "./ModelMesh";
import { CaliperOverlay } from "./CaliperOverlay";
import { PinMarkers } from "./PinMarkers";
import { StudioLightingRig } from "./StudioLightingRig";
import { CadGizmoViewport } from "./CadGizmoViewport";
import { SceneController, type OrbitControlsImpl } from "./SceneController";

export function StudioViewport() {
  const {
    payload,
    model,
    modelLoading,
    queryConfig,
    renderPackMode,
    localPins,
    nextPinNumber,
    outOfBounds,
    cutterWarning,
    resolveAssetUrl,
    viewport,
    dispatch,
    htmlPortalRef,
    focusPin,
    applyRenderPackView,
  } = useStudio();

  const [topoptReport, setTopoptReport] = useState<TopOptReportSummaryJson | null>(null);
  const [selectedTopoptSheet, setSelectedTopoptSheet] = useState<
    "bc_preview" | "topopt_preview" | null
  >(null);
  const [topoptZoomed, setTopoptZoomed] = useState(false);

  const purgeWarning = useMemo(
    () => hasQaFindingCode(payload?.qa_geometry, "PURGE_EXCLUSION_ZONE"),
    [payload?.qa_geometry]
  );
  const wrappingWarning = useMemo(
    () => hasQaFindingCode(payload?.qa_geometry, "WRAPPING_EXCLUSION_ZONE"),
    [payload?.qa_geometry]
  );

  const stage1Preview = useMemo(
    () =>
      !model && !renderPackMode
        ? resolveStage1TopOptPreview(payload, resolveAssetUrl, topoptReport)
        : null,
    [model, renderPackMode, payload, resolveAssetUrl, topoptReport]
  );

  const stage1ReportUrl = stage1Preview?.reportUrl ?? null;

  useEffect(() => {
    setSelectedTopoptSheet(null);
    setTopoptZoomed(false);
    if (!stage1ReportUrl) {
      setTopoptReport(null);
      return;
    }
    const controller = new AbortController();
    let cancelled = false;
    void (async () => {
      try {
        const res = await fetch(stage1ReportUrl, {
          signal: controller.signal,
          cache: "no-store",
        });
        if (!res.ok) {
          if (!cancelled) setTopoptReport(null);
          return;
        }
        const data = (await res.json()) as TopOptReportSummaryJson;
        if (!cancelled && data && typeof data === "object") {
          setTopoptReport(data);
        }
      } catch {
        if (!cancelled) setTopoptReport(null);
      }
    })();
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [stage1ReportUrl]);

  useEffect(() => {
    if (!topoptZoomed) return;
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") setTopoptZoomed(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [topoptZoomed]);

  const {
    filamentPreset,
    overrideSpoolColor,
    darkViewport,
    showPlate,
    scaleProp,
    showOverhang,
    showEdges,
    section,
    caliper,
    pinMode,
    draftPin,
    hoveredFace,
    selectedFace,
    cameraCommand,
  } = viewport;

  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const captureFnRef = useRef<
    () => { pngB64: string | null; camPosCad: Vec3; camTargetCad: Vec3 }
  >(() => ({
    pngB64: null,
    camPosCad: [120, -120, 90],
    camTargetCad: [0, 0, 10],
  }));

  const handleCaptureReady = useCallback(
    (fn: () => { pngB64: string | null; camPosCad: Vec3; camTargetCad: Vec3 }) => {
      captureFnRef.current = fn;
    },
    []
  );

  // Persistent THREE.Plane ref mutated in place on slider drag -> ZERO 60Hz shader recompiles
  const sectionPlaneRef = useRef<THREE.Plane | null>(null);
  if (sectionPlaneRef.current === null) {
    const initial = new THREE.Plane();
    applySectionToPlane(initial, section);
    sectionPlaneRef.current = initial;
  }

  useLayoutEffect(() => {
    if (sectionPlaneRef.current) {
      applySectionToPlane(sectionPlaneRef.current, section);
    }
  }, [section.axis, section.offsetMm, section.invert]);

  const activeClippingPlane = section.axis !== "none" ? sectionPlaneRef.current : null;

  const handleModelPinDrop = useCallback(
    (hit: { cad_mm: Vec3; normal_cad: Vec3; brep_face_index: number | null }) => {
      const snap = captureFnRef.current();
      dispatch({
        type: "DROP_DRAFT_PIN",
        draft: {
          cad_mm: hit.cad_mm,
          normal_cad: hit.normal_cad,
          brep_face_index: hit.brep_face_index,
          camera_position_cad_mm: snap.camPosCad,
          camera_target_cad_mm: snap.camTargetCad,
          screenshot_png_b64: snap.pngB64,
        },
      });
    },
    [dispatch]
  );

  const handleHoverFace = useCallback(
    (face: typeof hoveredFace) => dispatch({ type: "SET_HOVERED_FACE", face }),
    [dispatch]
  );
  const handleSelectFace = useCallback(
    (face: typeof selectedFace) => dispatch({ type: "SET_SELECTED_FACE", face }),
    [dispatch]
  );
  const handleCaliperPick = useCallback(
    (cadPoint: Vec3) => dispatch({ type: "PICK_CALIPER_POINT", cadPoint }),
    [dispatch]
  );

  const renderPackQuery = useMemo(() => {
    if (!renderPackMode || typeof window === "undefined") {
      return { showPlate: false, scaleProp: "none" as ScalePropId };
    }
    const params = new URLSearchParams(window.location.search);
    const sp = (params.get("showPlate") ?? "").trim().toLowerCase();
    const wantPlate = sp === "1" || sp === "true" || sp === "yes";
    const rawProp = (params.get("scaleProp") ?? "").trim();
    const validProp: ScalePropId =
      rawProp === "coin_eur1" || rawProp === "credit_card" || rawProp === "aa_battery"
        ? rawProp
        : "none";
    return { showPlate: wantPlate, scaleProp: validProp };
  }, [renderPackMode]);

  const handleRenderPackViewChange = useCallback(
    (view: RenderPackView) => {
      applyRenderPackView(view);
      if ((view as string) === "iso_rear_left") {
        const centerThree = model ? cadToThreeMm(model.centerCadMm) : ([0, 10, 0] as Vec3);
        const bboxCad = model?.bboxSizeCadMm ?? ([50, 50, 30] as Vec3);
        const dir = new THREE.Vector3(-0.72, 0.62, -0.72).normalize();
        const worldUp = new THREE.Vector3(0, 1, 0);
        const camRight = new THREE.Vector3().crossVectors(worldUp, dir).normalize();
        const camUp = new THREE.Vector3().crossVectors(dir, camRight).normalize();
        const hx = Math.max(0.5, Math.abs(bboxCad[0]) * 0.5);
        const hy = Math.max(0.5, Math.abs(bboxCad[2]) * 0.5);
        const hz = Math.max(0.5, Math.abs(bboxCad[1]) * 0.5);
        const tanHalfV = Math.tan((38 * Math.PI) / 360);
        const aspect =
          typeof window !== "undefined" && window.innerHeight > 0
            ? window.innerWidth / window.innerHeight
            : 772 / 406;
        const tanHalfH = tanHalfV * aspect;
        const fillRatio = 0.84;
        let fitDist = 12;
        const corner = new THREE.Vector3();
        for (const sx of [-1, 1]) {
          for (const sy of [-1, 1]) {
            for (const sz of [-1, 1]) {
              corner.set(sx * hx, sy * hy, sz * hz);
              const u = Math.abs(corner.dot(camRight));
              const v = Math.abs(corner.dot(camUp));
              const d = corner.dot(dir);
              fitDist = Math.max(
                fitDist,
                d + u / (fillRatio * tanHalfH),
                d + v / (fillRatio * tanHalfV)
              );
            }
          }
        }
        dispatch({
          type: "SEND_CAMERA_COMMAND",
          positionThree: [
            centerThree[0] + dir.x * fitDist,
            centerThree[1] + dir.y * fitDist,
            centerThree[2] + dir.z * fitDist,
          ],
          targetThree: centerThree,
          instant: true,
        });
      }
    },
    [applyRenderPackView, dispatch, model]
  );

  const effectiveShowPlate = renderPackMode
    ? renderPackQuery.showPlate && !showOverhang
    : showPlate;
  const effectiveScaleProp: ScalePropId = renderPackMode
    ? showOverhang
      ? "none"
      : renderPackQuery.scaleProp
    : scaleProp;
  const effectiveShowEdges = renderPackMode ? true : showEdges;
  const bgColor = darkViewport ? "#0F1117" : "#F4F5F7";

  const showStage1Hero = Boolean(!model && !modelLoading && !renderPackMode && stage1Preview);
  if (showStage1Hero && stage1Preview) {
    const activeKind =
      selectedTopoptSheet === "topopt_preview" && stage1Preview.topoptPreviewUrl
        ? "topopt_preview"
        : selectedTopoptSheet === "bc_preview" && stage1Preview.bcPreviewUrl
          ? "bc_preview"
          : stage1Preview.primaryKind;
    const activeUrl =
      activeKind === "bc_preview"
        ? (stage1Preview.bcPreviewUrl ?? stage1Preview.primaryUrl)
        : (stage1Preview.topoptPreviewUrl ?? stage1Preview.primaryUrl);
    const activeTitle =
      activeKind === "bc_preview"
        ? "TopOpt Stage 1 · Boundary Condition Preview"
        : "TopOpt Result Diagnostic Preview";
    const activeFile = activeKind === "bc_preview" ? "bc_preview.png" : "topopt_preview.png";
    const passiveFrac = stage1Preview.passiveSolidFraction;
    const passivePctStr = passiveFrac !== null ? `${(passiveFrac * 100).toFixed(1)}%` : null;
    const grid = topoptReport?.grid;
    const gridLabel =
      grid?.nx && grid?.ny && grid?.nz ? `${grid.nx}×${grid.ny}×${grid.nz} voxels` : null;
    const solveEstLabel =
      typeof topoptReport?.estimated_solve_s === "number" &&
      Number.isFinite(topoptReport.estimated_solve_s)
        ? `~${topoptReport.estimated_solve_s.toFixed(0)}s est. solve`
        : null;
    const reportWarnings = Array.isArray(topoptReport?.warnings) ? topoptReport.warnings : [];

    return (
      <div
        data-testid="topopt-stage1-hero-card"
        className={`relative z-[15] w-full h-full flex flex-col items-center justify-center p-6 pb-20 select-none ${
          darkViewport ? "bg-[#0F1117] text-slate-100" : "bg-[#F4F5F7] text-slate-900"
        }`}
      >
        <div
          className={`w-full max-w-4xl max-h-full flex flex-col rounded-2xl border shadow-2xl overflow-hidden ${
            darkViewport
              ? "bg-slate-950/95 border-slate-700/80"
              : "bg-white/95 border-slate-300"
          }`}
        >
          {/* Card Header */}
          <div
            className={`flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b ${
              darkViewport ? "border-slate-800 bg-slate-900/80" : "border-slate-200 bg-slate-50"
            }`}
          >
            <div className="flex items-center gap-2 min-w-0">
              <Layers className="w-4 h-4 text-sky-400 shrink-0" />
              <div className="min-w-0">
                <div className="text-sm font-semibold truncate">{activeTitle}</div>
                <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono text-slate-400">
                  {payload?.active_iteration && <span>{payload.active_iteration}</span>}
                  <span>{activeFile}</span>
                  {gridLabel && <span>· {gridLabel}</span>}
                  {solveEstLabel && <span>· {solveEstLabel}</span>}
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {passivePctStr !== null && (
                <span
                  data-testid="topopt-passive-solid-badge"
                  className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-mono font-semibold ${
                    stage1Preview.passiveSolidHighWarning
                      ? "bg-amber-500/20 border-amber-400/70 text-amber-300"
                      : "bg-emerald-500/15 border-emerald-500/40 text-emerald-300"
                  }`}
                >
                  {stage1Preview.passiveSolidHighWarning && (
                    <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                  )}
                  <span>
                    Keep-In Solid: {passivePctStr}
                    {stage1Preview.passiveSolidHighWarning ? " (>30%!)" : ""}
                  </span>
                </span>
              )}

              {stage1Preview.bcPreviewUrl && stage1Preview.topoptPreviewUrl && (
                <div className="inline-flex rounded-lg border border-slate-700/80 overflow-hidden text-[11px] font-mono">
                  <button
                    type="button"
                    onClick={() => setSelectedTopoptSheet("bc_preview")}
                    className={`px-2 py-1 cursor-pointer transition ${
                      activeKind === "bc_preview"
                        ? "bg-sky-600 text-white"
                        : "bg-slate-900/70 text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    BC Preview
                  </button>
                  <button
                    type="button"
                    onClick={() => setSelectedTopoptSheet("topopt_preview")}
                    className={`px-2 py-1 cursor-pointer transition ${
                      activeKind === "topopt_preview"
                        ? "bg-sky-600 text-white"
                        : "bg-slate-900/70 text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    Result Sheet
                  </button>
                </div>
              )}

              <button
                type="button"
                onClick={() => setTopoptZoomed(true)}
                title="Expand preview full screen"
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700/80 bg-slate-900/80 hover:bg-slate-800 px-2 py-1 text-[11px] text-slate-200 cursor-pointer transition"
              >
                <Maximize2 className="w-3.5 h-3.5" />
                <span>Zoom</span>
              </button>
            </div>
          </div>

          {/* Interactive Preview Image */}
          <button
            type="button"
            onClick={() => setTopoptZoomed(true)}
            className="group relative flex-1 min-h-0 flex items-center justify-center bg-slate-950 p-3 cursor-zoom-in overflow-hidden"
          >
            <img
              src={activeUrl}
              alt={activeFile}
              className="max-w-full max-h-[62vh] w-auto h-auto object-contain rounded-lg border border-slate-800/80 shadow-lg group-hover:scale-[1.01] transition-transform"
            />
            <span className="pointer-events-none absolute bottom-4 right-5 rounded-md bg-slate-950/85 border border-slate-700/70 px-2 py-0.5 text-[10px] font-mono text-slate-300 opacity-0 group-hover:opacity-100 transition-opacity">
              Click to expand
            </span>
          </button>

          {/* Footer Advisory & Warnings */}
          <div
            className={`px-4 py-2.5 border-t text-xs space-y-1 ${
              darkViewport
                ? "border-slate-800 bg-slate-900/70 text-slate-300"
                : "border-slate-200 bg-slate-50 text-slate-700"
            }`}
          >
            {stage1Preview.passiveSolidHighWarning && (
              <div className="flex items-center gap-1.5 text-amber-300 font-medium">
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                <span>
                  High passive keep-in fraction ({passivePctStr} &gt; 30%): shrink keep-in collars
                  or widen the design box so the solver has room to form load-bearing ribs.
                </span>
              </div>
            )}
            {reportWarnings
              .filter((w) => !w.toLowerCase().includes("passive_solid_fraction"))
              .slice(0, 2)
              .map((warn, idx) => (
                <div key={idx} className="text-[11px] text-amber-300/90 font-mono">
                  • {warn}
                </div>
              ))}
            <p className="text-[11px] text-slate-400">
              Stage 1 BC Gate: verify green fixed supports, red load vectors, and blue keep-in
              mounts before approving Stage 2 FEM solve.
            </p>
          </div>
        </div>

        {/* Full-resolution Zoom Lightbox */}
        {topoptZoomed && (
          <div
            className="fixed inset-0 z-50 bg-black/90 flex items-center justify-center p-6 cursor-zoom-out"
            onClick={() => setTopoptZoomed(false)}
          >
            <button
              type="button"
              onClick={() => setTopoptZoomed(false)}
              aria-label="Close full-screen preview"
              className="absolute top-4 right-4 p-2 rounded-lg bg-slate-900/90 border border-slate-700 text-slate-200 hover:bg-slate-800 cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
            <img
              src={activeUrl}
              alt={activeFile}
              className="max-w-full max-h-full rounded-lg border border-slate-700 shadow-2xl"
              onClick={(e) => e.stopPropagation()}
            />
          </div>
        )}
      </div>
    );
  }

  return (
    <div
      className="relative w-full h-full select-none"
      style={{
        backgroundColor: bgColor,
        cursor: !renderPackMode && (pinMode || caliper.active) ? "crosshair" : "grab",
      }}
    >
      <Canvas
        shadows
        dpr={[1, 2]}
        camera={{ fov: 38, near: 0.5, far: 4000, position: [120, 95, 120] }}
        gl={{
          antialias: true,
          stencil: true,
          preserveDrawingBuffer: true,
          localClippingEnabled: true,
          toneMapping: THREE.ACESFilmicToneMapping,
          toneMappingExposure: 1.05,
        }}
      >
        <color attach="background" args={[bgColor]} />

        <StudioLightingRig darkViewport={darkViewport} variant="primary" />

        <BuildPlateP2S
          visible={effectiveShowPlate}
          darkViewport={darkViewport}
          outOfBounds={outOfBounds}
          cutterWarning={cutterWarning}
          purgeWarning={purgeWarning}
          wrappingWarning={wrappingWarning}
          calibration={payload?.calibration ?? null}
          showLabels={!renderPackMode}
          htmlPortal={renderPackMode ? undefined : htmlPortalRef}
        />

        {!effectiveShowPlate && (
          <ContactShadows
            position={[0, -0.05, 0]}
            opacity={darkViewport ? 0.45 : 0.3}
            scale={220}
            blur={2.2}
            far={80}
          />
        )}

        {effectiveScaleProp !== "none" && (
          <ScaleProps
            propId={effectiveScaleProp}
            modelMinCadMm={model?.bboxMinCadMm ?? null}
            modelMaxCadMm={model?.bboxMaxCadMm ?? null}
            calibration={payload?.calibration ?? null}
            showLabels={!renderPackMode}
            htmlPortal={renderPackMode ? undefined : htmlPortalRef}
          />
        )}

        {model && (
          <ModelMesh
            model={model}
            filamentPreset={filamentPreset}
            calibration={payload?.calibration ?? null}
            overrideSpoolColor={renderPackMode ? false : overrideSpoolColor}
            showOverhang={showOverhang}
            showEdges={effectiveShowEdges}
            clippingPlane={activeClippingPlane}
            section={section}
            hoveredFace={renderPackMode ? null : hoveredFace}
            selectedFace={renderPackMode ? null : selectedFace}
            onHoverFace={renderPackMode ? undefined : handleHoverFace}
            onSelectFace={renderPackMode ? undefined : handleSelectFace}
            caliperActive={caliper.active && !renderPackMode}
            onCaliperPick={renderPackMode ? undefined : handleCaliperPick}
            pinMode={pinMode && !renderPackMode}
            onPinDrop={renderPackMode ? undefined : handleModelPinDrop}
            interactive={!renderPackMode}
          />
        )}

        {!renderPackMode && <CaliperOverlay caliper={caliper} htmlPortal={htmlPortalRef} />}
        {!renderPackMode && (
          <PinMarkers
            pins={localPins}
            draftPin={draftPin}
            nextPinNumber={nextPinNumber}
            onSelectPin={focusPin}
            htmlPortal={htmlPortalRef}
          />
        )}

        <OrbitControls
          ref={controlsRef}
          makeDefault
          enableDamping
          dampingFactor={0.08}
          maxDistance={1200}
          minDistance={8}
        />

        {!renderPackMode && (
          <GizmoHelper alignment="bottom-right" margin={[58, 108]}>
            <CadGizmoViewport />
          </GizmoHelper>
        )}

        <SceneController
          model={model}
          cameraCommand={cameraCommand}
          renderPackMode={renderPackMode}
          initialRenderPackView={queryConfig.view}
          controlsRef={controlsRef}
          onRenderPackViewChange={renderPackMode ? handleRenderPackViewChange : undefined}
          onCaptureReady={handleCaptureReady}
        />
      </Canvas>
    </div>
  );
}

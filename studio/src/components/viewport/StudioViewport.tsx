import { useCallback, useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { Canvas } from "@react-three/fiber";
import { ContactShadows, GizmoHelper, OrbitControls } from "@react-three/drei";
import type { RenderPackView, ScalePropId, Vec3 } from "../../types/studio";
import { applySectionToPlane, cadToThreeMm } from "../../lib/coords";
import { useStudio } from "../../state/StudioContext";
import { BuildPlateP2S } from "./BuildPlateP2S";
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
    queryConfig,
    renderPackMode,
    localPins,
    nextPinNumber,
    outOfBounds,
    cutterWarning,
    viewport,
    dispatch,
    htmlPortalRef,
    focusPin,
    applyRenderPackView,
  } = useStudio();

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

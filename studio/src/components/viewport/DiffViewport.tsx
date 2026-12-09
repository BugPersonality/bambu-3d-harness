import { useCallback, useRef, type ComponentRef } from "react";
import { Canvas } from "@react-three/fiber";
import {
  Environment,
  Lightformer,
  OrbitControls,
  PerspectiveCamera,
  View,
} from "@react-three/drei";
import type { FilamentPresetId, LoadedModelData } from "../../types/studio";

type OrbitControlsImpl = ComponentRef<typeof OrbitControls>;
import { cadToThreeMm } from "../../lib/coords";
import { BuildPlateP2S } from "./BuildPlateP2S";
import { ModelMesh } from "./ModelMesh";

interface DiffViewportProps {
  prevModel: LoadedModelData | null;
  currModel: LoadedModelData | null;
  prevLabel: string;
  currLabel: string;
  filamentPreset: FilamentPresetId;
  overrideSpoolColor?: boolean;
  darkViewport: boolean;
  showPlate: boolean;
  showOverhang: boolean;
}

/**
 * Synchronized Iteration Diff (`v(n-1) <-> v(n)`) rendered with Drei `<View>`
 * on a SINGLE shared WebGL `<Canvas>` to stay strictly within WebGL context budgets.
 */
export function DiffViewport({
  prevModel,
  currModel,
  prevLabel,
  currLabel,
  filamentPreset,
  overrideSpoolColor = false,
  darkViewport,
  showPlate,
  showOverhang,
}: DiffViewportProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const leftViewRef = useRef<HTMLDivElement>(null);
  const rightViewRef = useRef<HTMLDivElement>(null);
  const leftCtrlRef = useRef<OrbitControlsImpl | null>(null);
  const rightCtrlRef = useRef<OrbitControlsImpl | null>(null);
  const syncingRef = useRef(false);

  const primary = currModel ?? prevModel;
  const center = primary ? cadToThreeMm(primary.centerCadMm) : ([0, 15, 0] as [number, number, number]);
  const span = primary
    ? Math.max(40, ...primary.bboxSizeCadMm)
    : 80;
  const initialCamPos: [number, number, number] = [
    center[0] + span * 1.75,
    center[1] + span * 1.35,
    center[2] + span * 1.75,
  ];

  const syncControls = useCallback(
    (source: "left" | "right") => {
      if (syncingRef.current) return;
      const src = source === "left" ? leftCtrlRef.current : rightCtrlRef.current;
      const dst = source === "left" ? rightCtrlRef.current : leftCtrlRef.current;
      if (!src || !dst) return;
      syncingRef.current = true;
      dst.object.position.copy(src.object.position);
      dst.object.quaternion.copy(src.object.quaternion);
      dst.target.copy(src.target);
      dst.update();
      syncingRef.current = false;
    },
    []
  );

  const bgColor = darkViewport ? "#0F1117" : "#F4F5F7";

  return (
    <div ref={containerRef} className="relative w-full h-full grid grid-cols-2 gap-px bg-slate-800/80">
      {/* Left View Container: v(n-1) */}
      <div className="relative w-full h-full overflow-hidden">
        <div ref={leftViewRef} className="w-full h-full" />
        <div className="pointer-events-none absolute top-3 left-3 z-10 flex items-center gap-2 rounded-md bg-slate-950/85 border border-slate-700/80 px-2.5 py-1 text-xs font-mono">
          <span className="h-2 w-2 rounded-full bg-amber-400" />
          <span className="text-slate-200 font-semibold">{prevLabel}</span>
          {prevModel ? (
            <span className="text-slate-400">
              {prevModel.bboxSizeCadMm.map((v) => v.toFixed(1)).join("×")} mm
            </span>
          ) : (
            <span className="text-slate-500">No previous iteration</span>
          )}
        </div>
      </div>

      {/* Right View Container: v(n) */}
      <div className="relative w-full h-full overflow-hidden">
        <div ref={rightViewRef} className="w-full h-full" />
        <div className="pointer-events-none absolute top-3 left-3 z-10 flex items-center gap-2 rounded-md bg-slate-950/85 border border-sky-500/50 px-2.5 py-1 text-xs font-mono">
          <span className="h-2 w-2 rounded-full bg-sky-400" />
          <span className="text-sky-200 font-semibold">{currLabel} (Active)</span>
          {currModel ? (
            <span className="text-slate-400">
              {currModel.bboxSizeCadMm.map((v) => v.toFixed(1)).join("×")} mm
            </span>
          ) : (
            <span className="text-slate-500">No active model</span>
          )}
        </div>
      </div>

      {/* Single shared WebGL Canvas hosting both Drei <View> portals */}
      <Canvas
        className="!fixed !inset-0 pointer-events-none"
        style={{ position: "absolute", inset: 0, width: "100%", height: "100%" }}
        eventSource={containerRef as React.RefObject<HTMLElement>}
        gl={{ antialias: true, stencil: true, preserveDrawingBuffer: true, localClippingEnabled: true }}
        dpr={[1, 2]}
      >
        <View track={leftViewRef as React.RefObject<HTMLElement>}>
          <color attach="background" args={[bgColor]} />
          <PerspectiveCamera makeDefault fov={38} near={0.5} far={4000} position={initialCamPos} />
          <ambientLight intensity={0.45} />
          <directionalLight position={[140, 220, 120]} intensity={1.15} />
          <directionalLight position={[-120, 100, -140]} intensity={0.45} />
          <Environment resolution={128} frames={1}>
            <Lightformer form="rect" intensity={1.8} position={[0, 10, 0]} rotation={[Math.PI / 2, 0, 0]} scale={[16, 16, 1]} />
            <Lightformer form="rect" intensity={0.9} position={[12, 4, 8]} rotation={[0, -Math.PI / 3, 0]} scale={[10, 8, 1]} />
          </Environment>
          <BuildPlateP2S
            visible={showPlate}
            darkViewport={darkViewport}
            outOfBounds={false}
            cutterWarning={false}
            showLabels={false}
          />
          {prevModel && (
            <ModelMesh
              model={prevModel}
              filamentPreset={filamentPreset}
              overrideSpoolColor={overrideSpoolColor}
              showOverhang={showOverhang}
              showEdges
              clippingPlane={null}
              hoveredFace={null}
              selectedFace={null}
              caliperActive={false}
              pinMode={false}
              interactive={false}
            />
          )}
          <OrbitControls
            ref={leftCtrlRef}
            target={center}
            enableDamping
            dampingFactor={0.08}
            onChange={() => syncControls("left")}
          />
        </View>

        <View track={rightViewRef as React.RefObject<HTMLElement>}>
          <color attach="background" args={[bgColor]} />
          <PerspectiveCamera makeDefault fov={38} near={0.5} far={4000} position={initialCamPos} />
          <ambientLight intensity={0.45} />
          <directionalLight position={[140, 220, 120]} intensity={1.15} />
          <directionalLight position={[-120, 100, -140]} intensity={0.45} />
          <Environment resolution={128} frames={1}>
            <Lightformer form="rect" intensity={1.8} position={[0, 10, 0]} rotation={[Math.PI / 2, 0, 0]} scale={[16, 16, 1]} />
            <Lightformer form="rect" intensity={0.9} position={[12, 4, 8]} rotation={[0, -Math.PI / 3, 0]} scale={[10, 8, 1]} />
          </Environment>
          <BuildPlateP2S
            visible={showPlate}
            darkViewport={darkViewport}
            outOfBounds={false}
            cutterWarning={false}
            showLabels={false}
          />
          {currModel && (
            <ModelMesh
              model={currModel}
              filamentPreset={filamentPreset}
              overrideSpoolColor={overrideSpoolColor}
              showOverhang={showOverhang}
              showEdges
              clippingPlane={null}
              hoveredFace={null}
              selectedFace={null}
              caliperActive={false}
              pinMode={false}
              interactive={false}
            />
          )}
          <OrbitControls
            ref={rightCtrlRef}
            target={center}
            enableDamping
            dampingFactor={0.08}
            onChange={() => syncControls("right")}
          />
        </View>

        <View.Port />
      </Canvas>
    </div>
  );
}

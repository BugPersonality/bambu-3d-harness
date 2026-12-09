import { useCallback, useEffect, useMemo, useRef, useState, type ComponentRef } from "react";
import * as THREE from "three";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import {
  ContactShadows,
  Environment,
  GizmoHelper,
  Lightformer,
  OrbitControls,
  useGizmoContext,
} from "@react-three/drei";

type OrbitControlsImpl = ComponentRef<typeof OrbitControls>;
import type {
  BRepFaceMeta,
  CaliperState,
  CameraCommand,
  DraftPinState,
  FeedbackPin,
  FilamentPresetId,
  LoadedModelData,
  RenderPackView,
  ScalePropId,
  SectionState,
  Vec3,
} from "../../types/studio";
import { cadToThreeMm, threeToCadMm } from "../../lib/coords";
import { BuildPlateP2S } from "./BuildPlateP2S";
import { ScaleProps } from "./ScaleProps";
import { ModelMesh } from "./ModelMesh";
import { CaliperOverlay } from "./CaliperOverlay";
import { PinMarkers } from "./PinMarkers";

declare global {
  interface Window {
    __HARNESS_STUDIO__?: {
      setView: (view: RenderPackView) => Promise<void>;
      getMetrics: () => { triangles: number; bbox_mm: Vec3; loaded: boolean };
    };
    __HARNESS_STUDIO_READY__?: boolean;
  }
}

export interface StudioViewportProps {
  model: LoadedModelData | null;
  filamentPreset: FilamentPresetId;
  overrideSpoolColor?: boolean;
  darkViewport: boolean;
  showPlate: boolean;
  scaleProp: ScalePropId;
  showOverhang: boolean;
  showEdges: boolean;
  section: SectionState;
  caliper: CaliperState;
  pinMode: boolean;
  pins: FeedbackPin[];
  draftPin: DraftPinState | null;
  nextPinNumber: number;
  hoveredFace: BRepFaceMeta | null;
  selectedFace: BRepFaceMeta | null;
  cameraCommand: CameraCommand | null;
  outOfBounds: boolean;
  cutterWarning: boolean;
  renderPackMode: boolean;
  initialRenderPackView?: RenderPackView;
  htmlPortal?: React.RefObject<HTMLElement | null>;
  onHoverFace: (face: BRepFaceMeta | null) => void;
  onSelectFace: (face: BRepFaceMeta | null) => void;
  onCaliperPick: (cadPoint: Vec3) => void;
  onPinDrop: (draft: DraftPinState) => void;
  onSelectPin: (pin: FeedbackPin) => void;
  onRenderPackViewChange?: (view: RenderPackView) => void;
}

interface SceneControllerProps {
  model: LoadedModelData | null;
  cameraCommand: CameraCommand | null;
  renderPackMode: boolean;
  initialRenderPackView?: RenderPackView;
  controlsRef: React.RefObject<OrbitControlsImpl | null>;
  onRenderPackViewChange?: (view: RenderPackView) => void;
  onCaptureReady: (captureFn: () => {
    pngB64: string | null;
    camPosCad: Vec3;
    camTargetCad: Vec3;
  }) => void;
}

function computePresetPose(
  view: RenderPackView,
  model: LoadedModelData | null
): { position: Vec3; target: Vec3 } {
  const centerThree = model ? cadToThreeMm(model.centerCadMm) : ([0, 10, 0] as Vec3);
  const maxDim = model ? Math.max(25, ...model.bboxSizeCadMm) : 70;
  const dist = maxDim * 1.9;

  switch (view) {
    case "front":
      return {
        position: [centerThree[0], centerThree[1], centerThree[2] + dist],
        target: centerThree,
      };
    case "top":
      return {
        position: [centerThree[0], centerThree[1] + dist, centerThree[2] + 0.05],
        target: centerThree,
      };
    case "right":
      return {
        position: [centerThree[0] + dist, centerThree[1], centerThree[2]],
        target: centerThree,
      };
    case "section_x":
      return {
        position: [
          centerThree[0] + dist * 0.92,
          centerThree[1] + dist * 0.48,
          centerThree[2] + dist * 0.45,
        ],
        target: centerThree,
      };
    case "section_y":
      return {
        position: [
          centerThree[0] + dist * 0.45,
          centerThree[1] + dist * 0.48,
          centerThree[2] + dist * 0.92,
        ],
        target: centerThree,
      };
    case "overhang":
      return {
        position: [
          centerThree[0] + dist * 0.78,
          centerThree[1] + dist * 0.35,
          centerThree[2] + dist * 0.78,
        ],
        target: centerThree,
      };
    case "iso":
    default:
      return {
        position: [
          centerThree[0] + dist * 0.72,
          centerThree[1] + dist * 0.62,
          centerThree[2] + dist * 0.72,
        ],
        target: centerThree,
      };
  }
}

function SceneController({
  model,
  cameraCommand,
  renderPackMode,
  initialRenderPackView = "iso",
  controlsRef,
  onRenderPackViewChange,
  onCaptureReady,
}: SceneControllerProps) {
  const { camera, gl, scene } = useThree();
  const animRef = useRef<{
    goalPos: THREE.Vector3;
    goalTarget: THREE.Vector3;
    active: boolean;
  }>({
    goalPos: new THREE.Vector3(),
    goalTarget: new THREE.Vector3(),
    active: false,
  });
  const framedModelUrlRef = useRef<string | null>(null);
  const readyFramesRef = useRef(0);

  // Provide synchronous canvas PNG + CAD camera pose snapshot helper to parent
  useEffect(() => {
    onCaptureReady(() => {
      let pngB64: string | null = null;
      try {
        gl.render(scene, camera);
        const dataUrl = gl.domElement.toDataURL("image/png");
        pngB64 = dataUrl.includes(",") ? dataUrl.split(",")[1] : dataUrl;
      } catch {
        pngB64 = null;
      }
      const targetThree = controlsRef.current?.target ?? new THREE.Vector3();
      return {
        pngB64,
        camPosCad: threeToCadMm(camera.position),
        camTargetCad: threeToCadMm(targetThree),
      };
    });
  }, [gl, scene, camera, controlsRef, onCaptureReady]);

  // Auto-frame when a new model loads
  useEffect(() => {
    if (!model) {
      window.__HARNESS_STUDIO_READY__ = false;
      readyFramesRef.current = 0;
      return;
    }
    if (framedModelUrlRef.current === model.sourceUrl) return;
    framedModelUrlRef.current = model.sourceUrl;

    const view = renderPackMode ? initialRenderPackView : "iso";
    const pose = computePresetPose(view, model);
    camera.position.set(pose.position[0], pose.position[1], pose.position[2]);
    if (controlsRef.current) {
      controlsRef.current.target.set(pose.target[0], pose.target[1], pose.target[2]);
      controlsRef.current.update();
    } else {
      camera.lookAt(pose.target[0], pose.target[1], pose.target[2]);
    }
    readyFramesRef.current = 0;
  }, [model, camera, controlsRef, renderPackMode, initialRenderPackView]);

  // Smoothly animate to explicit cameraCommand (Decision [Focus], Reset View, etc.)
  useEffect(() => {
    if (!cameraCommand) return;
    if (cameraCommand.instant) {
      camera.position.set(...cameraCommand.positionThree);
      if (controlsRef.current) {
        controlsRef.current.target.set(...cameraCommand.targetThree);
        controlsRef.current.update();
      }
      animRef.current.active = false;
      return;
    }
    animRef.current.goalPos.set(...cameraCommand.positionThree);
    animRef.current.goalTarget.set(...cameraCommand.targetThree);
    animRef.current.active = true;
  }, [cameraCommand, camera, controlsRef]);

  // Expose window.__HARNESS_STUDIO__ bridge for render_pack.py & Playwright tests
  useEffect(() => {
    window.__HARNESS_STUDIO__ = {
      setView: async (view: RenderPackView) => {
        onRenderPackViewChange?.(view);
        const pose = computePresetPose(view, model);
        animRef.current.active = false;
        camera.position.set(pose.position[0], pose.position[1], pose.position[2]);
        if (controlsRef.current) {
          controlsRef.current.target.set(pose.target[0], pose.target[1], pose.target[2]);
          controlsRef.current.update();
        } else {
          camera.lookAt(pose.target[0], pose.target[1], pose.target[2]);
        }
        // Wait 3 animation frames so React state (section / overhang) and WebGL flush cleanly
        await new Promise<void>((resolve) => {
          requestAnimationFrame(() => {
            requestAnimationFrame(() => {
              requestAnimationFrame(() => {
                gl.render(scene, camera);
                resolve();
              });
            });
          });
        });
      },
      getMetrics: () => ({
        triangles: model?.triangleCount ?? 0,
        bbox_mm: model?.bboxSizeCadMm ?? [0, 0, 0],
        loaded: Boolean(model),
      }),
    };
  }, [model, camera, controlsRef, gl, scene, onRenderPackViewChange]);

  useFrame((_, delta) => {
    if (model && !window.__HARNESS_STUDIO_READY__) {
      readyFramesRef.current += 1;
      if (readyFramesRef.current >= 2) {
        window.__HARNESS_STUDIO_READY__ = true;
      }
    }

    if (animRef.current.active && controlsRef.current) {
      const alpha = Math.min(1, delta * 8);
      camera.position.lerp(animRef.current.goalPos, alpha);
      controlsRef.current.target.lerp(animRef.current.goalTarget, alpha);
      controlsRef.current.update();
      if (
        camera.position.distanceTo(animRef.current.goalPos) < 0.25 &&
        controlsRef.current.target.distanceTo(animRef.current.goalTarget) < 0.25
      ) {
        camera.position.copy(animRef.current.goalPos);
        controlsRef.current.target.copy(animRef.current.goalTarget);
        controlsRef.current.update();
        animRef.current.active = false;
      }
    }
  });

  return null;
}

function CadAxisHead({
  position,
  color,
  label,
}: {
  position: [number, number, number];
  color: string;
  label?: string;
}) {
  const { gl } = useThree();
  const { tweenCamera } = useGizmoContext();
  const [hovered, setHovered] = useState(false);

  const texture = useMemo(() => {
    const canvas = document.createElement("canvas");
    canvas.width = 64;
    canvas.height = 64;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.beginPath();
      ctx.arc(32, 32, 18, 0, Math.PI * 2);
      ctx.closePath();
      ctx.fillStyle = color;
      ctx.fill();
      if (label) {
        ctx.font = "bold 20px Inter, system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = "#F8FAFC";
        ctx.fillText(label, 32, 33);
      }
    }
    return new THREE.CanvasTexture(canvas);
  }, [color, label]);

  useEffect(() => {
    return () => {
      texture.dispose();
    };
  }, [texture]);

  const scale = (label ? 1 : 0.72) * (hovered ? 1.2 : 1);

  return (
    <sprite
      position={position}
      scale={scale}
      onPointerOver={(e) => {
        e.stopPropagation();
        setHovered(true);
      }}
      onPointerOut={(e) => {
        e.stopPropagation();
        setHovered(false);
      }}
      onPointerDown={(e) => {
        e.stopPropagation();
        tweenCamera(new THREE.Vector3(position[0], position[1], position[2]));
      }}
    >
      <spriteMaterial
        map={texture}
        map-anisotropy={gl.capabilities.getMaxAnisotropy() || 1}
        alphaTest={0.3}
        opacity={label ? 1 : 0.72}
        toneMapped={false}
      />
    </sprite>
  );
}

/**
 * CAD Z-up orientation triad for Three.js Y-up viewport:
 * - Red X   -> Three +X (1, 0, 0)  = CAD +X
 * - Green Y -> Three -Z (0, 0, -1) = CAD +Y
 * - Blue Z  -> Three +Y (0, 1, 0)  = CAD +Z (UP!)
 */
function CadGizmoViewport() {
  const colorX = "#EF4444";
  const colorY = "#22C55E";
  const colorZ = "#3B82F6";

  return (
    <group scale={40}>
      {/* CAD +X -> Three +X */}
      <group rotation={[0, 0, 0]}>
        <mesh position={[0.4, 0, 0]}>
          <boxGeometry args={[0.8, 0.05, 0.05]} />
          <meshBasicMaterial color={colorX} toneMapped={false} />
        </mesh>
      </group>
      {/* CAD +Y -> Three -Z */}
      <group rotation={[0, Math.PI / 2, 0]}>
        <mesh position={[0.4, 0, 0]}>
          <boxGeometry args={[0.8, 0.05, 0.05]} />
          <meshBasicMaterial color={colorY} toneMapped={false} />
        </mesh>
      </group>
      {/* CAD +Z -> Three +Y (UP) */}
      <group rotation={[0, 0, Math.PI / 2]}>
        <mesh position={[0.4, 0, 0]}>
          <boxGeometry args={[0.8, 0.05, 0.05]} />
          <meshBasicMaterial color={colorZ} toneMapped={false} />
        </mesh>
      </group>

      <CadAxisHead position={[1, 0, 0]} color={colorX} label="X" />
      <CadAxisHead position={[0, 0, -1]} color={colorY} label="Y" />
      <CadAxisHead position={[0, 1, 0]} color={colorZ} label="Z" />
      <CadAxisHead position={[-1, 0, 0]} color={colorX} />
      <CadAxisHead position={[0, 0, 1]} color={colorY} />
      <CadAxisHead position={[0, -1, 0]} color={colorZ} />
    </group>
  );
}

export function StudioViewport({
  model,
  filamentPreset,
  overrideSpoolColor = false,
  darkViewport,
  showPlate,
  scaleProp,
  showOverhang,
  showEdges,
  section,
  caliper,
  pinMode,
  pins,
  draftPin,
  nextPinNumber,
  hoveredFace,
  selectedFace,
  cameraCommand,
  outOfBounds,
  cutterWarning,
  renderPackMode,
  initialRenderPackView,
  htmlPortal,
  onHoverFace,
  onSelectFace,
  onCaliperPick,
  onPinDrop,
  onSelectPin,
  onRenderPackViewChange,
}: StudioViewportProps) {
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

  // Build Three.js clipping plane in Y-up mm from CAD axis + offset + invert
  const clippingPlane = useMemo(() => {
    if (section.axis === "none") return null;
    const sign = section.invert ? 1 : -1;
    // CAD X -> Three +X
    if (section.axis === "x") {
      return new THREE.Plane(new THREE.Vector3(sign, 0, 0), -sign * section.offsetMm);
    }
    // CAD Y -> Three -Z (so y_cad = -z_three => z_three = -offsetMm).
    // With invert=false (sign=-1), N=(0,0,-1) keeps Z <= -offsetMm (cuts front +Z half open toward camera).
    if (section.axis === "y") {
      return new THREE.Plane(new THREE.Vector3(0, 0, sign), sign * section.offsetMm);
    }
    // CAD Z -> Three +Y
    return new THREE.Plane(new THREE.Vector3(0, sign, 0), -sign * section.offsetMm);
  }, [section.axis, section.offsetMm, section.invert]);

  const handleModelPinDrop = useCallback(
    (hit: { cad_mm: Vec3; normal_cad: Vec3; brep_face_index: number | null }) => {
      const snap = captureFnRef.current();
      onPinDrop({
        cad_mm: hit.cad_mm,
        normal_cad: hit.normal_cad,
        brep_face_index: hit.brep_face_index,
        camera_position_cad_mm: snap.camPosCad,
        camera_target_cad_mm: snap.camTargetCad,
        screenshot_png_b64: snap.pngB64,
      });
    },
    [onPinDrop]
  );

  const bgColor = darkViewport ? "#0F1117" : "#F4F5F7";

  return (
    <div
      className="relative w-full h-full select-none"
      style={{
        backgroundColor: bgColor,
        cursor: pinMode || caliper.active ? "crosshair" : "grab",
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

        {/* Crisp 3-point CAD studio lighting + 100% procedural Lightformer Environment (0 CDN!) */}
        <ambientLight intensity={darkViewport ? 0.42 : 0.65} />
        <directionalLight
          position={[140, 220, 120]}
          intensity={1.15}
          castShadow
          shadow-mapSize-width={1024}
          shadow-mapSize-height={1024}
          shadow-camera-near={10}
          shadow-camera-far={700}
          shadow-camera-left={-150}
          shadow-camera-right={150}
          shadow-camera-top={150}
          shadow-camera-bottom={-150}
          shadow-bias={-0.0005}
        />
        <directionalLight position={[-130, 90, -140]} intensity={0.48} color="#CBD5E1" />
        <hemisphereLight args={["#E2E8F0", "#1E293B", 0.35]} />

        <Environment resolution={256} frames={1}>
          <Lightformer
            form="rect"
            intensity={2.0}
            color="#FFFFFF"
            position={[0, 12, 0]}
            rotation={[Math.PI / 2, 0, 0]}
            scale={[18, 18, 1]}
          />
          <Lightformer
            form="rect"
            intensity={1.1}
            color="#DBEAFE"
            position={[14, 5, 8]}
            rotation={[0, -Math.PI / 3, 0]}
            scale={[12, 8, 1]}
          />
          <Lightformer
            form="ring"
            intensity={0.7}
            color="#FDE68A"
            position={[-12, 4, -10]}
            rotation={[0, Math.PI / 4, 0]}
            scale={8}
          />
        </Environment>

        {/* Virtual Bambu Lab P2S 256^3 mm Build Plate */}
        <BuildPlateP2S
          visible={showPlate}
          darkViewport={darkViewport}
          outOfBounds={outOfBounds}
          cutterWarning={cutterWarning}
          showLabels={!renderPackMode}
          htmlPortal={htmlPortal}
        />

        {!showPlate && (
          <ContactShadows
            position={[0, -0.05, 0]}
            opacity={darkViewport ? 0.45 : 0.3}
            scale={220}
            blur={2.2}
            far={80}
          />
        )}

        {/* Tangible Scale Reference Props */}
        {!renderPackMode && (
          <ScaleProps
            propId={scaleProp}
            modelMaxCadMm={model?.bboxMaxCadMm ?? null}
            showLabels={!renderPackMode}
            htmlPortal={htmlPortal}
          />
        )}

        {/* Loaded CAD Model */}
        {model && (
          <ModelMesh
            model={model}
            filamentPreset={filamentPreset}
            overrideSpoolColor={overrideSpoolColor}
            showOverhang={showOverhang}
            showEdges={showEdges}
            clippingPlane={clippingPlane}
            hoveredFace={renderPackMode ? null : hoveredFace}
            selectedFace={renderPackMode ? null : selectedFace}
            onHoverFace={onHoverFace}
            onSelectFace={onSelectFace}
            caliperActive={caliper.active && !renderPackMode}
            onCaliperPick={onCaliperPick}
            pinMode={pinMode && !renderPackMode}
            onPinDrop={handleModelPinDrop}
            interactive={!renderPackMode}
          />
        )}

        {/* 3D Caliper & Spatial Pins */}
        {!renderPackMode && <CaliperOverlay caliper={caliper} htmlPortal={htmlPortal} />}
        {!renderPackMode && (
          <PinMarkers
            pins={pins}
            draftPin={draftPin}
            nextPinNumber={nextPinNumber}
            onSelectPin={onSelectPin}
            htmlPortal={htmlPortal}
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
          initialRenderPackView={initialRenderPackView}
          controlsRef={controlsRef}
          onRenderPackViewChange={onRenderPackViewChange}
          onCaptureReady={handleCaptureReady}
        />
      </Canvas>
    </div>
  );
}

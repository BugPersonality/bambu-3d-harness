import { useEffect, useRef, type ComponentRef } from "react";
import * as THREE from "three";
import { useFrame, useThree } from "@react-three/fiber";
import type { OrbitControls } from "@react-three/drei";
import type {
  CameraCommand,
  LoadedModelData,
  RenderPackView,
  Vec3,
} from "../../types/studio";
import { computePresetCameraPose, threeToCadMm } from "../../lib/coords";

export type OrbitControlsImpl = ComponentRef<typeof OrbitControls>;

declare global {
  interface Window {
    __HARNESS_STUDIO__?: {
      setView: (view: RenderPackView) => Promise<void>;
      getMetrics: () => { triangles: number; bbox_mm: Vec3; loaded: boolean };
    };
    __HARNESS_STUDIO_READY__?: boolean;
  }
}

export interface SceneControllerProps {
  model: LoadedModelData | null;
  cameraCommand: CameraCommand | null;
  renderPackMode: boolean;
  initialRenderPackView?: RenderPackView;
  controlsRef: React.RefObject<OrbitControlsImpl | null>;
  onRenderPackViewChange?: (view: RenderPackView) => void;
  onCaptureReady: (
    captureFn: () => {
      pngB64: string | null;
      camPosCad: Vec3;
      camTargetCad: Vec3;
    }
  ) => void;
}

export function SceneController({
  model,
  cameraCommand,
  renderPackMode,
  initialRenderPackView = "iso",
  controlsRef,
  onRenderPackViewChange,
  onCaptureReady,
}: SceneControllerProps) {
  const { camera, gl, scene, size } = useThree();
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
  const modelRef = useRef(model);
  const sizeRef = useRef(size);
  const onRenderPackViewChangeRef = useRef(onRenderPackViewChange);
  modelRef.current = model;
  sizeRef.current = size;
  onRenderPackViewChangeRef.current = onRenderPackViewChange;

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
      framedModelUrlRef.current = null;
      animRef.current.active = false;
      window.__HARNESS_STUDIO_READY__ = false;
      readyFramesRef.current = 0;
      return;
    }
    if (framedModelUrlRef.current === model.sourceUrl) return;
    framedModelUrlRef.current = model.sourceUrl;

    const view = renderPackMode ? initialRenderPackView : "iso";
    const fovDeg = camera instanceof THREE.PerspectiveCamera ? camera.fov : 38;
    const aspect =
      sizeRef.current.width > 0 && sizeRef.current.height > 0
        ? sizeRef.current.width / sizeRef.current.height
        : undefined;
    const pose = computePresetCameraPose(view, model, { fovDeg, aspect });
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

  // Expose window.__HARNESS_STUDIO__ bridge for render_pack.py & Playwright tests;
  // clean up on viewport unmount so no stale WebGL closures leak across mode switches.
  useEffect(() => {
    window.__HARNESS_STUDIO__ = {
      setView: async (view: RenderPackView) => {
        onRenderPackViewChangeRef.current?.(view);
        const fovDeg = camera instanceof THREE.PerspectiveCamera ? camera.fov : 38;
        const aspect =
          sizeRef.current.width > 0 && sizeRef.current.height > 0
            ? sizeRef.current.width / sizeRef.current.height
            : undefined;
        const pose = computePresetCameraPose(view, modelRef.current, { fovDeg, aspect });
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
      getMetrics: () => {
        const cur = modelRef.current;
        return {
          triangles: cur?.triangleCount ?? 0,
          bbox_mm: cur?.bboxSizeCadMm ?? [0, 0, 0],
          loaded: Boolean(cur),
        };
      },
    };
    return () => {
      delete window.__HARNESS_STUDIO__;
      window.__HARNESS_STUDIO_READY__ = false;
    };
  }, [camera, controlsRef, gl, scene]);

  useFrame((_, delta) => {
    if (modelRef.current && !window.__HARNESS_STUDIO_READY__) {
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

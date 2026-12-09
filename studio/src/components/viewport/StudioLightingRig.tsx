import { Environment, Lightformer } from "@react-three/drei";

export interface StudioLightingRigProps {
  darkViewport: boolean;
  variant?: "primary" | "diff";
}

/**
 * Shared 3-point CAD studio lighting + 100% procedural Lightformer Environment (0 CDN requests).
 * Reused across `StudioViewport` and both `<View>` panes in `DiffViewport`.
 */
export function StudioLightingRig({
  darkViewport,
  variant = "primary",
}: StudioLightingRigProps) {
  if (variant === "diff") {
    return (
      <>
        <ambientLight intensity={0.45} />
        <directionalLight position={[140, 220, 120]} intensity={1.15} />
        <directionalLight position={[-120, 100, -140]} intensity={0.45} />
        <Environment resolution={128} frames={1}>
          <Lightformer
            form="rect"
            intensity={1.8}
            position={[0, 10, 0]}
            rotation={[Math.PI / 2, 0, 0]}
            scale={[16, 16, 1]}
          />
          <Lightformer
            form="rect"
            intensity={0.9}
            position={[12, 4, 8]}
            rotation={[0, -Math.PI / 3, 0]}
            scale={[10, 8, 1]}
          />
        </Environment>
      </>
    );
  }

  return (
    <>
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
    </>
  );
}

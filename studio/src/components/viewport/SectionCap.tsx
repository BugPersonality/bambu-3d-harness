import { useMemo } from "react";
import * as THREE from "three";
import type { SectionState, Vec3 } from "../../types/studio";
import { computeSectionPlaneCoeffs } from "../../lib/coords";

interface SectionCapProps {
  geometry: THREE.BufferGeometry;
  scale: number;
  rotation: Vec3;
  clippingPlane: THREE.Plane | null;
  section?: SectionState | null;
  capColor?: string;
  capSize?: number;
}

/**
 * Custom R3F v9 two-pass stencil solid cross-section cap (zero third-party wrapper).
 * Requires `<Canvas gl={{ stencil: true, localClippingEnabled: true }}>`.
 *
 * Pass 1 (BackSide):  IncrementWrap stencil buffer on clipped back faces.
 * Pass 2 (FrontSide): DecrementWrap stencil buffer on clipped front faces.
 * Pass 3 (Cap Plane): Draw solid cross-section only where stencil != 0, then clear to 0.
 *
 * Keeps a stable `clippingPlanes` array reference when `clippingPlane` is mutated in place,
 * while recomputing only the lightweight cap plane transform from `section`.
 */
export function SectionCap({
  geometry,
  scale,
  rotation,
  clippingPlane,
  section = null,
  capColor = "#38BDF8",
  capSize = 640,
}: SectionCapProps) {
  const clippingPlanes = useMemo(
    () => (clippingPlane ? [clippingPlane] : []),
    [clippingPlane]
  );

  const sectionAxis = section?.axis ?? "none";
  const sectionOffsetMm = section?.offsetMm ?? 0;
  const sectionInvert = section?.invert ?? false;

  const { planePos, planeQuat } = useMemo(() => {
    if (!clippingPlane) {
      return {
        planePos: new THREE.Vector3(),
        planeQuat: new THREE.Quaternion(),
      };
    }

    const coeffs = computeSectionPlaneCoeffs({
      axis: sectionAxis,
      offsetMm: sectionOffsetMm,
      invert: sectionInvert,
    });
    const activePlane = coeffs
      ? new THREE.Plane(
          new THREE.Vector3(coeffs.normal[0], coeffs.normal[1], coeffs.normal[2]),
          coeffs.constant
        )
      : clippingPlane;

    // Project the P2S build-volume center (0, 128, 0) onto the clipping plane so
    // vertical X/Y sections cover the entire 0..256 mm build height with margin.
    const pos = activePlane.projectPoint(new THREE.Vector3(0, 128, 0), new THREE.Vector3());
    const quat = new THREE.Quaternion().setFromUnitVectors(
      new THREE.Vector3(0, 0, 1),
      activePlane.normal.clone().normalize()
    );
    return { planePos: pos, planeQuat: quat };
  }, [clippingPlane, sectionAxis, sectionOffsetMm, sectionInvert]);

  if (!clippingPlane) return null;

  return (
    <group name="stencil_section_cap">
      {/* Pass 1: Back faces increment stencil */}
      <mesh
        geometry={geometry}
        scale={[scale, scale, scale]}
        rotation={rotation}
        renderOrder={1}
      >
        <meshBasicMaterial
          colorWrite={false}
          depthWrite={false}
          depthTest={false}
          side={THREE.BackSide}
          stencilWrite
          stencilFunc={THREE.AlwaysStencilFunc}
          stencilFail={THREE.IncrementWrapStencilOp}
          stencilZFail={THREE.IncrementWrapStencilOp}
          stencilZPass={THREE.IncrementWrapStencilOp}
          clippingPlanes={clippingPlanes}
        />
      </mesh>

      {/* Pass 2: Front faces decrement stencil */}
      <mesh
        geometry={geometry}
        scale={[scale, scale, scale]}
        rotation={rotation}
        renderOrder={2}
      >
        <meshBasicMaterial
          colorWrite={false}
          depthWrite={false}
          depthTest={false}
          side={THREE.FrontSide}
          stencilWrite
          stencilFunc={THREE.AlwaysStencilFunc}
          stencilFail={THREE.DecrementWrapStencilOp}
          stencilZFail={THREE.DecrementWrapStencilOp}
          stencilZPass={THREE.DecrementWrapStencilOp}
          clippingPlanes={clippingPlanes}
        />
      </mesh>

      {/* Pass 3: Solid cap rendered strictly where stencil != 0, resetting stencil to 0 */}
      <mesh position={planePos} quaternion={planeQuat} renderOrder={3}>
        <planeGeometry args={[capSize, capSize]} />
        <meshStandardMaterial
          color={capColor}
          roughness={0.5}
          metalness={0.08}
          side={THREE.DoubleSide}
          stencilWrite
          stencilRef={0}
          stencilFunc={THREE.NotEqualStencilFunc}
          stencilFail={THREE.ReplaceStencilOp}
          stencilZFail={THREE.ReplaceStencilOp}
          stencilZPass={THREE.ReplaceStencilOp}
        />
      </mesh>
    </group>
  );
}

import { useEffect, useMemo } from "react";
import * as THREE from "three";
import { Html } from "@react-three/drei";
import type { CalibrationProfile } from "../../types/studio";
import {
  resolveBuildVolumeMm,
  resolveCutterExclusionMm,
  resolveSafeAmsEnvelopeMm,
} from "../../lib/coords";
import {
  buildRectHatchPositions,
  computeP2sZoneBoxesThreeMm,
} from "./plateZones";

interface BuildPlateP2SProps {
  visible: boolean;
  darkViewport: boolean;
  outOfBounds: boolean;
  cutterWarning: boolean;
  purgeWarning?: boolean;
  wrappingWarning?: boolean;
  calibration?: Partial<CalibrationProfile> | null;
  showLabels?: boolean;
  htmlPortal?: React.RefObject<HTMLElement | null>;
}

export function BuildPlateP2S({
  visible,
  darkViewport,
  outOfBounds,
  cutterWarning,
  purgeWarning = false,
  wrappingWarning = false,
  calibration = null,
  showLabels = true,
  htmlPortal,
}: BuildPlateP2SProps) {
  const [sizeX, sizeY, sizeZ] = resolveBuildVolumeMm(calibration);
  const [amsX, amsY, amsZ] = resolveSafeAmsEnvelopeMm(calibration);
  const [cutX, cutY] = resolveCutterExclusionMm(calibration);
  const zones = useMemo(() => computeP2sZoneBoxesThreeMm(calibration), [calibration]);
  const halfX = sizeX / 2;
  const halfZ = sizeY / 2;

  const {
    minorGridGeo,
    majorGridGeo,
    plateBorderGeo,
    cutterHatchGeo,
    purgeHatchGeo,
    wrappingHatchGeo,
    buildBoxGeo,
    amsBoxGeo,
  } = useMemo(() => {
    const minorPts: number[] = [];
    const majorPts: number[] = [];

    for (let x = -halfX; x <= halfX; x += 10) {
      const target = Math.abs(x) % 50 === 0 || Math.abs(x) === halfX ? majorPts : minorPts;
      target.push(x, 0.02, -halfZ, x, 0.02, halfZ);
    }
    for (let z = -halfZ; z <= halfZ; z += 10) {
      const target = Math.abs(z) % 50 === 0 || Math.abs(z) === halfZ ? majorPts : minorPts;
      target.push(-halfX, 0.02, z, halfX, 0.02, z);
    }

    const minorGeo = new THREE.BufferGeometry();
    minorGeo.setAttribute("position", new THREE.Float32BufferAttribute(minorPts, 3));

    const majorGeo = new THREE.BufferGeometry();
    majorGeo.setAttribute("position", new THREE.Float32BufferAttribute(majorPts, 3));

    const borderPts: number[] = [
      -halfX, 0.08, -halfZ, halfX, 0.08, -halfZ,
      halfX, 0.08, -halfZ, halfX, 0.08, halfZ,
      halfX, 0.08, halfZ, -halfX, 0.08, halfZ,
      -halfX, 0.08, halfZ, -halfX, 0.08, -halfZ,
    ];
    const borderGeo = new THREE.BufferGeometry();
    borderGeo.setAttribute("position", new THREE.Float32BufferAttribute(borderPts, 3));

    // Front-left filament cutter exclusion zone
    const cutterPts = zones.cutter ? buildRectHatchPositions(zones.cutter, 0.06, 4) : [];
    const hatchGeo = new THREE.BufferGeometry();
    hatchGeo.setAttribute("position", new THREE.Float32BufferAttribute(cutterPts, 3));

    // Front nozzle purge strip (bed Y in [0, 12] -> Three Z in [116, 128])
    const purgePts = zones.purge ? buildRectHatchPositions(zones.purge, 0.05, 8) : [];
    const purgeGeo = new THREE.BufferGeometry();
    purgeGeo.setAttribute("position", new THREE.Float32BufferAttribute(purgePts, 3));

    // Rear-right P2S wrapping_exclude_area (bed X in [153, 216], Y in [235, 256])
    const wrapPts = zones.wrapping ? buildRectHatchPositions(zones.wrapping, 0.06, 5) : [];
    const wrapGeo = new THREE.BufferGeometry();
    wrapGeo.setAttribute("position", new THREE.Float32BufferAttribute(wrapPts, 3));

    // 256^3 build volume wireframe
    const rawFullBox = new THREE.BoxGeometry(sizeX, sizeZ, sizeY);
    const fullBox = new THREE.EdgesGeometry(rawFullBox);
    rawFullBox.dispose();
    // Safe AMS envelope 245 x 245 x 250 mm wireframe
    const rawSafeAmsBox = new THREE.BoxGeometry(amsX, amsZ, amsY);
    const safeAmsBox = new THREE.EdgesGeometry(rawSafeAmsBox);
    rawSafeAmsBox.dispose();

    return {
      minorGridGeo: minorGeo,
      majorGridGeo: majorGeo,
      plateBorderGeo: borderGeo,
      cutterHatchGeo: hatchGeo,
      purgeHatchGeo: purgeGeo,
      wrappingHatchGeo: wrapGeo,
      buildBoxGeo: fullBox,
      amsBoxGeo: safeAmsBox,
    };
  }, [sizeX, sizeY, sizeZ, amsX, amsY, amsZ, zones, halfX, halfZ]);

  useEffect(() => {
    return () => {
      minorGridGeo.dispose();
      majorGridGeo.dispose();
      plateBorderGeo.dispose();
      cutterHatchGeo.dispose();
      purgeHatchGeo.dispose();
      wrappingHatchGeo.dispose();
      buildBoxGeo.dispose();
      amsBoxGeo.dispose();
    };
  }, [
    minorGridGeo,
    majorGridGeo,
    plateBorderGeo,
    cutterHatchGeo,
    purgeHatchGeo,
    wrappingHatchGeo,
    buildBoxGeo,
    amsBoxGeo,
  ]);

  if (!visible) return null;

  const plateColor = darkViewport ? "#171C26" : "#E5E7EB";
  const minorColor = darkViewport ? "#252D3D" : "#CBD5E1";
  const majorColor = darkViewport ? "#3B475E" : "#94A3B8";
  const volumeColor = outOfBounds ? "#EF4444" : darkViewport ? "#2E3A4F" : "#94A3B8";

  return (
    <group name="bambu_p2s_build_plate">
      {/* Textured PEI Base Plate (top surface at y = -0.02 mm to prevent coplanar z-fighting) */}
      <mesh position={[0, -0.62, 0]} receiveShadow>
        <boxGeometry args={[sizeX, 1.2, sizeY]} />
        <meshStandardMaterial
          color={plateColor}
          roughness={0.86}
          metalness={0.12}
        />
      </mesh>

      {/* Subtle gold/amber textured PEI perimeter accent rim */}
      <lineSegments geometry={majorGridGeo}>
        <lineBasicMaterial color={majorColor} transparent opacity={0.65} />
      </lineSegments>
      <lineSegments geometry={minorGridGeo}>
        <lineBasicMaterial color={minorColor} transparent opacity={0.4} />
      </lineSegments>

      {/* High-contrast red plate boundary highlight when model exceeds centered P2S bed */}
      {outOfBounds && (
        <group name="p2s_out_of_bounds_border">
          <lineSegments geometry={plateBorderGeo}>
            <lineBasicMaterial color="#EF4444" transparent opacity={0.98} />
          </lineSegments>
          <mesh position={[0, 0.07, -halfZ + 1.2]} rotation={[-Math.PI / 2, 0, 0]}>
            <planeGeometry args={[sizeX, 2.4]} />
            <meshBasicMaterial color="#EF4444" transparent opacity={0.55} depthWrite={false} />
          </mesh>
          <mesh position={[0, 0.07, halfZ - 1.2]} rotation={[-Math.PI / 2, 0, 0]}>
            <planeGeometry args={[sizeX, 2.4]} />
            <meshBasicMaterial color="#EF4444" transparent opacity={0.55} depthWrite={false} />
          </mesh>
          <mesh position={[-halfX + 1.2, 0.07, 0]} rotation={[-Math.PI / 2, 0, 0]}>
            <planeGeometry args={[2.4, sizeY - 4.8]} />
            <meshBasicMaterial color="#EF4444" transparent opacity={0.55} depthWrite={false} />
          </mesh>
          <mesh position={[halfX - 1.2, 0.07, 0]} rotation={[-Math.PI / 2, 0, 0]}>
            <planeGeometry args={[2.4, sizeY - 4.8]} />
            <meshBasicMaterial color="#EF4444" transparent opacity={0.55} depthWrite={false} />
          </mesh>
        </group>
      )}

      {/* Front Nozzle Purge Strip (bed Y in [0, 12] -> Three Z in [116, 128]) */}
      {zones.purge && (
        <group name="p2s_purge_exclusion_zone">
          <mesh
            position={[zones.purge.centerX, 0.03, zones.purge.centerZ]}
            rotation={[-Math.PI / 2, 0, 0]}
          >
            <planeGeometry args={[zones.purge.width, zones.purge.depth]} />
            <meshBasicMaterial
              color="#F59E0B"
              transparent
              opacity={purgeWarning ? 0.34 : 0.14}
              depthWrite={false}
            />
          </mesh>
          <lineSegments geometry={purgeHatchGeo}>
            <lineBasicMaterial
              color="#FBBF24"
              transparent
              opacity={purgeWarning ? 0.92 : 0.62}
            />
          </lineSegments>
        </group>
      )}

      {/* Rear-Right P2S Wrapping Exclude Area (bed [153..216] x [235..256]) */}
      {zones.wrapping && (
        <group name="p2s_wrapping_exclusion_zone">
          <mesh
            position={[zones.wrapping.centerX, 0.04, zones.wrapping.centerZ]}
            rotation={[-Math.PI / 2, 0, 0]}
          >
            <planeGeometry args={[zones.wrapping.width, zones.wrapping.depth]} />
            <meshBasicMaterial
              color="#A855F7"
              transparent
              opacity={wrappingWarning ? 0.38 : 0.18}
              depthWrite={false}
            />
          </mesh>
          <lineSegments geometry={wrappingHatchGeo}>
            <lineBasicMaterial
              color="#C084FC"
              transparent
              opacity={wrappingWarning ? 0.95 : 0.8}
            />
          </lineSegments>
        </group>
      )}

      {/* 18 x 28 mm Front-Left Filament Cutter Exclusion Zone */}
      {zones.cutter && (
        <group name="p2s_cutter_exclusion_zone">
          <mesh
            position={[zones.cutter.centerX, 0.045, zones.cutter.centerZ]}
            rotation={[-Math.PI / 2, 0, 0]}
          >
            <planeGeometry args={[zones.cutter.width, zones.cutter.depth]} />
            <meshBasicMaterial
              color="#EF4444"
              transparent
              opacity={cutterWarning ? 0.38 : 0.18}
              depthWrite={false}
            />
          </mesh>
          <lineSegments geometry={cutterHatchGeo}>
            <lineBasicMaterial color="#F87171" transparent opacity={0.9} />
          </lineSegments>
        </group>
      )}

      {/* Front Door Chevron Indicator (+Z in Three.js = Front of P2S) */}
      <mesh position={[0, 0.05, halfZ + 5.5]} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[4.5, 3]} />
        <meshBasicMaterial color={darkViewport ? "#38BDF8" : "#0284C7"} transparent opacity={0.75} />
      </mesh>

      {/* Safe AMS Envelope (245 x 245 x 250 mm) */}
      <lineSegments geometry={amsBoxGeo} position={[0, amsZ / 2, 0]}>
        <lineBasicMaterial
          color="#10B981"
          transparent
          opacity={darkViewport ? 0.14 : 0.22}
        />
      </lineSegments>

      {/* Full P2S Build Volume Wireframe (256 x 256 x 256 mm) */}
      <lineSegments geometry={buildBoxGeo} position={[0, sizeZ / 2, 0]}>
        <lineBasicMaterial
          color={volumeColor}
          transparent
          opacity={outOfBounds ? 0.85 : darkViewport ? 0.24 : 0.35}
        />
      </lineSegments>

      {showLabels && (
        <>
          {zones.cutter && (
            <Html
              position={[zones.cutter.centerX, 0.5, halfZ + 7]}
              center
              portal={htmlPortal as React.RefObject<HTMLElement> | undefined}
              style={{ pointerEvents: "none" }}
            >
              <div className="rounded bg-red-950/85 border border-red-500/40 px-1.5 py-0.5 text-[9px] font-mono text-red-200 whitespace-nowrap">
                Cutter {cutX}×{cutY} mm
              </div>
            </Html>
          )}
          {zones.purge && (
            <Html
              position={[halfX - 38, 0.5, halfZ + 7]}
              center
              portal={htmlPortal as React.RefObject<HTMLElement> | undefined}
              style={{ pointerEvents: "none" }}
            >
              <div
                className={`rounded px-1.5 py-0.5 text-[9px] font-mono whitespace-nowrap border ${
                  purgeWarning
                    ? "bg-amber-600/95 border-amber-300 text-slate-950 font-semibold"
                    : "bg-amber-950/85 border-amber-500/40 text-amber-200"
                }`}
              >
                Purge Y≤{zones.purge.depth} mm
              </div>
            </Html>
          )}
          {zones.wrapping && (
            <Html
              position={[zones.wrapping.centerX, 0.5, zones.wrapping.z0 - 7]}
              center
              portal={htmlPortal as React.RefObject<HTMLElement> | undefined}
              style={{ pointerEvents: "none" }}
            >
              <div
                className={`rounded px-1.5 py-0.5 text-[9px] font-mono whitespace-nowrap border ${
                  wrappingWarning
                    ? "bg-purple-600/95 border-purple-300 text-white font-semibold"
                    : "bg-purple-950/85 border-purple-500/40 text-purple-200"
                }`}
              >
                Wrap Excl {zones.wrapping.width}×{zones.wrapping.depth} mm
              </div>
            </Html>
          )}
          <Html
            position={[0, 0.5, halfZ + 14]}
            center
            portal={htmlPortal as React.RefObject<HTMLElement> | undefined}
            style={{ pointerEvents: "none" }}
          >
            <div className="text-[9px] font-mono uppercase tracking-widest text-slate-400/80 whitespace-nowrap select-none">
              P2S Front · {sizeX}×{sizeY} mm PEI
            </div>
          </Html>
        </>
      )}
    </group>
  );
}

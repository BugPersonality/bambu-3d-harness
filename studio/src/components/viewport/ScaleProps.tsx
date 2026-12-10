import { Html } from "@react-three/drei";
import type { CalibrationProfile, ScalePropId, Vec3 } from "../../types/studio";
import { computeScalePropPlacement } from "./scalePropLayout";

export { computeScalePropPlacement, type ScalePropPlacement } from "./scalePropLayout";

interface ScalePropsProps {
  propId: ScalePropId;
  modelMinCadMm?: Vec3 | null;
  modelMaxCadMm: Vec3 | null;
  calibration?: Partial<CalibrationProfile> | null;
  showLabels?: boolean;
  htmlPortal?: React.RefObject<HTMLElement | null>;
}

/**
 * Real-world millimeter-accurate scale reference props placed beside the part on the build plate:
 * - €1 Coin: Ø 23.25 × 2.33 mm (bi-metallic brass outer ring + silver-nickel core)
 * - Credit Card (ISO/IEC 7810 ID-1): 85.6 × 53.98 × 0.76 mm
 * - AA Battery: Ø 14.5 × 50.5 mm (standing upright for height intuition)
 */
export function ScaleProps({
  propId,
  modelMinCadMm = null,
  modelMaxCadMm,
  calibration = null,
  showLabels = true,
  htmlPortal,
}: ScalePropsProps) {
  if (propId === "none") return null;

  const placement = computeScalePropPlacement(propId, modelMinCadMm, modelMaxCadMm, calibration);
  const portalProp = htmlPortal as React.RefObject<HTMLElement> | undefined;

  if (propId === "coin_eur1") {
    const outerRadius = 23.25 / 2;
    const innerRadius = 16.2 / 2;
    const height = 2.33;
    return (
      <group
        position={placement.positionThree}
        rotation={[0, placement.rotationY, 0]}
        name="scale_prop_eur1_coin"
      >
        {/* Outer brass ring */}
        <mesh position={[0, height / 2, 0]} castShadow receiveShadow>
          <cylinderGeometry args={[outerRadius, outerRadius, height, 48]} />
          <meshStandardMaterial color="#D4AF37" metalness={0.78} roughness={0.28} />
        </mesh>
        {/* Inner silver-nickel disk */}
        <mesh position={[0, height / 2 + 0.03, 0]}>
          <cylinderGeometry args={[innerRadius, innerRadius, height + 0.04, 48]} />
          <meshStandardMaterial color="#CBD5E1" metalness={0.82} roughness={0.25} />
        </mesh>
        {showLabels && (
          <Html
            position={[0, height + 5, 0]}
            center
            portal={portalProp}
            style={{ pointerEvents: "none" }}
          >
            <div className="rounded bg-slate-900/90 border border-slate-700 px-1.5 py-0.5 text-[10px] font-mono text-amber-300 whitespace-nowrap">
              €1 Coin · Ø23.25×2.33 mm
            </div>
          </Html>
        )}
      </group>
    );
  }

  if (propId === "credit_card") {
    const w = 85.6;
    const d = 53.98;
    const h = 0.76;
    return (
      <group
        position={placement.positionThree}
        rotation={[0, placement.rotationY, 0]}
        name="scale_prop_credit_card"
      >
        {/* Card body oriented along Z so it fits cleanly beside parts on 256 mm plate */}
        <mesh position={[0, h / 2, 0]} castShadow receiveShadow>
          <boxGeometry args={[d, h, w]} />
          <meshStandardMaterial color="#1E3A5F" roughness={0.35} metalness={0.18} />
        </mesh>
        {/* Gold EMV contact chip */}
        <mesh position={[-10, h + 0.04, -18]}>
          <boxGeometry args={[10, 0.08, 12]} />
          <meshStandardMaterial color="#EAB308" metalness={0.85} roughness={0.25} />
        </mesh>
        {showLabels && (
          <Html
            position={[0, h + 6, 0]}
            center
            portal={portalProp}
            style={{ pointerEvents: "none" }}
          >
            <div className="rounded bg-slate-900/90 border border-slate-700 px-1.5 py-0.5 text-[10px] font-mono text-sky-300 whitespace-nowrap">
              Credit Card · 85.6×53.98×0.76 mm
            </div>
          </Html>
        )}
      </group>
    );
  }

  // AA Battery: Ø 14.5 × 50.5 mm (48.8 mm body + 1.7 mm positive nub)
  const radius = 14.5 / 2;
  const bodyH = 48.8;
  const nubH = 1.7;
  const copperH = 13.0;
  return (
    <group
      position={placement.positionThree}
      rotation={[0, placement.rotationY, 0]}
      name="scale_prop_aa_battery"
    >
      {/* Main matte dark battery sleeve */}
      <mesh position={[0, (bodyH - copperH) / 2, 0]} castShadow receiveShadow>
        <cylinderGeometry args={[radius, radius, bodyH - copperH, 40]} />
        <meshStandardMaterial color="#18181B" roughness={0.42} metalness={0.25} />
      </mesh>
      {/* Classic copper top band */}
      <mesh position={[0, bodyH - copperH / 2, 0]} castShadow>
        <cylinderGeometry args={[radius + 0.03, radius + 0.03, copperH, 40]} />
        <meshStandardMaterial color="#C87533" roughness={0.28} metalness={0.8} />
      </mesh>
      {/* Positive silver terminal nub */}
      <mesh position={[0, bodyH + nubH / 2, 0]}>
        <cylinderGeometry args={[2.75, 2.75, nubH, 24]} />
        <meshStandardMaterial color="#E2E8F0" roughness={0.22} metalness={0.9} />
      </mesh>
      {showLabels && (
        <Html
          position={[0, bodyH + nubH + 6, 0]}
          center
          portal={portalProp}
          style={{ pointerEvents: "none" }}
        >
          <div className="rounded bg-slate-900/90 border border-slate-700 px-1.5 py-0.5 text-[10px] font-mono text-orange-300 whitespace-nowrap">
            AA Battery · Ø14.5×50.5 mm
          </div>
        </Html>
      )}
    </group>
  );
}

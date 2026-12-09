import { Html, Line } from "@react-three/drei";
import type { CaliperState } from "../../types/studio";
import { cadToThreeMm } from "../../lib/coords";

interface CaliperOverlayProps {
  caliper: CaliperState;
  htmlPortal?: React.RefObject<HTMLElement | null>;
}

export function CaliperOverlay({ caliper, htmlPortal }: CaliperOverlayProps) {
  if (!caliper.pointACad) return null;
  const portalProp = htmlPortal as React.RefObject<HTMLElement> | undefined;

  const pA = cadToThreeMm(caliper.pointACad);
  const pB = caliper.pointBCad ? cadToThreeMm(caliper.pointBCad) : null;

  let dx = 0;
  let dy = 0;
  let dz = 0;
  let dist = 0;
  let midThree: [number, number, number] = pA;

  if (caliper.pointBCad && pB) {
    dx = Math.abs(caliper.pointBCad[0] - caliper.pointACad[0]);
    dy = Math.abs(caliper.pointBCad[1] - caliper.pointACad[1]);
    dz = Math.abs(caliper.pointBCad[2] - caliper.pointACad[2]);
    dist = Math.hypot(dx, dy, dz);
    midThree = [(pA[0] + pB[0]) / 2, (pA[1] + pB[1]) / 2 + 4, (pA[2] + pB[2]) / 2];
  }

  return (
    <group name="caliper_3d_overlay">
      <mesh position={pA}>
        <sphereGeometry args={[1.1, 16, 16]} />
        <meshBasicMaterial color="#22D3EE" depthTest={false} />
      </mesh>
      <Html
        position={[pA[0], pA[1] + 2.5, pA[2]]}
        center
        portal={portalProp}
        style={{ pointerEvents: "none" }}
      >
        <div className="rounded bg-cyan-950/95 border border-cyan-400/70 px-1.5 py-0.5 text-[10px] font-mono text-cyan-200 shadow">
          A ({caliper.pointACad.map((n) => n.toFixed(1)).join(", ")})
        </div>
      </Html>

      {pB && caliper.pointBCad && (
        <>
          <mesh position={pB}>
            <sphereGeometry args={[1.1, 16, 16]} />
            <meshBasicMaterial color="#22D3EE" depthTest={false} />
          </mesh>
          <Line
            points={[pA, pB]}
            color="#22D3EE"
            lineWidth={2.5}
            depthTest={false}
          />
          <Html
            position={midThree}
            center
            portal={portalProp}
            style={{ pointerEvents: "none" }}
          >
            <div className="rounded-md bg-slate-950/95 border border-cyan-400/80 px-2 py-1 text-[11px] font-mono text-cyan-100 shadow-lg whitespace-nowrap">
              <div className="font-semibold text-cyan-300">Δd = {dist.toFixed(2)} mm</div>
              <div className="text-[10px] text-slate-300">
                ΔX {dx.toFixed(2)} · ΔY {dy.toFixed(2)} · ΔZ {dz.toFixed(2)}
              </div>
            </div>
          </Html>
        </>
      )}
    </group>
  );
}

import { useEffect, useMemo, useState } from "react";
import * as THREE from "three";
import { useThree } from "@react-three/fiber";
import { useGizmoContext } from "@react-three/drei";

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
export function CadGizmoViewport() {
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

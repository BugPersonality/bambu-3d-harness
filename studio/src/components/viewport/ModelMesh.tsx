import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { Edges } from "@react-three/drei";
import type { ThreeEvent } from "@react-three/fiber";
import type {
  BRepFaceMeta,
  CalibrationProfile,
  FilamentPresetId,
  LoadedModelData,
  SectionState,
  Vec3,
} from "../../types/studio";
import {
  BED_FOOTPRINT_Y_MAX_MM,
  findBrepFaceByTriangle,
  normalThreeToCad,
  threeToCadMm,
} from "../../lib/coords";
import { getCarbonFiberRoughnessTexture, resolveFilamentPreset } from "../../lib/materials";
import { buildBrepFaceHighlightGeometry } from "../../lib/modelLoader";
import { createOverhangShaderMaterial } from "./OverhangMaterial";
import { SectionCap } from "./SectionCap";

interface ModelMeshProps {
  model: LoadedModelData;
  filamentPreset: FilamentPresetId;
  calibration?: Partial<CalibrationProfile> | null;
  overrideSpoolColor?: boolean;
  showOverhang: boolean;
  showEdges: boolean;
  clippingPlane: THREE.Plane | null;
  section?: SectionState | null;
  hoveredFace: BRepFaceMeta | null;
  selectedFace: BRepFaceMeta | null;
  onHoverFace?: (face: BRepFaceMeta | null) => void;
  onSelectFace?: (face: BRepFaceMeta | null) => void;
  caliperActive: boolean;
  onCaliperPick?: (cadPoint: Vec3) => void;
  pinMode: boolean;
  onPinDrop?: (hit: {
    cad_mm: Vec3;
    normal_cad: Vec3;
    brep_face_index: number | null;
  }) => void;
  interactive?: boolean;
}

export function ModelMesh({
  model,
  filamentPreset,
  calibration = null,
  overrideSpoolColor = false,
  showOverhang,
  showEdges,
  clippingPlane,
  section = null,
  hoveredFace,
  selectedFace,
  onHoverFace,
  onSelectFace,
  caliperActive,
  onCaliperPick,
  pinMode,
  onPinDrop,
  interactive = true,
}: ModelMeshProps) {
  const meshRef = useRef<THREE.Mesh>(null);
  const preset = useMemo(
    () => resolveFilamentPreset(filamentPreset, calibration),
    [filamentPreset, calibration]
  );

  const clippingPlanes = useMemo(
    () => (clippingPlane ? [clippingPlane] : []),
    [clippingPlane]
  );

  // Overhang custom GLSL shader material (disposed cleanly on param change/unmount)
  const overhangMaterial = useMemo(() => {
    if (!showOverhang) return null;
    return createOverhangShaderMaterial({
      materialId: preset.materialId,
      calibration,
      baseColorHex: preset.isCarbonFiber ? "#525B6B" : "#CBD5E1",
      bedBandMm: BED_FOOTPRINT_Y_MAX_MM + Math.min(0, model.bboxMinCadMm[2]),
      clippingPlanes,
    });
  }, [
    showOverhang,
    preset.materialId,
    preset.isCarbonFiber,
    calibration,
    model.bboxMinCadMm,
    clippingPlanes,
  ]);

  useEffect(() => {
    return () => {
      overhangMaterial?.dispose();
    };
  }, [overhangMaterial]);

  // Realistic Bambu spool material (PLA Basic satin vs PETG-CF matte carbon)
  const physicalMaterial = useMemo(() => {
    const useBakedVertexColors =
      !overrideSpoolColor && Boolean(model.geometry.getAttribute("color"));
    const mat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(useBakedVertexColors ? "#FFFFFF" : preset.colorHex),
      vertexColors: useBakedVertexColors,
      roughness: preset.roughness,
      metalness: preset.metalness,
      clearcoat: preset.clearcoat,
      clearcoatRoughness: preset.clearcoatRoughness,
      roughnessMap: preset.isCarbonFiber ? getCarbonFiberRoughnessTexture() : null,
      clippingPlanes,
      clipShadows: true,
    });
    return mat;
  }, [model.geometry, preset, clippingPlanes, overrideSpoolColor]);

  useEffect(() => {
    return () => {
      physicalMaterial.dispose();
    };
  }, [physicalMaterial]);

  // B-Rep face highlight geometries (hovered + selected)
  const activeHighlightFace = selectedFace ?? hoveredFace;
  const faceHighlightGeo = useMemo(() => {
    if (!activeHighlightFace) return null;
    return buildBrepFaceHighlightGeometry(model.geometry, activeHighlightFace);
  }, [model.geometry, activeHighlightFace]);

  useEffect(() => {
    return () => {
      faceHighlightGeo?.dispose();
    };
  }, [faceHighlightGeo]);

  const handlePointerMove = (e: ThreeEvent<PointerEvent>) => {
    if (!interactive || !onHoverFace || model.brepFaces.length === 0) return;
    e.stopPropagation();
    const face = findBrepFaceByTriangle(model.brepFaces, e.faceIndex);
    if (face?.face_id !== hoveredFace?.face_id) {
      onHoverFace(face);
    }
  };

  const handlePointerOut = () => {
    if (!interactive || !onHoverFace) return;
    if (hoveredFace) onHoverFace(null);
  };

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    if (!interactive) return;
    e.stopPropagation();

    const cadPoint = threeToCadMm(e.point);
    const face = findBrepFaceByTriangle(model.brepFaces, e.faceIndex);

    // Compute world-space outward normal, then map to CAD Z-up normal
    let normalCad: Vec3 = face?.normal_cad ?? [0, 0, 1];
    if (e.face && meshRef.current) {
      const worldNorm = e.face.normal
        .clone()
        .transformDirection(meshRef.current.matrixWorld)
        .normalize();
      normalCad = normalThreeToCad(worldNorm);
    }

    if (e.shiftKey || pinMode) {
      onPinDrop?.({
        cad_mm: cadPoint,
        normal_cad: normalCad,
        brep_face_index: face ? face.face_id : null,
      });
      return;
    }

    if (caliperActive) {
      onCaliperPick?.(cadPoint);
      return;
    }

    if (onSelectFace && model.brepFaces.length > 0) {
      onSelectFace(face?.face_id === selectedFace?.face_id ? null : face);
    }
  };

  const activeMaterial = showOverhang && overhangMaterial ? overhangMaterial : physicalMaterial;

  return (
    <group name="harness_loaded_model">
      <mesh
        ref={meshRef}
        geometry={model.geometry}
        material={activeMaterial}
        scale={[model.scale, model.scale, model.scale]}
        rotation={model.rotation}
        castShadow
        receiveShadow
        onPointerMove={handlePointerMove}
        onPointerOut={handlePointerOut}
        onClick={handleClick}
      >
        {showEdges && !showOverhang && !clippingPlane && (
          <Edges
            threshold={28}
            color={preset.isCarbonFiber ? "#64748B" : "#1E293B"}
          />
        )}
      </mesh>

      {/* B-Rep CAD Face Highlight Overlay (exact [first_tri, last_tri] range) */}
      {faceHighlightGeo && !clippingPlane && (
        <mesh
          geometry={faceHighlightGeo}
          scale={[model.scale, model.scale, model.scale]}
          rotation={model.rotation}
          renderOrder={5}
        >
          <meshBasicMaterial
            color={selectedFace ? "#38BDF8" : "#F59E0B"}
            transparent
            opacity={selectedFace ? 0.36 : 0.24}
            side={THREE.DoubleSide}
            depthWrite={false}
            polygonOffset
            polygonOffsetFactor={-2}
            polygonOffsetUnits={-2}
          />
        </mesh>
      )}

      {/* Custom R3F v9 two-pass stencil solid section cap */}
      <SectionCap
        geometry={model.geometry}
        scale={model.scale}
        rotation={model.rotation}
        clippingPlane={clippingPlane}
        section={section}
        capColor={showOverhang ? "#14B8A6" : "#38BDF8"}
      />
    </group>
  );
}

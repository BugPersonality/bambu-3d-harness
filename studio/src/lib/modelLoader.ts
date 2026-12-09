import * as THREE from "three";
import { acceleratedRaycast, computeBoundsTree, disposeBoundsTree } from "three-mesh-bvh";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";
import { ThreeMFLoader } from "three/examples/jsm/loaders/3MFLoader.js";
import type {
  BRepFaceMeta,
  GeometryQAReport,
  GlbAssetExtras,
  LoadedModelData,
  Vec3,
} from "../types/studio";
import { resolveModelTransform, threeToCadMm, verifyBboxAgainstQa } from "./coords";

const IDENTITY_MATRIX = new THREE.Matrix4();

// Register three-mesh-bvh prototype extensions once
let bvhPatched = false;
export function ensureBvhPatched(): void {
  if (bvhPatched) return;
  THREE.BufferGeometry.prototype.computeBoundsTree = computeBoundsTree;
  THREE.BufferGeometry.prototype.disposeBoundsTree = disposeBoundsTree;
  THREE.Mesh.prototype.raycast = acceleratedRaycast;
  bvhPatched = true;
}

/**
 * Safely dispose GPU geometry and BVH bounds tree for a loaded 3D model.
 */
export function disposeLoadedModel(m: LoadedModelData | null): void {
  if (!m) return;
  try {
    m.geometry.disposeBoundsTree?.();
    m.geometry.dispose();
  } catch {
    // ignore disposal errors
  }
}

/**
 * Directly parse glTF 2.0 binary `.glb` JSON chunk to extract `asset.extras`
 * (`GlbAssetExtras`, including `brep_faces`).
 */
export function parseGlbAssetExtras(buffer: ArrayBuffer): GlbAssetExtras | null {
  if (buffer.byteLength < 20) return null;
  const view = new DataView(buffer);
  const magic = view.getUint32(0, true);
  if (magic !== 0x46546c67) return null; // "glTF"
  const chunk0Len = view.getUint32(12, true);
  const chunk0Type = view.getUint32(16, true);
  if (chunk0Type !== 0x4e4f534a) return null; // "JSON"
  if (20 + chunk0Len > buffer.byteLength) return null;
  try {
    const jsonBytes = new Uint8Array(buffer, 20, chunk0Len);
    const jsonText = new TextDecoder("utf-8").decode(jsonBytes);
    const parsed = JSON.parse(jsonText) as { asset?: { extras?: GlbAssetExtras } };
    return parsed?.asset?.extras ?? null;
  } catch {
    return null;
  }
}

export function mergeGeometriesSimple(
  geometries: THREE.BufferGeometry[],
  disposeInputs = false
): THREE.BufferGeometry {
  if (geometries.length === 0) {
    return new THREE.BufferGeometry();
  }
  if (geometries.length === 1) {
    return geometries[0];
  }
  let totalVerts = 0;
  let totalIndices = 0;
  let hasColor = true;
  for (const g of geometries) {
    const pos = g.getAttribute("position");
    if (!pos) continue;
    totalVerts += pos.count;
    totalIndices += g.index ? g.index.count : pos.count;
    if (!g.getAttribute("color")) hasColor = false;
  }

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const colors = hasColor ? new Float32Array(totalVerts * 4) : null;
  const indices = new Uint32Array(totalIndices);

  let vOffset = 0;
  let iOffset = 0;

  for (const g of geometries) {
    const pos = g.getAttribute("position");
    if (!pos) continue;
    if (!g.getAttribute("normal")) {
      g.computeVertexNormals();
    }
    const norm = g.getAttribute("normal");
    const col = g.getAttribute("color");

    for (let v = 0; v < pos.count; v++) {
      const dst = (vOffset + v) * 3;
      positions[dst] = pos.getX(v);
      positions[dst + 1] = pos.getY(v);
      positions[dst + 2] = pos.getZ(v);
      if (norm) {
        normals[dst] = norm.getX(v);
        normals[dst + 1] = norm.getY(v);
        normals[dst + 2] = norm.getZ(v);
      }
      if (colors && col) {
        const cdst = (vOffset + v) * 4;
        colors[cdst] = col.getX(v);
        colors[cdst + 1] = col.getY(v);
        colors[cdst + 2] = col.getZ(v);
        colors[cdst + 3] = col.itemSize >= 4 ? col.getW(v) : 1;
      }
    }

    if (g.index) {
      const arr = g.index.array;
      for (let k = 0; k < arr.length; k++) {
        indices[iOffset + k] = arr[k] + vOffset;
      }
      iOffset += arr.length;
    } else {
      for (let k = 0; k < pos.count; k++) {
        indices[iOffset + k] = vOffset + k;
      }
      iOffset += pos.count;
    }
    vOffset += pos.count;
  }

  const merged = new THREE.BufferGeometry();
  merged.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  merged.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
  if (colors) {
    merged.setAttribute("color", new THREE.BufferAttribute(colors, 4));
  }
  merged.setIndex(new THREE.BufferAttribute(indices, 1));
  if (disposeInputs) {
    for (const g of geometries) {
      g.dispose();
    }
  }
  return merged;
}

function collectMeshGeometries(root: THREE.Object3D): THREE.BufferGeometry[] {
  const meshes: THREE.BufferGeometry[] = [];
  root.updateMatrixWorld(true);
  root.traverse((obj) => {
    if (obj instanceof THREE.Mesh && obj.geometry instanceof THREE.BufferGeometry) {
      const cloned = obj.geometry.clone();
      // Only bake non-identity node transforms (export.py uses identity root node)
      if (!obj.matrixWorld.equals(IDENTITY_MATRIX)) {
        cloned.applyMatrix4(obj.matrixWorld);
      }
      meshes.push(cloned);
      obj.geometry.dispose();
      if (Array.isArray(obj.material)) {
        obj.material.forEach((m) => m.dispose());
      } else if (obj.material) {
        obj.material.dispose();
      }
    }
  });
  return meshes;
}

function finalizeGeometryBounds(
  geometry: THREE.BufferGeometry,
  format: "glb" | "stl" | "3mf",
  extras: GlbAssetExtras | null,
  qaGeometry: GeometryQAReport | null | undefined,
  sourceUrl: string
): LoadedModelData {
  ensureBvhPatched();

  const posAttr = geometry.getAttribute("position");
  const triangleCount = geometry.index
    ? Math.floor(geometry.index.count / 3)
    : posAttr
      ? Math.floor(posAttr.count / 3)
      : 0;

  if (!posAttr || triangleCount <= 0) {
    geometry.dispose();
    throw new Error(`Loaded ${format.toUpperCase()} geometry contains zero triangles`);
  }

  for (let i = 0; i < posAttr.count; i++) {
    if (
      !Number.isFinite(posAttr.getX(i)) ||
      !Number.isFinite(posAttr.getY(i)) ||
      !Number.isFinite(posAttr.getZ(i))
    ) {
      geometry.dispose();
      throw new Error(
        `Loaded ${format.toUpperCase()} geometry contains non-finite (NaN/Infinity) vertex coordinates`
      );
    }
  }

  if (!geometry.getAttribute("normal")) {
    geometry.computeVertexNormals();
  }
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();

  if (
    !geometry.boundingBox ||
    geometry.boundingBox.isEmpty() ||
    !Number.isFinite(geometry.boundingBox.min.x) ||
    !Number.isFinite(geometry.boundingBox.min.y) ||
    !Number.isFinite(geometry.boundingBox.min.z) ||
    !Number.isFinite(geometry.boundingBox.max.x) ||
    !Number.isFinite(geometry.boundingBox.max.y) ||
    !Number.isFinite(geometry.boundingBox.max.z)
  ) {
    geometry.dispose();
    throw new Error(`Loaded ${format.toUpperCase()} geometry produced a non-finite bounding box`);
  }

  // CRITICAL: indirect:true preserves exact triangle index ordering for B-Rep face lookup!
  try {
    geometry.computeBoundsTree({ indirect: true });
  } catch {
    // Non-fatal fallback to standard raycast
  }

  const { scale, rotation } = resolveModelTransform(format, extras);
  const matrix = new THREE.Matrix4().compose(
    new THREE.Vector3(0, 0, 0),
    new THREE.Quaternion().setFromEuler(new THREE.Euler(rotation[0], rotation[1], rotation[2])),
    new THREE.Vector3(scale, scale, scale)
  );

  const localBox = geometry.boundingBox.clone();
  const worldBoxThree = localBox.applyMatrix4(matrix);

  // Transform Three.js Y-up mm bbox corners to CAD Z-up mm
  const cornersThree = [
    new THREE.Vector3(worldBoxThree.min.x, worldBoxThree.min.y, worldBoxThree.min.z),
    new THREE.Vector3(worldBoxThree.max.x, worldBoxThree.max.y, worldBoxThree.max.z),
  ];
  const minCad: Vec3 = [Infinity, Infinity, Infinity];
  const maxCad: Vec3 = [-Infinity, -Infinity, -Infinity];
  for (const x of [cornersThree[0].x, cornersThree[1].x]) {
    for (const y of [cornersThree[0].y, cornersThree[1].y]) {
      for (const z of [cornersThree[0].z, cornersThree[1].z]) {
        const cad = threeToCadMm([x, y, z]);
        minCad[0] = Math.min(minCad[0], cad[0]);
        minCad[1] = Math.min(minCad[1], cad[1]);
        minCad[2] = Math.min(minCad[2], cad[2]);
        maxCad[0] = Math.max(maxCad[0], cad[0]);
        maxCad[1] = Math.max(maxCad[1], cad[1]);
        maxCad[2] = Math.max(maxCad[2], cad[2]);
      }
    }
  }

  const bboxSizeCadMm: Vec3 = [
    Math.max(0, maxCad[0] - minCad[0]),
    Math.max(0, maxCad[1] - minCad[1]),
    Math.max(0, maxCad[2] - minCad[2]),
  ];
  const centerCadMm: Vec3 = [
    0.5 * (minCad[0] + maxCad[0]),
    0.5 * (minCad[1] + maxCad[1]),
    0.5 * (minCad[2] + maxCad[2]),
  ];

  if (
    !minCad.every(Number.isFinite) ||
    !maxCad.every(Number.isFinite) ||
    !bboxSizeCadMm.every(Number.isFinite) ||
    !centerCadMm.every(Number.isFinite)
  ) {
    geometry.disposeBoundsTree?.();
    geometry.dispose();
    throw new Error(`Loaded ${format.toUpperCase()} geometry produced a non-finite CAD bounding box`);
  }

  const brepFaces: BRepFaceMeta[] = Array.isArray(extras?.brep_faces) ? extras.brep_faces : [];
  const bboxWarning = verifyBboxAgainstQa(bboxSizeCadMm, qaGeometry, extras);

  return {
    format,
    geometry,
    extras,
    brepFaces,
    scale,
    rotation,
    bboxMinCadMm: minCad,
    bboxMaxCadMm: maxCad,
    bboxSizeCadMm,
    centerCadMm,
    triangleCount,
    bboxWarning,
    sourceUrl,
  };
}

export async function loadModelFromBuffer(
  buffer: ArrayBuffer,
  format: "glb" | "stl" | "3mf",
  sourceUrl: string,
  qaGeometry?: GeometryQAReport | null
): Promise<LoadedModelData> {
  if (format === "glb") {
    const extras = parseGlbAssetExtras(buffer);
    const loader = new GLTFLoader();
    const gltf = await new Promise<import("three/examples/jsm/loaders/GLTFLoader.js").GLTF>(
      (resolve, reject) => {
        loader.parse(buffer, "", resolve, reject);
      }
    );

    const meshes = collectMeshGeometries(gltf.scene);
    if (meshes.length === 0) {
      throw new Error("GLB archive contains no mesh primitives");
    }
    const geometry = mergeGeometriesSimple(meshes, true);
    const resolvedExtras =
      extras ?? ((gltf.asset as { extras?: GlbAssetExtras } | undefined)?.extras ?? null);
    return finalizeGeometryBounds(geometry, "glb", resolvedExtras, qaGeometry, sourceUrl);
  }

  if (format === "stl") {
    const loader = new STLLoader();
    const geometry = loader.parse(buffer);
    return finalizeGeometryBounds(geometry, "stl", null, qaGeometry, sourceUrl);
  }

  // .3mf fallback — merge directly and dispose intermediate geometries
  const loader = new ThreeMFLoader();
  const group = loader.parse(buffer);
  const rawGeoms = collectMeshGeometries(group);
  if (rawGeoms.length === 0) {
    throw new Error("3MF archive contains no mesh geometry");
  }
  const merged = mergeGeometriesSimple(rawGeoms, true);
  return finalizeGeometryBounds(merged, "3mf", null, qaGeometry, sourceUrl);
}

/**
 * Extract a standalone BufferGeometry for a single B-Rep face (`[first_tri, last_tri]` inclusive)
 * to render an exact CAD-face highlight mesh.
 */
export function buildBrepFaceHighlightGeometry(
  sourceGeometry: THREE.BufferGeometry,
  face: BRepFaceMeta
): THREE.BufferGeometry | null {
  const posAttr = sourceGeometry.getAttribute("position");
  const normAttr = sourceGeometry.getAttribute("normal");
  if (!posAttr) return null;

  const indexAttr = sourceGeometry.index;
  const totalTriangles = indexAttr
    ? Math.floor(indexAttr.count / 3)
    : Math.floor(posAttr.count / 3);
  if (totalTriangles <= 0) return null;

  if (
    !Number.isInteger(face.first_tri) ||
    !Number.isInteger(face.last_tri) ||
    face.first_tri < 0 ||
    face.last_tri < face.first_tri ||
    face.first_tri >= totalTriangles
  ) {
    return null;
  }

  // Clamp last_tri strictly against valid triangle count BEFORE allocating typed arrays
  const startTri = face.first_tri;
  const endTri = Math.min(face.last_tri, totalTriangles - 1);
  const triCount = endTri - startTri + 1;
  if (triCount <= 0) return null;

  const positions = new Float32Array(triCount * 9);
  const normals = new Float32Array(triCount * 9);

  let writeIdx = 0;
  for (let t = startTri; t <= endTri; t++) {
    const i0 = indexAttr ? indexAttr.getX(t * 3) : t * 3;
    const i1 = indexAttr ? indexAttr.getX(t * 3 + 1) : t * 3 + 1;
    const i2 = indexAttr ? indexAttr.getX(t * 3 + 2) : t * 3 + 2;
    if (
      i0 < 0 ||
      i1 < 0 ||
      i2 < 0 ||
      i0 >= posAttr.count ||
      i1 >= posAttr.count ||
      i2 >= posAttr.count
    ) {
      break;
    }
    for (const idx of [i0, i1, i2]) {
      positions[writeIdx] = posAttr.getX(idx);
      positions[writeIdx + 1] = posAttr.getY(idx);
      positions[writeIdx + 2] = posAttr.getZ(idx);
      if (normAttr) {
        normals[writeIdx] = normAttr.getX(idx);
        normals[writeIdx + 1] = normAttr.getY(idx);
        normals[writeIdx + 2] = normAttr.getZ(idx);
      }
      writeIdx += 3;
    }
  }

  if (writeIdx === 0) return null;

  const out = new THREE.BufferGeometry();
  out.setAttribute("position", new THREE.BufferAttribute(positions.subarray(0, writeIdx), 3));
  if (normAttr) {
    out.setAttribute("normal", new THREE.BufferAttribute(normals.subarray(0, writeIdx), 3));
  } else {
    out.computeVertexNormals();
  }
  return out;
}

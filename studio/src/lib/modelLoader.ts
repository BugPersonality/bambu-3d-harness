import * as THREE from "three";
import { acceleratedRaycast, computeBoundsTree, disposeBoundsTree } from "three-mesh-bvh";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";
import { ThreeMFLoader } from "three/examples/jsm/loaders/3MFLoader.js";
import { USDZExporter } from "three/examples/jsm/exporters/USDZExporter.js";
import { unzipSync, strFromU8 } from "fflate";
import type {
  BRepFaceMeta,
  GeometryQAReport,
  GlbAssetExtras,
  LoadedModelData,
  Vec3,
} from "../types/studio";
import { resolveModelTransform, threeToCadMm, verifyBboxAgainstQa } from "./coords";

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

function mergeGeometriesSimple(
  geometries: THREE.BufferGeometry[],
  disposeInputs = false
): THREE.BufferGeometry {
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

function finalizeGeometryBounds(
  geometry: THREE.BufferGeometry,
  format: "glb" | "stl" | "3mf",
  extras: GlbAssetExtras | null,
  qaGeometry: GeometryQAReport | null | undefined,
  sourceUrl: string,
  subParts?: Array<{ geometry: THREE.BufferGeometry; colorHex?: string }>
): LoadedModelData {
  ensureBvhPatched();

  if (!geometry.getAttribute("normal")) {
    geometry.computeVertexNormals();
  }
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();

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

  const localBox = geometry.boundingBox?.clone() ?? new THREE.Box3();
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

  const posAttr = geometry.getAttribute("position");
  const triangleCount = geometry.index
    ? Math.floor(geometry.index.count / 3)
    : posAttr
      ? Math.floor(posAttr.count / 3)
      : 0;

  const brepFaces: BRepFaceMeta[] = Array.isArray(extras?.brep_faces) ? extras.brep_faces : [];
  const bboxWarning = verifyBboxAgainstQa(bboxSizeCadMm, qaGeometry, extras);

  return {
    format,
    geometry,
    geometries: subParts,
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

/**
 * Parse Bambu `.3mf` Metadata/project_settings.config filament hex colors if present.
 */
function extractBambu3mfColors(buffer: ArrayBuffer): string[] {
  try {
    const files = unzipSync(new Uint8Array(buffer));
    const projRaw = files["Metadata/project_settings.config"];
    if (!projRaw) return [];
    const parsed = JSON.parse(strFromU8(projRaw)) as { filament_colour?: string[] };
    if (Array.isArray(parsed.filament_colour)) {
      return parsed.filament_colour.filter((c) => typeof c === "string" && c.startsWith("#"));
    }
  } catch {
    // ignore optional Bambu metadata
  }
  return [];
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

    const meshes: THREE.BufferGeometry[] = [];
    gltf.scene.updateMatrixWorld(true);
    gltf.scene.traverse((obj) => {
      if (obj instanceof THREE.Mesh && obj.geometry instanceof THREE.BufferGeometry) {
        const cloned = obj.geometry.clone();
        // Only bake non-identity node transforms (export.py uses identity root node)
        if (!obj.matrixWorld.equals(new THREE.Matrix4())) {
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

  // .3mf fallback
  const colors = extractBambu3mfColors(buffer);
  const loader = new ThreeMFLoader();
  const group = loader.parse(buffer);
  group.updateMatrixWorld(true);

  const subParts: Array<{ geometry: THREE.BufferGeometry; colorHex?: string }> = [];
  const rawGeoms: THREE.BufferGeometry[] = [];
  let partIdx = 0;

  group.traverse((obj) => {
    if (obj instanceof THREE.Mesh && obj.geometry instanceof THREE.BufferGeometry) {
      const cloned = obj.geometry.clone();
      if (!obj.matrixWorld.equals(new THREE.Matrix4())) {
        cloned.applyMatrix4(obj.matrixWorld);
      }
      rawGeoms.push(cloned);
      subParts.push({ geometry: cloned, colorHex: colors[partIdx % Math.max(1, colors.length)] });
      obj.geometry.dispose();
      if (Array.isArray(obj.material)) {
        obj.material.forEach((m) => m.dispose());
      } else if (obj.material) {
        obj.material.dispose();
      }
      partIdx++;
    }
  });

  if (rawGeoms.length === 0) {
    throw new Error("3MF archive contains no mesh geometry");
  }
  const merged = mergeGeometriesSimple(rawGeoms, false);
  return finalizeGeometryBounds(merged, "3mf", null, qaGeometry, sourceUrl, subParts);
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

  const triCount = face.last_tri - face.first_tri + 1;
  if (triCount <= 0) return null;

  const positions = new Float32Array(triCount * 9);
  const normals = new Float32Array(triCount * 9);
  const indexAttr = sourceGeometry.index;

  let writeIdx = 0;
  for (let t = face.first_tri; t <= face.last_tri; t++) {
    if (indexAttr) {
      if (t * 3 + 2 >= indexAttr.count) break;
    } else if (t * 3 + 2 >= posAttr.count) {
      break;
    }
    const i0 = indexAttr ? indexAttr.getX(t * 3) : t * 3;
    const i1 = indexAttr ? indexAttr.getX(t * 3 + 1) : t * 3 + 1;
    const i2 = indexAttr ? indexAttr.getX(t * 3 + 2) : t * 3 + 2;
    if (i0 >= posAttr.count || i1 >= posAttr.count || i2 >= posAttr.count) {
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

  const out = new THREE.BufferGeometry();
  out.setAttribute("position", new THREE.BufferAttribute(positions.subarray(0, writeIdx), 3));
  if (normAttr) {
    out.setAttribute("normal", new THREE.BufferAttribute(normals.subarray(0, writeIdx), 3));
  } else {
    out.computeVertexNormals();
  }
  return out;
}

/**
 * Export the current model to an Apple AR Quick Look `.usdz` file (Y-up meters!)
 * using Three.js `USDZExporter({ quickLookCompatible: true })`.
 */
export async function exportModelToUsdz(
  model: LoadedModelData,
  colorHex: string,
  filename = "model.usdz"
): Promise<{ bytes: number; filename: string }> {
  const exporter = new USDZExporter();
  const root = new THREE.Group();
  root.name = "HarnessModelAR";

  const mat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(colorHex),
    roughness: 0.42,
    metalness: 0.04,
  });

  const mesh = new THREE.Mesh(model.geometry.clone(), mat);
  // AR Quick Look expects Y-up meters (1 unit = 1 m); scene units are mm (model.scale * 0.001)
  const arScale = model.scale * 0.001;
  mesh.scale.set(arScale, arScale, arScale);
  mesh.rotation.set(model.rotation[0], model.rotation[1], model.rotation[2]);
  root.add(mesh);
  root.updateMatrixWorld(true);

  const usdzBytes = await exporter.parseAsync(root, {
    quickLookCompatible: true,
    includeAnchoringProperties: true,
  });

  const blob = new Blob([usdzBytes], { type: "model/vnd.usdz+zip" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 5000);

  mesh.geometry.dispose();
  mat.dispose();
  return { bytes: usdzBytes.byteLength, filename };
}

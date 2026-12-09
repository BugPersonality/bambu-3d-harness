import test from "node:test";
import assert from "node:assert/strict";
import * as THREE from "three";
import { zipSync, strToU8 } from "fflate";
import {
  buildBrepFaceHighlightGeometry,
  disposeLoadedModel,
  loadModelFromBuffer,
  mergeGeometriesSimple,
} from "../src/lib/modelLoader.ts";
import type { BRepFaceMeta } from "../src/types/studio.ts";

/**
 * Build a minimal binary STL buffer from triangle triples `[v0, v1, v2]` in CAD Z-up mm.
 */
function buildBinaryStl(triangles: Array<[[number, number, number], [number, number, number], [number, number, number]]>): ArrayBuffer {
  const buf = new ArrayBuffer(84 + triangles.length * 50);
  const view = new DataView(buf);
  view.setUint32(80, triangles.length, true);
  let offset = 84;
  for (const [v0, v1, v2] of triangles) {
    // normal (0, 0, 1)
    view.setFloat32(offset, 0, true);
    view.setFloat32(offset + 4, 0, true);
    view.setFloat32(offset + 8, 1, true);
    offset += 12;
    for (const v of [v0, v1, v2]) {
      view.setFloat32(offset, v[0], true);
      view.setFloat32(offset + 4, v[1], true);
      view.setFloat32(offset + 8, v[2], true);
      offset += 12;
    }
    view.setUint16(offset, 0, true);
    offset += 2;
  }
  return buf;
}

/**
 * Build a valid minimal glTF 2.0 binary `.glb` containing one triangle mesh in Y-up meters.
 */
function buildValidGlb(
  positionsMeters: Float32Array,
  extras?: Record<string, unknown>
): ArrayBuffer {
  const vertexCount = positionsMeters.length / 3;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < vertexCount; i++) {
    const x = positionsMeters[i * 3];
    const y = positionsMeters[i * 3 + 1];
    const z = positionsMeters[i * 3 + 2];
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }

  const binBytes = new Uint8Array(positionsMeters.buffer.slice(0));
  const paddedBinLen = (binBytes.byteLength + 3) & ~3;
  const binChunk = new Uint8Array(paddedBinLen);
  binChunk.set(binBytes);

  const gltfJson = {
    asset: {
      version: "2.0",
      ...(extras ? { extras } : {}),
    },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [
      {
        primitives: [{ attributes: { POSITION: 0 }, mode: 4 }],
      },
    ],
    buffers: [{ byteLength: binBytes.byteLength }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: binBytes.byteLength, target: 34962 }],
    accessors: [
      {
        bufferView: 0,
        componentType: 5126,
        count: vertexCount,
        type: "VEC3",
        min: [minX, minY, minZ],
        max: [maxX, maxY, maxZ],
      },
    ],
  };

  const rawJson = new TextEncoder().encode(JSON.stringify(gltfJson));
  const paddedJsonLen = (rawJson.byteLength + 3) & ~3;
  const totalLen = 12 + 8 + paddedJsonLen + 8 + paddedBinLen;
  const out = new ArrayBuffer(totalLen);
  const view = new DataView(out);

  // GLB Header
  view.setUint32(0, 0x46546c67, true); // "glTF"
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLen, true);

  // JSON chunk
  view.setUint32(12, paddedJsonLen, true);
  view.setUint32(16, 0x4e4f534a, true); // "JSON"
  const jsonDest = new Uint8Array(out, 20, paddedJsonLen);
  jsonDest.fill(0x20);
  jsonDest.set(rawJson);

  // BIN chunk
  const binHeaderOff = 20 + paddedJsonLen;
  view.setUint32(binHeaderOff, paddedBinLen, true);
  view.setUint32(binHeaderOff + 4, 0x004e4942, true); // "BIN\0"
  new Uint8Array(out, binHeaderOff + 8, paddedBinLen).set(binChunk);

  return out;
}

/**
 * Tiny zero-dependency XML DOMParser shim for Node so `ThreeMFLoader.parse`
 * can parse real `.3mf` ZIP packages during Node unit tests.
 */
interface XmlNode {
  nodeName: string;
  attributes: Array<{ name: string; value: string }>;
  children: XmlNode[];
  textContent: string;
  getAttribute: (name: string) => string | null;
  getAttributeNS: (_ns: string | null, name: string) => string | null;
  getElementsByTagNameNS: (_ns: string | null, tag: string) => XmlNode[];
  querySelector: (selector: string) => XmlNode | null;
  querySelectorAll: (selector: string) => XmlNode[];
}

function parseSimpleXml(xml: string): {
  documentElement: XmlNode;
  querySelector: (selector: string) => XmlNode | null;
  querySelectorAll: (selector: string) => XmlNode[];
} {
  const makeNode = (nodeName: string, attrs: Array<{ name: string; value: string }>): XmlNode => {
    const node: XmlNode = {
      nodeName,
      attributes: attrs,
      children: [],
      textContent: "",
      getAttribute(name: string) {
        const hit = attrs.find((a) => a.name === name);
        return hit ? hit.value : null;
      },
      getAttributeNS(_ns: string | null, name: string) {
        const hit = attrs.find((a) => a.name === name || a.name.endsWith(`:${name}`));
        return hit ? hit.value : null;
      },
      getElementsByTagNameNS(_ns: string | null, tag: string) {
        return node.querySelectorAll(tag);
      },
      querySelector(selector: string) {
        return node.querySelectorAll(selector)[0] ?? null;
      },
      querySelectorAll(selector: string) {
        const parts = selector.trim().split(/\s+/);
        const matchTag = (n: XmlNode, tag: string) =>
          n.nodeName.toLowerCase() === tag.toLowerCase() ||
          n.nodeName.toLowerCase().endsWith(`:${tag.toLowerCase()}`);

        const findDesc = (root: XmlNode, tag: string, includeSelf: boolean): XmlNode[] => {
          const acc: XmlNode[] = [];
          const walk = (curr: XmlNode, selfCheck: boolean) => {
            if (selfCheck && matchTag(curr, tag)) acc.push(curr);
            for (const c of curr.children) walk(c, true);
          };
          walk(root, includeSelf);
          return acc;
        };

        let current = findDesc(node, parts[0], false);
        for (let i = 1; i < parts.length; i++) {
          const next: XmlNode[] = [];
          for (const c of current) {
            next.push(...findDesc(c, parts[i], false));
          }
          current = next;
        }
        return current;
      },
    };
    return node;
  };

  const cleaned = xml.replace(/<\?[\s\S]*?\?>/g, "").replace(/<!--[\s\S]*?-->/g, "");
  const root = makeNode("#document", []);
  const stack: XmlNode[] = [root];
  const tokenRe = /<(\/?)([A-Za-z_][\w:.-]*)([^>]*?)(\/?)>|([^<]+)/g;
  let m: RegExpExecArray | null;
  while ((m = tokenRe.exec(cleaned)) !== null) {
    const [, closing, tag, attrStr, selfClosing, text] = m;
    const parent = stack[stack.length - 1];
    if (text != null) {
      parent.textContent += text;
      continue;
    }
    if (closing) {
      if (stack.length > 1) stack.pop();
      continue;
    }
    const attrs: Array<{ name: string; value: string }> = [];
    const attrRe = /([A-Za-z_][\w:.-]*)\s*=\s*["']([^"']*)["']/g;
    let am: RegExpExecArray | null;
    while ((am = attrRe.exec(attrStr)) !== null) {
      attrs.push({ name: am[1], value: am[2] });
    }
    const el = makeNode(tag, attrs);
    parent.children.push(el);
    if (!selfClosing) {
      stack.push(el);
    }
  }

  const docEl = root.children[0] ?? makeNode("parsererror", []);
  return {
    documentElement: docEl,
    querySelector: (sel: string) => root.querySelector(sel),
    querySelectorAll: (sel: string) => root.querySelectorAll(sel),
  };
}

async function withMockDomParser<T>(fn: () => Promise<T>): Promise<T> {
  const prev = (globalThis as Record<string, unknown>).DOMParser;
  (globalThis as Record<string, unknown>).DOMParser = class {
    parseFromString(text: string) {
      return parseSimpleXml(text);
    }
  };
  try {
    return await fn();
  } finally {
    if (prev === undefined) {
      delete (globalThis as Record<string, unknown>).DOMParser;
    } else {
      (globalThis as Record<string, unknown>).DOMParser = prev;
    }
  }
}

function buildValid3mfBuffer(includeMesh = true): ArrayBuffer {
  const relsXml = `<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" />
</Relationships>`;

  const modelXml = includeMesh
    ? `<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>
    <object id="1" type="model">
      <mesh>
        <vertices>
          <vertex x="0" y="0" z="0" />
          <vertex x="20" y="0" z="0" />
          <vertex x="20" y="10" z="0" />
          <vertex x="0" y="0" z="5" />
        </vertices>
        <triangles>
          <triangle v1="0" v2="1" v3="2" />
          <triangle v1="0" v2="1" v3="3" />
        </triangles>
      </mesh>
    </object>
  </resources>
  <build>
    <item objectid="1" />
  </build>
</model>`
    : `<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources />
  <build />
</model>`;

  const zipped = zipSync({
    "_rels/.rels": strToU8(relsXml),
    "3D/3dmodel.model": strToU8(modelXml),
  });
  return zipped.buffer.slice(zipped.byteOffset, zipped.byteOffset + zipped.byteLength);
}

test("loadModelFromBuffer loads valid GLB, STL, and 3MF geometries with accurate CAD mm bounds", async () => {
  // 1. Valid GLB (Y-up meters -> CAD Z-up mm: x=[0..0.04m]=40mm, y_three=[0..0.02m]->z_cad=20mm, z_three=[-0.03..0m]->y_cad=[0..30mm])
  const glbVerts = new Float32Array([
    0, 0, 0,
    0.04, 0, 0,
    0, 0.02, -0.03,
  ]);
  const glbBuf = buildValidGlb(glbVerts, {
    harness_up_axis: "Y",
    harness_units: "m",
    source_bbox_mm: [40, 30, 20],
    source_min_cad_mm: [0, 0, 0],
    source_max_cad_mm: [40, 30, 20],
    triangle_count: 1,
    source_format: "build123d",
    brep_faces: [
      {
        face_id: 0,
        first_tri: 0,
        last_tri: 0,
        geom_type: "plane",
        area_mm2: 500,
        center_cad_mm: [10, 10, 5],
        normal_cad: [0, 0, 1],
        part_index: 0,
        material_id: "pla_basic",
      },
    ],
  });

  const glbModel = await loadModelFromBuffer(glbBuf, "glb", "/projects/demo/preview.glb");
  assert.equal(glbModel.format, "glb");
  assert.equal(glbModel.scale, 1000);
  assert.equal(glbModel.triangleCount, 1);
  assert.equal(glbModel.brepFaces.length, 1);
  assert.equal(glbModel.bboxWarning, null);
  assert.ok(Math.abs(glbModel.bboxSizeCadMm[0] - 40) < 1e-3);
  assert.ok(Math.abs(glbModel.bboxSizeCadMm[1] - 30) < 1e-3);
  assert.ok(Math.abs(glbModel.bboxSizeCadMm[2] - 20) < 1e-3);
  disposeLoadedModel(glbModel);
  disposeLoadedModel(null);

  // 2. Valid binary STL (Z-up mm)
  const stlBuf = buildBinaryStl([
    [
      [0, 0, 0],
      [30, 0, 0],
      [0, 15, 10],
    ],
  ]);
  const stlModel = await loadModelFromBuffer(stlBuf, "stl", "/projects/demo/model.stl");
  assert.equal(stlModel.format, "stl");
  assert.equal(stlModel.scale, 1);
  assert.equal(stlModel.triangleCount, 1);
  assert.ok(Math.abs(stlModel.bboxSizeCadMm[0] - 30) < 1e-3);
  assert.ok(Math.abs(stlModel.bboxSizeCadMm[1] - 15) < 1e-3);
  assert.ok(Math.abs(stlModel.bboxSizeCadMm[2] - 10) < 1e-3);
  disposeLoadedModel(stlModel);

  // 3. Valid 3MF ZIP archive (Z-up mm)
  await withMockDomParser(async () => {
    const threemfBuf = buildValid3mfBuffer(true);
    const model3mf = await loadModelFromBuffer(threemfBuf, "3mf", "/projects/demo/model.3mf");
    assert.equal(model3mf.format, "3mf");
    assert.equal(model3mf.triangleCount, 2);
    assert.ok(Math.abs(model3mf.bboxSizeCadMm[0] - 20) < 1e-3);
    assert.ok(Math.abs(model3mf.bboxSizeCadMm[1] - 10) < 1e-3);
    assert.ok(Math.abs(model3mf.bboxSizeCadMm[2] - 5) < 1e-3);
    disposeLoadedModel(model3mf);
  });
});

test("loadModelFromBuffer rejects 0-triangle STL, NaN/Infinity vertices, and truncated/corrupt GLB/3MF", async () => {
  // 1. 84-byte 0-triangle binary STL must reject cleanly (no Infinity bbox / NaN center)
  const emptyStl = buildBinaryStl([]);
  await assert.rejects(
    () => loadModelFromBuffer(emptyStl, "stl", "/projects/demo/empty.stl"),
    /zero triangles/i
  );

  // 2. Binary STL with all-NaN vertices
  const allNanStl = buildBinaryStl([
    [
      [Number.NaN, 0, 0],
      [Number.NaN, 10, 0],
      [Number.NaN, 0, 10],
    ],
  ]);
  await assert.rejects(
    () => loadModelFromBuffer(allNanStl, "stl", "/projects/demo/nan.stl"),
    /non-finite/i
  );

  // 3. Binary STL mixing valid triangle + 1 NaN vertex (must NOT be hidden by Box3.setFromBufferAttribute)
  const mixedNanStl = buildBinaryStl([
    [
      [0, 0, 0],
      [10, 0, 0],
      [0, 10, 0],
    ],
    [
      [0, 0, 0],
      [10, Number.NaN, 0],
      [0, 10, 5],
    ],
  ]);
  await assert.rejects(
    () => loadModelFromBuffer(mixedNanStl, "stl", "/projects/demo/mixed-nan.stl"),
    /non-finite/i
  );

  // 4. Binary STL with Infinity vertex
  const infStl = buildBinaryStl([
    [
      [0, 0, 0],
      [Number.POSITIVE_INFINITY, 0, 0],
      [0, 10, 0],
    ],
  ]);
  await assert.rejects(
    () => loadModelFromBuffer(infStl, "stl", "/projects/demo/inf.stl"),
    /non-finite/i
  );

  // 5. Truncated / corrupt GLB
  const truncatedGlb = new ArrayBuffer(16);
  await assert.rejects(() => loadModelFromBuffer(truncatedGlb, "glb", "/projects/demo/bad.glb"));

  const corruptGlb = new Uint8Array([0x46, 0x54, 0x6c, 0x67, 2, 0, 0, 0, 32, 0, 0, 0, 12, 0, 0, 0, 0x4a, 0x53, 0x4f, 0x4e, 0x7b, 0x21, 0x21, 0x21]).buffer;
  await assert.rejects(() => loadModelFromBuffer(corruptGlb, "glb", "/projects/demo/corrupt.glb"));

  // 6. Corrupt / empty-mesh 3MF
  await withMockDomParser(async () => {
    const corrupt3mf = new Uint8Array([0x50, 0x4b, 0x03, 0x04, 0xff, 0xfe, 0xfd]).buffer;
    await assert.rejects(() => loadModelFromBuffer(corrupt3mf, "3mf", "/projects/demo/corrupt.3mf"));

    const empty3mf = buildValid3mfBuffer(false);
    await assert.rejects(
      () => loadModelFromBuffer(empty3mf, "3mf", "/projects/demo/empty.3mf"),
      /no mesh geometry/i
    );
  });
});

test("mergeGeometriesSimple handles empty, single, indexed/non-indexed, and vertex color merging", () => {
  // Empty array
  const empty = mergeGeometriesSimple([]);
  assert.equal(empty.getAttribute("position"), undefined);
  empty.dispose();

  // Single geometry returned directly
  const single = new THREE.BufferGeometry();
  single.setAttribute("position", new THREE.Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0], 3));
  assert.equal(mergeGeometriesSimple([single], true), single);
  single.dispose();

  // Two geometries: one indexed with 3-channel RGB color, one non-indexed with 4-channel RGBA color
  const g1 = new THREE.BufferGeometry();
  g1.setAttribute("position", new THREE.Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0], 3));
  g1.setAttribute("color", new THREE.Float32BufferAttribute([1, 0, 0, 0, 1, 0, 0, 0, 1], 3));
  g1.setIndex([0, 1, 2]);

  const g2 = new THREE.BufferGeometry();
  g2.setAttribute("position", new THREE.Float32BufferAttribute([2, 0, 0, 3, 0, 0, 2, 1, 0], 3));
  g2.setAttribute("color", new THREE.Float32BufferAttribute([0.5, 0.5, 0.5, 0.8, 0.5, 0.5, 0.5, 0.8, 0.5, 0.5, 0.5, 0.8], 4));

  const merged = mergeGeometriesSimple([g1, g2], true);
  assert.equal(merged.getAttribute("position").count, 6);
  assert.equal(merged.index?.count, 6);
  assert.deepEqual(Array.from(merged.index!.array), [0, 1, 2, 3, 4, 5]);
  const colorAttr = merged.getAttribute("color");
  assert.ok(colorAttr);
  assert.equal(colorAttr.itemSize, 4);
  assert.equal(colorAttr.getW(0), 1); // RGB promoted to alpha=1
  assert.ok(Math.abs(colorAttr.getW(3) - 0.8) < 1e-5);
  merged.dispose();

  // If one geometry lacks vertex color, merged omits color attribute
  const g3 = new THREE.BufferGeometry();
  g3.setAttribute("position", new THREE.Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0], 3));
  g3.setAttribute("color", new THREE.Float32BufferAttribute([1, 0, 0, 1, 0, 0, 1, 0, 0], 3));
  const g4 = new THREE.BufferGeometry();
  g4.setAttribute("position", new THREE.Float32BufferAttribute([0, 0, 1, 1, 0, 1, 0, 1, 1], 3));
  const mergedNoColor = mergeGeometriesSimple([g3, g4], true);
  assert.equal(mergedNoColor.getAttribute("color"), undefined);
  assert.equal(mergedNoColor.getAttribute("position").count, 6);
  mergedNoColor.dispose();
});

test("buildBrepFaceHighlightGeometry validates and clamps triangle bounds before allocation", () => {
  const geom = new THREE.BufferGeometry();
  geom.setAttribute(
    "position",
    new THREE.Float32BufferAttribute(
      [
        0, 0, 0,
        10, 0, 0,
        0, 10, 0,
        10, 10, 0,
      ],
      3
    )
  );
  geom.setIndex([0, 1, 2, 1, 3, 2]); // 2 triangles

  const makeFace = (first_tri: number, last_tri: number): BRepFaceMeta => ({
    face_id: 1,
    first_tri,
    last_tri,
    geom_type: "plane",
    area_mm2: 100,
    center_cad_mm: [5, 5, 0],
    normal_cad: [0, 0, 1],
    part_index: 0,
    material_id: null,
  });

  // Valid single triangle extraction
  const ok = buildBrepFaceHighlightGeometry(geom, makeFace(1, 1));
  assert.ok(ok);
  assert.equal(ok.getAttribute("position").count, 3);
  assert.ok(Array.from(ok.getAttribute("position").array).every(Number.isFinite));
  ok.dispose();

  // Negative first_tri must return null (no negative-index NaN)
  assert.equal(buildBrepFaceHighlightGeometry(geom, makeFace(-1, 0)), null);
  assert.equal(buildBrepFaceHighlightGeometry(geom, makeFace(-5, -1)), null);

  // Inverted range & OOB first_tri must return null
  assert.equal(buildBrepFaceHighlightGeometry(geom, makeFace(1, 0)), null);
  assert.equal(buildBrepFaceHighlightGeometry(geom, makeFace(2, 5)), null);
  assert.equal(buildBrepFaceHighlightGeometry(geom, makeFace(100, 200)), null);

  // Non-integer / NaN / Infinity ranges must return null
  assert.equal(buildBrepFaceHighlightGeometry(geom, makeFace(Number.NaN, 1)), null);
  assert.equal(buildBrepFaceHighlightGeometry(geom, makeFace(0, Number.POSITIVE_INFINITY)), null);
  assert.equal(buildBrepFaceHighlightGeometry(geom, makeFace(0.5, 1)), null);

  // Huge last_tri (e.g. 1e9) must clamp to totalTriangles-1 BEFORE allocating (ZERO OOM!)
  const clamped = buildBrepFaceHighlightGeometry(geom, makeFace(0, 1_000_000_000));
  assert.ok(clamped);
  assert.equal(clamped.getAttribute("position").count, 6);
  assert.ok(Array.from(clamped.getAttribute("position").array).every(Number.isFinite));
  clamped.dispose();

  // Corrupt out-of-bounds vertex index in geometry.index -> returns null safely
  const badIdxGeom = new THREE.BufferGeometry();
  badIdxGeom.setAttribute("position", new THREE.Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0], 3));
  badIdxGeom.setIndex([0, 1, 999]);
  assert.equal(buildBrepFaceHighlightGeometry(badIdxGeom, makeFace(0, 0)), null);
  badIdxGeom.dispose();

  geom.dispose();
});

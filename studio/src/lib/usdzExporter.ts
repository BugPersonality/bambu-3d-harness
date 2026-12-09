import * as THREE from "three";
import { USDZExporter } from "three/examples/jsm/exporters/USDZExporter.js";
import type { LoadedModelData } from "../types/studio";

/**
 * Export the current model to an Apple AR Quick Look `.usdz` file (Y-up meters)
 * using Three.js `USDZExporter({ quickLookCompatible: true })`.
 * Always disposes temporary cloned geometry and material in `try/finally`.
 */
export async function exportModelToUsdz(
  model: LoadedModelData,
  colorHex: string,
  filename = "model.usdz"
): Promise<{ bytes: number; filename: string }> {
  const exporter = new USDZExporter();
  const root = new THREE.Group();
  root.name = "HarnessModelAR";

  const clonedGeo = model.geometry.clone();
  const mat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(colorHex),
    roughness: 0.42,
    metalness: 0.04,
  });

  try {
    const mesh = new THREE.Mesh(clonedGeo, mat);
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

    return { bytes: usdzBytes.byteLength, filename };
  } finally {
    clonedGeo.dispose();
    mat.dispose();
  }
}

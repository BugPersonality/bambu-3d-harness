import * as THREE from "three";
import type { FilamentPresetId } from "../types/studio";

export interface FilamentPresetSpec {
  id: FilamentPresetId;
  slot: number;
  materialId: "pla_basic" | "petg_cf";
  label: string;
  shortLabel: string;
  colorHex: string;
  roughness: number;
  metalness: number;
  clearcoat: number;
  clearcoatRoughness: number;
  isCarbonFiber: boolean;
}

export const FILAMENT_PRESETS: Record<FilamentPresetId, FilamentPresetSpec> = {
  pla_yellow: {
    id: "pla_yellow",
    slot: 1,
    materialId: "pla_basic",
    label: "Slot 1 · PLA Basic Yellow",
    shortLabel: "PLA Yellow",
    colorHex: "#F4D03F",
    roughness: 0.36,
    metalness: 0.02,
    clearcoat: 0.16,
    clearcoatRoughness: 0.32,
    isCarbonFiber: false,
  },
  pla_white: {
    id: "pla_white",
    slot: 2,
    materialId: "pla_basic",
    label: "Slot 2 · PLA Basic White",
    shortLabel: "PLA White",
    colorHex: "#EEF1F5",
    roughness: 0.38,
    metalness: 0.02,
    clearcoat: 0.14,
    clearcoatRoughness: 0.35,
    isCarbonFiber: false,
  },
  pla_red: {
    id: "pla_red",
    slot: 3,
    materialId: "pla_basic",
    label: "Slot 3 · PLA Basic Red",
    shortLabel: "PLA Red",
    colorHex: "#DC2626",
    roughness: 0.36,
    metalness: 0.02,
    clearcoat: 0.18,
    clearcoatRoughness: 0.3,
    isCarbonFiber: false,
  },
  petg_cf_black: {
    id: "petg_cf_black",
    slot: 4,
    materialId: "petg_cf",
    label: "Slot 4 · PETG-CF Black",
    shortLabel: "PETG-CF",
    colorHex: "#232730",
    roughness: 0.74,
    metalness: 0.1,
    clearcoat: 0.02,
    clearcoatRoughness: 0.8,
    isCarbonFiber: true,
  },
};

export const FILAMENT_PRESET_LIST: FilamentPresetSpec[] = [
  FILAMENT_PRESETS.pla_yellow,
  FILAMENT_PRESETS.pla_white,
  FILAMENT_PRESETS.pla_red,
  FILAMENT_PRESETS.petg_cf_black,
];

export function presetFromMaterialId(materialId: string | null | undefined): FilamentPresetId {
  const norm = (materialId ?? "").trim().toLowerCase();
  if (norm.includes("petg") || norm.includes("cf")) {
    return "petg_cf_black";
  }
  return "pla_yellow";
}

let cachedCfRoughnessTex: THREE.CanvasTexture | null = null;

/**
 * Generate a lightweight procedural micro-speckle roughness texture for matte carbon-fiber PETG-CF.
 * Zero external CDN assets (100% CSP safe).
 */
export function getCarbonFiberRoughnessTexture(): THREE.CanvasTexture {
  if (cachedCfRoughnessTex) return cachedCfRoughnessTex;
  const size = 128;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    const img = ctx.createImageData(size, size);
    // Deterministic pseudo-random carbon fiber grain
    let seed = 1337;
    const nextRand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };
    for (let i = 0; i < img.data.length; i += 4) {
      const grain = 165 + Math.floor(nextRand() * 75);
      const glint = nextRand() > 0.96 ? 95 : grain;
      img.data[i] = glint;
      img.data[i + 1] = glint;
      img.data[i + 2] = glint;
      img.data[i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(8, 8);
  tex.needsUpdate = true;
  cachedCfRoughnessTex = tex;
  return tex;
}

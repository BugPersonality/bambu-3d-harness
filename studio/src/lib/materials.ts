import * as THREE from "three";
import type {
  AmsSpoolSlotConfig,
  BuiltinFilamentPresetId,
  CalibrationProfile,
  FilamentPresetId,
} from "../types/studio";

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

export const FILAMENT_PRESETS: Record<BuiltinFilamentPresetId, FilamentPresetSpec> = {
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
    colorHex: "#F8F9FA",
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

const NEUTRAL_COLOR_TOKENS = ["white", "neutral", "natural", "gray", "grey", "silver", "ivory"];

function slugifyToken(raw: string): string {
  return raw
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "");
}

function resolveSlotPbrFinish(
  finish: AmsSpoolSlotConfig["finish"] | undefined,
  isCfMaterial: boolean
): Pick<
  FilamentPresetSpec,
  "roughness" | "metalness" | "clearcoat" | "clearcoatRoughness" | "isCarbonFiber"
> {
  if (finish === "matte_carbon" || isCfMaterial) {
    return {
      roughness: 0.74,
      metalness: 0.1,
      clearcoat: 0.02,
      clearcoatRoughness: 0.8,
      isCarbonFiber: true,
    };
  }
  if (finish === "matte") {
    return {
      roughness: 0.72,
      metalness: 0.02,
      clearcoat: 0.04,
      clearcoatRoughness: 0.75,
      isCarbonFiber: false,
    };
  }
  if (finish === "gloss") {
    return {
      roughness: 0.18,
      metalness: 0.04,
      clearcoat: 0.45,
      clearcoatRoughness: 0.15,
      isCarbonFiber: false,
    };
  }
  return {
    roughness: 0.36,
    metalness: 0.02,
    clearcoat: 0.16,
    clearcoatRoughness: 0.32,
    isCarbonFiber: false,
  };
}

function isValidHexColor(hex: unknown): hex is string {
  return typeof hex === "string" && /^#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?$/.test(hex.trim());
}

/**
 * Hydrate 3D Studio filament spool presets dynamically from `payload.calibration.ams_slots`,
 * falling back safely to `FILAMENT_PRESET_LIST` when calibration slots are absent or empty.
 */
export function buildFilamentPresets(
  calibration?: Partial<CalibrationProfile> | null
): FilamentPresetSpec[] {
  const rawSlots = calibration?.ams_slots;
  if (!Array.isArray(rawSlots) || rawSlots.length === 0) {
    return FILAMENT_PRESET_LIST;
  }

  const validSlots = rawSlots
    .filter(
      (s): s is AmsSpoolSlotConfig =>
        Boolean(s) &&
        typeof s.slot === "number" &&
        Number.isFinite(s.slot) &&
        typeof s.material_id === "string" &&
        s.material_id.trim().length > 0 &&
        typeof s.color_name === "string" &&
        s.color_name.trim().length > 0 &&
        isValidHexColor(s.color_hex)
    )
    .slice()
    .sort((a, b) => a.slot - b.slot);

  if (validSlots.length === 0) {
    return FILAMENT_PRESET_LIST;
  }

  const usedIds = new Set<string>();
  return validSlots.map((slot) => {
    const normMat = slot.material_id.trim().toLowerCase();
    const isPetgCf = normMat.includes("petg") || normMat.includes("cf");
    const materialId: "pla_basic" | "petg_cf" = isPetgCf ? "petg_cf" : "pla_basic";
    const matPrefix = isPetgCf ? "petg_cf" : "pla";
    const colorSlug = slugifyToken(slot.color_name) || `slot_${slot.slot}`;
    let id = `${matPrefix}_${colorSlug}`;
    if (usedIds.has(id)) {
      id = `${id}_slot${slot.slot}`;
    }
    usedIds.add(id);

    const pbr = resolveSlotPbrFinish(slot.finish, isPetgCf);
    const matDisplay = isPetgCf ? "PETG-CF" : "PLA Basic";
    const shortMat = isPetgCf ? "PETG-CF" : "PLA";
    const colorTrimmed = slot.color_name.trim();

    return {
      id,
      slot: slot.slot,
      materialId,
      label: `Slot ${slot.slot} · ${matDisplay} ${colorTrimmed}`,
      shortLabel:
        isPetgCf && colorTrimmed.toLowerCase() === "black"
          ? "PETG-CF"
          : `${shortMat} ${colorTrimmed}`,
      colorHex: slot.color_hex.trim(),
      ...pbr,
    };
  });
}

/**
 * Resolve a `FilamentPresetSpec` from hydrated AMS slots (falling back to built-ins / neutral white).
 */
export function resolveFilamentPreset(
  presetId: FilamentPresetId,
  calibration?: Partial<CalibrationProfile> | null
): FilamentPresetSpec {
  const presets = buildFilamentPresets(calibration);
  const direct = presets.find((p) => p.id === presetId);
  if (direct) return direct;
  if (presetId in FILAMENT_PRESETS) {
    return FILAMENT_PRESETS[presetId as BuiltinFilamentPresetId];
  }
  return presets[0] ?? FILAMENT_PRESETS.pla_white;
}

/**
 * Map a backend material identifier (e.g. `"pla_basic"`, `"petg_cf"`) to the best matching
 * hydrated AMS spool preset. Never defaults `"pla_basic"` to bright yellow: prefers a neutral
 * white PLA slot when available, otherwise selects the first PLA slot or neutral `"pla_white"`.
 */
export function presetFromMaterialId(
  materialId: string | null | undefined,
  calibration?: Partial<CalibrationProfile> | null
): FilamentPresetId {
  const norm = (materialId ?? "").trim().toLowerCase();
  const hasCalibrationSlots =
    Array.isArray(calibration?.ams_slots) && calibration.ams_slots.length > 0;
  const presets = buildFilamentPresets(calibration);

  if (norm) {
    const exact = presets.find((p) => p.id.toLowerCase() === norm);
    if (exact) return exact.id;
  }

  if (norm.includes("petg") || norm.includes("cf")) {
    const petgSlot = presets.find((p) => p.materialId === "petg_cf");
    return petgSlot ? petgSlot.id : "petg_cf_black";
  }

  if (!hasCalibrationSlots) {
    return "pla_white";
  }

  const plaSlots = presets.filter((p) => p.materialId === "pla_basic");
  if (plaSlots.length === 0) {
    return "pla_white";
  }
  const neutralPla = plaSlots.find((p) => {
    const hay = `${p.id} ${p.label}`.toLowerCase();
    return NEUTRAL_COLOR_TOKENS.some((tok) => hay.includes(tok));
  });
  return (neutralPla ?? plaSlots[0]).id;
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

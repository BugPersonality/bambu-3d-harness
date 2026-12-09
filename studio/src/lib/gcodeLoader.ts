import { unzipSync, strFromU8 } from "fflate";

export interface ExtractedGcodePlate {
  gcode: string;
  layerCount: number;
  filamentColors: string[];
  toolchanges: number;
  sourceEntry: string;
  estimatedTimeS: number | null;
  totalWeightG: number | null;
}

const DEFAULT_AMS_COLORS = ["#F4D03F", "#F8F9FA", "#DC2626", "#1F2937"];

/**
 * Normalize Bambu Studio / AMS 2 Pro G-code toolchanges so `gcode-preview` renders
 * accurate multi-slot AMS colors:
 * - Converts `M620 S<n>A` / `M620 S<n>` (slot 0..7) into standard `T<n>`
 * - Preserves coordinates, extrusions, arcs, and layer change markers
 */
export function normalizeBambuGcode(rawGcode: string): {
  normalized: string;
  toolchanges: number;
  declaredLayers: number;
} {
  const lines = rawGcode.split(/\r?\n/);
  const out: string[] = new Array(lines.length);
  let toolchanges = 0;
  let declaredLayers = 0;

  const m620Regex = /^\s*M620\s+S(\d+)[A-Za-z]?\b/i;
  const totalLayersRegex = /;\s*total\s+layer\s+number:\s*(\d+)/i;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const layerMatch = totalLayersRegex.exec(line);
    if (layerMatch) {
      declaredLayers = Math.max(declaredLayers, parseInt(layerMatch[1], 10));
    }

    const m620 = m620Regex.exec(line);
    if (m620) {
      const slotIdx = parseInt(m620[1], 10);
      // Bambu uses S255 for unload / park; real AMS slots are 0..7
      if (slotIdx >= 0 && slotIdx <= 7) {
        out[i] = `T${slotIdx} ; normalized from ${line.trim()}`;
        toolchanges++;
        continue;
      }
    }
    out[i] = line;
  }

  return {
    normalized: out.join("\n"),
    toolchanges,
    declaredLayers,
  };
}

/**
 * Extract `Metadata/plate_1.gcode` (or raw `.gcode` text) and `Metadata/slice_info.config`
 * from a Bambu `.gcode.3mf` archive using `fflate`.
 */
export function extractGcodeFromArchive(buffer: ArrayBuffer): ExtractedGcodePlate {
  const bytes = new Uint8Array(buffer);
  // Check ZIP magic header `PK\x03\x04`
  const isZip =
    bytes.byteLength >= 4 &&
    bytes[0] === 0x50 &&
    bytes[1] === 0x4b &&
    bytes[2] === 0x03 &&
    bytes[3] === 0x04;

  if (!isZip) {
    const rawText = strFromU8(bytes);
    const { normalized, toolchanges, declaredLayers } = normalizeBambuGcode(rawText);
    return {
      gcode: normalized,
      layerCount: declaredLayers,
      filamentColors: [...DEFAULT_AMS_COLORS],
      toolchanges,
      sourceEntry: "raw.gcode",
      estimatedTimeS: null,
      totalWeightG: null,
    };
  }

  const archive = unzipSync(bytes);
  const entryNames = Object.keys(archive);

  // Find plate G-code (prefer Metadata/plate_1.gcode, then any .gcode entry)
  const gcodeEntry =
    entryNames.find((k) => /^Metadata\/plate_1\.gcode$/i.test(k)) ??
    entryNames.find((k) => /\.gcode$/i.test(k));

  if (!gcodeEntry) {
    throw new Error("Archive does not contain a .gcode plate file (Metadata/plate_1.gcode)");
  }

  const rawGcode = strFromU8(archive[gcodeEntry]);
  const { normalized, toolchanges, declaredLayers } = normalizeBambuGcode(rawGcode);

  const filamentColors = [...DEFAULT_AMS_COLORS];
  let estimatedTimeS: number | null = null;
  let totalWeightG: number | null = null;

  // Optional Metadata/project_settings.config for AMS colors
  const projEntry = entryNames.find((k) => /Metadata\/project_settings\.config$/i.test(k));
  if (projEntry) {
    try {
      const proj = JSON.parse(strFromU8(archive[projEntry])) as { filament_colour?: string[] };
      if (Array.isArray(proj.filament_colour)) {
        proj.filament_colour.forEach((hex, idx) => {
          if (typeof hex === "string" && /^#[0-9a-fA-F]{6}/.test(hex)) {
            filamentColors[idx] = hex.slice(0, 7);
          }
        });
      }
    } catch {
      // ignore malformed settings
    }
  }

  // Optional Metadata/slice_info.config XML for filament colors, time, weight
  const sliceInfoEntry = entryNames.find((k) => /Metadata\/slice_info\.config$/i.test(k));
  if (sliceInfoEntry) {
    try {
      const xml = strFromU8(archive[sliceInfoEntry]);
      const predMatch = /key="prediction"\s+value="(\d+)"/i.exec(xml);
      if (predMatch) estimatedTimeS = parseInt(predMatch[1], 10);
      const weightMatch = /key="weight"\s+value="([\d.]+)"/i.exec(xml);
      if (weightMatch) totalWeightG = parseFloat(weightMatch[1]);

      const filRegex = /<filament[^>]*\bid="(\d+)"[^>]*\bcolor="(#[0-9a-fA-F]{6})/gi;
      let m: RegExpExecArray | null;
      while ((m = filRegex.exec(xml)) !== null) {
        const slotIdx = Math.max(0, parseInt(m[1], 10) - 1);
        filamentColors[slotIdx] = m[2];
      }
    } catch {
      // ignore XML errors
    }
  }

  return {
    gcode: normalized,
    layerCount: declaredLayers,
    filamentColors,
    toolchanges,
    sourceEntry: gcodeEntry,
    estimatedTimeS,
    totalWeightG,
  };
}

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

export interface ExtractGcodeOptions {
  /** Override maximum total decompressed bytes (default: 40 MiB). */
  maxUncompressedBytes?: number;
}

export const MAX_GCODE_DECOMPRESSED_BYTES = 32 * 1024 * 1024;
export const MAX_CONFIG_ENTRY_BYTES = 4 * 1024 * 1024;
export const MAX_ARCHIVE_UNCOMPRESSED_BYTES = 40 * 1024 * 1024;
export const MAX_AMS_SLOT_INDEX = 15;
const MAX_MATCHED_ARCHIVE_ENTRIES = 64;

const DEFAULT_AMS_COLORS = ["#F4D03F", "#F8F9FA", "#DC2626", "#1F2937"];

function setFilamentColorSlot(filamentColors: string[], slotIdx: number, hexColor: string): void {
  if (!Number.isInteger(slotIdx) || slotIdx < 0 || slotIdx > MAX_AMS_SLOT_INDEX) {
    return;
  }
  while (filamentColors.length <= slotIdx) {
    filamentColors.push(DEFAULT_AMS_COLORS[filamentColors.length % DEFAULT_AMS_COLORS.length]);
  }
  filamentColors[slotIdx] = hexColor;
}

function decodeValidUtf8Text(bytes: Uint8Array): string {
  for (let i = 0; i < bytes.byteLength; i++) {
    const b = bytes[i];
    if (b === 0x00 || (b < 0x20 && b !== 0x09 && b !== 0x0a && b !== 0x0d) || b === 0x7f) {
      throw new Error("Payload appears to be binary data, not valid G-code or .gcode.3mf archive");
    }
  }
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    throw new Error("Payload is not valid UTF-8 G-code text or a .gcode.3mf ZIP archive");
  }
}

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
export function extractGcodeFromArchive(
  buffer: ArrayBuffer,
  options?: ExtractGcodeOptions
): ExtractedGcodePlate {
  const bytes = new Uint8Array(buffer);
  if (bytes.byteLength === 0) {
    throw new Error("Empty G-code or .gcode.3mf buffer");
  }

  const maxTotalBytes =
    typeof options?.maxUncompressedBytes === "number" &&
    Number.isFinite(options.maxUncompressedBytes) &&
    options.maxUncompressedBytes > 0
      ? options.maxUncompressedBytes
      : MAX_ARCHIVE_UNCOMPRESSED_BYTES;
  const maxGcodeBytes = Math.min(MAX_GCODE_DECOMPRESSED_BYTES, maxTotalBytes);
  const maxConfigBytes = Math.min(MAX_CONFIG_ENTRY_BYTES, maxTotalBytes);

  // Check ZIP magic header `PK\x03\x04`
  const isZip =
    bytes.byteLength >= 4 &&
    bytes[0] === 0x50 &&
    bytes[1] === 0x4b &&
    bytes[2] === 0x03 &&
    bytes[3] === 0x04;

  if (!isZip) {
    if (bytes.byteLength > maxGcodeBytes) {
      throw new Error(
        `Raw G-code payload (${bytes.byteLength} bytes) exceeds safe limit (${maxGcodeBytes} bytes)`
      );
    }
    const rawText = decodeValidUtf8Text(bytes);
    if (rawText.trim().length === 0) {
      throw new Error("G-code payload is empty");
    }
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

  let declaredTotalBytes = 0;
  let matchedEntries = 0;

  const archive = unzipSync(bytes, {
    filter: (file) => {
      if (!file.name || file.name.endsWith("/") || file.name.includes("..")) {
        return false;
      }
      const isGcode = /\.gcode$/i.test(file.name);
      const isProjectSettings = /(?:^|\/)Metadata\/project_settings\.config$/i.test(file.name);
      const isSliceInfo = /(?:^|\/)Metadata\/slice_info\.config$/i.test(file.name);
      if (!isGcode && !isProjectSettings && !isSliceInfo) {
        return false;
      }

      matchedEntries += 1;
      if (matchedEntries > MAX_MATCHED_ARCHIVE_ENTRIES) {
        throw new Error(
          `Archive exceeds maximum allowed G-code/config entries (${MAX_MATCHED_ARCHIVE_ENTRIES})`
        );
      }

      // Guard both deflated (originalSize) and stored (size) entries before allocation
      const entryBytes = Math.max(file.originalSize, file.size);
      const entryLimit = isGcode ? maxGcodeBytes : maxConfigBytes;
      if (entryBytes > entryLimit) {
        throw new Error(
          `Archive entry "${file.name}" (${entryBytes} bytes) exceeds safe decompression limit (${entryLimit} bytes)`
        );
      }
      declaredTotalBytes += entryBytes;
      if (declaredTotalBytes > maxTotalBytes) {
        throw new Error(
          `Archive uncompressed size (${declaredTotalBytes} bytes) exceeds safe limit (${maxTotalBytes} bytes)`
        );
      }
      return true;
    },
  });

  const entryNames = Object.keys(archive);
  let actualTotalBytes = 0;
  for (const name of entryNames) {
    actualTotalBytes += archive[name].byteLength;
    if (actualTotalBytes > maxTotalBytes) {
      throw new Error(
        `Archive decompressed payload (${actualTotalBytes} bytes) exceeds safe limit (${maxTotalBytes} bytes)`
      );
    }
  }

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
  const projEntry = entryNames.find((k) => /(?:^|\/)Metadata\/project_settings\.config$/i.test(k));
  if (projEntry) {
    try {
      const proj = JSON.parse(strFromU8(archive[projEntry])) as { filament_colour?: string[] };
      if (Array.isArray(proj.filament_colour)) {
        const limit = Math.min(proj.filament_colour.length, MAX_AMS_SLOT_INDEX + 1);
        for (let idx = 0; idx < limit; idx++) {
          const hex = proj.filament_colour[idx];
          if (typeof hex === "string" && /^#[0-9a-fA-F]{6}/.test(hex)) {
            setFilamentColorSlot(filamentColors, idx, hex.slice(0, 7));
          }
        }
      }
    } catch {
      // ignore malformed settings
    }
  }

  // Optional Metadata/slice_info.config XML for filament colors, time, weight
  const sliceInfoEntry = entryNames.find((k) => /(?:^|\/)Metadata\/slice_info\.config$/i.test(k));
  if (sliceInfoEntry) {
    try {
      const xml = strFromU8(archive[sliceInfoEntry]);
      const predMatch = /key=["']prediction["']\s+value=["'](\d+)["']/i.exec(xml);
      if (predMatch) {
        const parsed = parseInt(predMatch[1], 10);
        if (Number.isFinite(parsed) && parsed >= 0) estimatedTimeS = parsed;
      }
      const weightMatch = /key=["']weight["']\s+value=["']([\d.]+)["']/i.exec(xml);
      if (weightMatch) {
        const parsed = parseFloat(weightMatch[1]);
        if (Number.isFinite(parsed) && parsed >= 0) totalWeightG = parsed;
      }

      const filTagRegex = /<filament\b([^>]*)>/gi;
      let tagMatch: RegExpExecArray | null;
      while ((tagMatch = filTagRegex.exec(xml)) !== null) {
        const attrs = tagMatch[1];
        const idMatch = /\bid=["'](\d+)["']/i.exec(attrs);
        const colorMatch = /\bcolor=["'](#[0-9a-fA-F]{6})[0-9a-fA-F]{0,2}["']/i.exec(attrs);
        if (!idMatch || !colorMatch) continue;
        const parsedId = parseInt(idMatch[1], 10);
        if (!Number.isInteger(parsedId) || parsedId < 1) continue;
        const slotIdx = parsedId - 1;
        if (slotIdx > MAX_AMS_SLOT_INDEX) continue;
        setFilamentColorSlot(filamentColors, slotIdx, colorMatch[1]);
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

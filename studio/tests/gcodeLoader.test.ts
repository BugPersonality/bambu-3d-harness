import test from "node:test";
import assert from "node:assert/strict";
import { zipSync, strToU8 } from "fflate";
import {
  extractGcodeFromArchive,
  MAX_AMS_SLOT_INDEX,
  normalizeBambuGcode,
} from "../src/lib/gcodeLoader.ts";

function toArrayBuffer(u8: Uint8Array): ArrayBuffer {
  return u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
}

test("normalizeBambuGcode converts M620 S0..S7 toolchanges and preserves S255/out-of-range commands", () => {
  const raw = [
    "; total layer number: 12",
    "G90",
    "M620 S0A",
    "G1 X10 Y10 E1.0",
    "M620 S7",
    "G1 X20 Y20 E2.0",
    "m620 s3b",
    "M620 S255", // Bambu park/unload — must NOT become T255
    "M620 S8A", // Outside real AMS slots 0..7 — must NOT become T8
    "; total layer number: 24",
  ].join("\r\n");

  const res = normalizeBambuGcode(raw);
  assert.equal(res.toolchanges, 3);
  assert.equal(res.declaredLayers, 24);
  assert.match(res.normalized, /^T0 ; normalized from M620 S0A$/m);
  assert.match(res.normalized, /^T7 ; normalized from M620 S7$/m);
  assert.match(res.normalized, /^T3 ; normalized from m620 s3b$/m);
  assert.match(res.normalized, /^M620 S255$/m);
  assert.match(res.normalized, /^M620 S8A$/m);
  assert.doesNotMatch(res.normalized, /^T255\b/m);
  assert.doesNotMatch(res.normalized, /^T8\b/m);
});

test("extractGcodeFromArchive parses valid .gcode.3mf with settings, slice_info, and raw .gcode fallback", () => {
  const gcode = [
    "; total layer number: 5",
    "M620 S0A",
    "G1 Z0.2 F1200",
    "M620 S1A",
    "G1 X50 Y50 E1.2",
  ].join("\n");

  const projSettings = JSON.stringify({
    filament_colour: ["#111111", "#222222", "#333333", "#444444"],
  });

  const sliceXml = `<?xml version="1.0" encoding="UTF-8"?>
<config>
  <plate>
    <metadata key="prediction" value="1845"/>
    <metadata key="weight" value="32.75"/>
    <filament id="1" type="PLA" color="#F4D03F" />
    <filament color="#DC2626FF" type="PLA" id="3" />
  </plate>
</config>`;

  const zipped = zipSync({
    "Metadata/plate_1.gcode": strToU8(gcode),
    "Metadata/project_settings.config": strToU8(projSettings),
    "Metadata/slice_info.config": strToU8(sliceXml),
    "3D/3dmodel.model": strToU8("<model />"), // Ignored by filter
  });

  const plate = extractGcodeFromArchive(toArrayBuffer(zipped));
  assert.equal(plate.sourceEntry, "Metadata/plate_1.gcode");
  assert.equal(plate.layerCount, 5);
  assert.equal(plate.toolchanges, 2);
  assert.equal(plate.estimatedTimeS, 1845);
  assert.equal(plate.totalWeightG, 32.75);
  assert.equal(plate.filamentColors[0], "#F4D03F");
  assert.equal(plate.filamentColors[1], "#222222");
  assert.equal(plate.filamentColors[2], "#DC2626"); // color-before-id variant + 8-digit hex trimmed
  assert.equal(plate.filamentColors[3], "#444444");

  // Fallback to non-plate_1 .gcode entry
  const altZip = zipSync({ "custom/print.gcode": strToU8("; total layer number: 2\nG1 X1 Y1 E0.1\n") });
  const altPlate = extractGcodeFromArchive(toArrayBuffer(altZip));
  assert.equal(altPlate.sourceEntry, "custom/print.gcode");
  assert.equal(altPlate.layerCount, 2);

  // Valid raw UTF-8 .gcode text (non-ZIP)
  const rawPlate = extractGcodeFromArchive(toArrayBuffer(strToU8(gcode)));
  assert.equal(rawPlate.sourceEntry, "raw.gcode");
  assert.equal(rawPlate.layerCount, 5);
  assert.equal(rawPlate.toolchanges, 2);
});

test("extractGcodeFromArchive rejects missing .gcode, corrupt ZIP, empty buffers, and binary non-ZIP payloads", () => {
  // 1. Valid ZIP missing any .gcode entry
  const noGcodeZip = zipSync({
    "Metadata/slice_info.config": strToU8("<config />"),
    "3D/3dmodel.model": strToU8("<model />"),
  });
  assert.throws(
    () => extractGcodeFromArchive(toArrayBuffer(noGcodeZip)),
    /does not contain a \.gcode/i
  );

  // 2. Corrupt/truncated ZIP with PK\x03\x04 magic
  const corruptZip = new Uint8Array([0x50, 0x4b, 0x03, 0x04, 0x14, 0x00, 0xff, 0xff]);
  assert.throws(() => extractGcodeFromArchive(toArrayBuffer(corruptZip)));

  // 3. Empty 0-byte buffer and whitespace-only buffer
  assert.throws(() => extractGcodeFromArchive(new ArrayBuffer(0)), /empty/i);
  assert.throws(() => extractGcodeFromArchive(toArrayBuffer(strToU8("   \n\t  "))), /empty/i);

  // 4. PNG binary payload (must NOT return fake "raw.gcode" with layerCount=0)
  const pngBytes = new Uint8Array([
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a,
    0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
  ]);
  assert.throws(() => extractGcodeFromArchive(toArrayBuffer(pngBytes)), /binary|UTF-8/i);

  // 5. NUL-containing binary payload
  const nulBytes = new Uint8Array([0x47, 0x31, 0x20, 0x00, 0x58, 0x31]);
  assert.throws(() => extractGcodeFromArchive(toArrayBuffer(nulBytes)), /binary/i);

  // 6. Invalid UTF-8 bytes without NUL
  const invalidUtf8 = new Uint8Array([0xff, 0xfe, 0x80, 0x81]);
  assert.throws(() => extractGcodeFromArchive(toArrayBuffer(invalidUtf8)), /UTF-8/i);
});

test("extractGcodeFromArchive enforces decompression size caps (ZIP bomb protection) and skips unrelated files", () => {
  // 1. Deflated ZIP exceeding configured maxUncompressedBytes is rejected before decompression
  const bigGcode = new Uint8Array(64 * 1024).fill(0x20); // 64 KiB highly compressible spaces
  bigGcode.set(strToU8("G1 X1 Y1\n"), 0);
  const bombZip = zipSync({ "Metadata/plate_1.gcode": bigGcode }, { level: 9 });
  assert.ok(bombZip.byteLength < 2048, "Expected high compression ratio for test payload");

  assert.throws(
    () => extractGcodeFromArchive(toArrayBuffer(bombZip), { maxUncompressedBytes: 16 * 1024 }),
    /exceeds safe/i
  );

  // 2. Stored (level 0) entry exceeding limit is also rejected
  const storedZip = zipSync({ "Metadata/plate_1.gcode": bigGcode }, { level: 0 });
  assert.throws(
    () => extractGcodeFromArchive(toArrayBuffer(storedZip), { maxUncompressedBytes: 16 * 1024 }),
    /exceeds safe/i
  );

  // 3. Unrelated huge entry (3D/3dmodel.model) is filtered out so valid G-code still extracts
  const hugeModel = new Uint8Array(128 * 1024).fill(0x41);
  const filteredZip = zipSync({
    "3D/3dmodel.model": hugeModel,
    "Metadata/plate_1.gcode": strToU8("; total layer number: 3\nG1 X10 Y10 E0.5\n"),
  });
  const ok = extractGcodeFromArchive(toArrayBuffer(filteredZip), {
    maxUncompressedBytes: 16 * 1024,
  });
  assert.equal(ok.layerCount, 3);
  assert.equal(ok.sourceEntry, "Metadata/plate_1.gcode");
});

test("extractGcodeFromArchive handles malformed configs, attribute-order variants, and caps slotIdx to 0..15", () => {
  // 1. Malformed JSON & XML degrade cleanly without throwing
  const malformedZip = zipSync({
    "Metadata/plate_1.gcode": strToU8("; total layer number: 1\nG1 X1 Y1 E0.1\n"),
    "Metadata/project_settings.config": strToU8("{not valid json"),
    "Metadata/slice_info.config": strToU8("<config><broken"),
  });
  const degraded = extractGcodeFromArchive(toArrayBuffer(malformedZip));
  assert.equal(degraded.layerCount, 1);
  assert.equal(degraded.estimatedTimeS, null);
  assert.equal(degraded.totalWeightG, null);
  assert.equal(degraded.filamentColors.length, 4);

  // 2. Attribute-order variants + out-of-range slot IDs capped strictly to 0..15 with no sparse holes
  const variantXml = `<?xml version="1.0" encoding="UTF-8"?>
<config>
  <plate>
    <filament color="#AA11BB" id="1" />
    <filament id="2" color="#22CC33" />
    <filament color='#4455DD' id='6' />
    <filament id="0" color="#FFFFFF" />
    <filament id="17" color="#000000" />
    <filament id="9999999" color="#123456" />
  </plate>
</config>`;

  const oversizedSettings = JSON.stringify({
    filament_colour: Array.from({ length: 40 }, () => "#ABCDEF"),
  });

  const variantZip = zipSync({
    "Metadata/plate_1.gcode": strToU8("G1 X5 Y5 E0.2\n"),
    "Metadata/project_settings.config": strToU8(oversizedSettings),
    "Metadata/slice_info.config": strToU8(variantXml),
  });
  const res = extractGcodeFromArchive(toArrayBuffer(variantZip));
  assert.ok(res.filamentColors.length <= MAX_AMS_SLOT_INDEX + 1);
  assert.equal(res.filamentColors[0], "#AA11BB");
  assert.equal(res.filamentColors[1], "#22CC33");
  assert.equal(res.filamentColors[5], "#4455DD");
  // Ensure array is dense (no undefined holes)
  for (let i = 0; i < res.filamentColors.length; i++) {
    assert.equal(typeof res.filamentColors[i], "string");
    assert.match(res.filamentColors[i], /^#[0-9a-fA-F]{6}$/);
  }
});

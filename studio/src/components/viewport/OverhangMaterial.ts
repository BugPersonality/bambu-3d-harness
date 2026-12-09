import * as THREE from "three";
import type { CalibrationProfile } from "../../types/studio";
import { BED_FOOTPRINT_Y_MAX_MM, resolveOverhangThresholdsDeg } from "../../lib/coords";

export interface OverhangMaterialParams {
  materialId: "pla_basic" | "petg_cf";
  calibration?: Partial<CalibrationProfile> | null;
  safeDeg?: number;
  warnMaxDeg?: number;
  baseColorHex?: string;
  bedBandMm?: number;
  clippingPlanes?: THREE.Plane[];
}

const VERTEX_SHADER = /* glsl */ `
#include <common>
#include <clipping_planes_pars_vertex>

varying vec3 vWorldPos;
varying vec3 vWorldNormal;

void main() {
  vec4 worldPosition = modelMatrix * vec4(position, 1.0);
  vWorldPos = worldPosition.xyz;
  vWorldNormal = normalize(mat3(modelMatrix) * normal);

  vec4 mvPosition = viewMatrix * worldPosition;
  gl_Position = projectionMatrix * mvPosition;
  #include <clipping_planes_vertex>
}
`;

const FRAGMENT_SHADER = /* glsl */ `
#include <common>
#include <clipping_planes_pars_fragment>

uniform vec3 uBaseColor;
uniform vec3 uBedColor;
uniform vec3 uWarnColor;
uniform vec3 uRiskColor;
uniform float uSafeDeg;
uniform float uWarnMaxDeg;
uniform float uBedBandMm;

varying vec3 vWorldPos;
varying vec3 vWorldNormal;

void main() {
  #include <clipping_planes_fragment>

  vec3 N = normalize(gl_FrontFacing ? vWorldNormal : -vWorldNormal);
  float down = clamp(-N.y, 0.0, 1.0);
  float overhangDeg = degrees(asin(down));

  vec3 albedo = uBaseColor;
  if (vWorldPos.y <= uBedBandMm && down > 0.96) {
    // Emerald bed-contact footprint (Z <= 0.15 mm in CAD / Y <= 0.15 mm in Three.js)
    albedo = uBedColor;
  } else if (overhangDeg > uWarnMaxDeg + 0.25) {
    albedo = uRiskColor;
  } else if (overhangDeg > uSafeDeg + 0.25) {
    float t = clamp((overhangDeg - (uSafeDeg + 0.25)) / max(0.001, (uWarnMaxDeg - uSafeDeg)), 0.0, 1.0);
    albedo = mix(uWarnColor * 0.95, uWarnColor, t);
  }

  // Crisp studio 3-point + hemisphere shading for strong CAD legibility
  vec3 keyDir = normalize(vec3(0.55, 0.78, 0.48));
  vec3 fillDir = normalize(vec3(-0.65, 0.35, -0.55));
  vec3 bottomDir = normalize(vec3(0.15, -0.95, 0.25));

  float keyLight = max(dot(N, keyDir), 0.0) * 0.62;
  float fillLight = max(dot(N, fillDir), 0.0) * 0.28;
  float underLight = max(dot(N, bottomDir), 0.0) * 0.32;
  float hemi = 0.38 + 0.14 * N.y;

  vec3 color = albedo * (hemi + keyLight + fillLight + underLight);
  gl_FragColor = vec4(color, 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

export function createOverhangShaderMaterial(params: OverhangMaterialParams): THREE.ShaderMaterial {
  const resolved = resolveOverhangThresholdsDeg(params.materialId, params.calibration);
  const safeDeg =
    typeof params.safeDeg === "number" && Number.isFinite(params.safeDeg)
      ? params.safeDeg
      : resolved.safeDeg;
  const warnMaxDeg =
    typeof params.warnMaxDeg === "number" && Number.isFinite(params.warnMaxDeg)
      ? params.warnMaxDeg
      : resolved.warnMaxDeg;

  return new THREE.ShaderMaterial({
    vertexShader: VERTEX_SHADER,
    fragmentShader: FRAGMENT_SHADER,
    clipping: true,
    clippingPlanes: params.clippingPlanes ?? [],
    side: THREE.FrontSide,
    uniforms: {
      uBaseColor: { value: new THREE.Color(params.baseColorHex ?? "#94A3B8") },
      uBedColor: { value: new THREE.Color("#10B981") },
      uWarnColor: { value: new THREE.Color("#F59E0B") },
      uRiskColor: { value: new THREE.Color("#EF4444") },
      uSafeDeg: { value: safeDeg },
      uWarnMaxDeg: { value: warnMaxDeg },
      uBedBandMm: { value: params.bedBandMm ?? BED_FOOTPRINT_Y_MAX_MM },
    },
  });
}

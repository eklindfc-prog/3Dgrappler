export interface MatPanelConfig {
  tileWidth: number;
  tileLength: number;
  staggerOffset: number;
  originOffsetX: number;
  originOffsetZ: number;
  seamHalfWidth: number;
  bevelOuterWidth: number;
  bevelSlopeStrength: number;
  albedoVariance: number;
  roughnessVariance: number;
  creaseAlbedoDark: number;
  creaseAlbedoLight: number;
  creaseIndirectAo: number;
  vignetteInnerRadius: number;
  vignetteOuterRadius: number;
  vignetteFloorDark: number;
  vignetteFloorLight: number;
  vignetteInkProtect: number;
}

export const MAT_PANEL_CONFIG: MatPanelConfig = {
  tileWidth: 2.0,
  tileLength: 1.0,
  staggerOffset: 1.0,
  originOffsetX: 0.5,
  originOffsetZ: 0.5,
  seamHalfWidth: 0.0042, // ~8.4 mm recessed seam width
  bevelOuterWidth: 0.016, // ~12 mm rounded vinyl edge lip outside seam groove
  bevelSlopeStrength: 0.28,
  albedoVariance: 0.022, // ±2.2% per-tile albedo variation
  roughnessVariance: 0.022, // ±2.2% per-tile roughness variation
  creaseAlbedoDark: 0.36,
  creaseAlbedoLight: 0.28,
  creaseIndirectAo: 0.34,
  vignetteInnerRadius: 1.35,
  vignetteOuterRadius: 5.6,
  vignetteFloorDark: 0.50,
  vignetteFloorLight: 0.78,
  vignetteInkProtect: 0.32,
};

export interface MatPanelSample {
  tileCol: number;
  tileRow: number;
  distX: number;
  distZ: number;
  seamCrease: number;
  bevelXZ: [number, number];
  albedoScale: number;
  roughnessDelta: number;
}

function fract(x: number): number {
  return x - Math.floor(x);
}

function glslMod(x: number, y: number): number {
  return x - y * Math.floor(x / y);
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / Math.max(1e-8, edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Deterministic 2D tile hash (matches the GLSL matTileHash in sceneCore.ts).
 */
export function matTileHash(px: number, py: number): number {
  let x = fract(px * 0.1031);
  let y = fract(py * 0.1030);
  let z = fract(px * 0.0973);
  const d = x * (y + 33.33) + y * (z + 33.33) + z * (x + 33.33);
  x += d;
  y += d;
  z += d;
  return fract((x + y) * z);
}

/**
 * Evaluates the 2.0m x 1.0m staggered brick-bond competition mat panel tiling,
 * recessed seam crease, analytical edge bevel normal tilt, and per-tile hash
 * variation at a world-space XZ coordinate.
 */
export function evaluateMatPanelAtXZ(
  worldX: number,
  worldZ: number,
  pixelFootprintX = 0.001,
  pixelFootprintZ = 0.001,
  cfg: MatPanelConfig = MAT_PANEL_CONFIG
): MatPanelSample {
  const px = worldX + cfg.originOffsetX;
  const pz = worldZ + cfg.originOffsetZ;

  const tileRow = Math.floor(pz / cfg.tileLength);
  const rowParity = glslMod(tileRow, 2.0);
  const sx = px + rowParity * cfg.staggerOffset;
  const tileCol = Math.floor(sx / cfg.tileWidth);

  const localX = sx - tileCol * cfg.tileWidth;
  const localZ = pz - tileRow * cfg.tileLength;

  const distX = Math.min(localX, cfg.tileWidth - localX);
  const distZ = Math.min(localZ, cfg.tileLength - localZ);

  const aaX = Math.max(0.0012, pixelFootprintX * 0.85);
  const aaZ = Math.max(0.0012, pixelFootprintZ * 0.85);
  const fadeX = 1.0 - smoothstep(0.008, 0.036, pixelFootprintX);
  const fadeZ = 1.0 - smoothstep(0.008, 0.036, pixelFootprintZ);

  const grooveX = (1.0 - smoothstep(0.0014, cfg.seamHalfWidth + aaX, distX)) * (0.35 + 0.65 * fadeX);
  const grooveZ = (1.0 - smoothstep(0.0014, cfg.seamHalfWidth + aaZ, distZ)) * (0.35 + 0.65 * fadeZ);
  const seamCrease = clamp(grooveX + grooveZ - grooveX * grooveZ * 0.35, 0.0, 1.0);

  // Analytical rounded vinyl bevel lip sloping down into the recessed seam
  const bevelStart = 0.0020;
  const bevelSpan = Math.max(1e-5, cfg.bevelOuterWidth - bevelStart);
  const tx = clamp((distX - bevelStart) / bevelSpan, 0.0, 1.0);
  const tz = clamp((distZ - bevelStart) / bevelSpan, 0.0, 1.0);
  const slopeX = 4.0 * tx * (1.0 - tx) * fadeX;
  const slopeZ = 4.0 * tz * (1.0 - tz) * fadeZ;

  // Normal tilts toward the seam groove (left edge tilts -X, right edge tilts +X)
  const dirX = localX < 0.5 * cfg.tileWidth ? -1.0 : 1.0;
  const dirZ = localZ < 0.5 * cfg.tileLength ? -1.0 : 1.0;

  const bevelXZ: [number, number] = [
    dirX * slopeX * cfg.bevelSlopeStrength + 0,
    dirZ * slopeZ * cfg.bevelSlopeStrength + 0,
  ];

  const hAlbedo = matTileHash(tileCol, tileRow) * 2.0 - 1.0;
  const hRough = matTileHash(tileCol + 37.17, tileRow + 19.43) * 2.0 - 1.0;

  return {
    tileCol,
    tileRow,
    distX,
    distZ,
    seamCrease,
    bevelXZ,
    albedoScale: 1.0 + hAlbedo * cfg.albedoVariance,
    roughnessDelta: hRough * cfg.roughnessVariance,
  };
}

/**
 * Evaluates the smooth radial studio vignette centered on the active grappling zone.
 * Preserves 100% brightness inside the center grappling area and gently protects
 * printed Grappling Lab ink legibility in the outer safety zone.
 */
export function evaluateStudioVignette(
  worldX: number,
  worldZ: number,
  focusX: number,
  focusZ: number,
  isDarkTheme: boolean,
  inkMask = 0.0,
  cfg: MatPanelConfig = MAT_PANEL_CONFIG
): number {
  const focusR = Math.hypot(worldX - focusX, worldZ - focusZ);
  const vigT = smoothstep(cfg.vignetteInnerRadius, cfg.vignetteOuterRadius, focusR);
  const floorVal = isDarkTheme ? cfg.vignetteFloorDark : cfg.vignetteFloorLight;
  const rawVig = 1.0 + (floorVal - 1.0) * vigT;
  const inkProtected = rawVig + (1.0 - rawVig) * cfg.vignetteInkProtect;
  const clampedInk = clamp(inkMask, 0.0, 1.0);
  return rawVig + (inkProtected - rawVig) * clampedInk;
}

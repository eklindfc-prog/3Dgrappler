import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import * as SkeletonUtils from 'three/examples/jsm/utils/SkeletonUtils.js';
import { GL_LINK_PATH } from './brandMark';
import { Grapple3DConfig, PlayerPalette, ResolvedQuality, resolveQualityTier, THEME_SURFACES } from './config';
import { DecodedFrame, PlayerJoints } from './decoder';
import {
  createJointDeformDrivers,
  smoothAthleteJointWeights,
  updateJointDeformDrivers,
} from './jointDeformer';
import { MAT_PANEL_CONFIG } from './matShaderMath';
import { smoothAthleteGeometryNormals } from './normalSmoother';
import { SegmentMetaFile, SolvedPlayerPose } from './poseSolver';
import {
  createEnhancedSkinNormalMap,
  createProceduralFabricMaps,
  createProceduralMatVinylMaps,
  createProceduralSkinRoughnessMap,
} from './skinEnhancer';

export type MaterialSlotName =
  | 'mat_head'
  | 'mat_rashguard'
  | 'mat_shorts'
  | 'mat_arm_lower'
  | 'mat_leg_lower'
  | 'mat_skin'
  | 'mat_palm'
  | 'mat_sole';

export interface SharedTexturePack {
  lycraBump: THREE.Texture;
  lycraRough: THREE.Texture;
  ripstopBump: THREE.Texture;
  ripstopRough: THREE.Texture;
  skinNormal: THREE.Texture;
  skinRough: THREE.Texture;
  athleteNormal?: THREE.Texture;
  matVinylBump: THREE.Texture;
  matVinylRough: THREE.Texture;
  tatamiDark: THREE.Texture;
  tatamiLight: THREE.Texture;
  matLogo: THREE.Texture;
  matLogoAspect: number;
  matEmblem: THREE.Texture;
  dispose: () => void;
}

export interface LoadedGrapplerAsset {
  templateRoot: THREE.Group;
  meta: SegmentMetaFile;
  textures: SharedTexturePack;
  isGlbAthlete?: boolean;
}

const AXES_BONES = new Set(['head', 'pelvis', 'hand_L', 'hand_R', 'foot_L', 'foot_R']);
const assetCache = new Map<string, Promise<LoadedGrapplerAsset>>();
const OPP_CAP_COUNT = 12;
const FLOOR_CONTACT_COUNT = 18;

function makeFallbackTexture(r: number, g: number, b: number, isSrgb: boolean): THREE.DataTexture {
  const data = new Uint8Array([r, g, b, 255]);
  const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
  tex.flipY = false;
  if (isSrgb) tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

async function loadTextureSafe(
  loader: THREE.TextureLoader,
  url: string,
  opts: { srgb?: boolean; repeat?: number; maxAniso?: number; fallbackRgb: [number, number, number] }
): Promise<{ tex: THREE.Texture; usedFallback: boolean }> {
  try {
    const tex = await loader.loadAsync(url);
    tex.flipY = false;
    if (opts.srgb) tex.colorSpace = THREE.SRGBColorSpace;
    if (opts.repeat && opts.repeat > 1) {
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      tex.repeat.set(opts.repeat, opts.repeat);
    }
    if (opts.maxAniso) tex.anisotropy = Math.min(8, opts.maxAniso);
    tex.needsUpdate = true;
    return { tex, usedFallback: false };
  } catch (err) {
    console.warn(`[grapple3d] Missing texture ${url}, using fallback:`, err);
    return {
      tex: makeFallbackTexture(opts.fallbackRgb[0], opts.fallbackRgb[1], opts.fallbackRgb[2], !!opts.srgb),
      usedFallback: true,
    };
  }
}

function makeEmptyTransparentTex(): THREE.DataTexture {
  const tex = new THREE.DataTexture(new Uint8Array([0, 0, 0, 0]), 1, 1, THREE.RGBAFormat);
  tex.flipY = false;
  tex.needsUpdate = true;
  return tex;
}

function drawEmblemToContext(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  size: number
): void {
  const path = new Path2D(GL_LINK_PATH);
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(size / 100, size / 100);
  // White upper-left link
  ctx.fillStyle = '#F3F5F8';
  ctx.fill(path);
  // Cyan lower-right link (exact 180-degree rotation around 50, 50)
  ctx.translate(50, 50);
  ctx.rotate(Math.PI);
  ctx.translate(-50, -50);
  ctx.fillStyle = '#4FE5F2';
  ctx.fill(path);
  ctx.restore();
}

function createVectorMatEmblemTexture(maxAniso = 8): THREE.Texture {
  if (typeof document === 'undefined' || typeof Path2D === 'undefined') {
    return makeEmptyTransparentTex();
  }
  const size = 2048;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return makeEmptyTransparentTex();
  ctx.clearRect(0, 0, size, size);
  drawEmblemToContext(ctx, 0, 0, size);

  const tex = new THREE.CanvasTexture(canvas);
  tex.flipY = false;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = Math.min(8, maxAniso);
  tex.needsUpdate = true;
  return tex;
}

async function createVectorMatWordmarkTexture(
  maxAniso = 8
): Promise<{ tex: THREE.Texture; aspect: number }> {
  if (typeof document === 'undefined' || typeof Path2D === 'undefined') {
    return { tex: makeEmptyTransparentTex(), aspect: 5.5 };
  }
  if (typeof document.fonts !== 'undefined') {
    try {
      await Promise.race([
        document.fonts.load('700 220px "Plus Jakarta Sans"'),
        new Promise((resolve) => setTimeout(resolve, 600)),
      ]);
    } catch {
      // Fallback to system sans-serif if font loading is blocked
    }
  }
  const w = 2048;
  const h = 384;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) return { tex: makeEmptyTransparentTex(), aspect: 5.5 };
  ctx.clearRect(0, 0, w, h);

  ctx.font = '700 224px "Plus Jakarta Sans", system-ui, -apple-system, sans-serif';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';

  const iconSize = 370;
  const iconToTextGap = 58;
  const word1 = 'Grappling';
  const wordGap = 54;
  const word2 = 'Lab';
  const w1 = ctx.measureText(word1).width;
  const w2 = ctx.measureText(word2).width;
  const totalW = iconSize * 0.52 + iconToTextGap + w1 + wordGap + w2;
  const startX = (w - totalW) * 0.5;
  const midY = h * 0.50;

  // Offset draw so the tightly bounded emblem (x: 24..76 in 0..100) aligns flush at startX
  drawEmblemToContext(ctx, startX - iconSize * 0.24, midY - iconSize * 0.5, iconSize);

  const textX = startX + iconSize * 0.52 + iconToTextGap;
  ctx.fillStyle = '#F3F5F8';
  ctx.fillText(word1, textX, midY + 4);
  ctx.fillStyle = '#4FE5F2';
  ctx.fillText(word2, textX + w1 + wordGap, midY + 4);

  const tex = new THREE.CanvasTexture(canvas);
  tex.flipY = false;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = Math.min(8, maxAniso);
  tex.needsUpdate = true;
  return { tex, aspect: w / h };
}

async function loadSharedTextures(base: string, maxAniso = 8): Promise<SharedTexturePack> {
  const loader = new THREE.TextureLoader();
  const tDir = `${base}/textures`;
  const [tatamiDarkRes, tatamiLightRes, matLogoRes, athleteNormalRes] = await Promise.all([
    loadTextureSafe(loader, `${tDir}/tatami_dark.webp`, { srgb: true, repeat: 9, maxAniso, fallbackRgb: [31, 37, 47] }),
    loadTextureSafe(loader, `${tDir}/tatami_light.webp`, { srgb: true, repeat: 9, maxAniso, fallbackRgb: [207, 214, 224] }),
    createVectorMatWordmarkTexture(maxAniso),
    loadTextureSafe(loader, `${tDir}/athlete_normal.png`, { srgb: false, repeat: 1, maxAniso, fallbackRgb: [128, 128, 255] }),
  ]);
  const matEmblem = createVectorMatEmblemTexture(maxAniso);

  // Lightweight 256x256 procedural PBR CanvasTextures (zero external image dependencies)
  const lycraMaps = createProceduralFabricMaps('lycra', maxAniso);
  const ripstopMaps = createProceduralFabricMaps('ripstop', maxAniso);
  const skinNormal = createEnhancedSkinNormalMap(maxAniso);
  const skinRough = createProceduralSkinRoughnessMap(maxAniso);
  const matVinylMaps = createProceduralMatVinylMaps(maxAniso);

  const tatamiDark = tatamiDarkRes.tex;
  const tatamiLight = tatamiLightRes.tex;
  const matLogo = matLogoRes.tex;
  const matLogoAspect = matLogoRes.aspect;
  const athleteNormal = athleteNormalRes.tex;
  athleteNormal.wrapS = THREE.ClampToEdgeWrapping;
  athleteNormal.wrapT = THREE.ClampToEdgeWrapping;

  const all: THREE.Texture[] = [
    lycraMaps.bumpMap,
    lycraMaps.roughnessMap,
    ripstopMaps.bumpMap,
    ripstopMaps.roughnessMap,
    skinNormal,
    skinRough,
    athleteNormal,
    matVinylMaps.bumpMap,
    matVinylMaps.roughnessMap,
    tatamiDark,
    tatamiLight,
    matLogo,
    matEmblem,
  ];
  return {
    lycraBump: lycraMaps.bumpMap,
    lycraRough: lycraMaps.roughnessMap,
    ripstopBump: ripstopMaps.bumpMap,
    ripstopRough: ripstopMaps.roughnessMap,
    skinNormal,
    skinRough,
    athleteNormal,
    matVinylBump: matVinylMaps.bumpMap,
    matVinylRough: matVinylMaps.roughnessMap,
    tatamiDark,
    tatamiLight,
    matLogo,
    matLogoAspect,
    matEmblem,
    dispose() {
      for (const t of all) t.dispose();
    },
  };
}

function createStudioRoomEnvironment(renderer: THREE.WebGLRenderer): { tex: THREE.Texture; dispose: () => void } {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const roomEnv = new RoomEnvironment();
  const rt = pmrem.fromScene(roomEnv, 0.04);
  roomEnv.dispose();
  pmrem.dispose();

  return {
    tex: rt.texture,
    dispose() {
      rt.dispose();
    },
  };
}

function resolveAthleteGlbUrl(base: string): string {
  if (base === 'assets') return 'models/athlete.glb';
  if (base.endsWith('/assets')) return `${base.slice(0, -'/assets'.length)}/models/athlete.glb`;
  return `${base}/../models/athlete.glb`;
}

export function loadGrapplerAsset(assetBaseUrl = './assets'): Promise<LoadedGrapplerAsset> {
  const base = assetBaseUrl.replace(/\/+$/, '');
  const cacheKey = `${base}:athlete`;
  const existing = assetCache.get(cacheKey);
  if (existing) return existing;

  const glbUrl = resolveAthleteGlbUrl(base);

  const promise = (async () => {
    const [metaRes, gltf, textures] = await Promise.all([
      fetch(`${base}/segment_meta.json`),
      new GLTFLoader().loadAsync(glbUrl),
      loadSharedTextures(base, 8),
    ]);
    if (!metaRes.ok) throw new Error(`Failed to load ${base}/segment_meta.json (${metaRes.status})`);
    const meta = (await metaRes.json()) as SegmentMetaFile;
    // Compute position-welded smooth vertex normals + baked geometric cavity AO across seams
    smoothAthleteGeometryNormals(gltf.scene);
    // Smooth shoulder, hip, and knee skinning weights across material/UV seams with strict X-symmetry
    smoothAthleteJointWeights(gltf.scene);
    gltf.scene.userData.isGlbAthlete = true;
    return { templateRoot: gltf.scene, meta, textures, isGlbAthlete: true };
  })().catch((err) => {
    // Evict failed promise so retries can recover cleanly
    assetCache.delete(cacheKey);
    throw err;
  });

  assetCache.set(cacheKey, promise);
  return promise;
}

export interface StudioRig {
  maxAnisotropy: number;
  resolvedQuality: ResolvedQuality;
  setTextures: (textures: SharedTexturePack) => void;
  updateConfig: (cfg: Grapple3DConfig) => void;
  updateQuality: (q: ResolvedQuality) => void;
  updateFrameContact: (frame: DecodedFrame | null, center?: THREE.Vector3) => void;
  dispose: () => void;
}

export function setupStudioLighting(
  renderer: THREE.WebGLRenderer,
  scene: THREE.Scene,
  cfg: Grapple3DConfig,
  initialTextures?: SharedTexturePack | null
): StudioRig {
  let qTier = resolveQualityTier(cfg.quality);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.90;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const envRig = createStudioRoomEnvironment(renderer);
  scene.environment = envRig.tex;

  const surf = THEME_SURFACES[cfg.theme];
  scene.environmentIntensity = cfg.envIntensity;
  scene.background = new THREE.Color(surf.bg);
  scene.fog = new THREE.Fog(surf.bg, 4.4, 9.2);

  // Subtle photographic studio cyclorama dome (direct sRGB output so floor perimeter fade matches bit-for-bit)
  const domeGeo = new THREE.SphereGeometry(26, 20, 12);
  const getDomePalette = (theme: Grapple3DConfig['theme']) =>
    theme === 'dark'
      ? {
          bottom: new THREE.Vector3(0.044, 0.060, 0.094),
          horizon: new THREE.Vector3(0.0588, 0.0784, 0.1216),
          zenith: new THREE.Vector3(0.102, 0.140, 0.208),
        }
      : {
          bottom: new THREE.Vector3(0.825, 0.858, 0.902),
          horizon: new THREE.Vector3(0.8745, 0.9020, 0.9373),
          zenith: new THREE.Vector3(0.952, 0.968, 0.986),
        };
  const initDome = getDomePalette(cfg.theme);
  const domeMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    toneMapped: false,
    uniforms: {
      uBottom: { value: initDome.bottom.clone() },
      uHorizon: { value: initDome.horizon.clone() },
      uZenith: { value: initDome.zenith.clone() },
    },
    vertexShader: `
      varying vec3 vDir;
      void main() {
        vDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      varying vec3 vDir;
      uniform vec3 uBottom;
      uniform vec3 uHorizon;
      uniform vec3 uZenith;
      void main() {
        float y = clamp(vDir.y, -1.0, 1.0);
        vec3 col = y < 0.0
          ? mix(uHorizon, uBottom, smoothstep(0.0, 0.35, -y))
          : mix(uHorizon, uZenith, pow(smoothstep(0.05, 0.84, y), 0.82));
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  const domeMesh = new THREE.Mesh(domeGeo, domeMat);
  domeMesh.renderOrder = -10;
  scene.add(domeMesh);

  // Restrained cool sky / deep mat bounce hemisphere so directional 3-point contrast shines
  const hemi = new THREE.HemisphereLight('#cedeff', '#1e2634', 0.25);
  scene.add(hemi);

  // 1. Key Light: warm-neutral upper front-side directional light with tightened contact-shadow frustum
  const keyLight = new THREE.DirectionalLight('#fff3e0', cfg.keyIntensity);
  keyLight.position.set(2.5, 3.8, 3.1);
  keyLight.castShadow = true;
  const shadowRes = qTier === 'mobile' ? 1024 : 2048;
  keyLight.shadow.mapSize.set(shadowRes, shadowRes);
  keyLight.shadow.camera.near = 0.8;
  keyLight.shadow.camera.far = 9.5;
  keyLight.shadow.camera.left = -1.35;
  keyLight.shadow.camera.right = 1.35;
  keyLight.shadow.camera.top = 1.35;
  keyLight.shadow.camera.bottom = -1.35;
  keyLight.shadow.camera.updateProjectionMatrix();
  keyLight.shadow.bias = -0.00018;
  keyLight.shadow.normalBias = 0.018;
  keyLight.shadow.radius = 2.4;
  scene.add(keyLight);
  scene.add(keyLight.target);

  // 2. Fill Light: reduced cool-tinted shadow lift (~40% lower) for deeper sculpted contrast
  const fillLight = new THREE.DirectionalLight('#bcd6f6', 0.26);
  fillLight.position.set(-2.9, 1.9, 2.5);
  scene.add(fillLight);

  // 3. Rim Light: dedicated back/edge kicker carving crisp silhouette separation from the dark mat
  const rimLight = new THREE.DirectionalLight('#d4ebff', cfg.rimIntensity);
  rimLight.position.set(-2.6, 2.15, -3.2);
  scene.add(rimLight);
  scene.add(rimLight.target);

  const maxAniso = renderer.capabilities.getMaxAnisotropy();
  let sharedTex: SharedTexturePack | null = initialTextures ?? null;
  let lastTheme = cfg.theme;

  const floorContacts: THREE.Vector4[] = Array.from({ length: FLOOR_CONTACT_COUNT }, () => new THREE.Vector4(0, 5, 0, 0.01));
  const uFloorAoEnabled = { value: cfg.contactAo ? 1.0 : 0.0 };
  const uFloorThemeDark = { value: cfg.theme === 'dark' ? 1.0 : 0.0 };
  const uFloorHorizonColor = { value: initDome.horizon.clone() };
  const uFloorFocusCenter = { value: new THREE.Vector2(0, 0) };

  const emptyLogoTex = makeEmptyTransparentTex();
  const uFloorLogoTex: { value: THREE.Texture } = { value: sharedTex?.matLogo ?? emptyLogoTex };
  const uFloorLogoAspect = { value: sharedTex?.matLogoAspect ?? 5.33 };
  const uFloorEmblemTex: { value: THREE.Texture } = { value: sharedTex?.matEmblem ?? emptyLogoTex };
  const uFloorLogoEnabled = { value: sharedTex?.matLogo ? 1.0 : 0.0 };

  const matGeo = new THREE.CircleGeometry(10.5, 96);
  const initialMap = sharedTex ? (cfg.theme === 'dark' ? sharedTex.tatamiDark : sharedTex.tatamiLight) : null;
  const matMaterial = new THREE.MeshStandardMaterial({
    color: initialMap ? new THREE.Color('#ffffff') : new THREE.Color(surf.matBase),
    map: initialMap,
    bumpMap: sharedTex?.matVinylBump ?? null,
    bumpScale: 0.0032,
    roughnessMap: sharedTex?.matVinylRough ?? null,
    roughness: 0.90,
    metalness: 0.0,
    envMapIntensity: 0.15,
  });
  matMaterial.customProgramCacheKey = () => 'gl-v104-tatami-floor-panel-seams-vignette-ao';
  matMaterial.onBeforeCompile = (shader) => {
    shader.uniforms.uFloorContacts = { value: floorContacts };
    shader.uniforms.uFloorAoEnabled = uFloorAoEnabled;
    shader.uniforms.uFloorThemeDark = uFloorThemeDark;
    shader.uniforms.uFloorHorizonColor = uFloorHorizonColor;
    shader.uniforms.uFloorFocusCenter = uFloorFocusCenter;
    shader.uniforms.uFloorLogoTex = uFloorLogoTex;
    shader.uniforms.uFloorLogoAspect = uFloorLogoAspect;
    shader.uniforms.uFloorEmblemTex = uFloorEmblemTex;
    shader.uniforms.uFloorLogoEnabled = uFloorLogoEnabled;
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', `#include <common>\nvarying vec3 vFloorWorldPos;`)
      .replace('#include <begin_vertex>', `#include <begin_vertex>\nvFloorWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;`);
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        varying vec3 vFloorWorldPos;
        uniform vec4 uFloorContacts[${FLOOR_CONTACT_COUNT}];
        uniform float uFloorAoEnabled;
        uniform float uFloorThemeDark;
        uniform vec3 uFloorHorizonColor;
        uniform vec2 uFloorFocusCenter;
        uniform sampler2D uFloorLogoTex;
        uniform float uFloorLogoAspect;
        uniform sampler2D uFloorEmblemTex;
        uniform float uFloorLogoEnabled;

        float matTileHash(vec2 p) {
          vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
          p3 += dot(p3, p3.yzx + 33.33);
          return fract((p3.x + p3.y) * p3.z);
        }`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        // Restore rich dark charcoal mat surface in dark theme before compositing crisp logo/markings
        if (uFloorThemeDark > 0.5) {
          diffuseColor.rgb *= vec3(0.74, 0.76, 0.80);
        }

        // Procedural 2.0m x 1.0m staggered brick-bond competition mat panels in world-space XZ
        vec2 matCoord = vFloorWorldPos.xz + vec2(${MAT_PANEL_CONFIG.originOffsetX.toFixed(4)}, ${MAT_PANEL_CONFIG.originOffsetZ.toFixed(4)});
        float matRow = floor(matCoord.y / ${MAT_PANEL_CONFIG.tileLength.toFixed(4)});
        float matStagger = mod(matRow, 2.0) * ${MAT_PANEL_CONFIG.staggerOffset.toFixed(4)};
        float matShiftedX = matCoord.x + matStagger;
        float matCol = floor(matShiftedX / ${MAT_PANEL_CONFIG.tileWidth.toFixed(4)});
        vec2 matTileId = vec2(matCol, matRow);

        float matLocalX = matShiftedX - matCol * ${MAT_PANEL_CONFIG.tileWidth.toFixed(4)};
        float matLocalZ = matCoord.y - matRow * ${MAT_PANEL_CONFIG.tileLength.toFixed(4)};
        float matDistX = min(matLocalX, ${MAT_PANEL_CONFIG.tileWidth.toFixed(4)} - matLocalX);
        float matDistZ = min(matLocalZ, ${MAT_PANEL_CONFIG.tileLength.toFixed(4)} - matLocalZ);

        // Derivative-filtered recessed seam (~8.4mm wide) and analytical rounded bevel lip
        vec2 matFw = fwidth(vFloorWorldPos.xz);
        float matAaX = max(0.0012, matFw.x * 0.85);
        float matAaZ = max(0.0012, matFw.y * 0.85);
        float matFadeX = 1.0 - smoothstep(0.008, 0.036, matFw.x);
        float matFadeZ = 1.0 - smoothstep(0.008, 0.036, matFw.y);

        float seamGrooveX = (1.0 - smoothstep(0.0014, ${MAT_PANEL_CONFIG.seamHalfWidth.toFixed(4)} + matAaX, matDistX)) * (0.35 + 0.65 * matFadeX);
        float seamGrooveZ = (1.0 - smoothstep(0.0014, ${MAT_PANEL_CONFIG.seamHalfWidth.toFixed(4)} + matAaZ, matDistZ)) * (0.35 + 0.65 * matFadeZ);
        float seamCrease = clamp(seamGrooveX + seamGrooveZ - seamGrooveX * seamGrooveZ * 0.35, 0.0, 1.0);

        float bevelSpan = ${(MAT_PANEL_CONFIG.bevelOuterWidth - 0.002).toFixed(4)};
        float matTx = clamp((matDistX - 0.0020) / bevelSpan, 0.0, 1.0);
        float matTz = clamp((matDistZ - 0.0020) / bevelSpan, 0.0, 1.0);
        float bevelSlopeX = 4.0 * matTx * (1.0 - matTx) * matFadeX;
        float bevelSlopeZ = 4.0 * matTz * (1.0 - matTz) * matFadeZ;
        float bevelDirX = matLocalX < ${(0.5 * MAT_PANEL_CONFIG.tileWidth).toFixed(4)} ? -1.0 : 1.0;
        float bevelDirZ = matLocalZ < ${(0.5 * MAT_PANEL_CONFIG.tileLength).toFixed(4)} ? -1.0 : 1.0;
        vec2 seamBevelXZ = vec2(bevelDirX * bevelSlopeX, bevelDirZ * bevelSlopeZ) * ${MAT_PANEL_CONFIG.bevelSlopeStrength.toFixed(4)};

        // Subtle ±2.2% per-tile hash variation in albedo & roughness so adjacent vinyl panels catch light uniquely
        float tileHashAlbedo = matTileHash(matTileId) * 2.0 - 1.0;
        float tileHashRough = matTileHash(matTileId + vec2(37.17, 19.43)) * 2.0 - 1.0;
        float tileAlbedoScale = 1.0 + tileHashAlbedo * ${MAT_PANEL_CONFIG.albedoVariance.toFixed(4)};
        float tileRoughDelta = tileHashRough * ${MAT_PANEL_CONFIG.roughnessVariance.toFixed(4)};
        diffuseColor.rgb *= tileAlbedoScale;

        float arenaR = length(vFloorWorldPos.xz);
        float glInkMask = 0.0;
        // Subtle competition mat outer zone band & refined tournament rings framing the giant emblem
        float safetyBand = smoothstep(2.63, 2.71, arenaR) * (1.0 - smoothstep(3.95, 4.10, arenaR));
        vec3 safetyTint = uFloorThemeDark > 0.5 ? vec3(0.052, 0.072, 0.106) : vec3(0.56, 0.62, 0.70);
        diffuseColor.rgb = mix(diffuseColor.rgb, safetyTint * tileAlbedoScale, safetyBand * (uFloorThemeDark > 0.5 ? 0.28 : 0.20));

        float aaW = max(0.0055, fwidth(arenaR) * 1.25);
        float outerRing = 1.0 - smoothstep(0.007, 0.007 + aaW, abs(arenaR - 2.65));
        float innerRing = 1.0 - smoothstep(0.005, 0.005 + aaW, abs(arenaR - 1.62));
        float crossMask = smoothstep(0.06, 0.13, arenaR) * (1.0 - smoothstep(0.24, 0.30, arenaR));
        float crossLineX = 1.0 - smoothstep(0.004, 0.004 + aaW, abs(vFloorWorldPos.x));
        float crossLineZ = 1.0 - smoothstep(0.004, 0.004 + aaW, abs(vFloorWorldPos.z));
        float centerMark = max(crossLineX, crossLineZ) * crossMask * (1.0 - uFloorLogoEnabled);

        vec3 lineCol = uFloorThemeDark > 0.5 ? vec3(0.32, 0.42, 0.56) : vec3(0.36, 0.43, 0.54);
        float lineMix = uFloorThemeDark > 0.5
          ? clamp(outerRing * 0.24 + innerRing * 0.16 + centerMark * 0.16, 0.0, 0.30)
          : clamp(outerRing * 0.32 + innerRing * 0.20 + centerMark * 0.22, 0.0, 0.36);
        diffuseColor.rgb = mix(diffuseColor.rgb, lineCol, lineMix);

        // Supersampled vector Grappling Lab mat branding (hero-sized center emblem + bold outer wordmarks)
        if (uFloorLogoEnabled > 0.5) {
          vec2 camFwdXZ = normalize(vec2(-1.65, 1.85));
          vec2 camRightXZ = vec2(-camFwdXZ.y, camFwdXZ.x);

          // 1. Large hero center mat emblem framed cleanly inside the r=1.62m inner ring
          float embSize = 4.30;
          vec2 embUv = vec2(
            0.5 + dot(vFloorWorldPos.xz, camRightXZ) / embSize,
            0.5 - dot(vFloorWorldPos.xz, camFwdXZ) / embSize
          );
          float inEmb = step(0.0, embUv.x) * step(embUv.x, 1.0) * step(0.0, embUv.y) * step(embUv.y, 1.0);
          vec4 embS = texture2D(uFloorEmblemTex, clamp(embUv, 0.0, 1.0));
          float embMask = inEmb * embS.a;
          if (embMask > 0.005) {
            float isCyanE = smoothstep(0.08, 0.25, embS.g - embS.r);
            vec3 darkEmb = pow(max(embS.rgb, vec3(0.0)), vec3(2.2));
            vec3 lightEmb = mix(vec3(0.018, 0.030, 0.056), vec3(0.008, 0.255, 0.355), isCyanE);
            vec3 embCol = (uFloorThemeDark > 0.5 ? darkEmb : lightEmb) * mix(1.0, tileAlbedoScale, 0.45);
            float embOpacity = uFloorThemeDark > 0.5 ? 0.27 : 0.24;
            diffuseColor.rgb = mix(diffuseColor.rgb, embCol, embMask * embOpacity);
            glInkMask = max(glInkMask, embMask * 0.75);
          }

          // 2. Bold opposing wordmarks in the outer safety zone band
          float logoDist = 3.35;
          float logoW = 3.10;
          float logoH = logoW / max(1.0, uFloorLogoAspect);

          vec2 relB = vFloorWorldPos.xz - camFwdXZ * logoDist;
          vec2 uvB = vec2(0.5 + dot(relB, camRightXZ) / logoW, 0.5 - dot(relB, camFwdXZ) / logoH);
          float maskB = step(0.0, uvB.x) * step(uvB.x, 1.0) * step(0.0, uvB.y) * step(uvB.y, 1.0);
          vec4 sampB = texture2D(uFloorLogoTex, clamp(uvB, 0.0, 1.0));

          vec2 relF = vFloorWorldPos.xz + camFwdXZ * logoDist;
          vec2 uvF = vec2(0.5 + dot(relF, -camRightXZ) / logoW, 0.5 - dot(relF, -camFwdXZ) / logoH);
          float maskF = step(0.0, uvF.x) * step(uvF.x, 1.0) * step(0.0, uvF.y) * step(uvF.y, 1.0);
          vec4 sampF = texture2D(uFloorLogoTex, clamp(uvF, 0.0, 1.0));

          vec4 logoS = maskB > 0.5 ? sampB : sampF;
          float logoMask = max(maskB, maskF) * logoS.a;
          if (logoMask > 0.005) {
            float isCyan = smoothstep(0.08, 0.25, logoS.g - logoS.r);
            vec3 darkLogoCol = pow(max(logoS.rgb, vec3(0.0)), vec3(2.2));
            vec3 lightLogoCol = mix(vec3(0.018, 0.030, 0.056), vec3(0.008, 0.255, 0.355), isCyan);
            vec3 logoCol = (uFloorThemeDark > 0.5 ? darkLogoCol : lightLogoCol) * mix(1.0, tileAlbedoScale, 0.45);
            float logoOpacity = uFloorThemeDark > 0.5 ? 0.84 : 0.88;
            diffuseColor.rgb = mix(diffuseColor.rgb, logoCol, logoMask * logoOpacity);
            glInkMask = max(glInkMask, logoMask);
          }
        }

        // Smooth radial studio vignette centered on the active grappling zone
        float focusR = length(vFloorWorldPos.xz - uFloorFocusCenter);
        float vigT = smoothstep(${MAT_PANEL_CONFIG.vignetteInnerRadius.toFixed(2)}, ${MAT_PANEL_CONFIG.vignetteOuterRadius.toFixed(2)}, focusR);
        float vigFloor = uFloorThemeDark > 0.5 ? ${MAT_PANEL_CONFIG.vignetteFloorDark.toFixed(2)} : ${MAT_PANEL_CONFIG.vignetteFloorLight.toFixed(2)};
        float studioVignette = mix(1.0, vigFloor, vigT);
        studioVignette = mix(studioVignette, mix(studioVignette, 1.0, ${MAT_PANEL_CONFIG.vignetteInkProtect.toFixed(2)}), glInkMask);
        diffuseColor.rgb *= studioVignette;

        // Subtle recessed seam crease darkening passing across vinyl & printed markings like real competition mats
        float seamDarkAmt = uFloorThemeDark > 0.5 ? ${MAT_PANEL_CONFIG.creaseAlbedoDark.toFixed(2)} : ${MAT_PANEL_CONFIG.creaseAlbedoLight.toFixed(2)};
        diffuseColor.rgb *= (1.0 - seamCrease * seamDarkAmt);`
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        // Per-tile vinyl roughness variance (±2.2%) + matte recessed seam groove
        roughnessFactor = clamp(roughnessFactor + tileRoughDelta, 0.83, 0.94);
        roughnessFactor = mix(roughnessFactor, 0.95, seamCrease * 0.75);
        // Authentic subtle satin silk-screen sheen on printed mat ink without washing out dark charcoal
        roughnessFactor = mix(roughnessFactor, clamp(0.68 + tileRoughDelta * 0.65, 0.64, 0.72), glInkMask * 0.55);`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        // Analytical normal bevel along 2m x 1m panel edges so seams catch grazing rim & key light
        vec3 seamNormalOffset = (viewMatrix * vec4(seamBevelXZ.x, 0.0, seamBevelXZ.y, 0.0)).xyz;
        normal = normalize(normal + seamNormalOffset);`
      )
      .replace(
        '#include <aomap_fragment>',
        `#include <aomap_fragment>
        reflectedLight.indirectDiffuse *= (1.0 - seamCrease * ${MAT_PANEL_CONFIG.creaseIndirectAo.toFixed(2)});
        if (uFloorAoEnabled > 0.5) {
          float floorOcc = 0.0;
          for (int i = 0; i < ${FLOOR_CONTACT_COUNT}; i++) {
            vec4 c = uFloorContacts[i];
            float h = max(0.0, c.y);
            if (h < 0.42) {
              vec2 d = vFloorWorldPos.xz - c.xz;
              float r = c.w + h * 0.55;
              float dist2 = dot(d, d);
              float prox = exp(-dist2 / max(0.0025, r * r * 1.45));
              float hFade = 1.0 - smoothstep(0.02, 0.42, h);
              floorOcc += prox * hFade * 0.44;
            }
          }
          float floorAo = clamp(1.0 - floorOcc * 0.70, 0.44, 1.0);
          reflectedLight.indirectDiffuse *= floorAo;
          reflectedLight.directDiffuse *= mix(1.0, floorAo, 0.36);
        }`
      )
      .replace(
        '#include <dithering_fragment>',
        `#include <dithering_fragment>
        float edgeFade = smoothstep(5.0, 9.6, length(vFloorWorldPos.xz));
        gl_FragColor.rgb = mix(gl_FragColor.rgb, uFloorHorizonColor, edgeFade);`
      );
  };

  const matMesh = new THREE.Mesh(matGeo, matMaterial);
  matMesh.rotation.x = -Math.PI / 2;
  matMesh.receiveShadow = true;
  scene.add(matMesh);

  const applyMatTheme = (theme: Grapple3DConfig['theme']) => {
    const nextSurf = THEME_SURFACES[theme];
    const nextDome = getDomePalette(theme);
    domeMat.uniforms.uBottom.value.copy(nextDome.bottom);
    domeMat.uniforms.uHorizon.value.copy(nextDome.horizon);
    domeMat.uniforms.uZenith.value.copy(nextDome.zenith);
    uFloorThemeDark.value = theme === 'dark' ? 1.0 : 0.0;
    uFloorHorizonColor.value.copy(nextDome.horizon);
    if (sharedTex) {
      matMaterial.color.set('#ffffff');
      matMaterial.map = theme === 'dark' ? sharedTex.tatamiDark : sharedTex.tatamiLight;
      matMaterial.bumpMap = sharedTex.matVinylBump;
      matMaterial.roughnessMap = sharedTex.matVinylRough;
    } else {
      matMaterial.color.set(nextSurf.matBase);
      matMaterial.map = null;
      matMaterial.bumpMap = null;
      matMaterial.roughnessMap = null;
    }
    matMaterial.needsUpdate = true;
  };

  return {
    maxAnisotropy: maxAniso,
    get resolvedQuality() {
      return qTier;
    },
    setTextures(textures: SharedTexturePack) {
      sharedTex = textures;
      uFloorLogoTex.value = textures.matLogo;
      uFloorLogoAspect.value = textures.matLogoAspect;
      uFloorEmblemTex.value = textures.matEmblem;
      uFloorLogoEnabled.value = 1.0;
      applyMatTheme(lastTheme);
    },
    updateConfig(next: Grapple3DConfig) {
      const nextSurf = THEME_SURFACES[next.theme];
      scene.environmentIntensity = next.envIntensity;
      scene.background = new THREE.Color(nextSurf.bg);
      if (scene.fog instanceof THREE.Fog) scene.fog.color.set(nextSurf.bg);
      keyLight.intensity = next.keyIntensity;
      rimLight.intensity = next.rimIntensity;
      uFloorAoEnabled.value = next.contactAo ? 1.0 : 0.0;
      if (next.theme !== lastTheme) {
        lastTheme = next.theme;
        applyMatTheme(next.theme);
      }
    },
    updateQuality(nextQ: ResolvedQuality) {
      qTier = nextQ;
      const targetRes = nextQ === 'mobile' ? 1024 : 2048;
      if (keyLight.shadow.mapSize.x !== targetRes) {
        keyLight.shadow.mapSize.set(targetRes, targetRes);
        if (keyLight.shadow.map) {
          keyLight.shadow.map.dispose();
          keyLight.shadow.map = null;
        }
      }
      // Keep Auto (HIGH) & MOBILE shadow settings untouched; tune ULTRA bias to prevent thigh striping
      if (nextQ === 'ultra') {
        keyLight.shadow.bias = -0.00032;
        keyLight.shadow.normalBias = 0.032;
      } else {
        keyLight.shadow.bias = -0.00018;
        keyLight.shadow.normalBias = 0.018;
      }
    },
    updateFrameContact(frame: DecodedFrame | null, center?: THREE.Vector3) {
      if (center) {
        uFloorFocusCenter.value.set(center.x, center.z);
        keyLight.target.position.set(center.x, 0, center.z);
        keyLight.position.set(center.x + 2.5, 3.8, center.z + 3.1);
        keyLight.target.updateMatrixWorld();
        rimLight.target.position.set(center.x, Math.max(0.32, center.y * 0.65), center.z);
        rimLight.position.set(center.x - 2.6, 2.15, center.z - 3.2);
        rimLight.target.updateMatrixWorld();
      }
      if (!frame) {
        if (!center) uFloorFocusCenter.value.set(0, 0);
        floorContacts[0].set(0.13, 0.03, 0.02, 0.12);
        floorContacts[1].set(-0.13, 0.03, 0.02, 0.12);
        for (let i = 2; i < FLOOR_CONTACT_COUNT; i++) floorContacts[i].set(0, 5, 0, 0.01);
        return;
      }
      let idx = 0;
      for (let pi = 0; pi < 2; pi++) {
        const pl = frame[pi];
        const hipMidX = 0.5 * (pl.LeftHip.x + pl.RightHip.x);
        const hipMidY = 0.5 * (pl.LeftHip.y + pl.RightHip.y);
        const hipMidZ = 0.5 * (pl.LeftHip.z + pl.RightHip.z);
        floorContacts[idx++].set(pl.Core.x, pl.Core.y, pl.Core.z, 0.22);
        floorContacts[idx++].set(hipMidX, hipMidY, hipMidZ, 0.21);
        floorContacts[idx++].set(pl.Head.x, pl.Head.y, pl.Head.z, 0.14);
        floorContacts[idx++].set(pl.LeftElbow.x, pl.LeftElbow.y, pl.LeftElbow.z, 0.11);
        floorContacts[idx++].set(pl.RightElbow.x, pl.RightElbow.y, pl.RightElbow.z, 0.11);
        floorContacts[idx++].set(pl.LeftKnee.x, pl.LeftKnee.y, pl.LeftKnee.z, 0.13);
        floorContacts[idx++].set(pl.RightKnee.x, pl.RightKnee.y, pl.RightKnee.z, 0.13);
        floorContacts[idx++].set(pl.LeftAnkle.x, pl.LeftAnkle.y, pl.LeftAnkle.z, 0.11);
        floorContacts[idx++].set(pl.RightAnkle.x, pl.RightAnkle.y, pl.RightAnkle.z, 0.11);
      }
    },
    dispose() {
      scene.remove(domeMesh, hemi, keyLight, keyLight.target, fillLight, rimLight, rimLight.target, matMesh);
      if (keyLight.shadow.map) {
        keyLight.shadow.map.dispose();
        keyLight.shadow.map = null;
      }
      scene.environment = null;
      scene.fog = null;
      domeGeo.dispose();
      domeMat.dispose();
      envRig.dispose();
      matGeo.dispose();
      matMaterial.dispose();
      emptyLogoTex.dispose();
    },
  };
}

interface UniformBag {
  uKitMode: { value: number };
  uContactAo: { value: number };
  uLimbScale: { value: number };
  uRimIntensity: { value: number };
  uSkinColor: { value: THREE.Color };
  uHairColor: { value: THREE.Color };
  uHairFade: { value: number };
  uSleeveColor: { value: THREE.Color };
  uSpatsColor: { value: THREE.Color };
  uPanelDark: { value: THREE.Color };
  uStripeColor: { value: THREE.Color };
  uAccentColor: { value: THREE.Color };
  uOppA: { value: THREE.Vector3[] };
  uOppB: { value: THREE.Vector3[] };
  uOppR: { value: number[] };
  uSelfA: { value: THREE.Vector3[] };
  uSelfB: { value: THREE.Vector3[] };
  uSelfR: { value: number[] };
  uBoneDqR: { value: THREE.Vector4[] };
  uBoneDqD: { value: THREE.Vector4[] };
  uShoulderL: { value: THREE.Vector4 };
  uShoulderR: { value: THREE.Vector4 };
  uHipL: { value: THREE.Vector4 };
  uHipR: { value: THREE.Vector4 };
  uKneeL: { value: THREE.Vector4 };
  uKneeR: { value: THREE.Vector4 };
}

const DQS_BONE_COUNT = 17;
const _scratchColorA = new THREE.Color();
const _scratchColorB = new THREE.Color();

function kitModeToFloat(mode: Grapple3DConfig['kitStyle']): number {
  if (mode === 'long') return 1.0;
  if (mode === 'clean') return 2.0;
  return 0.0;
}

function injectSkinnedAthleteShader(
  mat: THREE.MeshPhysicalMaterial | THREE.MeshStandardMaterial,
  slot: MaterialSlotName,
  sharedUniforms: UniformBag,
  athleteNormalTex: THREE.Texture | null = null,
  neckSkinNormalTex: THREE.Texture | null = null,
  neckSkinRoughTex: THREE.Texture | null = null
): void {
  const hasBakedNormal = athleteNormalTex !== null;
  const hasNeckSkinTex = slot === 'mat_rashguard' && neckSkinNormalTex !== null && neckSkinRoughTex !== null;
  const needsAthleteUv = hasBakedNormal || hasNeckSkinTex;
  const cacheKey = `gl-v111-dqsr-psd-athlete-${slot}`;
  mat.customProgramCacheKey = () => cacheKey;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uKitMode = sharedUniforms.uKitMode;
    shader.uniforms.uContactAo = sharedUniforms.uContactAo;
    shader.uniforms.uLimbScale = sharedUniforms.uLimbScale;
    shader.uniforms.uRimIntensity = sharedUniforms.uRimIntensity;
    shader.uniforms.uSkinColor = sharedUniforms.uSkinColor;
    shader.uniforms.uHairColor = sharedUniforms.uHairColor;
    shader.uniforms.uHairFade = sharedUniforms.uHairFade;
    shader.uniforms.uSleeveColor = sharedUniforms.uSleeveColor;
    shader.uniforms.uSpatsColor = sharedUniforms.uSpatsColor;
    shader.uniforms.uPanelDark = sharedUniforms.uPanelDark;
    shader.uniforms.uStripeColor = sharedUniforms.uStripeColor;
    shader.uniforms.uAccentColor = sharedUniforms.uAccentColor;
    shader.uniforms.uOppA = sharedUniforms.uOppA;
    shader.uniforms.uOppB = sharedUniforms.uOppB;
    shader.uniforms.uOppR = sharedUniforms.uOppR;
    shader.uniforms.uSelfA = sharedUniforms.uSelfA;
    shader.uniforms.uSelfB = sharedUniforms.uSelfB;
    shader.uniforms.uSelfR = sharedUniforms.uSelfR;
    shader.uniforms.uBoneDqR = sharedUniforms.uBoneDqR;
    shader.uniforms.uBoneDqD = sharedUniforms.uBoneDqD;
    shader.uniforms.uShoulderL = sharedUniforms.uShoulderL;
    shader.uniforms.uShoulderR = sharedUniforms.uShoulderR;
    shader.uniforms.uHipL = sharedUniforms.uHipL;
    shader.uniforms.uHipR = sharedUniforms.uHipR;
    shader.uniforms.uKneeL = sharedUniforms.uKneeL;
    shader.uniforms.uKneeR = sharedUniforms.uKneeR;
    if (hasBakedNormal) {
      shader.uniforms.uAthleteNormal = { value: athleteNormalTex };
    }
    if (hasNeckSkinTex) {
      shader.uniforms.uNeckSkinNormal = { value: neckSkinNormalTex };
      shader.uniforms.uNeckSkinRough = { value: neckSkinRoughTex };
    }

    const dqsParsVertex = `#include <skinning_pars_vertex>
#ifdef USE_SKINNING
uniform vec4 uBoneDqR[${DQS_BONE_COUNT}];
uniform vec4 uBoneDqD[${DQS_BONE_COUNT}];
uniform vec4 uShoulderL;
uniform vec4 uShoulderR;
uniform vec4 uHipL;
uniform vec4 uHipR;
uniform vec4 uKneeL;
uniform vec4 uKneeR;

vec3 glQuatRotateVec(vec4 q, vec3 v) {
  return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

vec3 glDualQuatTransform(vec4 qr, vec4 qd, vec3 v) {
  vec3 r = glQuatRotateVec(qr, v);
  vec3 t = 2.0 * (qd.xyz * qr.w - qr.xyz * qd.w + cross(qr.xyz, qd.xyz));
  return r + t;
}

// X-symmetric bind-space Pose-Space Deformation (PSD) correctives for shoulders, hips, knees & elbows.
// Strictly zero at rest pose and identical across material/UV seams (depends only on welded pos/normal).
vec3 glComputeSideJointPsd(vec3 p, vec3 n, float sideSign, vec4 sh, vec4 hip, vec4 kn) {
  float sx = p.x * sideSign;
  if (sx < -0.025) return vec3(0.0);
  float sideMask = smoothstep(-0.022, 0.028, sx);
  float midLock = smoothstep(0.004, 0.036, abs(p.x));
  vec3 delta = vec3(0.0);

  // 1. SHOULDER & AXILLA (pivot at sx=0.168, y=1.460, z=0.0)
  float shAct = sh.x + sh.y + sh.z + sh.w;
  if (shAct > 0.001 && p.y > 1.25 && p.y < 1.57) {
    float shBandY = smoothstep(1.26, 1.33, p.y) * (1.0 - smoothstep(1.50, 1.56, p.y));
    float shBandX = smoothstep(0.065, 0.125, sx) * (1.0 - smoothstep(0.245, 0.305, sx));

    // Deltoid cap volume lift during overhead elevation, cross-body reach & shoulder twist
    float deltY = smoothstep(1.37, 1.43, p.y) * (1.0 - smoothstep(1.50, 1.555, p.y));
    float deltX = smoothstep(0.125, 0.175, sx) * (1.0 - smoothstep(0.235, 0.285, sx));
    float deltOut = smoothstep(0.05, 0.55, n.x * sideSign * 0.72 + n.y * 0.68);
    float deltAmt = (sh.x * 0.78 + sh.y * 0.38 + sh.w * 0.22) * deltY * deltX * deltOut;
    delta += vec3(sideSign * 0.70, 0.66, 0.08) * (0.0110 * deltAmt);

    // Axilla (armpit) fold anti-pinch cushion
    float axY = smoothstep(1.29, 1.355, p.y) * (1.0 - smoothstep(1.41, 1.465, p.y));
    float axX = smoothstep(0.095, 0.145, sx) * (1.0 - smoothstep(0.195, 0.245, sx));
    float axAmt = (sh.x * 0.58 + sh.y * 0.68 + sh.z * 0.58) * axY * axX;
    vec3 axDir = normalize(n * 0.72 + vec3(sideSign * 0.42, -0.34, 0.08));
    delta += axDir * (0.0085 * axAmt);

    // Anterior pec-deltoid bridge decompression during cross-body reach
    float antMask = smoothstep(0.025, 0.085, p.z) * shBandY * shBandX;
    delta += normalize(n * 0.65 + vec3(sideSign * 0.22, 0.14, 0.72)) * (0.0065 * sh.y * antMask);

    // Posterior rear-deltoid / scapular cushion during posterior arm extension
    float postMask = smoothstep(-0.025, -0.085, p.z) * shBandY * shBandX;
    delta += normalize(n * 0.65 + vec3(sideSign * 0.24, 0.10, -0.72)) * (0.0065 * sh.z * postMask);
  }

  // 2. HIP, INGUINAL CREASE, GLUTE & ADDUCTOR (pivot at sx=0.114, y=0.920, z=0.0)
  float hipAct = hip.x + hip.y + hip.z + hip.w;
  if (hipAct > 0.001 && p.y > 0.70 && p.y < 1.06) {
    float hipFlexPow = pow(clamp(hip.x, 0.0, 1.0), 1.15);

    // Anterior inguinal hip-crease anti-pinch (prevents deep guard/tuck abdominal folding)
    float ingY = smoothstep(0.81, 0.885, p.y) * (1.0 - smoothstep(0.955, 1.025, p.y));
    float ingX = smoothstep(0.020, 0.070, sx) * (1.0 - smoothstep(0.160, 0.215, sx));
    float ingZ = smoothstep(0.005, 0.065, p.z);
    float ingAmt = hipFlexPow * ingY * ingX * ingZ;
    delta += vec3(sideSign * 0.20 * midLock, 0.14, 0.96) * (0.0115 * ingAmt);

    // Posterior gluteal & sub-gluteal volume preservation during hip flexion & abduction
    float gluteY = smoothstep(0.75, 0.835, p.y) * (1.0 - smoothstep(0.945, 1.015, p.y));
    float gluteX = sideMask * (1.0 - smoothstep(0.165, 0.225, sx));
    float gluteZ = smoothstep(-0.015, -0.075, p.z);
    float gluteAmt = (hip.x * 0.88 + hip.y * 0.28) * gluteY * gluteX * gluteZ;
    delta += vec3(sideSign * 0.18 * midLock, -0.22, -0.95) * (0.0120 * gluteAmt);

    // Lateral trochanter / iliac-crest cushion during hip abduction (wide guard / splits)
    float latY = smoothstep(0.81, 0.88, p.y) * (1.0 - smoothstep(0.96, 1.03, p.y));
    float latX = smoothstep(0.115, 0.160, sx) * (1.0 - smoothstep(0.205, 0.245, sx));
    float latAmt = (hip.y * 0.82 + hip.x * 0.24) * latY * latX;
    delta += vec3(sideSign * 0.88, 0.26, 0.0) * (0.0075 * latAmt);

    // Medial upper-thigh / adductor crease decompression during splits & cross-midline passes
    float medY = smoothstep(0.73, 0.80, p.y) * (1.0 - smoothstep(0.885, 0.945, p.y));
    float medX = sideMask * (1.0 - smoothstep(0.078, 0.118, sx));
    float medAmt = (hip.y * 0.65 + hip.w * 0.55 + hip.x * 0.22) * medY * medX;
    delta += vec3(n.x * midLock, n.y, n.z) * (0.0058 * medAmt);

    // Posterior hip-extension bridge fill
    float extY = smoothstep(0.80, 0.88, p.y) * (1.0 - smoothstep(0.95, 1.01, p.y));
    delta += vec3(sideSign * 0.14 * midLock, 0.12, -0.96) * (0.0065 * hip.z * extY * gluteX * gluteZ);
  }

  // 3. KNEE & POPLITEAL FOSSA (pivot at sx=0.122, y=0.487, z=0.015; sloped leg centerline)
  if (kn.x > 0.001 && p.y > 0.30 && p.y < 0.68) {
    float legT = clamp((p.y - 0.10) / 0.56, 0.0, 1.0);
    float legCenterX = mix(0.178, 0.128, legT);
    float legCenterZ = mix(-0.060, 0.008, legT);
    float zRel = p.z - legCenterZ;
    float latRel = sx - legCenterX;
    float legXMask = smoothstep(0.045, 0.085, sx) * (1.0 - smoothstep(0.215, 0.265, sx));
    float kneePow = pow(clamp(kn.x, 0.0, 1.0), 1.20);

    // Anterior patella volume preservation (stops kneecap flattening at 120-150 deg bends)
    float patY = smoothstep(0.425, 0.472, p.y) * (1.0 - smoothstep(0.515, 0.565, p.y));
    float patZ = smoothstep(0.005, 0.045, zRel);
    float patAmt = kn.x * patY * patZ * legXMask;
    delta += vec3(0.0, 0.08, 0.99) * (0.0108 * patAmt);

    // Posterior popliteal fossa anti-pinch: lateral soft-tissue spreading + gentle posterior lift
    float popY = smoothstep(0.415, 0.468, p.y) * (1.0 - smoothstep(0.515, 0.565, p.y));
    float popZ = smoothstep(-0.012, -0.052, zRel);
    float popAmt = kneePow * popY * popZ * legXMask;
    float spreadDir = clamp(latRel / 0.032, -1.0, 1.0) * sideSign;
    delta += vec3(spreadDir * 0.0086, 0.0, 0.0) * popAmt;
    delta += n * (0.0044 * popAmt);

    // Distal anterior quad & upper gastrocnemius calf anatomical bulge during deep knee flexion
    float quadY = smoothstep(0.535, 0.585, p.y) * (1.0 - smoothstep(0.625, 0.675, p.y));
    float calfY = smoothstep(0.315, 0.365, p.y) * (1.0 - smoothstep(0.410, 0.455, p.y));
    delta += n * (0.0045 * kn.x * legXMask * (quadY * patZ + calfY * popZ));
  }

  // 4. ELBOW ANTECUBITAL CREASE (pivot at sx=0.275, y=1.191, z=0.0)
  if (kn.y > 0.001 && p.y > 1.12 && p.y < 1.29) {
    float elbY = smoothstep(1.13, 1.18, p.y) * (1.0 - smoothstep(1.22, 1.275, p.y));
    float elbX = smoothstep(0.205, 0.245, sx) * (1.0 - smoothstep(0.325, 0.375, sx));
    float elbAmt = pow(clamp(kn.y, 0.0, 1.0), 1.20) * elbY * elbX;
    delta += n * (0.0052 * elbAmt);
  }

  return delta * sideMask;
}

vec3 glComputeJointPsd(vec3 p, vec3 n) {
  return glComputeSideJointPsd(p, n, 1.0, uShoulderL, uHipL, uKneeL)
       + glComputeSideJointPsd(p, n, -1.0, uShoulderR, uHipR, uKneeR);
}
#endif`;

    const dqsSkinNormalVertex = `#ifdef USE_SKINNING
  vec4 dqsQr0 = uBoneDqR[int(skinIndex.x)];
  vec4 dqsQr1 = uBoneDqR[int(skinIndex.y)];
  vec4 dqsQr2 = uBoneDqR[int(skinIndex.z)];
  vec4 dqsQr3 = uBoneDqR[int(skinIndex.w)];

  vec4 dqsQd0 = uBoneDqD[int(skinIndex.x)];
  vec4 dqsQd1 = uBoneDqD[int(skinIndex.y)];
  vec4 dqsQd2 = uBoneDqD[int(skinIndex.z)];
  vec4 dqsQd3 = uBoneDqD[int(skinIndex.w)];

  // Antipodal shortest-hemisphere alignment relative to dominant-weight bone
  vec4 dqsQrRef = dqsQr0;
  float dqsMaxW = skinWeight.x;
  if (skinWeight.y > dqsMaxW) { dqsMaxW = skinWeight.y; dqsQrRef = dqsQr1; }
  if (skinWeight.z > dqsMaxW) { dqsMaxW = skinWeight.z; dqsQrRef = dqsQr2; }
  if (skinWeight.w > dqsMaxW) { dqsQrRef = dqsQr3; }
  if (dot(dqsQrRef, dqsQr0) < 0.0) { dqsQr0 = -dqsQr0; dqsQd0 = -dqsQd0; }
  if (dot(dqsQrRef, dqsQr1) < 0.0) { dqsQr1 = -dqsQr1; dqsQd1 = -dqsQd1; }
  if (dot(dqsQrRef, dqsQr2) < 0.0) { dqsQr2 = -dqsQr2; dqsQd2 = -dqsQd2; }
  if (dot(dqsQrRef, dqsQr3) < 0.0) { dqsQr3 = -dqsQr3; dqsQd3 = -dqsQd3; }

  vec4 dqsBlendQr = dqsQr0 * skinWeight.x + dqsQr1 * skinWeight.y + dqsQr2 * skinWeight.z + dqsQr3 * skinWeight.w;
  vec4 dqsBlendQd = dqsQd0 * skinWeight.x + dqsQd1 * skinWeight.y + dqsQd2 * skinWeight.z + dqsQd3 * skinWeight.w;
  float dqsNorm = length(dqsBlendQr);
  float dqsInvNorm = dqsNorm > 1e-6 ? 1.0 / dqsNorm : 1.0;
  dqsBlendQr *= dqsInvNorm;
  dqsBlendQd *= dqsInvNorm;

  objectNormal = mat3(bindMatrixInverse) * glQuatRotateVec(dqsBlendQr, mat3(bindMatrix) * objectNormal);
  #ifdef USE_TANGENT
    objectTangent = mat3(bindMatrixInverse) * glQuatRotateVec(dqsBlendQr, mat3(bindMatrix) * objectTangent);
  #endif
#endif`;

    const dqsSkinVertex = `#ifdef USE_SKINNING
  vec4 skinVertex = bindMatrix * vec4(transformed, 1.0);
  // Pure rigid Dual Quaternion Skinning (zero pivot drift, zero candy-wrapper pinching)
  vec3 dqsRigidPos = glDualQuatTransform(dqsBlendQr, dqsBlendQd, skinVertex.xyz);
  // Exact bone-length / limb-thickness residual (0.0 at rest pose & rigid bends!)
  vec3 dqsScaleDelta =
    ((boneMatX * skinVertex).xyz - glDualQuatTransform(dqsQr0, dqsQd0, skinVertex.xyz)) * skinWeight.x +
    ((boneMatY * skinVertex).xyz - glDualQuatTransform(dqsQr1, dqsQd1, skinVertex.xyz)) * skinWeight.y +
    ((boneMatZ * skinVertex).xyz - glDualQuatTransform(dqsQr2, dqsQd2, skinVertex.xyz)) * skinWeight.z +
    ((boneMatW * skinVertex).xyz - glDualQuatTransform(dqsQr3, dqsQd3, skinVertex.xyz)) * skinWeight.w;
  transformed = (bindMatrixInverse * vec4(dqsRigidPos + dqsScaleDelta, 1.0)).xyz;
#endif`;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uLimbScale;
        varying vec3 vBindPos;
        varying vec3 vBindNorm;
        varying vec3 vWorldPosAO;
        varying vec3 vWorldNormAO;
        ${needsAthleteUv ? 'varying vec2 vAthleteUv;' : ''}`
      )
      .replace('#include <skinning_pars_vertex>', dqsParsVertex)
      .replace(
        '#include <beginnormal_vertex>',
        `#include <beginnormal_vertex>
        #ifdef USE_SKINNING
          vec3 glPsdOffset = glComputeJointPsd(position, normalize(objectNormal));
          objectNormal = normalize(objectNormal + glPsdOffset * 5.8);
        #endif`
      )
      .replace('#include <skinnormal_vertex>', dqsSkinNormalVertex)
      .replace('#include <skinning_vertex>', dqsSkinVertex)
      .replace(
        '#include <defaultnormal_vertex>',
        `#include <defaultnormal_vertex>
        vWorldNormAO = normalize(mat3(modelMatrix) * objectNormal);`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vBindPos = position;
        vBindNorm = normalize(normal);
        #ifdef USE_SKINNING
          transformed += glPsdOffset;
        #endif
        ${needsAthleteUv ? 'vAthleteUv = uv;' : ''}`
      )
      .replace(
        '#include <project_vertex>',
        `#include <project_vertex>
        vWorldPosAO = (modelMatrix * vec4(transformed, 1.0)).xyz;`
      );

    const headHairHelper =
      slot === 'mat_head'
        ? `
      // Calibrated to athlete.glb head bounds: x[-0.098..0.098], y[1.586..1.822], z[-0.060..0.177].
      // Ear pinna sits at |x|>0.081, y[1.652..1.709], z[0.018..0.056].
      // Returns vec3(hairMask, hairDensity, strandTex). 100% X-symmetric.
      vec3 evalAthleticHair(vec3 bp, float fadeAmt) {
        float hx = abs(bp.x);
        float hy = bp.y;
        float hz = bp.z;
        float frontT = smoothstep(-0.042, 0.125, hz);
        float baseY = mix(1.638, 1.754, frontT);
        // Tapered short sideburn in front of the ear
        float sideburnDip = 0.022 * exp(-0.5 * pow((hz - 0.074) / 0.015, 2.0)) * smoothstep(0.048, 0.072, hx);
        // Clean athletic arch above the ear pinna (clears y=1.709 with margin)
        float earArch = 0.030 * exp(-0.5 * pow((hz - 0.036) / 0.021, 2.0)) * smoothstep(0.045, 0.068, hx);
        // Subtle natural athletic temple corner recession on forehead
        float templeCorner = 0.009 * exp(-0.5 * pow((hx - 0.054) / 0.015, 2.0)) * smoothstep(0.078, 0.118, hz);
        // High-fade variation (Blue: classic crop 0.0; Red: tighter high-fade ~0.48)
        float sideBackWeight = 1.0 - smoothstep(0.064, 0.114, hz);
        float fadeLift = fadeAmt * 0.026 * sideBackWeight;
        float hairLineY = baseY - sideburnDip + earArch + templeCorner + fadeLift;

        float dHair = hy - hairLineY;
        float aa = max(0.0012, fwidth(dHair) * 1.15);
        float feather = mix(0.0055, mix(0.012, 0.026, fadeAmt), sideBackWeight);
        // Explicit lateral ear pinna guard so zero hair bleeds onto the ears
        float earPinnaGuard = smoothstep(0.076, 0.083, hx)
                            * smoothstep(1.722, 1.710, hy)
                            * smoothstep(0.008, 0.020, hz)
                            * smoothstep(0.066, 0.054, hz);
        float rawMask = smoothstep(-aa, feather + aa, dHair)
                      * (1.0 - earPinnaGuard)
                      * smoothstep(1.618, 1.636, hy);
        // Clipper-fade density gradient: fuller on crown, tapered buzz along lower sides/nape
        float fadeBand = mix(0.014, 0.034 + fadeAmt * 0.026, sideBackWeight);
        float density = rawMask * mix(0.68, 1.0, smoothstep(0.0, fadeBand, max(0.0, dHair)));

        // Seamless X-symmetric multi-frequency short cropped hair strand texture
        float s1 = sin(hx * 310.0 + (hz - 0.045) * 95.0 + hy * 55.0);
        float s2 = sin(hx * 540.0 - (hz - 0.045) * 210.0 + hy * 120.0);
        float s3 = cos(hy * 420.0 + (hz - 0.045) * 340.0 + hx * 140.0);
        float strandTex = clamp(0.5 + 0.28 * s1 + 0.14 * s2 + 0.08 * s3, 0.0, 1.0);
        return vec3(rawMask, density, strandTex);
      }`
        : '';

    const commonFrag = `#include <common>
      varying vec3 vBindPos;
      varying vec3 vBindNorm;
      varying vec3 vWorldPosAO;
      varying vec3 vWorldNormAO;
      ${needsAthleteUv ? 'varying vec2 vAthleteUv;' : ''}
      ${hasBakedNormal ? 'uniform sampler2D uAthleteNormal;' : ''}
      ${hasNeckSkinTex ? 'uniform sampler2D uNeckSkinNormal;\n      uniform sampler2D uNeckSkinRough;' : ''}
      uniform float uKitMode;
      uniform float uContactAo;
      uniform float uLimbScale;
      uniform float uRimIntensity;
      uniform vec3 uSkinColor;
      uniform vec3 uHairColor;
      uniform float uHairFade;
      uniform vec3 uSleeveColor;
      uniform vec3 uSpatsColor;
      uniform vec3 uPanelDark;
      uniform vec3 uStripeColor;
      uniform vec3 uAccentColor;
      uniform vec3 uOppA[${OPP_CAP_COUNT}];
      uniform vec3 uOppB[${OPP_CAP_COUNT}];
      uniform float uOppR[${OPP_CAP_COUNT}];
      uniform vec3 uSelfA[2];
      uniform vec3 uSelfB[2];
      uniform float uSelfR[2];
      ${headHairHelper}

      float evalCapOcc(vec3 p, vec3 n, vec3 a, vec3 b, float rad, float strength) {
        if (rad <= 0.001) return 0.0;
        vec3 ba = b - a;
        float b2 = dot(ba, ba);
        float h = b2 > 1e-6 ? clamp(dot(p - a, ba) / b2, 0.0, 1.0) : 0.0;
        vec3 closest = a + ba * h;
        vec3 toCap = closest - p;
        float d = length(toCap);
        float surfDist = max(0.0, d - rad);
        if (surfDist >= 0.175) return 0.0;
        float facing = d > 1e-4 ? clamp(dot(n, toCap / d) * 0.54 + 0.46, 0.0, 1.0) : 0.90;
        // Sharpened two-scale contact falloff: deep compressed crevice (<0.058m) + crisp proximity (<0.175m)
        float contact = 1.0 - smoothstep(0.0, 0.058, surfDist);
        float nearProx = 1.0 - smoothstep(0.0, 0.175, surfDist);
        return (contact * contact * 0.96 + nearProx * nearProx * 0.42) * facing * strength;
      }

      float computeDualCapsuleAo(vec3 p, vec3 n, vec3 bp) {
        float occ = 0.0;
        for (int i = 0; i < ${OPP_CAP_COUNT}; i++) {
          occ += evalCapOcc(p, n, uOppA[i], uOppB[i], uOppR[i], 0.96);
        }
        float isArmExt = smoothstep(0.22, 0.26, abs(bp.x)) * smoothstep(0.70, 0.85, bp.y);
        float isLegExt = smoothstep(0.62, 0.52, bp.y);
        float extMask = max(isArmExt, isLegExt);
        if (extMask > 0.01) {
          occ += evalCapOcc(p, n, uSelfA[0], uSelfB[0], uSelfR[0], 0.50 * extMask);
          occ += evalCapOcc(p, n, uSelfA[1], uSelfB[1], uSelfR[1], 0.42 * extMask);
        }
        float gProx = 1.0 - smoothstep(0.0, 0.24, p.y);
        float downFace = clamp(-n.y * 0.75 + 0.25, 0.0, 1.0);
        occ += gProx * downFace * 0.40;
        return clamp(1.0 - occ * 0.95, 0.14, 1.0);
      }`;

    let colorChunk = '#include <color_fragment>';
    let roughnessChunk = '#include <roughnessmap_fragment>';

    if (slot === 'mat_head') {
      colorChunk = `#include <color_fragment>
        // Sculpted athletic head (no painted eyes/brows) + short cropped athletic hair cap
        vec3 bnHead = normalize(vBindNorm);
        float hx = abs(vBindPos.x);
        float hy = vBindPos.y;
        float hz = vBindPos.z;
        vec3 hairEval = evalAthleticHair(vBindPos, uHairFade);
        float hairMask = hairEval.x;
        float hairDensity = hairEval.y;
        float hairStrand = hairEval.z;

        // Subtle natural facial skin tonal warmth (cheeks, nose bridge, ear pinna, natural lips)
        float cheekWarm = exp(-0.5 * pow((hx - 0.046) / 0.022, 2.0))
                        * exp(-0.5 * pow((hy - 1.676) / 0.022, 2.0))
                        * smoothstep(0.095, 0.135, hz);
        float noseWarm = exp(-0.5 * pow(hx / 0.016, 2.0))
                       * smoothstep(1.648, 1.664, hy) * smoothstep(1.714, 1.692, hy)
                       * smoothstep(0.140, 0.165, hz);
        float earWarm = smoothstep(0.078, 0.089, hx)
                      * smoothstep(1.646, 1.664, hy) * smoothstep(1.718, 1.702, hy)
                      * smoothstep(0.012, 0.026, hz) * smoothstep(0.062, 0.048, hz);
        float lipZone = exp(-0.5 * pow(hx / 0.024, 2.0))
                      * exp(-0.5 * pow((hy - 1.634) / 0.0075, 2.0))
                      * smoothstep(0.142, 0.158, hz);

        // Gentle sculpted shadow depth complementing baked vertex cavity AO
        float browShade = exp(-0.5 * pow((hx - 0.031) / 0.018, 2.0))
                        * exp(-0.5 * pow((hy - 1.706) / 0.012, 2.0))
                        * smoothstep(0.120, 0.145, hz)
                        * smoothstep(0.22, -0.35, bnHead.y);
        float underNoseShade = exp(-0.5 * pow(hx / 0.020, 2.0))
                             * exp(-0.5 * pow((hy - 1.651) / 0.008, 2.0))
                             * smoothstep(0.138, 0.160, hz)
                             * smoothstep(0.15, -0.45, bnHead.y);
        float subJawShade = smoothstep(1.636, 1.592, hy)
                          * smoothstep(0.16, -0.55, bnHead.y)
                          * smoothstep(-0.015, 0.075, hz);

        vec3 faceSkin = diffuseColor.rgb;
        float facialShade = clamp(browShade * 0.055 + underNoseShade * 0.065 + subJawShade * 0.125, 0.0, 0.18);
        faceSkin *= mix(vec3(1.0), vec3(0.84, 0.75, 0.70), facialShade);
        float dermalFlush = clamp(cheekWarm * 0.11 + noseWarm * 0.10 + earWarm * 0.16, 0.0, 0.20);
        faceSkin = mix(faceSkin, faceSkin * vec3(1.05, 0.89, 0.84), dermalFlush);
        faceSkin = mix(faceSkin, faceSkin * vec3(1.04, 0.84, 0.80), lipZone * 0.14);

        // Short athletic cropped hair with subtle crown depth & strand variation
        float crownLift = smoothstep(1.66, 1.81, hy);
        vec3 hairAlbedo = uHairColor * (0.86 + 0.18 * hairStrand) * (0.88 + 0.16 * crownLift);
        // Soft scalp-shadow tint right along the clipper-fade margin
        vec3 fadedScalp = mix(faceSkin * 0.86, hairAlbedo, smoothstep(0.0, 0.72, hairDensity));
        diffuseColor.rgb = mix(faceSkin, mix(fadedScalp, hairAlbedo, smoothstep(0.35, 0.95, hairDensity)), hairMask);`;

      roughnessChunk = `#include <roughnessmap_fragment>
        float rhx = abs(vBindPos.x);
        float rhy = vBindPos.y;
        float rhz = vBindPos.z;
        vec3 rHairEval = evalAthleticHair(vBindPos, uHairFade);
        // Multi-zone athletic facial skin roughness: satin T-zone & lips, velvety cheeks/jaw, dry matte cropped hair
        float tZone = (exp(-0.5 * pow(rhx / 0.018, 2.0)) * smoothstep(1.650, 1.668, rhy) * smoothstep(1.720, 1.696, rhy)
                    + smoothstep(0.055, 0.018, rhx) * smoothstep(1.726, 1.744, rhy) * smoothstep(1.766, 1.748, rhy) * 0.65)
                    * smoothstep(0.125, 0.155, rhz);
        float lipSpec = exp(-0.5 * pow(rhx / 0.024, 2.0)) * exp(-0.5 * pow((rhy - 1.634) / 0.008, 2.0)) * smoothstep(0.140, 0.158, rhz);
        float skinR = clamp(roughnessFactor - clamp(tZone * 0.065 + lipSpec * 0.095, 0.0, 0.11), 0.45, 0.61);
        float hairR = clamp(0.84 + 0.09 * (1.0 - rHairEval.z), 0.82, 0.94);
        roughnessFactor = mix(skinR, hairR, rHairEval.x * smoothstep(0.12, 0.85, rHairEval.y));`;
    } else if (slot === 'mat_arm_lower') {
      colorChunk = `#include <color_fragment>
        // Track sloped athlete.glb forearm centerline (elbow z~-0.015 -> wrist z~+0.048)
        float armT = clamp((vBindPos.y - 0.96) / 0.38, 0.0, 1.0);
        float armCenterZ = mix(0.048, -0.015, armT);
        float armZRel = vBindPos.z - armCenterZ;
        if (uKitMode > 0.5 && uKitMode < 1.5) {
          diffuseColor.rgb = uSleeveColor;
          // Forearm anatomical compression seam & subtle elbow flex crease darkening
          float armSeam = exp(-0.5 * pow((armZRel + 0.012) / 0.0045, 2.0)) * smoothstep(0.99, 1.03, vBindPos.y);
          float elbowFold = exp(-0.5 * pow((vBindPos.y - 1.23) / 0.045, 2.0)) * (0.5 + 0.5 * sin(vBindPos.y * 260.0));
          diffuseColor.rgb *= (1.0 - armSeam * 0.14 - elbowFold * 0.06);
          // Crisp wrist cuff ribbing, accent ring & double-needle hem stitch
          float cuffStripe = smoothstep(1.018, 1.022, vBindPos.y) * smoothstep(1.034, 1.030, vBindPos.y);
          float wristCuff = smoothstep(1.004, 0.986, vBindPos.y);
          float cuffRib = 0.94 + 0.06 * sin(atan(armZRel, abs(vBindPos.x) - 0.39 + 1e-4) * 32.0);
          float cuffStitch = exp(-0.5 * pow((vBindPos.y - 1.006) / 0.0025, 2.0));
          diffuseColor.rgb = mix(diffuseColor.rgb, uAccentColor, cuffStripe * 0.85);
          diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark * cuffRib, wristCuff * 0.84);
          diffuseColor.rgb *= (1.0 - cuffStitch * 0.24);
        } else {
          // Realistic athletic upper-arm & forearm muscle/tendon tonal sculpting calibrated to athlete.glb
          float isCleanFull = step(1.5, uKitMode);
          float armSkinGrain = sin(vBindPos.y * 92.0 + abs(vBindPos.x) * 46.0) * sin(armZRel * 85.0);
          float bicepsSulcus = exp(-0.5 * pow((armZRel + 0.002) / 0.010, 2.0))
                             * smoothstep(1.20, 1.26, vBindPos.y) * smoothstep(1.345, 1.29, vBindPos.y);
          float brachioRidge = exp(-0.5 * pow((armZRel - 0.016) / 0.018, 2.0))
                             * smoothstep(1.02, 1.12, vBindPos.y) * smoothstep(1.24, 1.16, vBindPos.y);
          float forearmSulcus = exp(-0.5 * pow((armZRel - 0.002) / 0.010, 2.0))
                              * smoothstep(1.00, 1.08, vBindPos.y) * smoothstep(1.21, 1.14, vBindPos.y);
          float wristTendons = exp(-0.5 * pow((vBindPos.y - 1.005) / 0.042, 2.0))
                             * pow(0.5 + 0.5 * sin(armZRel * 250.0), 3.0);
          float elbowCrease = exp(-0.5 * pow((vBindPos.y - 1.225) / 0.014, 2.0)) * smoothstep(0.006, 0.032, armZRel);
          float elbowBone = exp(-0.5 * pow((vBindPos.y - 1.225) / 0.032, 2.0)) * smoothstep(-0.006, -0.034, armZRel);
          float wristWarm = exp(-0.5 * pow((vBindPos.y - 0.975) / 0.035, 2.0)) * smoothstep(0.965, 1.005, vBindPos.y);

          vec3 skinTone = diffuseColor.rgb * (0.988 + 0.014 * armSkinGrain);
          skinTone *= (1.0 - bicepsSulcus * 0.075 - forearmSulcus * 0.060 - elbowCrease * 0.145 + brachioRidge * 0.035 + wristTendons * 0.025);
          skinTone = mix(skinTone, skinTone * vec3(1.05, 0.88, 0.82), clamp(elbowBone * 0.26 + wristWarm * 0.10 + isCleanFull * 0.02, 0.0, 0.30));
          diffuseColor.rgb = skinTone;
        }`;
      roughnessChunk = `#include <roughnessmap_fragment>
        float armTR = clamp((vBindPos.y - 0.96) / 0.38, 0.0, 1.0);
        float armZRelR = vBindPos.z - mix(0.048, -0.015, armTR);
        if (uKitMode > 0.5 && uKitMode < 1.5) {
          float armPrint = smoothstep(1.018, 1.022, vBindPos.y) * smoothstep(1.034, 1.030, vBindPos.y);
          roughnessFactor = mix(clamp(roughnessFactor, 0.82, 0.92), 0.76, armPrint * 0.8);
        } else {
          float armHighlight = exp(-0.5 * pow((armZRelR - 0.016) / 0.018, 2.0)) * smoothstep(1.02, 1.12, vBindPos.y) * smoothstep(1.24, 1.16, vBindPos.y)
                             + exp(-0.5 * pow((vBindPos.y - 1.225) / 0.030, 2.0)) * smoothstep(-0.006, -0.032, armZRelR);
          float elbowCreaseR = exp(-0.5 * pow((vBindPos.y - 1.225) / 0.014, 2.0)) * smoothstep(0.006, 0.032, armZRelR);
          roughnessFactor = clamp(roughnessFactor - clamp(armHighlight, 0.0, 1.0) * 0.045 + elbowCreaseR * 0.045, 0.50, 0.62);
        }`;
    } else if (slot === 'mat_leg_lower') {
      colorChunk = `#include <color_fragment>
        // Track sloped athlete.glb leg centerline (ankle |x|~0.178, z~-0.060 -> low thigh |x|~0.128, z~+0.008)
        float legT = clamp((vBindPos.y - 0.10) / 0.56, 0.0, 1.0);
        float legCenterX = mix(0.178, 0.128, legT);
        float legCenterZ = mix(-0.060, 0.008, legT);
        float legXRel = abs(vBindPos.x) - legCenterX;
        float legZRel = vBindPos.z - legCenterZ;
        if (uKitMode > 0.5 && uKitMode < 1.5) {
          diffuseColor.rgb = uSpatsColor;
          // Knee articulation panel seam & subtle calf compression gradient
          float kneeRing = exp(-0.5 * pow((abs(vBindPos.y - 0.50) - 0.055) / 0.0035, 2.0));
          float calfGrad = smoothstep(0.14, 0.46, vBindPos.y);
          diffuseColor.rgb *= (0.90 + 0.10 * calfGrad);
          diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark, kneeRing * 0.42);
          // Outer leg double stripe aligned along sloped lateral centerline
          float legOuter = smoothstep(0.036, 0.042, legXRel) * smoothstep(0.13, 0.17, vBindPos.y);
          float legPanel = smoothstep(0.030, 0.036, legXRel) * smoothstep(0.13, 0.17, vBindPos.y);
          float legPin = smoothstep(0.025, 0.028, legXRel) * smoothstep(0.032, 0.029, legXRel) * smoothstep(0.13, 0.17, vBindPos.y);
          float legSideMask = smoothstep(0.052, 0.024, abs(legZRel));
          diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark, legPanel * legSideMask * 0.48);
          diffuseColor.rgb = mix(diffuseColor.rgb, uAccentColor, legOuter * legSideMask * 0.78);
          diffuseColor.rgb = mix(diffuseColor.rgb, uStripeColor, legPin * legSideMask * 0.76);
          // Ankle cuff hem & stitch
          float ankleCuff = smoothstep(0.134, 0.114, vBindPos.y);
          float ankleStitch = exp(-0.5 * pow((vBindPos.y - 0.135) / 0.0028, 2.0));
          diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark, ankleCuff * 0.82);
          diffuseColor.rgb *= (1.0 - ankleStitch * 0.24);
        } else {
          // Realistic athletic thigh, knee, shin & calf anatomical sculpting calibrated to athlete.glb
          float legSkinGrain = sin(vBindPos.y * 78.0 + abs(vBindPos.x) * 48.0) * sin(legZRel * 74.0);
          float quadSweep = smoothstep(0.51, 0.64, vBindPos.y) * smoothstep(-0.005, 0.052, legZRel);
          float itbGroove = exp(-0.5 * pow((legXRel - 0.046) / 0.012, 2.0)) * smoothstep(0.50, 0.64, vBindPos.y);
          float patella = exp(-0.5 * pow((vBindPos.y - 0.495) / 0.032, 2.0)) * smoothstep(0.018, 0.054, legZRel);
          float patellaSides = exp(-0.5 * pow((abs(legXRel) - 0.026) / 0.010, 2.0)) * exp(-0.5 * pow((vBindPos.y - 0.492) / 0.026, 2.0)) * smoothstep(0.010, 0.042, legZRel);
          float kneeCrease = exp(-0.5 * pow((vBindPos.y - 0.492) / 0.016, 2.0)) * smoothstep(-0.010, -0.044, legZRel);
          float tibialCrest = exp(-0.5 * pow(legXRel / 0.016, 2.0)) * smoothstep(0.13, 0.22, vBindPos.y) * smoothstep(0.46, 0.36, vBindPos.y) * smoothstep(0.015, 0.044, legZRel);
          float peronealGroove = exp(-0.5 * pow((legXRel - 0.034) / 0.011, 2.0)) * smoothstep(0.15, 0.24, vBindPos.y) * smoothstep(0.46, 0.38, vBindPos.y);
          float calfBelly = exp(-0.5 * pow((vBindPos.y - 0.345) / 0.075, 2.0)) * smoothstep(-0.008, -0.044, legZRel);
          float achillesGroove = exp(-0.5 * pow((abs(legXRel) - 0.020) / 0.008, 2.0)) * smoothstep(0.118, 0.165, vBindPos.y) * smoothstep(0.28, 0.20, vBindPos.y) * smoothstep(-0.010, -0.042, legZRel);

          vec3 legTone = diffuseColor.rgb * (0.988 + 0.014 * legSkinGrain);
          legTone *= (1.0 + quadSweep * 0.030 - itbGroove * 0.065 - kneeCrease * 0.150 - patellaSides * 0.055 + tibialCrest * 0.045 - peronealGroove * 0.055 + calfBelly * 0.025 - achillesGroove * 0.070);
          legTone = mix(legTone, legTone * vec3(1.05, 0.88, 0.82), clamp(patella * 0.25 + calfBelly * 0.06, 0.0, 0.28));
          diffuseColor.rgb = legTone;
        }`;
      roughnessChunk = `#include <roughnessmap_fragment>
        float legTR = clamp((vBindPos.y - 0.10) / 0.56, 0.0, 1.0);
        float legXRelR = abs(vBindPos.x) - mix(0.178, 0.128, legTR);
        float legZRelR = vBindPos.z - mix(-0.060, 0.008, legTR);
        if (uKitMode > 0.5 && uKitMode < 1.5) {
          float legPrint = smoothstep(0.036, 0.042, legXRelR) * smoothstep(0.052, 0.024, abs(legZRelR)) * smoothstep(0.13, 0.17, vBindPos.y);
          roughnessFactor = mix(clamp(roughnessFactor, 0.82, 0.92), 0.76, legPrint * 0.8);
        } else {
          float legRidgeR = exp(-0.5 * pow((vBindPos.y - 0.495) / 0.034, 2.0)) * smoothstep(0.018, 0.052, legZRelR)
                          + exp(-0.5 * pow(legXRelR / 0.018, 2.0)) * smoothstep(0.13, 0.22, vBindPos.y) * smoothstep(0.46, 0.36, vBindPos.y) * smoothstep(0.015, 0.044, legZRelR);
          float kneeCreaseR = exp(-0.5 * pow((vBindPos.y - 0.492) / 0.016, 2.0)) * smoothstep(-0.010, -0.044, legZRelR);
          roughnessFactor = clamp(roughnessFactor - clamp(legRidgeR, 0.0, 1.0) * 0.045 + kneeCreaseR * 0.045, 0.50, 0.62);
        }`;
    } else if (slot === 'mat_skin') {
      colorChunk = `#include <color_fragment>
        // 1. Neck sternocleidomastoid (SCM), sub-jawline transition shadow & suprasternal notch (y = 1.535..1.61)
        float isNeck = smoothstep(1.535, 1.565, vBindPos.y);
        float scmDist = abs(abs(vBindPos.x) - max(0.0, vBindPos.y - 1.545) * 0.30);
        float scmRidge = exp(-0.5 * pow(scmDist / 0.007, 2.0)) * smoothstep(0.01, 0.045, vBindPos.z) * isNeck;
        float sternalNotch = exp(-0.5 * pow(abs(vBindPos.x) / 0.016, 2.0)) * exp(-0.5 * pow((vBindPos.y - 1.568) / 0.018, 2.0)) * smoothstep(0.025, 0.052, vBindPos.z) * isNeck;
        float upperNeckJawShadow = smoothstep(1.585, 1.610, vBindPos.y) * smoothstep(-0.020, 0.045, vBindPos.z) * isNeck;

        // 2. Hand, wrist, knuckles & finger-joint anatomy calibrated to athlete.glb (|x| 0.39..0.504, y 0.783..0.976, z 0.034..0.192)
        float isHandZone = smoothstep(0.36, 0.40, abs(vBindPos.x)) * smoothstep(0.77, 0.80, vBindPos.y) * smoothstep(0.99, 0.96, vBindPos.y);
        float dorsalFace = smoothstep(0.20, 0.65, abs(normalize(vBindNorm).x));
        float wristCrease = exp(-0.5 * pow((vBindPos.y - 0.955) / 0.0065, 2.0)) * smoothstep(0.11, 0.05, vBindPos.z) * isHandZone;
        float handTendons = pow(0.5 + 0.5 * sin((vBindPos.z - 0.085) * 240.0), 3.0)
                          * smoothstep(0.955, 0.920, vBindPos.y) * smoothstep(0.870, 0.892, vBindPos.y)
                          * dorsalFace * isHandZone;
        float knuckles = (exp(-0.5 * pow((vBindPos.y - 0.878) / 0.013, 2.0)) * 0.92
                        + exp(-0.5 * pow((vBindPos.y - 0.838) / 0.010, 2.0)) * 0.72
                        + exp(-0.5 * pow((vBindPos.y - 0.810) / 0.008, 2.0)) * 0.55) * dorsalFace * isHandZone;
        float fingerJointCreases = (exp(-0.5 * pow((vBindPos.y - 0.858) / 0.0045, 2.0)) * 0.72
                                  + exp(-0.5 * pow((vBindPos.y - 0.824) / 0.0040, 2.0)) * 0.65) * isHandZone;
        float fingerWarmth = smoothstep(0.855, 0.798, vBindPos.y) * isHandZone;

        // 3. Ankle & dorsal foot anatomy calibrated to athlete.glb (|x| 0.152..0.296 around center 0.215, y < 0.115, z -0.112..0.144)
        float isFootZone = smoothstep(0.125, 0.095, vBindPos.y);
        float footCenterX = 0.215;
        float ankXRel = abs(abs(vBindPos.x) - footCenterX);
        float malleolus = exp(-0.5 * pow((vBindPos.y - 0.070) / 0.016, 2.0))
                        * smoothstep(0.018, 0.036, ankXRel)
                        * exp(-0.5 * pow((vBindPos.z + 0.052) / 0.024, 2.0)) * isFootZone;
        float instepTendons = pow(0.5 + 0.5 * sin((abs(vBindPos.x) - footCenterX) * 280.0), 3.0)
                            * smoothstep(-0.03, 0.01, vBindPos.z) * smoothstep(0.10, 0.06, vBindPos.z)
                            * smoothstep(0.018, 0.052, vBindPos.y) * isFootZone;
        float toeWarm = smoothstep(0.075, 0.135, vBindPos.z) * isFootZone;

        vec3 skinBase = diffuseColor.rgb;
        skinBase *= (1.0 + scmRidge * 0.032 - sternalNotch * 0.095 - upperNeckJawShadow * 0.115 - wristCrease * 0.10 - fingerJointCreases * 0.095 + handTendons * 0.028 + malleolus * 0.035 + instepTendons * 0.025);
        float warmAmt = clamp(knuckles * 0.28 + fingerWarmth * 0.16 + malleolus * 0.16 + toeWarm * 0.18 + isNeck * 0.05, 0.0, 0.34);
        diffuseColor.rgb = mix(skinBase, skinBase * vec3(1.05, 0.87, 0.81), warmAmt);
        // Analytical fwidth()-sharp crew-neck collar band on mat_skin so the ENTIRE visible
        // neck is 100% pure mat_skin and the mat_skin<->mat_rashguard seam sits hidden inside
        // the dark matte ribbed collar band (collarDist in [-0.028, 0.0]).
        float skCollarY = 1.538 - 0.022 * clamp((vBindPos.z + 0.02) / 0.10, 0.0, 1.0);
        float skCollarD = vBindPos.y - skCollarY;
        float skCollarAA = max(0.0009, fwidth(skCollarD) * 1.15);
        float skNeckMask = 1.0 - smoothstep(0.122, 0.128, abs(vBindPos.x));
        float skInCollar = (1.0 - smoothstep(-skCollarAA, skCollarAA, skCollarD)) * smoothstep(-0.028 - skCollarAA, -0.025 + skCollarAA, skCollarD) * skNeckMask;
        float skCollarRib = 0.94 + 0.06 * cos(atan(vBindPos.z, vBindPos.x) * 36.0);
        float skBevel = exp(-0.5 * pow((skCollarD + 0.0015) / 0.0022, 2.0)) * skInCollar;
        float skColSeam = (1.0 - smoothstep(0.0008, 0.0018 + skCollarAA, abs(skCollarD + 0.026))) * skInCollar;
        vec3 skCollarCol = uPanelDark * skCollarRib * (1.0 - skBevel * 0.32 - skColSeam * 0.24);
        diffuseColor.rgb = mix(diffuseColor.rgb, skCollarCol, skInCollar);`;
      roughnessChunk = `#include <roughnessmap_fragment>
        float rkMalleolus = exp(-0.5 * pow((vBindPos.y - 0.070) / 0.018, 2.0)) * smoothstep(0.018, 0.036, abs(abs(vBindPos.x) - 0.215)) * exp(-0.5 * pow((vBindPos.z + 0.052) / 0.026, 2.0));
        float rkKnuckle = exp(-0.5 * pow((vBindPos.y - 0.878) / 0.015, 2.0)) * smoothstep(0.38, 0.42, abs(vBindPos.x));
        float rkCrease = exp(-0.5 * pow((vBindPos.y - 0.955) / 0.008, 2.0)) * smoothstep(0.38, 0.42, abs(vBindPos.x));
        roughnessFactor = clamp(roughnessFactor - clamp(rkMalleolus + rkKnuckle, 0.0, 1.0) * 0.045 + rkCrease * 0.045, 0.50, 0.62);
        float skRCollarY = 1.538 - 0.022 * clamp((vBindPos.z + 0.02) / 0.10, 0.0, 1.0);
        float skRCollarD = vBindPos.y - skRCollarY;
        float skRCollarAA = max(0.0009, fwidth(skRCollarD) * 1.15);
        float skRInCollar = (1.0 - smoothstep(-skRCollarAA, skRCollarAA, skRCollarD)) * smoothstep(-0.028 - skRCollarAA, -0.025 + skRCollarAA, skRCollarD) * (1.0 - smoothstep(0.122, 0.128, abs(vBindPos.x)));
        roughnessFactor = mix(roughnessFactor, 0.88, skRInCollar);`;
    } else if (slot === 'mat_palm') {
      colorChunk = `#include <color_fragment>
        // Natural palmar & inter-phalangeal finger crease shading + subtle warm ochre pad flush (athlete.glb z 0.038..0.194)
        float palmCrease1 = exp(-0.5 * pow((vBindPos.y - 0.896) / 0.0045, 2.0)) * smoothstep(0.058, 0.125, vBindPos.z);
        float palmCrease2 = exp(-0.5 * pow((vBindPos.z - (0.102 - (vBindPos.y - 0.905) * 0.45)) / 0.0045, 2.0)) * smoothstep(0.875, 0.930, vBindPos.y);
        float fingerFlexCreases = exp(-0.5 * pow((vBindPos.y - 0.858) / 0.0040, 2.0)) * 0.85
                                + exp(-0.5 * pow((vBindPos.y - 0.824) / 0.0036, 2.0)) * 0.78;
        float padFlush = smoothstep(0.848, 0.798, vBindPos.y);
        diffuseColor.rgb *= (1.0 - palmCrease1 * 0.095 - palmCrease2 * 0.085 - fingerFlexCreases * 0.115);
        diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(1.05, 0.88, 0.83), clamp(padFlush * 0.22, 0.0, 0.26));`;
    } else if (slot === 'mat_sole') {
      colorChunk = `#include <color_fragment>
        // Plantar arch relief & slight heel/ball warmth calibrated to athlete.glb sole (z -0.108..0.143)
        float archLift = exp(-0.5 * pow((vBindPos.z - 0.005) / 0.030, 2.0));
        float heelBall = smoothstep(-0.030, -0.075, vBindPos.z) + smoothstep(0.055, 0.112, vBindPos.z);
        diffuseColor.rgb *= (0.94 + 0.08 * archLift);
        diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(1.04, 0.93, 0.89), clamp(heelBall * 0.16, 0.0, 0.20));`;
    } else if (slot === 'mat_rashguard') {
      colorChunk = `#include <color_fragment>
        // Exact resolution-independent analytical crew-neck curve (mat_rashguard extends onto base
        // of neck in athlete.glb so the visible neckline has ZERO jagged polygon teeth).
        float collarY = 1.538 - 0.022 * clamp((vBindPos.z + 0.02) / 0.10, 0.0, 1.0);
        float collarDist = vBindPos.y - collarY;
        float collarEdgeAA = max(0.0009, fwidth(collarDist) * 1.15);
        float neckRegionMask = 1.0 - smoothstep(0.122, 0.128, abs(vBindPos.x));
        float skinAboveCollar = smoothstep(-collarEdgeAA, collarEdgeAA, collarDist) * neckRegionMask;

        if (uKitMode < 1.5) {
          float isCollar = smoothstep(-0.028 - collarEdgeAA, -0.025 + collarEdgeAA, collarDist) * (1.0 - skinAboveCollar) * neckRegionMask;
          float collarContactBevel = exp(-0.5 * pow((collarDist + 0.0015) / 0.0022, 2.0)) * (1.0 - skinAboveCollar) * neckRegionMask;
          float raglanLine = abs(vBindPos.x) + 0.667 * (vBindPos.y - 1.385) - 0.168;
          float raglanAA = max(0.0008, fwidth(raglanLine) * 1.10);
          float raglanMask = smoothstep(-raglanAA - 0.002, raglanAA + 0.002, raglanLine);
          float flatlock = (1.0 - smoothstep(0.0016, 0.0028 + raglanAA, abs(raglanLine))) * (1.0 - isCollar) * (1.0 - skinAboveCollar);
          // Dashed flatlock thread cadence for authentic athletic coverstitching
          float stitchDash = 0.72 + 0.28 * smoothstep(-0.2, 0.4, sin(vBindPos.y * 520.0 + abs(vBindPos.x) * 240.0));
          float seamGroove = (1.0 - smoothstep(0.0008, 0.0022 + raglanAA, abs(abs(raglanLine) - 0.0046))) * (1.0 - isCollar) * (1.0 - skinAboveCollar);

          // Subtle vertical tonal sculpting gradient (richer near waist, brighter across chest & delts)
          float torsoGrad = smoothstep(1.03, 1.44, vBindPos.y);
          diffuseColor.rgb *= (0.86 + 0.17 * torsoGrad);

          // Subtle compression tension folds hugging waist hem & underarm curves
          float waistFold = exp(-0.5 * pow((vBindPos.y - 1.11) / 0.072, 2.0))
                          * sin(vBindPos.y * 115.0 + abs(vBindPos.x) * 26.0);
          float armFold = exp(-0.5 * pow((abs(vBindPos.x) - 0.16) / 0.045, 2.0))
                        * exp(-0.5 * pow((vBindPos.y - 1.34) / 0.055, 2.0))
                        * sin((vBindPos.y - abs(vBindPos.x) * 0.8) * 165.0);
          diffuseColor.rgb *= (1.0 - clamp(waistFold * 0.022 + armFold * 0.036, -0.018, 0.045));

          // Breathable micro-perforated dark athletic mesh side gussets
          float sideP = smoothstep(0.110, 0.148, abs(vBindPos.x)) * smoothstep(1.40, 1.34, vBindPos.y) * (1.0 - raglanMask);
          float meshDot = smoothstep(0.32, 0.68, sin(vBindPos.z * 620.0) * sin(vBindPos.y * 620.0));
          float lowHem = smoothstep(1.064, 1.032, vBindPos.y);
          vec3 meshCol = uPanelDark * (0.90 + 0.10 * meshDot);
          diffuseColor.rgb = mix(diffuseColor.rgb, meshCol, clamp(sideP * 0.78 + lowHem * 0.44, 0.0, 0.82));
          // Vertical side-panel flatlock piping
          float sideSeam = exp(-0.5 * pow((abs(vBindPos.x) - 0.118) / 0.0026, 2.0))
                         * smoothstep(1.36, 1.33, vBindPos.y) * smoothstep(1.03, 1.06, vBindPos.y) * (1.0 - raglanMask);
          diffuseColor.rgb = mix(diffuseColor.rgb, uAccentColor, sideSeam * 0.34);

          // Crisp back upper-yoke seam & flatlock center spine seam (enhances back/3/4 silhouettes)
          float isBack = smoothstep(-0.02, -0.07, vBindPos.z);
          float backYoke = exp(-0.5 * pow((vBindPos.y - 1.448) / 0.0026, 2.0)) * (1.0 - raglanMask) * isBack;
          float spineSeam = exp(-0.5 * pow(abs(vBindPos.x) / 0.0024, 2.0)) * smoothstep(1.448, 1.42, vBindPos.y) * smoothstep(1.04, 1.08, vBindPos.y) * isBack;
          diffuseColor.rgb *= (1.0 - backYoke * 0.28 - spineSeam * 0.20);
          diffuseColor.rgb = mix(diffuseColor.rgb, uStripeColor, (backYoke * 0.16 + spineSeam * 0.12));

          // Ranked-style crisp double chest & back stripe with razor-sharp trim
          float mainBand = smoothstep(1.358, 1.362, vBindPos.y) * smoothstep(1.394, 1.390, vBindPos.y) * (1.0 - raglanMask);
          float accentBand = smoothstep(1.344, 1.348, vBindPos.y) * smoothstep(1.356, 1.352, vBindPos.y) * (1.0 - raglanMask);
          float topPin = smoothstep(1.396, 1.399, vBindPos.y) * smoothstep(1.404, 1.401, vBindPos.y) * (1.0 - raglanMask);
          diffuseColor.rgb = mix(diffuseColor.rgb, uAccentColor, clamp(accentBand * 0.92 + topPin * 0.65, 0.0, 0.92));
          diffuseColor.rgb = mix(diffuseColor.rgb, uStripeColor, mainBand * 0.95);

          // Subtle woven fight-wear brand label tab on lower left front hem
          float hemTag = smoothstep(0.056, 0.060, vBindPos.x) * smoothstep(0.102, 0.098, vBindPos.x)
                       * smoothstep(1.050, 1.053, vBindPos.y) * smoothstep(1.074, 1.071, vBindPos.y)
                       * smoothstep(0.04, 0.07, vBindPos.z);
          float hemTagBorder = hemTag * (1.0 - smoothstep(0.063, 0.065, vBindPos.x) * smoothstep(0.095, 0.093, vBindPos.x) * smoothstep(1.055, 1.057, vBindPos.y) * smoothstep(1.069, 1.067, vBindPos.y));
          diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark, hemTag * 0.85);
          diffuseColor.rgb = mix(diffuseColor.rgb, uStripeColor, hemTagBorder * 0.55);

          // Perpendicular arm-axis double stripe & dark hem cuff aligned cleanly with short-sleeve edge
          vec3 sleeveCol = uSleeveColor;
          float sArm = dot(vec3(abs(vBindPos.x) - 0.168, vBindPos.y - 1.460, vBindPos.z), vec3(0.370, -0.929, 0.0));
          float armBand = smoothstep(0.185, 0.195, abs(vBindPos.x))
                        * smoothstep(0.128, 0.132, sArm)
                        * smoothstep(0.148, 0.144, sArm);
          float armPin = smoothstep(0.185, 0.195, abs(vBindPos.x))
                       * smoothstep(0.118, 0.121, sArm)
                       * smoothstep(0.126, 0.123, sArm);
          float sleeveCuffStitch = exp(-0.5 * pow((sArm - 0.153) / 0.0024, 2.0)) * smoothstep(0.185, 0.195, abs(vBindPos.x));
          sleeveCol = mix(sleeveCol, uAccentColor, armPin * 0.82);
          sleeveCol = mix(sleeveCol, uStripeColor, armBand * 0.92);
          sleeveCol *= (1.0 - sleeveCuffStitch * 0.22);
          diffuseColor.rgb = mix(diffuseColor.rgb, sleeveCol, raglanMask);

          // Raglan groove + dashed flatlock thread highlights
          diffuseColor.rgb *= (1.0 - seamGroove * 0.18);
          diffuseColor.rgb = mix(diffuseColor.rgb, uStripeColor, flatlock * stitchDash * 0.44);

          // Smooth ribbed crew-neck collar band + subtle contact bevel + waist hem stitch seams
          float collarRib = 0.94 + 0.06 * cos(atan(vBindPos.z, vBindPos.x) * 36.0);
          diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark * collarRib, isCollar);
          diffuseColor.rgb *= (1.0 - collarContactBevel * 0.32);
          float collarSeam = (1.0 - smoothstep(0.0008, 0.0018 + collarEdgeAA, abs(collarDist + 0.026))) * neckRegionMask * (1.0 - skinAboveCollar);
          float waistHemSeam = exp(-0.5 * pow((vBindPos.y - 1.036) / 0.0024, 2.0));
          float waistHemSeam2 = exp(-0.5 * pow((vBindPos.y - 1.043) / 0.0016, 2.0));
          diffuseColor.rgb *= (1.0 - collarSeam * 0.24 - waistHemSeam * 0.20 - waistHemSeam2 * 0.10);
          // Seamlessly blend bare neck skin above the razor-sharp analytical crew-neck curve
          // matching mat_skin neck anatomy (SCM, sternal notch, sub-jaw shadow, warmth) 1:1.
          float _rgIsNeck = smoothstep(1.535, 1.565, vBindPos.y);
          float _rgScmD = abs(abs(vBindPos.x) - max(0.0, vBindPos.y - 1.545) * 0.30);
          float _rgScmR = exp(-0.5 * pow(_rgScmD / 0.007, 2.0)) * smoothstep(0.01, 0.045, vBindPos.z) * _rgIsNeck;
          float _rgNotch = exp(-0.5 * pow(abs(vBindPos.x) / 0.016, 2.0)) * exp(-0.5 * pow((vBindPos.y - 1.568) / 0.018, 2.0)) * smoothstep(0.025, 0.052, vBindPos.z) * _rgIsNeck;
          float _rgJawSh = smoothstep(1.592, 1.638, vBindPos.y) * smoothstep(-0.025, 0.035, vBindPos.z) * _rgIsNeck;
          vec3 _rgSkinCol = uSkinColor * (1.0 + _rgScmR * 0.032 - _rgNotch * 0.095 - _rgJawSh * 0.12);
          _rgSkinCol = mix(_rgSkinCol, _rgSkinCol * vec3(1.05, 0.87, 0.81), clamp(_rgIsNeck * 0.05, 0.0, 0.34));
          diffuseColor.rgb = mix(diffuseColor.rgb, _rgSkinCol, skinAboveCollar);
        } else {
          float isCollarClean = smoothstep(-0.028 - collarEdgeAA, -0.025 + collarEdgeAA, collarDist) * (1.0 - skinAboveCollar) * neckRegionMask;
          float collarRibClean = 0.94 + 0.06 * cos(atan(vBindPos.z, vBindPos.x) * 36.0);
          diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark * collarRibClean, isCollarClean);
          float _rgIsNeckC = smoothstep(1.535, 1.565, vBindPos.y);
          float _rgScmDC = abs(abs(vBindPos.x) - max(0.0, vBindPos.y - 1.545) * 0.30);
          float _rgScmRC = exp(-0.5 * pow(_rgScmDC / 0.007, 2.0)) * smoothstep(0.01, 0.045, vBindPos.z) * _rgIsNeckC;
          float _rgNotchC = exp(-0.5 * pow(abs(vBindPos.x) / 0.016, 2.0)) * exp(-0.5 * pow((vBindPos.y - 1.568) / 0.018, 2.0)) * smoothstep(0.025, 0.052, vBindPos.z) * _rgIsNeckC;
          float _rgJawShC = smoothstep(1.592, 1.638, vBindPos.y) * smoothstep(-0.025, 0.035, vBindPos.z) * _rgIsNeckC;
          vec3 _rgSkinColC = uSkinColor * (1.0 + _rgScmRC * 0.032 - _rgNotchC * 0.095 - _rgJawShC * 0.12);
          _rgSkinColC = mix(_rgSkinColC, _rgSkinColC * vec3(1.05, 0.87, 0.81), clamp(_rgIsNeckC * 0.05, 0.0, 0.34));
          diffuseColor.rgb = mix(diffuseColor.rgb, _rgSkinColC, skinAboveCollar);
        }`;
      roughnessChunk = `#include <roughnessmap_fragment>
        float rgCollarY = 1.538 - 0.022 * clamp((vBindPos.z + 0.02) / 0.10, 0.0, 1.0);
        float rgCollarDist = vBindPos.y - rgCollarY;
        float rgCollarAA = max(0.0009, fwidth(rgCollarDist) * 1.15);
        float rgSkinAbove = smoothstep(-rgCollarAA, rgCollarAA, rgCollarDist) * (1.0 - smoothstep(0.122, 0.128, abs(vBindPos.x)));
        float rgRaglan = smoothstep(-0.006, 0.008, abs(vBindPos.x) + 0.667 * (vBindPos.y - 1.385) - 0.168);
        float rgSidePanel = smoothstep(0.110, 0.148, abs(vBindPos.x)) * smoothstep(1.40, 1.34, vBindPos.y) * (1.0 - rgRaglan);
        float rgMainBand = smoothstep(1.358, 1.362, vBindPos.y) * smoothstep(1.394, 1.390, vBindPos.y) * (1.0 - rgRaglan);
        float rgAccentBand = smoothstep(1.344, 1.348, vBindPos.y) * smoothstep(1.356, 1.352, vBindPos.y) * (1.0 - rgRaglan);
        float rgArmS = dot(vec3(abs(vBindPos.x) - 0.168, vBindPos.y - 1.460, vBindPos.z), vec3(0.370, -0.929, 0.0));
        float rgArmBand = rgRaglan * smoothstep(0.185, 0.195, abs(vBindPos.x)) * smoothstep(0.128, 0.132, rgArmS) * smoothstep(0.148, 0.144, rgArmS);
        float rgPrintMask = clamp(rgMainBand + rgAccentBand + rgArmBand, 0.0, 1.0);
        // Matte synthetic rashguard fabric (0.82–0.92) clearly contrasts with skin;
        // above the analytical collar, match mat_skin roughness 1:1 (zero lycraRough contribution).
        float baseR = clamp(mix(roughnessFactor, roughnessFactor + 0.05, rgSidePanel), 0.82, 0.92);
        roughnessFactor = mix(baseR, 0.78, rgPrintMask * (uKitMode < 1.5 ? 0.75 : 0.0));
        if (rgSkinAbove > 0.001) {
          float neckSkinR = clamp(${hasNeckSkinTex ? '0.58 * texture2D(uNeckSkinRough, vAthleteUv * 4.0).g' : '0.58'}, 0.50, 0.62);
          roughnessFactor = mix(roughnessFactor, neckSkinR, rgSkinAbove);
        }`;
    } else if (slot === 'mat_shorts') {
      colorChunk = `#include <color_fragment>
        if (uKitMode < 1.5) {
          // Subtle diagonal ripstop drape folds around hips/groin
          float hipFold = exp(-0.5 * pow((vBindPos.y - 0.85) / 0.075, 2.0))
                        * sin((vBindPos.y - abs(vBindPos.x) * 0.6) * 120.0);
          diffuseColor.rgb *= (1.0 - clamp(hipFold * 0.045, -0.02, 0.06));

          // Inner-thigh 4-way stretch lycra mobility gusset panel
          float gusset = smoothstep(0.078, 0.056, abs(vBindPos.x)) * smoothstep(0.895, 0.855, vBindPos.y);
          diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(0.80, 0.84, 0.90), gusset * 0.75);
          float gussetSeam = exp(-0.5 * pow((abs(vBindPos.x) - 0.072) / 0.0025, 2.0)) * smoothstep(0.895, 0.865, vBindPos.y);
          diffuseColor.rgb *= (1.0 - gussetSeam * 0.28);

          // Structured micro-ribbed elastic fight-short waistband + top/bottom binding seams
          float wb = smoothstep(0.988, 0.992, vBindPos.y) * smoothstep(1.022, 1.018, vBindPos.y);
          float wbRib = 0.88 + 0.12 * sin(vBindPos.y * 1150.0);
          diffuseColor.rgb = mix(diffuseColor.rgb, uAccentColor * wbRib, wb * 0.86);
          float wbTopSeam = exp(-0.5 * pow((vBindPos.y - 1.018) / 0.0022, 2.0));
          float wbBotSeam = exp(-0.5 * pow((vBindPos.y - 0.990) / 0.0026, 2.0));
          diffuseColor.rgb *= (1.0 - wbTopSeam * 0.26 - wbBotSeam * 0.34);

          // Front hook-and-loop velcro closure tab + twin subtle drawstring tips
          float isFront = smoothstep(0.055, 0.068, vBindPos.z);
          float velcroTab = smoothstep(0.036, 0.032, abs(vBindPos.x)) * wb * isFront;
          float velcroOutline = velcroTab * (1.0 - smoothstep(0.029, 0.027, abs(vBindPos.x)) * smoothstep(0.995, 0.997, vBindPos.y) * smoothstep(1.016, 1.014, vBindPos.y));
          diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark, velcroTab * 0.65);
          diffuseColor.rgb = mix(diffuseColor.rgb, uStripeColor, velcroOutline * 0.32);

          float fly = smoothstep(0.017, 0.011, abs(vBindPos.x)) * isFront
                    * smoothstep(0.992, 0.980, vBindPos.y) * smoothstep(0.892, 0.908, vBindPos.y);
          float flyStitch = exp(-0.5 * pow((abs(vBindPos.x) - 0.018) / 0.0018, 2.0)) * isFront
                          * smoothstep(0.992, 0.980, vBindPos.y) * smoothstep(0.895, 0.910, vBindPos.y);
          diffuseColor.rgb *= (1.0 - fly * 0.28 - flyStitch * 0.20);

          // Outer thigh competition side panel + split-vent trim & crisp pinstripe
          float sidePanel = smoothstep(0.162, 0.172, abs(vBindPos.x))
                          * smoothstep(0.955, 0.930, vBindPos.y)
                          * smoothstep(0.672, 0.684, vBindPos.y);
          float sideAccent = smoothstep(0.178, 0.184, abs(vBindPos.x))
                           * smoothstep(0.935, 0.912, vBindPos.y)
                           * smoothstep(0.672, 0.684, vBindPos.y);
          float sidePin = smoothstep(0.166, 0.169, abs(vBindPos.x)) * smoothstep(0.173, 0.170, abs(vBindPos.x))
                        * smoothstep(0.935, 0.912, vBindPos.y)
                        * smoothstep(0.672, 0.684, vBindPos.y);
          // Split-vent reinforcement bar-tack dot at top of side vent
          float ventSlit = smoothstep(0.182, 0.188, abs(vBindPos.x)) * smoothstep(0.750, 0.742, vBindPos.y) * smoothstep(0.668, 0.676, vBindPos.y) * exp(-0.5 * pow(vBindPos.z / 0.007, 2.0));
          float barTack = exp(-0.5 * pow((vBindPos.y - 0.752) / 0.004, 2.0)) * exp(-0.5 * pow(vBindPos.z / 0.009, 2.0)) * smoothstep(0.176, 0.186, abs(vBindPos.x));

          diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark, sidePanel * 0.45);
          diffuseColor.rgb = mix(diffuseColor.rgb, uAccentColor, sideAccent * 0.86);
          diffuseColor.rgb = mix(diffuseColor.rgb, uStripeColor, clamp(sidePin * 0.72 + barTack * 0.68, 0.0, 0.80));
          diffuseColor.rgb *= (1.0 - ventSlit * 0.42);

          // Double-stitched tailored leg hem cuff
          float hemTrim = smoothstep(0.692, 0.668, vBindPos.y);
          float hemStitch = exp(-0.5 * pow((vBindPos.y - 0.686) / 0.0024, 2.0));
          float hemStitch2 = exp(-0.5 * pow((vBindPos.y - 0.678) / 0.0018, 2.0));
          diffuseColor.rgb *= (1.0 - hemTrim * 0.28 - hemStitch * 0.20 - hemStitch2 * 0.12);
        }`;
      roughnessChunk = `#include <roughnessmap_fragment>
        if (uKitMode < 1.5) {
          float shWb = smoothstep(0.988, 0.992, vBindPos.y) * smoothstep(1.022, 1.018, vBindPos.y);
          float shSide = smoothstep(0.178, 0.184, abs(vBindPos.x)) * smoothstep(0.935, 0.912, vBindPos.y) * smoothstep(0.672, 0.684, vBindPos.y);
          float shPrint = clamp(shWb * 0.55 + shSide * 0.75, 0.0, 1.0);
          roughnessFactor = mix(clamp(roughnessFactor, 0.84, 0.94), 0.80, shPrint);
        }`;
    }

    const isSkinLike =
      slot === 'mat_head' ||
      slot === 'mat_skin' ||
      slot === 'mat_palm' ||
      slot === 'mat_sole' ||
      slot === 'mat_arm_lower' ||
      slot === 'mat_leg_lower';

    const skinWeightExpr =
      slot === 'mat_head'
        ? '(1.0 - evalAthleticHair(vBindPos, uHairFade).x)'
        : slot === 'mat_arm_lower' || slot === 'mat_leg_lower'
          ? '(uKitMode > 0.5 && uKitMode < 1.5 ? 0.0 : 1.0)'
          : slot === 'mat_skin'
            ? '(1.0 - (1.0 - smoothstep(-max(0.0009, fwidth(vBindPos.y - (1.538 - 0.022 * clamp((vBindPos.z + 0.02) / 0.10, 0.0, 1.0))) * 1.15), max(0.0009, fwidth(vBindPos.y - (1.538 - 0.022 * clamp((vBindPos.z + 0.02) / 0.10, 0.0, 1.0))) * 1.15), vBindPos.y - (1.538 - 0.022 * clamp((vBindPos.z + 0.02) / 0.10, 0.0, 1.0)))) * smoothstep(-0.028 - max(0.0009, fwidth(vBindPos.y - (1.538 - 0.022 * clamp((vBindPos.z + 0.02) / 0.10, 0.0, 1.0))) * 1.15), -0.025 + max(0.0009, fwidth(vBindPos.y - (1.538 - 0.022 * clamp((vBindPos.z + 0.02) / 0.10, 0.0, 1.0))) * 1.15), vBindPos.y - (1.538 - 0.022 * clamp((vBindPos.z + 0.02) / 0.10, 0.0, 1.0))) * (1.0 - smoothstep(0.122, 0.128, abs(vBindPos.x))))'
            : '1.0';

    const wrapSkinSnippet = isSkinLike
      ? `
        // Warm subsurface wrap-scatter along shadow terminator (suppressed on cropped hair & fabric)
        vec3 nWrap = normalize(vWorldNormAO);
        vec3 vWrap = normalize(cameraPosition - vWorldPosAO);
        vec3 keyDirW = normalize(vec3(2.5, 3.8, 3.1));
        vec3 rimDirW = normalize(vec3(-2.6, 2.15, -3.2));
        float skinNDL = dot(nWrap, keyDirW);
        float wrapMask = smoothstep(-0.55, 0.35, skinNDL) * (1.0 - smoothstep(0.22, 0.88, skinNDL));
        float skinWeight = ${skinWeightExpr};
        vec3 sssTint = vec3(0.92, 0.35, 0.19);
        reflectedLight.directDiffuse += diffuseColor.rgb * sssTint * wrapMask * 0.15 * skinWeight;
        // Controlled grazing rim edge separation (suppressed on key-lit faces to prevent blown-out thighs/forearms/cheeks)
        float rimPower = pow(1.0 - max(0.0, dot(nWrap, vWrap)), 3.0);
        float keyOverlapGuard = 1.0 - smoothstep(0.18, 0.72, max(0.0, skinNDL)) * 0.78;
        float rimDirMask = (smoothstep(-0.20, 0.65, dot(nWrap, rimDirW)) * 0.75 + 0.25) * keyOverlapGuard;
        float rimScale = clamp(uRimIntensity / 1.35, 0.0, 1.5);
        vec3 skinRimCol = mix(diffuseColor.rgb * vec3(0.98, 0.68, 0.52), vec3(0.68, 0.82, 0.98), 0.34);
        reflectedLight.indirectDiffuse += skinRimCol * rimPower * rimDirMask * 0.13 * rimScale * skinWeight;
        reflectedLight.indirectDiffuse += (diffuseColor.rgb * 0.45 + vec3(0.22, 0.30, 0.42)) * rimPower * rimDirMask * 0.15 * rimScale * (1.0 - skinWeight);
      `
      : slot === 'mat_rashguard'
        ? `
        // Match neck skin wrap-SSS & warm rim 1:1 above the analytical crew-neck curve
        float _rgCollarY = 1.538 - 0.022 * clamp((vBindPos.z + 0.02) / 0.10, 0.0, 1.0);
        float _rgCollarD = vBindPos.y - _rgCollarY;
        float _rgCollarAA = max(0.0009, fwidth(_rgCollarD) * 1.15);
        float _rgSkinM = smoothstep(-_rgCollarAA, _rgCollarAA, _rgCollarD) * (1.0 - smoothstep(0.122, 0.128, abs(vBindPos.x)));
        vec3 nFab = normalize(vWorldNormAO);
        vec3 vFab = normalize(cameraPosition - vWorldPosAO);
        vec3 keyDirF = normalize(vec3(2.5, 3.8, 3.1));
        vec3 rimDirF = normalize(vec3(-2.6, 2.15, -3.2));
        float _ndlF = dot(nFab, keyDirF);
        float fabRim = pow(1.0 - max(0.0, dot(nFab, vFab)), 2.6);
        float fabKeyGuard = 1.0 - smoothstep(0.25, 0.78, max(0.0, _ndlF)) * 0.65;
        float fabRimDir = (smoothstep(-0.20, 0.65, dot(nFab, rimDirF)) * 0.75 + 0.25) * fabKeyGuard;
        float fabRimScale = clamp(uRimIntensity / 1.35, 0.0, 1.5);
        vec3 _fabRimTerm = (diffuseColor.rgb * 0.48 + vec3(0.24, 0.34, 0.48)) * fabRim * fabRimDir * 0.18 * fabRimScale;
        float _wrapM = smoothstep(-0.55, 0.35, _ndlF) * (1.0 - smoothstep(0.22, 0.88, _ndlF));
        vec3 _skinRimTerm = mix(diffuseColor.rgb * vec3(0.98, 0.68, 0.52), vec3(0.68, 0.82, 0.98), 0.34) * pow(1.0 - max(0.0, dot(nFab, vFab)), 3.0) * fabRimDir * 0.13 * fabRimScale;
        // Exact wrap-SSS & rim match above the analytical crew-neck curve
        // (IBL ratio 0.24/0.32 = 0.75 is applied cleanly to iblIrradiance & radiance in lights_fragment_maps,
        // leaving HemisphereLight untouched!)
        reflectedLight.directDiffuse += diffuseColor.rgb * vec3(0.92, 0.35, 0.19) * _wrapM * 0.15 * _rgSkinM;
        reflectedLight.indirectDiffuse += mix(_fabRimTerm, _skinRimTerm, _rgSkinM);
      `
      : `
        // Crisp cool back-rim edge separation on matte athletic apparel & dark shorts (guarded against key overlap)
        vec3 nFab = normalize(vWorldNormAO);
        vec3 vFab = normalize(cameraPosition - vWorldPosAO);
        vec3 keyDirF = normalize(vec3(2.5, 3.8, 3.1));
        vec3 rimDirF = normalize(vec3(-2.6, 2.15, -3.2));
        float fabRim = pow(1.0 - max(0.0, dot(nFab, vFab)), 2.6);
        float fabKeyGuard = 1.0 - smoothstep(0.25, 0.78, max(0.0, dot(nFab, keyDirF))) * 0.65;
        float fabRimDir = (smoothstep(-0.20, 0.65, dot(nFab, rimDirF)) * 0.75 + 0.25) * fabKeyGuard;
        float fabRimScale = clamp(uRimIntensity / 1.35, 0.0, 1.5);
        reflectedLight.indirectDiffuse += (diffuseColor.rgb * 0.48 + vec3(0.24, 0.34, 0.48)) * fabRim * fabRimDir * 0.18 * fabRimScale;
      `;

    const aoChunk = `#include <aomap_fragment>
      ${wrapSkinSnippet}
      if (uContactAo > 0.5) {
        float capAo = computeDualCapsuleAo(vWorldPosAO, normalize(vWorldNormAO), vBindPos);
        reflectedLight.indirectDiffuse *= capAo;
        reflectedLight.indirectSpecular *= mix(1.0, capAo, 0.92);
        reflectedLight.directDiffuse *= mix(1.0, capAo, 0.72);
        reflectedLight.directSpecular *= mix(1.0, capAo, 0.82);
      }`;

    // Blend Multires Level 3 -> Level 0 baked tangent-space normal map on athlete skin-like slots
    // using the exact Schüler cotangent frame (eliminates skewed tangents / neck UV banding).
    const headHairNormalAddon =
      slot === 'mat_head'
        ? `
        vec3 _nHair = evalAthleticHair(vBindPos, uHairFade);
        float _nHairM = _nHair.x * _nHair.y;
        float _sA = sin(abs(vBindPos.x) * 380.0 + (vBindPos.z - 0.045) * 140.0 + vBindPos.y * 90.0);
        float _sB = cos(vBindPos.y * 440.0 + (vBindPos.z - 0.045) * 280.0);
        vec3 hairGrain = (T * (_sA * invmax) + B * (_sB * invmax)) * (0.055 * _nHairM);
        perturb = mix(perturb, perturb * 0.40 + hairGrain, _nHairM);`
        : '';

    const applyBakedNormalChunk = hasBakedNormal && isSkinLike
      ? `#include <normal_fragment_maps>
      {
        vec3 bakedTS = texture2D(uAthleteNormal, vAthleteUv).xyz * 2.0 - 1.0;
        vec3 dp1 = dFdx(-vViewPosition);
        vec3 dp2 = dFdy(-vViewPosition);
        vec2 duv1 = dFdx(vAthleteUv);
        vec2 duv2 = dFdy(vAthleteUv);
        vec3 nBase = normalize(normal);
        vec3 dp2perp = cross(dp2, nBase);
        vec3 dp1perp = cross(nBase, dp1);
        vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
        vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
        float invmax = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-8));
        // Calibrated strength: crisp sculpted facial planes, deltoids & clavicles without neck banding
        float bakeStrength = ${(slot === 'mat_arm_lower' || slot === 'mat_leg_lower') ? '(uKitMode > 0.5 && uKitMode < 1.5 ? 0.0 : 0.34)' : slot === 'mat_head' ? '0.28' : '0.22'};
        vec3 perturb = (T * (bakedTS.x * invmax) + B * (bakedTS.y * invmax)) * bakeStrength;
        ${headHairNormalAddon}
        float plen = length(perturb);
        if (plen > 0.26) perturb *= 0.26 / plen;
        normal = normalize(nBase + perturb);
      }`
      : slot === 'mat_rashguard' && hasBakedNormal && hasNeckSkinTex
        ? `#include <normal_fragment_maps>
      {
        // Above the analytical crew-neck curve, zero out lycraBump completely and apply
        // exact mat_skin micro-normal + baked L3 normal (1:1 match -> invisible neck seam).
        float _nCollarY = 1.538 - 0.022 * clamp((vBindPos.z + 0.02) / 0.10, 0.0, 1.0);
        float _nCollarD = vBindPos.y - _nCollarY;
        float _nCollarAA = max(0.0009, fwidth(_nCollarD) * 1.15);
        float _nSkinM = smoothstep(-_nCollarAA, _nCollarAA, _nCollarD) * (1.0 - smoothstep(0.122, 0.128, abs(vBindPos.x)));
        if (_nSkinM > 0.001) {
          vec3 nGeom = normalize(nonPerturbedNormal);
          vec3 dp1 = dFdx(-vViewPosition);
          vec3 dp2 = dFdy(-vViewPosition);
          vec2 duv1 = dFdx(vAthleteUv);
          vec2 duv2 = dFdy(vAthleteUv);
          vec3 dp2perp = cross(dp2, nGeom);
          vec3 dp1perp = cross(nGeom, dp1);
          vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
          vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
          float invmax = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-8));
          vec3 microTS = texture2D(uNeckSkinNormal, vAthleteUv * 4.0).xyz * 2.0 - 1.0;
          vec3 bakedTS = texture2D(uAthleteNormal, vAthleteUv).xyz * 2.0 - 1.0;
          vec3 pMicro = (T * (microTS.x * invmax) + B * (microTS.y * invmax)) * 0.24;
          vec3 pBaked = (T * (bakedTS.x * invmax) + B * (bakedTS.y * invmax)) * 0.22;
          float plen = length(pBaked);
          if (plen > 0.25) pBaked *= 0.25 / plen;
          vec3 nSkinExact = normalize(nGeom + pMicro + pBaked);
          normal = normalize(mix(normal, nSkinExact, _nSkinM));
        }
      }`
        : '#include <normal_fragment_maps>';

    const sheenNeckChunk =
      slot === 'mat_head'
        ? `#include <lights_physical_fragment>
        {
          vec3 _hh = evalAthleticHair(vBindPos, uHairFade);
          float _hhM = _hh.x * smoothstep(0.12, 0.85, _hh.y);
          #ifdef USE_CLEARCOAT
            material.clearcoat *= (1.0 - _hhM);
          #endif
          #ifdef USE_SHEEN
            material.sheenColor = mix(material.sheenColor, uHairColor * 0.50 + vec3(0.06, 0.07, 0.08), _hhM);
            material.sheenRoughness = mix(material.sheenRoughness, 0.62, _hhM);
          #endif
        }`
        : slot === 'mat_rashguard'
          ? `#include <lights_physical_fragment>
        {
          float _shCollarY = 1.538 - 0.022 * clamp((vBindPos.z + 0.02) / 0.10, 0.0, 1.0);
          float _shCollarD = vBindPos.y - _shCollarY;
          float _shCollarAA = max(0.0009, fwidth(_shCollarD) * 1.15);
          float _shSkinM = smoothstep(-_shCollarAA, _shCollarAA, _shCollarD) * (1.0 - smoothstep(0.122, 0.128, abs(vBindPos.x)));
          #ifdef USE_SHEEN
            material.sheenColor = mix(material.sheenColor, vec3(0.1285, 0.0370, 0.0168), _shSkinM);
            material.sheenRoughness = mix(material.sheenRoughness, 0.72, _shSkinM);
          #endif
          #ifdef USE_CLEARCOAT
            material.clearcoat = 0.07 * _shSkinM;
          #endif
        }`
          : slot === 'mat_skin'
            ? `#include <lights_physical_fragment>
        {
          float _skCCY = 1.538 - 0.022 * clamp((vBindPos.z + 0.02) / 0.10, 0.0, 1.0);
          float _skCCD = vBindPos.y - _skCCY;
          float _skCCAA = max(0.0009, fwidth(_skCCD) * 1.15);
          float _skInCol = (1.0 - smoothstep(-_skCCAA, _skCCAA, _skCCD)) * smoothstep(-0.028 - _skCCAA, -0.025 + _skCCAA, _skCCD) * (1.0 - smoothstep(0.122, 0.128, abs(vBindPos.x)));
          #ifdef USE_CLEARCOAT
            material.clearcoat *= (1.0 - _skInCol);
          #endif
          #ifdef USE_SHEEN
            material.sheenColor = mix(material.sheenColor, vec3(0.08, 0.13, 0.22), _skInCol);
            material.sheenRoughness = mix(material.sheenRoughness, 0.70, _skInCol);
          #endif
        }`
            : '#include <lights_physical_fragment>';

    const iblNeckChunk =
      slot === 'mat_rashguard'
        ? `#include <lights_fragment_maps>
        {
          float _iblCollarY = 1.538 - 0.022 * clamp((vBindPos.z + 0.02) / 0.10, 0.0, 1.0);
          float _iblCollarD = vBindPos.y - _iblCollarY;
          float _iblCollarAA = max(0.0009, fwidth(_iblCollarD) * 1.15);
          float _iblSkinM = smoothstep(-_iblCollarAA, _iblCollarAA, _iblCollarD) * (1.0 - smoothstep(0.122, 0.128, abs(vBindPos.x)));
          #if defined( RE_IndirectDiffuse )
            iblIrradiance *= mix(1.0, 0.75, _iblSkinM);
          #endif
          #if defined( RE_IndirectSpecular )
            radiance *= mix(1.0, 0.75, _iblSkinM);
            #ifdef USE_CLEARCOAT
              clearcoatRadiance *= mix(1.0, 0.75, _iblSkinM);
            #endif
          #endif
        }`
        : slot === 'mat_skin'
          ? `#include <lights_fragment_maps>
        {
          float _skIblY = 1.538 - 0.022 * clamp((vBindPos.z + 0.02) / 0.10, 0.0, 1.0);
          float _skIblD = vBindPos.y - _skIblY;
          float _skIblAA = max(0.0009, fwidth(_skIblD) * 1.15);
          float _skInColIbl = (1.0 - smoothstep(-_skIblAA, _skIblAA, _skIblD)) * smoothstep(-0.028 - _skIblAA, -0.025 + _skIblAA, _skIblD) * (1.0 - smoothstep(0.122, 0.128, abs(vBindPos.x)));
          #if defined( RE_IndirectDiffuse )
            iblIrradiance *= mix(1.0, 1.3333, _skInColIbl);
          #endif
          #if defined( RE_IndirectSpecular )
            radiance *= mix(1.0, 1.3333, _skInColIbl);
          #endif
        }`
          : '#include <lights_fragment_maps>';

    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', commonFrag)
      .replace('#include <color_fragment>', colorChunk)
      .replace('#include <roughnessmap_fragment>', roughnessChunk)
      .replace('#include <normal_fragment_maps>', applyBakedNormalChunk)
      .replace('#include <lights_physical_fragment>', sheenNeckChunk)
      .replace('#include <lights_fragment_maps>', iblNeckChunk)
      .replace('#include <aomap_fragment>', aoChunk);
  };
}

export interface FighterRigInstance {
  group: THREE.Group;
  applyPose: (pose: SolvedPlayerPose) => void;
  applyRestPose: () => void;
  updateAoCapsules: (selfPl: PlayerJoints | null, oppPl: PlayerJoints | null, thicknessScale?: number) => void;
  setDebugAxes: (visible: boolean) => void;
  updateConfig: (cfg: Grapple3DConfig) => void;
  dispose: () => void;
}

export function createFighterRig(
  asset: LoadedGrapplerAsset,
  playerIndex: 0 | 1,
  cfg: Grapple3DConfig
): FighterRigInstance {
  const pal: PlayerPalette = cfg.players[playerIndex];
  const tex = asset.textures;

  const oppA = Array.from({ length: OPP_CAP_COUNT }, () => new THREE.Vector3(0, -10, 0));
  const oppB = Array.from({ length: OPP_CAP_COUNT }, () => new THREE.Vector3(0, -10, 0));
  const oppR = new Array<number>(OPP_CAP_COUNT).fill(0);
  const selfA = [new THREE.Vector3(0, -10, 0), new THREE.Vector3(0, -10, 0)];
  const selfB = [new THREE.Vector3(0, -10, 0), new THREE.Vector3(0, -10, 0)];
  const selfR = [0, 0];

  const boneDqR = Array.from({ length: DQS_BONE_COUNT }, () => new THREE.Vector4(0, 0, 0, 1));
  const boneDqD = Array.from({ length: DQS_BONE_COUNT }, () => new THREE.Vector4(0, 0, 0, 0));
  const jointDrivers = createJointDeformDrivers();

  const sharedUniforms: UniformBag = {
    uKitMode: { value: kitModeToFloat(cfg.kitStyle) },
    uContactAo: { value: cfg.contactAo ? 1.0 : 0.0 },
    uLimbScale: { value: cfg.limbThicknessScale },
    uRimIntensity: { value: cfg.rimIntensity },
    uSkinColor: { value: new THREE.Color(pal.skin) },
    uHairColor: { value: new THREE.Color(pal.hair) },
    uHairFade: { value: pal.hairFadeHeight ?? 0.0 },
    uSleeveColor: { value: new THREE.Color(pal.sleeve) },
    uSpatsColor: { value: new THREE.Color(pal.spats) },
    uPanelDark: { value: new THREE.Color(pal.panelDark) },
    uStripeColor: { value: new THREE.Color(pal.stripe) },
    uAccentColor: { value: new THREE.Color(pal.accent) },
    uOppA: { value: oppA },
    uOppB: { value: oppB },
    uOppR: { value: oppR },
    uSelfA: { value: selfA },
    uSelfB: { value: selfB },
    uSelfR: { value: selfR },
    uBoneDqR: { value: boneDqR },
    uBoneDqD: { value: boneDqD },
    uShoulderL: { value: jointDrivers.shoulderL },
    uShoulderR: { value: jointDrivers.shoulderR },
    uHipL: { value: jointDrivers.hipL },
    uHipR: { value: jointDrivers.hipR },
    uKneeL: { value: jointDrivers.kneeL },
    uKneeR: { value: jointDrivers.kneeR },
  };

  const createdMaterials: Array<{ mat: THREE.MeshPhysicalMaterial; slot: MaterialSlotName }> = [];
  const matCache = new Map<MaterialSlotName, THREE.MeshPhysicalMaterial>();

  const getMaterial = (slot: MaterialSlotName) => {
    const existing = matCache.get(slot);
    if (existing) return existing;

    let mat: THREE.MeshPhysicalMaterial;
    if (slot === 'mat_head') {
      // Unified warm athletic skin material matching mat_skin for zero seam at neck/collar
      mat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(pal.skin),
        normalMap: tex.skinNormal,
        normalScale: new THREE.Vector2(0.15, 0.15),
        roughnessMap: tex.skinRough,
        roughness: 0.58,
        metalness: 0.0,
        clearcoat: 0.07,
        clearcoatRoughness: 0.50,
        sheen: 0.22,
        sheenRoughness: 0.72,
        sheenColor: new THREE.Color('#c9724e'),
        envMapIntensity: 0.24,
        vertexColors: true,
      });
    } else if (slot === 'mat_rashguard') {
      mat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(pal.rashguard),
        bumpMap: tex.lycraBump,
        bumpScale: 0.0055,
        roughnessMap: tex.lycraRough,
        roughness: Math.min(0.92, Math.max(0.82, cfg.roughness)),
        metalness: 0.0,
        clearcoat: 0.07,
        clearcoatRoughness: 0.50,
        sheen: 0.45,
        sheenRoughness: 0.70,
        sheenColor: new THREE.Color(pal.accent).lerp(new THREE.Color('#dbe8ff'), 0.35),
        envMapIntensity: 0.32,
        vertexColors: true,
      });
    } else if (slot === 'mat_shorts') {
      mat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(pal.shorts),
        bumpMap: tex.ripstopBump,
        bumpScale: 0.0072,
        roughnessMap: tex.ripstopRough,
        roughness: Math.min(0.94, Math.max(0.84, cfg.roughness + 0.04)),
        metalness: 0.0,
        clearcoat: 0.0,
        sheen: 0.45,
        sheenRoughness: 0.70,
        sheenColor: new THREE.Color('#8ba0bd'),
        envMapIntensity: 0.30,
        vertexColors: true,
      });
    } else if (slot === 'mat_arm_lower' || slot === 'mat_leg_lower' || slot === 'mat_skin') {
      const isFabric = cfg.kitStyle === 'long' && (slot === 'mat_arm_lower' || slot === 'mat_leg_lower');
      mat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(pal.skin),
        normalMap: isFabric ? null : tex.skinNormal,
        normalScale: new THREE.Vector2(0.24, 0.24),
        bumpMap: isFabric ? tex.lycraBump : null,
        bumpScale: isFabric ? 0.0052 : 0.0,
        roughnessMap: isFabric ? tex.lycraRough : tex.skinRough,
        roughness: isFabric ? Math.min(0.92, Math.max(0.82, cfg.roughness)) : 0.58,
        metalness: 0.0,
        clearcoat: isFabric ? 0.0 : 0.07,
        clearcoatRoughness: 0.50,
        sheen: isFabric ? 0.45 : 0.22,
        sheenRoughness: isFabric ? 0.70 : 0.72,
        sheenColor: isFabric
          ? new THREE.Color(pal.accent).lerp(new THREE.Color('#dbe8ff'), 0.35)
          : new THREE.Color('#c9724e'),
        envMapIntensity: isFabric ? 0.32 : 0.24,
        vertexColors: true,
      });
    } else if (slot === 'mat_palm') {
      mat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(pal.palm),
        normalMap: tex.skinNormal,
        normalScale: new THREE.Vector2(0.22, 0.22),
        roughnessMap: tex.skinRough,
        roughness: 0.61,
        metalness: 0.0,
        clearcoat: 0.06,
        clearcoatRoughness: 0.50,
        sheen: 0.20,
        sheenRoughness: 0.74,
        sheenColor: new THREE.Color('#c4704d'),
        envMapIntensity: 0.23,
        vertexColors: true,
      });
    } else {
      mat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(pal.sole),
        normalMap: tex.skinNormal,
        normalScale: new THREE.Vector2(0.26, 0.26),
        roughnessMap: tex.skinRough,
        roughness: 0.62,
        metalness: 0.0,
        clearcoat: 0.05,
        clearcoatRoughness: 0.50,
        sheen: 0.16,
        sheenRoughness: 0.76,
        sheenColor: new THREE.Color('#b86847'),
        envMapIntensity: 0.22,
        vertexColors: true,
      });
    }

    // Closed body meshes: FrontSide only prevents double-sided depth/shadow striping in ULTRA GTAO
    mat.side = THREE.FrontSide;
    injectSkinnedAthleteShader(
      mat,
      slot,
      sharedUniforms,
      tex.athleteNormal ?? null,
      tex.skinNormal,
      tex.skinRough
    );
    matCache.set(slot, mat);
    createdMaterials.push({ mat, slot });
    return mat;
  };

  const group = SkeletonUtils.clone(asset.templateRoot) as THREE.Group;
  const bonesByName: Record<string, THREE.Object3D> = {};
  const axesHelpers: THREE.AxesHelper[] = [];
  let skeletonBones: THREE.Bone[] = [];

  group.traverse((obj) => {
    if (obj instanceof THREE.SkinnedMesh || obj instanceof THREE.Mesh) {
      if (obj instanceof THREE.SkinnedMesh && skeletonBones.length === 0 && obj.skeleton?.bones?.length) {
        skeletonBones = obj.skeleton.bones;
      }
      obj.castShadow = true;
      obj.receiveShadow = true;
      obj.frustumCulled = false;
      const origMat = obj.material as THREE.Material | THREE.Material[];
      if (Array.isArray(origMat)) {
        obj.material = origMat.map((m) => getMaterial((m.name as MaterialSlotName) || 'mat_skin'));
      } else {
        obj.material = getMaterial((origMat?.name as MaterialSlotName) || 'mat_skin');
      }
    }
    if (obj.name && obj.name in asset.meta.segments) {
      bonesByName[obj.name] = obj;
      if (AXES_BONES.has(obj.name)) {
        const axes = new THREE.AxesHelper(0.14);
        axes.visible = false;
        obj.add(axes);
        axesHelpers.push(axes);
      }
    }
  });

  // Precompute rest-pose quaternions, inverses & positions in exact JOINTS_0 order for zero-drift rigid DQS + PSD
  const restQuats = skeletonBones.map((b) => {
    const seg = asset.meta.segments[b.name];
    if (!seg) return new THREE.Quaternion();
    const [x, y, z, w] = seg.restQuaternionXYZW;
    return new THREE.Quaternion(x, y, z, w).normalize();
  });
  const restQuatsInv = restQuats.map((q) => q.clone().invert());
  const restPositions = skeletonBones.map((b) => {
    const seg = asset.meta.segments[b.name];
    return seg ? new THREE.Vector3(seg.restPosition[0], seg.restPosition[1], seg.restPosition[2]) : new THREE.Vector3();
  });
  const _dqQ = new THREE.Quaternion();
  const _dqT = new THREE.Vector3();
  const syncRigidDualQuats = () => {
    const n = Math.min(DQS_BONE_COUNT, skeletonBones.length);
    for (let i = 0; i < n; i++) {
      const b = skeletonBones[i];
      _dqQ.copy(b.quaternion).multiply(restQuatsInv[i]).normalize();
      _dqT.copy(restPositions[i]).applyQuaternion(_dqQ);
      const tx = b.position.x - _dqT.x;
      const ty = b.position.y - _dqT.y;
      const tz = b.position.z - _dqT.z;
      boneDqR[i].set(_dqQ.x, _dqQ.y, _dqQ.z, _dqQ.w);
      boneDqD[i].set(
        0.5 * (tx * _dqQ.w + ty * _dqQ.z - tz * _dqQ.y),
        0.5 * (ty * _dqQ.w + tz * _dqQ.x - tx * _dqQ.z),
        0.5 * (tz * _dqQ.w + tx * _dqQ.y - ty * _dqQ.x),
        0.5 * (-tx * _dqQ.x - ty * _dqQ.y - tz * _dqQ.z)
      );
    }
    updateJointDeformDrivers(jointDrivers, skeletonBones, restQuats, restQuatsInv);
  };

  return {
    group,
    applyPose(pose: SolvedPlayerPose) {
      for (const [name, tf] of Object.entries(pose)) {
        const bone = bonesByName[name];
        if (!bone) continue;
        bone.position.copy(tf.position);
        bone.quaternion.copy(tf.quaternion);
        bone.scale.copy(tf.scale);
      }
      syncRigidDualQuats();
    },
    applyRestPose() {
      for (const [name, info] of Object.entries(asset.meta.segments)) {
        const bone = bonesByName[name];
        if (!bone) continue;
        bone.position.set(info.restPosition[0], info.restPosition[1], info.restPosition[2]);
        bone.quaternion.set(
          info.restQuaternionXYZW[0],
          info.restQuaternionXYZW[1],
          info.restQuaternionXYZW[2],
          info.restQuaternionXYZW[3]
        );
        bone.scale.set(1, 1, 1);
      }
      syncRigidDualQuats();
    },
    updateAoCapsules(selfPl: PlayerJoints | null, oppPl: PlayerJoints | null, s = 0.92) {
      if (!oppPl) {
        for (let i = 0; i < OPP_CAP_COUNT; i++) oppR[i] = 0;
      } else {
        const setCap = (idx: number, a: THREE.Vector3, b: THREE.Vector3, r: number) => {
          oppA[idx].copy(a);
          oppB[idx].copy(b);
          oppR[idx] = r;
        };
        const hipMidX = 0.5 * (oppPl.LeftHip.x + oppPl.RightHip.x);
        const hipMidY = 0.5 * (oppPl.LeftHip.y + oppPl.RightHip.y);
        const hipMidZ = 0.5 * (oppPl.LeftHip.z + oppPl.RightHip.z);
        setCap(0, oppPl.Core, oppPl.Neck, 0.122 * s);
        setCap(1, oppPl.LeftHip, oppPl.RightHip, 0.112 * s);
        setCap(2, oppPl.Head, oppPl.Head, 0.100);
        setCap(3, oppPl.LeftShoulder, oppPl.LeftElbow, 0.060 * s);
        setCap(4, oppPl.RightShoulder, oppPl.RightElbow, 0.060 * s);
        setCap(5, oppPl.LeftElbow, oppPl.LeftWrist, 0.048 * s);
        setCap(6, oppPl.RightElbow, oppPl.RightWrist, 0.048 * s);
        setCap(7, oppPl.LeftHip, oppPl.LeftKnee, 0.088 * s);
        setCap(8, oppPl.RightHip, oppPl.RightKnee, 0.088 * s);
        setCap(9, oppPl.LeftKnee, oppPl.LeftAnkle, 0.058 * s);
        setCap(10, oppPl.RightKnee, oppPl.RightAnkle, 0.058 * s);
        oppA[11].set(hipMidX, hipMidY, hipMidZ);
        oppB[11].copy(oppPl.Core);
        oppR[11] = 0.112 * s;
      }

      if (!selfPl) {
        selfR[0] = 0;
        selfR[1] = 0;
      } else {
        selfA[0].copy(selfPl.Core);
        selfB[0].copy(selfPl.Neck);
        selfR[0] = 0.116 * s;
        selfA[1].copy(selfPl.LeftHip);
        selfB[1].copy(selfPl.RightHip);
        selfR[1] = 0.106 * s;
      }
    },
    setDebugAxes(visible: boolean) {
      for (const a of axesHelpers) a.visible = visible;
    },
    updateConfig(nextCfg: Grapple3DConfig) {
      const np = nextCfg.players[playerIndex];
      const isLong = nextCfg.kitStyle === 'long';
      sharedUniforms.uKitMode.value = kitModeToFloat(nextCfg.kitStyle);
      sharedUniforms.uContactAo.value = nextCfg.contactAo ? 1.0 : 0.0;
      sharedUniforms.uLimbScale.value = nextCfg.limbThicknessScale;
      sharedUniforms.uRimIntensity.value = nextCfg.rimIntensity;
      sharedUniforms.uSkinColor.value.set(np.skin);
      sharedUniforms.uHairColor.value.set(np.hair);
      sharedUniforms.uHairFade.value = np.hairFadeHeight ?? 0.0;
      sharedUniforms.uSleeveColor.value.set(np.sleeve);
      sharedUniforms.uSpatsColor.value.set(np.spats);
      sharedUniforms.uPanelDark.value.set(np.panelDark);
      sharedUniforms.uStripeColor.value.set(np.stripe);
      sharedUniforms.uAccentColor.value.set(np.accent);

      for (const { mat, slot } of createdMaterials) {
        if (slot === 'mat_rashguard') {
          mat.color.set(np.rashguard);
          mat.roughness = Math.min(0.92, Math.max(0.82, nextCfg.roughness));
        } else if (slot === 'mat_shorts') {
          mat.color.set(np.shorts);
          mat.roughness = Math.min(0.94, Math.max(0.84, nextCfg.roughness + 0.04));
        } else if (slot === 'mat_arm_lower' || slot === 'mat_leg_lower') {
          mat.color.set(np.skin);
          mat.normalMap = isLong ? null : tex.skinNormal;
          mat.normalScale.set(0.24, 0.24);
          mat.bumpMap = isLong ? tex.lycraBump : null;
          mat.bumpScale = isLong ? 0.0052 : 0.0;
          mat.roughnessMap = isLong ? tex.lycraRough : tex.skinRough;
          mat.roughness = isLong ? Math.min(0.92, Math.max(0.82, nextCfg.roughness)) : 0.58;
          mat.clearcoat = isLong ? 0.0 : 0.07;
          mat.clearcoatRoughness = 0.50;
          mat.sheen = isLong ? 0.45 : 0.22;
          mat.sheenRoughness = isLong ? 0.70 : 0.72;
          if (isLong) {
            _scratchColorA.set(np.accent).lerp(_scratchColorB.set('#dbe8ff'), 0.35);
            mat.sheenColor.copy(_scratchColorA);
          } else {
            mat.sheenColor.set('#c9724e');
          }
          mat.envMapIntensity = isLong ? 0.32 : 0.24;
          mat.needsUpdate = true;
        } else if (slot === 'mat_skin' || slot === 'mat_head') {
          mat.color.set(np.skin);
        } else if (slot === 'mat_palm') {
          mat.color.set(np.palm);
        } else if (slot === 'mat_sole') {
          mat.color.set(np.sole);
        }
      }
    },
    dispose() {
      for (const { mat } of createdMaterials) mat.dispose();
      for (const a of axesHelpers) {
        a.parent?.remove(a);
        a.geometry.dispose();
        const m = a.material as THREE.Material | THREE.Material[];
        if (Array.isArray(m)) m.forEach((x) => x.dispose());
        else m.dispose();
      }
      // Shared textures belong to assetCache so both rigs share GPU memory safely
    },
  };
}

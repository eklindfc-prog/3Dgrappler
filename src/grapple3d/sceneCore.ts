import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import * as SkeletonUtils from 'three/examples/jsm/utils/SkeletonUtils.js';
import { Grapple3DConfig, PlayerPalette, ResolvedQuality, resolveQualityTier, THEME_SURFACES } from './config';
import { DecodedFrame, PlayerJoints } from './decoder';
import { SegmentMetaFile, SolvedPlayerPose } from './poseSolver';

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
  lycraNormal: THREE.Texture;
  ripstopNormal: THREE.Texture;
  skinNormal: THREE.Texture;
  tatamiDark: THREE.Texture;
  tatamiLight: THREE.Texture;
  faceP0Albedo: THREE.Texture;
  faceP0Rough: THREE.Texture;
  faceP1Albedo: THREE.Texture;
  faceP1Rough: THREE.Texture;
  dispose: () => void;
}

export interface LoadedGrapplerAsset {
  templateRoot: THREE.Group;
  meta: SegmentMetaFile;
  textures: SharedTexturePack;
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

let faceDiagnosticsLogged = false;

async function logFaceTextureStatus(url: string, tex: THREE.Texture, usedFallback: boolean): Promise<void> {
  const resolvedUrl = new URL(url, window.location.href).href;
  let statusText = 'unknown';
  try {
    let res = await fetch(resolvedUrl, { method: 'HEAD' });
    if (!res.ok && res.status === 405) {
      res = await fetch(resolvedUrl, { method: 'GET' });
    }
    statusText = `${res.status} ${res.statusText || ''}`.trim();
  } catch (err) {
    statusText = `fetch error: ${err instanceof Error ? err.message : String(err)}`;
  }
  const img = tex.image as { width?: number; height?: number } | undefined;
  const dims = img?.width && img?.height ? `${img.width}x${img.height}` : 'unknown';
  if (usedFallback) {
    console.warn(`[grapple3d] Face texture fallback active: ${resolvedUrl} (HTTP ${statusText}, size ${dims})`);
  } else {
    console.info(`[grapple3d] Face texture loaded: ${resolvedUrl} (HTTP ${statusText}, size ${dims}, flipY=${tex.flipY}, colorSpace=${tex.colorSpace})`);
  }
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

async function loadSharedTextures(base: string, maxAniso = 8): Promise<SharedTexturePack> {
  const loader = new THREE.TextureLoader();
  const tDir = `${base}/textures`;
  const faceP0Url = `${tDir}/face_p0_albedo.webp`;
  const faceP1Url = `${tDir}/face_p1_albedo.webp`;
  const [
    lycraNormalRes,
    ripstopNormalRes,
    skinNormalRes,
    tatamiDarkRes,
    tatamiLightRes,
    faceP0AlbedoRes,
    faceP0RoughRes,
    faceP1AlbedoRes,
    faceP1RoughRes,
  ] = await Promise.all([
    loadTextureSafe(loader, `${tDir}/lycra_normal.png`, { repeat: 4, maxAniso, fallbackRgb: [128, 128, 255] }),
    loadTextureSafe(loader, `${tDir}/ripstop_normal.png`, { repeat: 4, maxAniso, fallbackRgb: [128, 128, 255] }),
    loadTextureSafe(loader, `${tDir}/skin_normal.png`, { repeat: 3, maxAniso, fallbackRgb: [128, 128, 255] }),
    loadTextureSafe(loader, `${tDir}/tatami_dark.webp`, { srgb: true, repeat: 9, maxAniso, fallbackRgb: [31, 37, 47] }),
    loadTextureSafe(loader, `${tDir}/tatami_light.webp`, { srgb: true, repeat: 9, maxAniso, fallbackRgb: [207, 214, 224] }),
    loadTextureSafe(loader, faceP0Url, { srgb: true, maxAniso, fallbackRgb: [200, 146, 114] }),
    loadTextureSafe(loader, `${tDir}/face_p0_rough.png`, { maxAniso, fallbackRgb: [164, 164, 164] }),
    loadTextureSafe(loader, faceP1Url, { srgb: true, maxAniso, fallbackRgb: [181, 127, 97] }),
    loadTextureSafe(loader, `${tDir}/face_p1_rough.png`, { maxAniso, fallbackRgb: [164, 164, 164] }),
  ]);

  if (!faceDiagnosticsLogged && typeof window !== 'undefined') {
    faceDiagnosticsLogged = true;
    void Promise.all([
      logFaceTextureStatus(faceP0Url, faceP0AlbedoRes.tex, faceP0AlbedoRes.usedFallback),
      logFaceTextureStatus(faceP1Url, faceP1AlbedoRes.tex, faceP1AlbedoRes.usedFallback),
    ]);
  }

  const lycraNormal = lycraNormalRes.tex;
  const ripstopNormal = ripstopNormalRes.tex;
  const skinNormal = skinNormalRes.tex;
  const tatamiDark = tatamiDarkRes.tex;
  const tatamiLight = tatamiLightRes.tex;
  const faceP0Albedo = faceP0AlbedoRes.tex;
  const faceP0Rough = faceP0RoughRes.tex;
  const faceP1Albedo = faceP1AlbedoRes.tex;
  const faceP1Rough = faceP1RoughRes.tex;

  const all = [
    lycraNormal,
    ripstopNormal,
    skinNormal,
    tatamiDark,
    tatamiLight,
    faceP0Albedo,
    faceP0Rough,
    faceP1Albedo,
    faceP1Rough,
  ];
  return {
    lycraNormal,
    ripstopNormal,
    skinNormal,
    tatamiDark,
    tatamiLight,
    faceP0Albedo,
    faceP0Rough,
    faceP1Albedo,
    faceP1Rough,
    dispose() {
      for (const t of all) t.dispose();
    },
  };
}

function createGymSoftboxEnvironment(renderer: THREE.WebGLRenderer): { tex: THREE.Texture; dispose: () => void } {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color('#141922');

  const boxGeo = new THREE.PlaneGeometry(1, 1);
  const addSoftbox = (pos: [number, number, number], scale: [number, number], color: string, intensity: number) => {
    const mat = new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(intensity), side: THREE.DoubleSide });
    const mesh = new THREE.Mesh(boxGeo, mat);
    mesh.position.set(pos[0], pos[1], pos[2]);
    mesh.scale.set(scale[0], scale[1], 1);
    mesh.lookAt(0, 0, 0);
    envScene.add(mesh);
    return mat;
  };

  const mats = [
    addSoftbox([0, 6.5, 0], [8.5, 8.5], '#fffbf5', 2.0),
    addSoftbox([4.5, 3.8, 4.0], [5.0, 4.0], '#fff3e4', 1.55),
    addSoftbox([-5.0, 3.2, -4.5], [5.5, 4.0], '#c9e0ff', 1.35),
    addSoftbox([-4.5, 2.2, 4.0], [4.5, 3.5], '#d9e3f0', 0.70),
    addSoftbox([0, -4.0, 0], [10.0, 10.0], '#242b36', 0.45),
  ];

  const rt = pmrem.fromScene(envScene, 0.08);
  boxGeo.dispose();
  mats.forEach((m) => m.dispose());
  pmrem.dispose();

  return {
    tex: rt.texture,
    dispose() {
      rt.dispose();
    },
  };
}

export function loadGrapplerAsset(assetBaseUrl = './assets'): Promise<LoadedGrapplerAsset> {
  const base = assetBaseUrl.replace(/\/+$/, '');
  const existing = assetCache.get(base);
  if (existing) return existing;

  const promise = (async () => {
    const [metaRes, gltf, textures] = await Promise.all([
      fetch(`${base}/segment_meta.json`),
      new GLTFLoader().loadAsync(`${base}/grappler_clean.glb`),
      loadSharedTextures(base, 8),
    ]);
    if (!metaRes.ok) throw new Error(`Failed to load ${base}/segment_meta.json (${metaRes.status})`);
    const meta = (await metaRes.json()) as SegmentMetaFile;
    return { templateRoot: gltf.scene, meta, textures };
  })().catch((err) => {
    // Evict failed promise so retries can recover cleanly
    assetCache.delete(base);
    throw err;
  });

  assetCache.set(base, promise);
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
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.98;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const envRig = createGymSoftboxEnvironment(renderer);
  scene.environment = envRig.tex;

  const surf = THEME_SURFACES[cfg.theme];
  scene.environmentIntensity = cfg.envIntensity;
  scene.background = new THREE.Color(surf.bg);

  const hemi = new THREE.HemisphereLight('#ffffff', '#5a687a', 0.48);
  scene.add(hemi);

  const keyLight = new THREE.DirectionalLight('#fffaf2', cfg.keyIntensity);
  keyLight.position.set(2.4, 5.2, 2.8);
  keyLight.castShadow = true;
  const shadowRes = qTier === 'mobile' ? 1024 : 2048;
  keyLight.shadow.mapSize.set(shadowRes, shadowRes);
  keyLight.shadow.camera.near = 0.6;
  keyLight.shadow.camera.far = 13;
  keyLight.shadow.camera.left = -1.85;
  keyLight.shadow.camera.right = 1.85;
  keyLight.shadow.camera.top = 1.85;
  keyLight.shadow.camera.bottom = -1.85;
  keyLight.shadow.bias = -0.0003;
  keyLight.shadow.normalBias = 0.012;
  scene.add(keyLight);
  scene.add(keyLight.target);

  const rimLight = new THREE.DirectionalLight('#cce2ff', cfg.rimIntensity);
  rimLight.position.set(-3.0, 3.2, -3.4);
  scene.add(rimLight);

  const maxAniso = renderer.capabilities.getMaxAnisotropy();
  let sharedTex: SharedTexturePack | null = initialTextures ?? null;
  let lastTheme = cfg.theme;

  const floorContacts: THREE.Vector4[] = Array.from({ length: FLOOR_CONTACT_COUNT }, () => new THREE.Vector4(0, 5, 0, 0.01));
  const uFloorAoEnabled = { value: cfg.contactAo ? 1.0 : 0.0 };

  const matGeo = new THREE.CircleGeometry(5.8, 72);
  const initialMap = sharedTex ? (cfg.theme === 'dark' ? sharedTex.tatamiDark : sharedTex.tatamiLight) : null;
  const matMaterial = new THREE.MeshStandardMaterial({
    color: initialMap ? new THREE.Color('#ffffff') : new THREE.Color(surf.matBase),
    map: initialMap,
    roughness: 0.90,
    metalness: 0.0,
  });
  matMaterial.customProgramCacheKey = () => 'gl-v91-tatami-floor-contact-ao';
  matMaterial.onBeforeCompile = (shader) => {
    shader.uniforms.uFloorContacts = { value: floorContacts };
    shader.uniforms.uFloorAoEnabled = uFloorAoEnabled;
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', `#include <common>\nvarying vec3 vFloorWorldPos;`)
      .replace('#include <begin_vertex>', `#include <begin_vertex>\nvFloorWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;`);
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        varying vec3 vFloorWorldPos;
        uniform vec4 uFloorContacts[${FLOOR_CONTACT_COUNT}];
        uniform float uFloorAoEnabled;`
      )
      .replace(
        '#include <aomap_fragment>',
        `#include <aomap_fragment>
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
              floorOcc += prox * hFade * 0.42;
            }
          }
          float floorAo = clamp(1.0 - floorOcc * 0.68, 0.46, 1.0);
          reflectedLight.indirectDiffuse *= floorAo;
          reflectedLight.directDiffuse *= mix(1.0, floorAo, 0.35);
        }`
      );
  };

  const matMesh = new THREE.Mesh(matGeo, matMaterial);
  matMesh.rotation.x = -Math.PI / 2;
  matMesh.receiveShadow = true;
  scene.add(matMesh);

  const applyMatTheme = (theme: Grapple3DConfig['theme']) => {
    const nextSurf = THEME_SURFACES[theme];
    if (sharedTex) {
      matMaterial.color.set('#ffffff');
      matMaterial.map = theme === 'dark' ? sharedTex.tatamiDark : sharedTex.tatamiLight;
    } else {
      matMaterial.color.set(nextSurf.matBase);
      matMaterial.map = null;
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
      applyMatTheme(lastTheme);
    },
    updateConfig(next: Grapple3DConfig) {
      const nextSurf = THEME_SURFACES[next.theme];
      scene.environmentIntensity = next.envIntensity;
      scene.background = new THREE.Color(nextSurf.bg);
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
    },
    updateFrameContact(frame: DecodedFrame | null, center?: THREE.Vector3) {
      if (center) {
        keyLight.target.position.set(center.x, 0, center.z);
        keyLight.position.set(center.x + 2.4, 5.2, center.z + 2.8);
      }
      if (!frame) {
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
      scene.remove(hemi, keyLight, keyLight.target, rimLight, matMesh);
      if (keyLight.shadow.map) {
        keyLight.shadow.map.dispose();
        keyLight.shadow.map = null;
      }
      scene.environment = null;
      envRig.dispose();
      matGeo.dispose();
      matMaterial.dispose();
    },
  };
}

interface UniformBag {
  uKitMode: { value: number };
  uContactAo: { value: number };
  uSkinColor: { value: THREE.Color };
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
}

function kitModeToFloat(mode: Grapple3DConfig['kitStyle']): number {
  if (mode === 'long') return 1.0;
  if (mode === 'clean') return 2.0;
  return 0.0;
}

function injectSkinnedAthleteShader(
  mat: THREE.MeshPhysicalMaterial | THREE.MeshStandardMaterial,
  slot: MaterialSlotName,
  sharedUniforms: UniformBag
): void {
  const cacheKey = `gl-v91-skinned-${slot}`;
  mat.customProgramCacheKey = () => cacheKey;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uKitMode = sharedUniforms.uKitMode;
    shader.uniforms.uContactAo = sharedUniforms.uContactAo;
    shader.uniforms.uSkinColor = sharedUniforms.uSkinColor;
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

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        varying vec3 vBindPos;
        varying vec3 vWorldPosAO;
        varying vec3 vWorldNormAO;`
      )
      .replace(
        '#include <defaultnormal_vertex>',
        `#include <defaultnormal_vertex>
        vWorldNormAO = normalize(mat3(modelMatrix) * objectNormal);`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vBindPos = position;`
      )
      .replace(
        '#include <project_vertex>',
        `#include <project_vertex>
        vWorldPosAO = (modelMatrix * vec4(transformed, 1.0)).xyz;`
      );

    const commonFrag = `#include <common>
      varying vec3 vBindPos;
      varying vec3 vWorldPosAO;
      varying vec3 vWorldNormAO;
      uniform float uKitMode;
      uniform float uContactAo;
      uniform vec3 uSkinColor;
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

      float evalCapOcc(vec3 p, vec3 n, vec3 a, vec3 b, float rad, float strength) {
        if (rad <= 0.001) return 0.0;
        vec3 ba = b - a;
        float b2 = dot(ba, ba);
        float h = b2 > 1e-6 ? clamp(dot(p - a, ba) / b2, 0.0, 1.0) : 0.0;
        vec3 closest = a + ba * h;
        vec3 toCap = closest - p;
        float d = length(toCap);
        float surfDist = max(0.0, d - rad);
        if (surfDist >= 0.16) return 0.0;
        float facing = d > 1e-4 ? clamp(dot(n, toCap / d) * 0.65 + 0.35, 0.0, 1.0) : 0.7;
        float att = 1.0 - smoothstep(0.0, 0.16, surfDist);
        return att * att * facing * strength;
      }

      float computeDualCapsuleAo(vec3 p, vec3 n, vec3 bp) {
        float occ = 0.0;
        for (int i = 0; i < ${OPP_CAP_COUNT}; i++) {
          occ += evalCapOcc(p, n, uOppA[i], uOppB[i], uOppR[i], 0.44);
        }
        float isArmExt = smoothstep(0.22, 0.26, abs(bp.x)) * smoothstep(0.70, 0.85, bp.y);
        float isLegExt = smoothstep(0.62, 0.52, bp.y);
        float extMask = max(isArmExt, isLegExt);
        if (extMask > 0.01) {
          occ += evalCapOcc(p, n, uSelfA[0], uSelfB[0], uSelfR[0], 0.34 * extMask);
          occ += evalCapOcc(p, n, uSelfA[1], uSelfB[1], uSelfR[1], 0.30 * extMask);
        }
        float gProx = 1.0 - smoothstep(0.0, 0.24, p.y);
        float downFace = clamp(-n.y * 0.75 + 0.25, 0.0, 1.0);
        occ += gProx * downFace * 0.34;
        return clamp(1.0 - occ * 0.78, 0.38, 1.0);
      }`;

    let colorChunk = '#include <color_fragment>';

    if (slot === 'mat_arm_lower') {
      colorChunk = `#include <color_fragment>
        if (uKitMode > 0.5 && uKitMode < 1.5) {
          diffuseColor.rgb = uSleeveColor;
          float wristCuff = smoothstep(1.005, 0.990, vBindPos.y);
          diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark, wristCuff * 0.80);
        } else {
          diffuseColor.rgb = uSkinColor;
        }`;
    } else if (slot === 'mat_leg_lower') {
      colorChunk = `#include <color_fragment>
        if (uKitMode > 0.5 && uKitMode < 1.5) {
          diffuseColor.rgb = uSpatsColor;
          float legStr = smoothstep(0.156, 0.166, abs(vBindPos.x)) * smoothstep(0.10, 0.15, vBindPos.y);
          diffuseColor.rgb = mix(diffuseColor.rgb, uAccentColor, legStr * 0.65);
          float ankleCuff = smoothstep(0.130, 0.112, vBindPos.y);
          diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark, ankleCuff * 0.72);
        } else {
          diffuseColor.rgb = uSkinColor;
        }`;
    } else if (slot === 'mat_rashguard') {
      colorChunk = `#include <color_fragment>
        if (uKitMode < 1.5) {
          float isCollar = smoothstep(1.532, 1.540, vBindPos.y);
          float raglanLine = abs(vBindPos.x) + 0.667 * (vBindPos.y - 1.385) - 0.168;
          float raglanMask = smoothstep(-0.006, 0.008, raglanLine);
          float flatlock = exp(-0.5 * pow(raglanLine / 0.0030, 2.0)) * (1.0 - isCollar);

          float sideP = smoothstep(0.114, 0.152, abs(vBindPos.x)) * smoothstep(1.40, 1.35, vBindPos.y) * (1.0 - raglanMask);
          float lowHem = smoothstep(1.052, 1.028, vBindPos.y);
          diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark, clamp(sideP * 0.68 + lowHem * 0.45, 0.0, 0.78));

          float mainBand = smoothstep(1.358, 1.362, vBindPos.y) * smoothstep(1.394, 1.390, vBindPos.y) * (1.0 - raglanMask);
          float accentBand = smoothstep(1.347, 1.351, vBindPos.y) * smoothstep(1.360, 1.356, vBindPos.y) * (1.0 - raglanMask);
          diffuseColor.rgb = mix(diffuseColor.rgb, uAccentColor, accentBand * 0.88);
          diffuseColor.rgb = mix(diffuseColor.rgb, uStripeColor, mainBand * 0.94);

          // Perpendicular arm-axis stripe aligned cleanly with short-sleeve hem
          vec3 sleeveCol = uSleeveColor;
          float sArm = dot(vec3(abs(vBindPos.x) - 0.168, vBindPos.y - 1.460, vBindPos.z), vec3(0.370, -0.929, 0.0));
          float armBand = smoothstep(0.185, 0.195, abs(vBindPos.x))
                        * smoothstep(0.128, 0.132, sArm)
                        * smoothstep(0.149, 0.145, sArm);
          sleeveCol = mix(sleeveCol, uStripeColor, armBand * 0.90);
          diffuseColor.rgb = mix(diffuseColor.rgb, sleeveCol, raglanMask);

          diffuseColor.rgb = mix(diffuseColor.rgb, uStripeColor, flatlock * 0.36);
          diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark, isCollar);
        } else {
          float isCollarClean = smoothstep(1.532, 1.540, vBindPos.y);
          diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark, isCollarClean);
        }`;
    } else if (slot === 'mat_shorts') {
      colorChunk = `#include <color_fragment>
        if (uKitMode < 1.5) {
          float wb = smoothstep(0.990, 0.994, vBindPos.y) * smoothstep(1.020, 1.016, vBindPos.y);
          diffuseColor.rgb = mix(diffuseColor.rgb, uAccentColor, wb * 0.78);
          float fly = smoothstep(0.018, 0.012, abs(vBindPos.x)) * smoothstep(0.055, 0.065, vBindPos.z)
                    * smoothstep(1.016, 1.000, vBindPos.y) * smoothstep(0.895, 0.910, vBindPos.y);
          diffuseColor.rgb *= (1.0 - fly * 0.22);
          float sideStr = smoothstep(0.174, 0.184, abs(vBindPos.x))
                        * smoothstep(0.935, 0.910, vBindPos.y)
                        * smoothstep(0.672, 0.684, vBindPos.y);
          float hemTrim = smoothstep(0.688, 0.668, vBindPos.y);
          diffuseColor.rgb = mix(diffuseColor.rgb, uAccentColor, sideStr * 0.76);
          diffuseColor.rgb *= (1.0 - hemTrim * 0.24);
        }`;
    }

    const aoChunk = `#include <aomap_fragment>
      if (uContactAo > 0.5) {
        float capAo = computeDualCapsuleAo(vWorldPosAO, normalize(vWorldNormAO), vBindPos);
        reflectedLight.indirectDiffuse *= capAo;
        reflectedLight.indirectSpecular *= mix(1.0, capAo, 0.72);
        reflectedLight.directDiffuse *= mix(1.0, capAo, 0.34);
      }`;

    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', commonFrag)
      .replace('#include <color_fragment>', colorChunk)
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
  const faceMap = playerIndex === 0 ? tex.faceP0Albedo : tex.faceP1Albedo;
  const faceRough = playerIndex === 0 ? tex.faceP0Rough : tex.faceP1Rough;

  const oppA = Array.from({ length: OPP_CAP_COUNT }, () => new THREE.Vector3(0, -10, 0));
  const oppB = Array.from({ length: OPP_CAP_COUNT }, () => new THREE.Vector3(0, -10, 0));
  const oppR = new Array<number>(OPP_CAP_COUNT).fill(0);
  const selfA = [new THREE.Vector3(0, -10, 0), new THREE.Vector3(0, -10, 0)];
  const selfB = [new THREE.Vector3(0, -10, 0), new THREE.Vector3(0, -10, 0)];
  const selfR = [0, 0];

  const sharedUniforms: UniformBag = {
    uKitMode: { value: kitModeToFloat(cfg.kitStyle) },
    uContactAo: { value: cfg.contactAo ? 1.0 : 0.0 },
    uSkinColor: { value: new THREE.Color(pal.skin) },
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
  };

  const createdMaterials: Array<{ mat: THREE.MeshPhysicalMaterial | THREE.MeshStandardMaterial; slot: MaterialSlotName }> = [];
  const matCache = new Map<MaterialSlotName, THREE.MeshPhysicalMaterial | THREE.MeshStandardMaterial>();

  const getMaterial = (slot: MaterialSlotName) => {
    const existing = matCache.get(slot);
    if (existing) return existing;

    let mat: THREE.MeshPhysicalMaterial | THREE.MeshStandardMaterial;
    if (slot === 'mat_head') {
      mat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color('#ffffff'),
        map: faceMap,
        roughnessMap: faceRough,
        normalMap: tex.skinNormal,
        normalScale: new THREE.Vector2(0.16, 0.16),
        roughness: 1.0,
        metalness: 0.0,
        sheen: 0.14,
        sheenRoughness: 0.78,
        sheenColor: new THREE.Color('#d88c6a'),
        emissive: new THREE.Color('#1a0804'),
        emissiveIntensity: 0.52,
        vertexColors: true,
      });
    } else if (slot === 'mat_rashguard') {
      mat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(pal.rashguard),
        normalMap: tex.lycraNormal,
        normalScale: new THREE.Vector2(0.28, 0.28),
        roughness: Math.min(0.88, Math.max(0.64, cfg.roughness)),
        metalness: 0.01,
        sheen: 0.24,
        sheenRoughness: 0.68,
        sheenColor: new THREE.Color(pal.accent),
        vertexColors: true,
      });
    } else if (slot === 'mat_shorts') {
      mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(pal.shorts),
        normalMap: tex.ripstopNormal,
        normalScale: new THREE.Vector2(0.36, 0.36),
        roughness: Math.min(0.96, Math.max(0.78, cfg.roughness + 0.10)),
        metalness: 0.0,
        vertexColors: true,
      });
    } else if (slot === 'mat_arm_lower' || slot === 'mat_leg_lower' || slot === 'mat_skin') {
      const isFabric = cfg.kitStyle === 'long' && (slot === 'mat_arm_lower' || slot === 'mat_leg_lower');
      mat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(pal.skin),
        normalMap: isFabric ? tex.lycraNormal : tex.skinNormal,
        normalScale: new THREE.Vector2(0.20, 0.20),
        roughness: isFabric ? 0.76 : 0.65,
        metalness: 0.0,
        sheen: 0.14,
        sheenRoughness: 0.76,
        sheenColor: new THREE.Color('#d88c6a'),
        emissive: new THREE.Color('#1a0804'),
        emissiveIntensity: isFabric ? 0.0 : 0.48,
        vertexColors: true,
      });
    } else if (slot === 'mat_palm') {
      mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(pal.palm),
        normalMap: tex.skinNormal,
        normalScale: new THREE.Vector2(0.18, 0.18),
        roughness: 0.68,
        metalness: 0.0,
        emissive: new THREE.Color('#1a0905'),
        emissiveIntensity: 0.44,
        vertexColors: true,
      });
    } else {
      mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(pal.sole),
        normalMap: tex.skinNormal,
        normalScale: new THREE.Vector2(0.24, 0.24),
        roughness: 0.80,
        metalness: 0.0,
        vertexColors: true,
      });
    }

    injectSkinnedAthleteShader(mat, slot, sharedUniforms);
    matCache.set(slot, mat);
    createdMaterials.push({ mat, slot });
    return mat;
  };

  const group = SkeletonUtils.clone(asset.templateRoot) as THREE.Group;
  const bonesByName: Record<string, THREE.Object3D> = {};
  const axesHelpers: THREE.AxesHelper[] = [];

  group.traverse((obj) => {
    if (obj instanceof THREE.SkinnedMesh || obj instanceof THREE.Mesh) {
      obj.castShadow = true;
      obj.receiveShadow = false;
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
        setCap(0, oppPl.Core, oppPl.Neck, 0.115 * s);
        setCap(1, oppPl.LeftHip, oppPl.RightHip, 0.105 * s);
        setCap(2, oppPl.Head, oppPl.Head, 0.095);
        setCap(3, oppPl.LeftShoulder, oppPl.LeftElbow, 0.056 * s);
        setCap(4, oppPl.RightShoulder, oppPl.RightElbow, 0.056 * s);
        setCap(5, oppPl.LeftElbow, oppPl.LeftWrist, 0.044 * s);
        setCap(6, oppPl.RightElbow, oppPl.RightWrist, 0.044 * s);
        setCap(7, oppPl.LeftHip, oppPl.LeftKnee, 0.082 * s);
        setCap(8, oppPl.RightHip, oppPl.RightKnee, 0.082 * s);
        setCap(9, oppPl.LeftKnee, oppPl.LeftAnkle, 0.054 * s);
        setCap(10, oppPl.RightKnee, oppPl.RightAnkle, 0.054 * s);
        oppA[11].set(hipMidX, hipMidY, hipMidZ);
        oppB[11].copy(oppPl.Core);
        oppR[11] = 0.105 * s;
      }

      if (!selfPl) {
        selfR[0] = 0;
        selfR[1] = 0;
      } else {
        selfA[0].copy(selfPl.Core);
        selfB[0].copy(selfPl.Neck);
        selfR[0] = 0.112 * s;
        selfA[1].copy(selfPl.LeftHip);
        selfB[1].copy(selfPl.RightHip);
        selfR[1] = 0.102 * s;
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
      sharedUniforms.uSkinColor.value.set(np.skin);
      sharedUniforms.uSleeveColor.value.set(np.sleeve);
      sharedUniforms.uSpatsColor.value.set(np.spats);
      sharedUniforms.uPanelDark.value.set(np.panelDark);
      sharedUniforms.uStripeColor.value.set(np.stripe);
      sharedUniforms.uAccentColor.value.set(np.accent);

      for (const { mat, slot } of createdMaterials) {
        if (slot === 'mat_rashguard') {
          mat.color.set(np.rashguard);
          mat.roughness = Math.min(0.88, Math.max(0.62, nextCfg.roughness));
        } else if (slot === 'mat_shorts') {
          mat.color.set(np.shorts);
          mat.roughness = Math.min(0.96, Math.max(0.78, nextCfg.roughness + 0.10));
        } else if (slot === 'mat_arm_lower' || slot === 'mat_leg_lower') {
          mat.color.set(np.skin);
          mat.normalMap = isLong ? tex.lycraNormal : tex.skinNormal;
          mat.roughness = isLong ? Math.min(0.88, Math.max(0.64, nextCfg.roughness)) : 0.65;
          mat.emissiveIntensity = isLong ? 0.0 : 0.48;
          mat.needsUpdate = true;
        } else if (slot === 'mat_skin') {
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

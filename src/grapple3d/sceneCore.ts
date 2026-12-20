import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { Grapple3DConfig, PlayerPalette, THEME_SURFACES } from './config';
import { SegmentMetaFile, SolvedPlayerPose } from './poseSolver';

export type MaterialSlotName =
  | 'mat_rashguard'
  | 'mat_shorts'
  | 'mat_arm_lower'
  | 'mat_leg_lower'
  | 'mat_skin'
  | 'mat_palm'
  | 'mat_sole';

export interface LoadedGrapplerAsset {
  templateRoot: THREE.Group;
  meta: SegmentMetaFile;
}

const AXES_SEGMENTS = new Set(['head', 'pelvis', 'hand_L', 'hand_R', 'foot_L', 'foot_R']);
const assetCache = new Map<string, Promise<LoadedGrapplerAsset>>();

function createFabricMicroTexture(): THREE.DataTexture {
  const size = 64;
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const u = (x / size) * Math.PI * 2;
      const v = (y / size) * Math.PI * 2;
      const lycra = 0.5 + 0.28 * Math.sin(u * 16) * Math.cos(v * 16) + 0.14 * Math.sin(u * 32 + v * 16);
      const ripstop = 0.5 + 0.24 * Math.sin(u * 8) + 0.24 * Math.sin(v * 8) - 0.10 * Math.cos((u + v) * 16);
      const skin = 0.5 + 0.20 * Math.sin(u * 3 + Math.cos(v * 5)) * Math.cos(v * 4 + Math.sin(u * 3)) + 0.10 * Math.sin(u * 7 - v * 9);
      const hair = 0.5 + 0.26 * Math.sin(u * 14 + Math.sin(v * 10)) + 0.22 * Math.cos(v * 20 - u * 6);
      const idx = (y * size + x) * 4;
      data[idx] = Math.round(Math.max(0, Math.min(1, lycra)) * 255);
      data[idx + 1] = Math.round(Math.max(0, Math.min(1, ripstop)) * 255);
      data[idx + 2] = Math.round(Math.max(0, Math.min(1, skin)) * 255);
      data[idx + 3] = Math.round(Math.max(0, Math.min(1, hair)) * 255);
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Generates a realistic matte vinyl BJJ tatami tile texture (256x256, repeating)
 * with fine rice-straw / vinyl grain and recessed tile seams.
 */
function createTatamiMatTexture(baseHex: string, seamHex: string, maxAnisotropy: number): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  ctx.fillStyle = baseHex;
  ctx.fillRect(0, 0, size, size);

  // Subtle woven tatami vinyl grain
  ctx.fillStyle = 'rgba(255,255,255,0.018)';
  for (let y = 0; y < size; y += 4) {
    ctx.fillRect(0, y, size, 1);
  }
  ctx.fillStyle = 'rgba(0,0,0,0.022)';
  for (let x = 0; x < size; x += 8) {
    ctx.fillRect(x, 0, 1, size);
  }

  // Crisp recessed tatami mat tile border seam
  ctx.strokeStyle = seamHex;
  ctx.lineWidth = 4;
  ctx.strokeRect(2, 2, size - 4, size - 4);

  // Subtle inner bevel highlight along tile edge
  ctx.strokeStyle = 'rgba(255,255,255,0.028)';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(5, 5, size - 10, size - 10);

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(9, 9);
  tex.anisotropy = Math.min(8, maxAnisotropy);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

export function loadGrapplerAsset(assetBaseUrl = './assets'): Promise<LoadedGrapplerAsset> {
  const base = assetBaseUrl.replace(/\/+$/, '');
  const existing = assetCache.get(base);
  if (existing) return existing;

  const promise = (async () => {
    const [metaRes, gltf] = await Promise.all([
      fetch(`${base}/segment_meta.json`),
      new GLTFLoader().loadAsync(`${base}/grappler_clean.glb`),
    ]);
    if (!metaRes.ok) throw new Error(`Failed to load ${base}/segment_meta.json (${metaRes.status})`);
    const meta = (await metaRes.json()) as SegmentMetaFile;
    return { templateRoot: gltf.scene, meta };
  })();
  assetCache.set(base, promise);
  return promise;
}

export interface StudioRig {
  updateConfig: (cfg: Grapple3DConfig) => void;
  dispose: () => void;
}

export function setupStudioLighting(
  renderer: THREE.WebGLRenderer,
  scene: THREE.Scene,
  cfg: Grapple3DConfig
): StudioRig {
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.97;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const pmrem = new THREE.PMREMGenerator(renderer);
  const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environment = envTex;

  const surf = THEME_SURFACES[cfg.theme];
  scene.environmentIntensity = cfg.envIntensity;
  scene.background = new THREE.Color(surf.bg);

  // Soft overhead gym fill (inspired by flat, glare-free sparring room lighting)
  const hemi = new THREE.HemisphereLight('#ffffff', '#6d7b8e', 0.58);
  scene.add(hemi);

  const keyLight = new THREE.DirectionalLight('#fffaf3', cfg.keyIntensity);
  keyLight.position.set(2.6, 5.4, 3.0);
  keyLight.castShadow = true;
  const shadowRes = typeof window !== 'undefined' && window.innerWidth < 768 ? 1024 : 2048;
  keyLight.shadow.mapSize.set(shadowRes, shadowRes);
  keyLight.shadow.camera.near = 0.5;
  keyLight.shadow.camera.far = 14;
  keyLight.shadow.camera.left = -2.4;
  keyLight.shadow.camera.right = 2.4;
  keyLight.shadow.camera.top = 2.4;
  keyLight.shadow.camera.bottom = -2.4;
  keyLight.shadow.bias = -0.0004;
  keyLight.shadow.normalBias = 0.015;
  scene.add(keyLight);

  const rimLight = new THREE.DirectionalLight('#cfe3ff', cfg.rimIntensity);
  rimLight.position.set(-3.2, 3.4, -3.5);
  scene.add(rimLight);

  const maxAniso = renderer.capabilities.getMaxAnisotropy();
  let tatamiTex = createTatamiMatTexture(surf.matBase, surf.matSeam, maxAniso);
  const matGeo = new THREE.CircleGeometry(5.5, 72);
  const matMaterial = new THREE.MeshStandardMaterial({
    map: tatamiTex,
    roughness: 0.92,
    metalness: 0.0,
  });
  const matMesh = new THREE.Mesh(matGeo, matMaterial);
  matMesh.rotation.x = -Math.PI / 2;
  matMesh.receiveShadow = true;
  scene.add(matMesh);

  let lastTheme = cfg.theme;

  return {
    updateConfig(next: Grapple3DConfig) {
      const nextSurf = THEME_SURFACES[next.theme];
      scene.environmentIntensity = next.envIntensity;
      scene.background = new THREE.Color(nextSurf.bg);
      keyLight.intensity = next.keyIntensity;
      rimLight.intensity = next.rimIntensity;
      if (next.theme !== lastTheme) {
        tatamiTex.dispose();
        tatamiTex = createTatamiMatTexture(nextSurf.matBase, nextSurf.matSeam, maxAniso);
        matMaterial.map = tatamiTex;
        matMaterial.needsUpdate = true;
        lastTheme = next.theme;
      }
    },
    dispose() {
      envTex.dispose();
      pmrem.dispose();
      tatamiTex.dispose();
      matGeo.dispose();
      matMaterial.dispose();
    },
  };
}

interface UniformBag {
  uMicroTex: { value: THREE.DataTexture };
  uKitMode: { value: number }; // 0 = short pro no-gi, 1 = long sleeves + spats, 2 = clean solid short
  uSkinColor: { value: THREE.Color };
  uHairColor: { value: THREE.Color };
  uBeardStrength: { value: number };
  uSleeveColor: { value: THREE.Color };
  uSpatsColor: { value: THREE.Color };
  uPanelDark: { value: THREE.Color };
  uStripeColor: { value: THREE.Color };
  uAccentColor: { value: THREE.Color };
}

function segmentCodeFor(segName: string): number {
  if (segName === 'head') return 1;
  if (segName === 'neck') return 2;
  if (segName === 'chest') return 3;
  if (segName === 'waist') return 4;
  if (segName === 'pelvis') return 5;
  if (segName === 'upper_arm_L' || segName === 'upper_arm_R') return 6;
  if (segName === 'forearm_L' || segName === 'forearm_R') return 7;
  if (segName === 'thigh_L' || segName === 'shin_L') return 8;
  if (segName === 'thigh_R' || segName === 'shin_R') return 9;
  return 0;
}

function kitModeToFloat(mode: Grapple3DConfig['kitStyle']): number {
  if (mode === 'long') return 1.0;
  if (mode === 'clean') return 2.0;
  return 0.0;
}

function injectLocalShader(
  mat: THREE.MeshPhysicalMaterial | THREE.MeshStandardMaterial,
  slot: MaterialSlotName,
  segCode: number,
  sharedUniforms: UniformBag
): void {
  const cacheKey = `gl-v6-${slot}-${segCode}`;
  mat.customProgramCacheKey = () => cacheKey;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uMicroTex = sharedUniforms.uMicroTex;
    shader.uniforms.uKitMode = sharedUniforms.uKitMode;
    shader.uniforms.uSkinColor = sharedUniforms.uSkinColor;
    shader.uniforms.uHairColor = sharedUniforms.uHairColor;
    shader.uniforms.uBeardStrength = sharedUniforms.uBeardStrength;
    shader.uniforms.uSleeveColor = sharedUniforms.uSleeveColor;
    shader.uniforms.uSpatsColor = sharedUniforms.uSpatsColor;
    shader.uniforms.uPanelDark = sharedUniforms.uPanelDark;
    shader.uniforms.uStripeColor = sharedUniforms.uStripeColor;
    shader.uniforms.uAccentColor = sharedUniforms.uAccentColor;
    shader.uniforms.uSegCode = { value: segCode };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        varying vec3 vLocalPos;
        varying vec3 vLocalNorm;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vLocalPos = position;
        vLocalNorm = normalize(normal);`
      );

    const commonFrag = `#include <common>
      varying vec3 vLocalPos;
      varying vec3 vLocalNorm;
      uniform sampler2D uMicroTex;
      uniform float uKitMode;
      uniform vec3 uSkinColor;
      uniform vec3 uHairColor;
      uniform float uBeardStrength;
      uniform vec3 uSleeveColor;
      uniform vec3 uSpatsColor;
      uniform vec3 uPanelDark;
      uniform vec3 uStripeColor;
      uniform vec3 uAccentColor;
      uniform float uSegCode;

      vec4 sampleTriMicro(vec3 p, vec3 n, float freq) {
        vec3 w = abs(n);
        w /= max(w.x + w.y + w.z, 0.0001);
        return texture2D(uMicroTex, p.xy * freq) * w.z
             + texture2D(uMicroTex, p.zy * freq) * w.x
             + texture2D(uMicroTex, p.xz * freq) * w.y;
      }`;

    let colorChunk = '#include <color_fragment>';
    let roughChunk = '#include <roughnessmap_fragment>';
    let normChunk = '#include <normal_fragment_maps>';

    if (slot === 'mat_skin') {
      colorChunk = `#include <color_fragment>
        vec4 mSkin = sampleTriMicro(vLocalPos, vLocalNorm, 9.0);
        diffuseColor.rgb *= (0.97 + 0.06 * mSkin.b);
        if (uSegCode > 0.5 && uSegCode < 1.5) {
          // Subtle under-jaw and orbital depth shading
          float underJaw = smoothstep(-0.04, -0.10, vLocalPos.y) * smoothstep(0.06, -0.02, vLocalPos.z);
          diffuseColor.rgb *= (1.0 - 0.16 * underJaw);

          float underBrow = exp(-0.5 * pow((vLocalPos.y - 0.004) / 0.011, 2.0))
                          * smoothstep(0.055, 0.012, abs(vLocalPos.x))
                          * smoothstep(0.058, 0.082, vLocalPos.z);
          diffuseColor.rgb *= (1.0 - 0.11 * underBrow);

          // Crisp athletic fade haircut
          float hl = 0.050 - 0.096 * clamp((-vLocalPos.z + 0.048) / 0.145, 0.0, 1.0);
          float sideLift = 0.026 * smoothstep(0.048, 0.072, abs(vLocalPos.x)) * smoothstep(-0.032, 0.045, vLocalPos.z);
          float hairMix = smoothstep(hl + sideLift - 0.009, hl + sideLift + 0.012, vLocalPos.y);
          vec3 hairCol = uHairColor * (0.85 + 0.30 * mSkin.a);
          diffuseColor.rgb = mix(diffuseColor.rgb, hairCol, hairMix);

          // Refined masculine eyebrows
          float browArch = 0.022 + 0.004 * exp(-0.5 * pow((abs(vLocalPos.x) / 0.073 - 0.32) / 0.22, 2.0));
          float eb = exp(-0.5 * pow((vLocalPos.y - browArch) / 0.0038, 2.0))
                   * smoothstep(0.009, 0.015, abs(vLocalPos.x))
                   * smoothstep(0.049, 0.037, abs(vLocalPos.x))
                   * smoothstep(0.066, 0.080, vLocalPos.z);
          diffuseColor.rgb = mix(diffuseColor.rgb, uHairColor, eb * 0.48);

          // Subtle lash/eye crease line for focused gaze without uncanny eyeballs
          float eyeCrease = exp(-0.5 * pow((vLocalPos.y - 0.0055) / 0.0024, 2.0))
                          * exp(-0.5 * pow((abs(vLocalPos.x) - 0.026) / 0.0095, 2.0))
                          * smoothstep(0.068, 0.082, vLocalPos.z);
          diffuseColor.rgb = mix(diffuseColor.rgb, uHairColor * 0.85, eyeCrease * 0.36);

          // Subtle natural lip tone
          float lipZone = exp(-0.5 * pow((vLocalPos.y + 0.058) / 0.0065, 2.0))
                        * exp(-0.5 * pow(vLocalPos.x / 0.018, 2.0))
                        * smoothstep(0.072, 0.088, vLocalPos.z);
          diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(0.92, 0.78, 0.76), lipZone * 0.32);

          // Athlete beard/stubble fade on jaw, chin & upper lip (distinguishes Red vs Blue instantly!)
          if (uBeardStrength > 0.01) {
            float jawBeard = smoothstep(-0.022, -0.055, vLocalPos.y)
                           * smoothstep(-0.018, 0.030, vLocalPos.z)
                           * smoothstep(0.074, 0.058, abs(vLocalPos.x));
            float mustache = exp(-0.5 * pow((vLocalPos.y + 0.045) / 0.007, 2.0))
                           * exp(-0.5 * pow(vLocalPos.x / 0.025, 2.0))
                           * smoothstep(0.068, 0.084, vLocalPos.z);
            float mouthClear = 1.0 - lipZone * 0.85;
            float bMask = clamp(max(jawBeard * 0.85, mustache), 0.0, 1.0) * mouthClear * uBeardStrength;
            diffuseColor.rgb = mix(diffuseColor.rgb, uHairColor * (0.90 + 0.20 * mSkin.a), bMask);
          }
        }`;
      roughChunk = `#include <roughnessmap_fragment>
        vec4 mSkinR = sampleTriMicro(vLocalPos, vLocalNorm, 9.0);
        roughnessFactor = clamp(roughnessFactor + (mSkinR.b - 0.5) * 0.08, 0.58, 0.74);
        if (uSegCode > 0.5 && uSegCode < 1.5) {
          float hlR = 0.050 - 0.096 * clamp((-vLocalPos.z + 0.048) / 0.145, 0.0, 1.0);
          float slR = 0.026 * smoothstep(0.048, 0.072, abs(vLocalPos.x)) * smoothstep(-0.032, 0.045, vLocalPos.z);
          float hairR = smoothstep(hlR + slR - 0.009, hlR + slR + 0.012, vLocalPos.y);
          roughnessFactor = mix(roughnessFactor, 0.90, hairR);
        }`;
    } else if (slot === 'mat_arm_lower') {
      // Bare muscular forearm/elbow in Short/Clean modes; athletic rashguard sleeve in Long mode!
      colorChunk = `#include <color_fragment>
        vec4 mArm = sampleTriMicro(vLocalPos, vLocalNorm, 14.0);
        if (uKitMode > 0.5 && uKitMode < 1.5) {
          diffuseColor.rgb = uSleeveColor * (0.96 + 0.08 * mArm.r);
          if (uSegCode > 6.5 && uSegCode < 7.5) {
            float cuff = smoothstep(0.194, 0.208, vLocalPos.y);
            diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark, cuff * 0.80);
          }
        } else {
          diffuseColor.rgb = uSkinColor * (0.97 + 0.06 * mArm.b);
        }`;
      roughChunk = `#include <roughnessmap_fragment>
        vec4 mArmR = sampleTriMicro(vLocalPos, vLocalNorm, 14.0);
        if (uKitMode > 0.5 && uKitMode < 1.5) {
          roughnessFactor = clamp(roughnessFactor + (mArmR.r - 0.5) * 0.14, 0.64, 0.86);
        } else {
          roughnessFactor = clamp(0.66 + (mArmR.b - 0.5) * 0.08, 0.58, 0.74);
        }`;
    } else if (slot === 'mat_leg_lower') {
      // Bare muscular knees/calves/shins in Short/Clean modes; compression spats in Long mode!
      colorChunk = `#include <color_fragment>
        vec4 mLeg = sampleTriMicro(vLocalPos, vLocalNorm, 14.0);
        if (uKitMode > 0.5 && uKitMode < 1.5) {
          diffuseColor.rgb = uSpatsColor * (0.96 + 0.08 * mLeg.r);
          if (uSegCode > 7.5) {
            float outerX = (uSegCode < 8.5) ? -vLocalPos.x : vLocalPos.x;
            float legStr = smoothstep(0.036, 0.042, outerX);
            diffuseColor.rgb = mix(diffuseColor.rgb, uAccentColor, legStr * 0.65);
          }
        } else {
          diffuseColor.rgb = uSkinColor * (0.97 + 0.06 * mLeg.b);
        }`;
      roughChunk = `#include <roughnessmap_fragment>
        vec4 mLegR = sampleTriMicro(vLocalPos, vLocalNorm, 14.0);
        if (uKitMode > 0.5 && uKitMode < 1.5) {
          roughnessFactor = clamp(roughnessFactor + (mLegR.r - 0.5) * 0.12, 0.62, 0.86);
        } else {
          roughnessFactor = clamp(0.66 + (mLegR.b - 0.5) * 0.08, 0.58, 0.74);
        }`;
    } else if (slot === 'mat_rashguard') {
      colorChunk = `#include <color_fragment>
        vec4 mLy = sampleTriMicro(vLocalPos, vLocalNorm, 20.0);
        diffuseColor.rgb *= (0.96 + 0.08 * mLy.r);
        if (uKitMode < 1.5) {
          if (uSegCode > 1.5 && uSegCode < 2.5) {
            diffuseColor.rgb = uPanelDark * (0.96 + 0.08 * mLy.r);
          } else if (uSegCode > 2.5 && uSegCode < 3.5) {
            float sideP = smoothstep(0.118, 0.156, abs(vLocalPos.x));
            diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark, sideP * 0.68);
            float raglanLine = abs(vLocalPos.x) + 0.65 * (vLocalPos.y - 0.220) - 0.148;
            float raglanMask = smoothstep(-0.006, 0.008, raglanLine);
            float flatlock = exp(-0.5 * pow(raglanLine / 0.0032, 2.0));
            float mainBand = smoothstep(0.194, 0.198, vLocalPos.y) * smoothstep(0.228, 0.224, vLocalPos.y) * (1.0 - raglanMask);
            float accentBand = smoothstep(0.183, 0.187, vLocalPos.y) * smoothstep(0.196, 0.192, vLocalPos.y) * (1.0 - raglanMask);
            diffuseColor.rgb = mix(diffuseColor.rgb, uAccentColor, accentBand * 0.88);
            diffuseColor.rgb = mix(diffuseColor.rgb, uStripeColor, mainBand * 0.94);
            diffuseColor.rgb = mix(diffuseColor.rgb, uSleeveColor * (0.96 + 0.08 * mLy.r), raglanMask);
            diffuseColor.rgb = mix(diffuseColor.rgb, uStripeColor, flatlock * 0.34);
          } else if (uSegCode > 3.5 && uSegCode < 4.5) {
            float sideW = smoothstep(0.102, 0.136, abs(vLocalPos.x));
            float lowHem = smoothstep(0.115, 0.085, vLocalPos.y);
            diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark, clamp(sideW * 0.68 + lowHem * 0.45, 0.0, 0.78));
          } else if (uSegCode > 5.5 && uSegCode < 6.5) {
            // Exact 100% seamless raglan sleeve color + crisp short-sleeve hem stripe
            diffuseColor.rgb = uSleeveColor * (0.96 + 0.08 * mLy.r);
            float armBand = smoothstep(0.132, 0.136, vLocalPos.y) * smoothstep(0.153, 0.149, vLocalPos.y);
            diffuseColor.rgb = mix(diffuseColor.rgb, uStripeColor, armBand * 0.90);
          }
        } else {
          // Clean minimalist solid kit
          if (uSegCode > 1.5 && uSegCode < 2.5) {
            diffuseColor.rgb = uPanelDark * (0.96 + 0.08 * mLy.r);
          }
        }`;
      roughChunk = `#include <roughnessmap_fragment>
        vec4 mLyR = sampleTriMicro(vLocalPos, vLocalNorm, 20.0);
        roughnessFactor = clamp(roughnessFactor + (mLyR.r - 0.5) * 0.14, 0.64, 0.86);`;
      normChunk = `#include <normal_fragment_maps>
        float lyH = sampleTriMicro(vLocalPos, vLocalNorm, 24.0).r;
        vec3 dLy = vec3(dFdx(lyH), dFdy(lyH), 0.0);
        normal = normalize(normal - dLy * 0.36);`;
    } else if (slot === 'mat_shorts') {
      colorChunk = `#include <color_fragment>
        vec4 mRip = sampleTriMicro(vLocalPos, vLocalNorm, 15.0);
        diffuseColor.rgb *= (0.95 + 0.10 * mRip.g);
        if (uKitMode < 1.5) {
          if (uSegCode > 4.5 && uSegCode < 5.5) {
            float wb = smoothstep(0.072, 0.076, vLocalPos.y) * smoothstep(0.098, 0.094, vLocalPos.y);
            diffuseColor.rgb = mix(diffuseColor.rgb, uAccentColor, wb * 0.78);
          } else if (uSegCode > 7.5) {
            float outerX = (uSegCode < 8.5) ? -vLocalPos.x : vLocalPos.x;
            float sideStr = smoothstep(0.058, 0.064, outerX) * smoothstep(0.252, 0.240, vLocalPos.y);
            float hemTrim = smoothstep(0.232, 0.250, vLocalPos.y);
            diffuseColor.rgb = mix(diffuseColor.rgb, uAccentColor, sideStr * 0.75);
            diffuseColor.rgb *= (1.0 - hemTrim * 0.24);
          }
        }`;
      roughChunk = `#include <roughnessmap_fragment>
        vec4 mRipR = sampleTriMicro(vLocalPos, vLocalNorm, 15.0);
        roughnessFactor = clamp(roughnessFactor + (mRipR.g - 0.5) * 0.12, 0.80, 0.96);`;
      normChunk = `#include <normal_fragment_maps>
        float ripH = sampleTriMicro(vLocalPos, vLocalNorm, 17.0).g;
        vec3 dRip = vec3(dFdx(ripH), dFdy(ripH), 0.0);
        normal = normalize(normal - dRip * 0.45);`;
    }

    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', commonFrag)
      .replace('#include <color_fragment>', colorChunk)
      .replace('#include <roughnessmap_fragment>', roughChunk)
      .replace('#include <normal_fragment_maps>', normChunk);
  };
}

export interface FighterRigInstance {
  group: THREE.Group;
  applyPose: (pose: SolvedPlayerPose) => void;
  applyRestPose: () => void;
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
  const microTex = createFabricMicroTexture();

  const sharedUniforms: UniformBag = {
    uMicroTex: { value: microTex },
    uKitMode: { value: kitModeToFloat(cfg.kitStyle) },
    uSkinColor: { value: new THREE.Color(pal.skin) },
    uHairColor: { value: new THREE.Color(pal.hair) },
    uBeardStrength: { value: pal.beardStrength },
    uSleeveColor: { value: new THREE.Color(pal.sleeve) },
    uSpatsColor: { value: new THREE.Color(pal.spats) },
    uPanelDark: { value: new THREE.Color(pal.panelDark) },
    uStripeColor: { value: new THREE.Color(pal.stripe) },
    uAccentColor: { value: new THREE.Color(pal.accent) },
  };

  const createdMaterials: Array<{ mat: THREE.MeshPhysicalMaterial | THREE.MeshStandardMaterial; slot: MaterialSlotName }> = [];
  const matCache = new Map<string, THREE.MeshPhysicalMaterial | THREE.MeshStandardMaterial>();

  const getMaterial = (slot: MaterialSlotName, segName: string) => {
    const code = segmentCodeFor(segName);
    const key = `${slot}:${code}`;
    const existing = matCache.get(key);
    if (existing) return existing;

    let mat: THREE.MeshPhysicalMaterial | THREE.MeshStandardMaterial;
    if (slot === 'mat_rashguard') {
      mat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(pal.rashguard),
        roughness: Math.min(0.88, Math.max(0.64, cfg.roughness)),
        metalness: 0.01,
        sheen: 0.24,
        sheenRoughness: 0.68,
        sheenColor: new THREE.Color(pal.accent),
      });
    } else if (slot === 'mat_shorts') {
      mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(pal.shorts),
        roughness: Math.min(0.96, Math.max(0.78, cfg.roughness + 0.10)),
        metalness: 0.0,
      });
    } else if (slot === 'mat_arm_lower' || slot === 'mat_leg_lower' || slot === 'mat_skin') {
      mat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(pal.skin),
        roughness: 0.66,
        metalness: 0.0,
        sheen: 0.14,
        sheenRoughness: 0.76,
        sheenColor: new THREE.Color('#d88c6a'),
      });
    } else if (slot === 'mat_palm') {
      mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(pal.palm),
        roughness: 0.68,
        metalness: 0.0,
      });
    } else {
      mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(pal.sole),
        roughness: 0.80,
        metalness: 0.0,
      });
    }

    if (slot !== 'mat_palm' && slot !== 'mat_sole') {
      injectLocalShader(mat, slot, code, sharedUniforms);
    }

    matCache.set(key, mat);
    createdMaterials.push({ mat, slot });
    return mat;
  };

  const group = new THREE.Group();
  const segments: Record<string, THREE.Object3D> = {};
  const axesHelpers: THREE.AxesHelper[] = [];

  for (const child of asset.templateRoot.children) {
    const segClone = child.clone(true);
    segClone.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.castShadow = true;
        obj.receiveShadow = false;
        const origMat = obj.material as THREE.Material | THREE.Material[];
        if (Array.isArray(origMat)) {
          obj.material = origMat.map((m) => getMaterial((m.name as MaterialSlotName) || 'mat_skin', child.name));
        } else {
          obj.material = getMaterial((origMat?.name as MaterialSlotName) || 'mat_skin', child.name);
        }
      }
    });
    if (AXES_SEGMENTS.has(child.name)) {
      const axes = new THREE.AxesHelper(0.14);
      axes.visible = false;
      segClone.add(axes);
      axesHelpers.push(axes);
    }
    segments[child.name] = segClone;
    group.add(segClone);
  }

  return {
    group,
    applyPose(pose: SolvedPlayerPose) {
      for (const [name, tf] of Object.entries(pose)) {
        const obj = segments[name];
        if (!obj) continue;
        obj.position.copy(tf.position);
        obj.quaternion.copy(tf.quaternion);
        obj.scale.copy(tf.scale);
      }
    },
    applyRestPose() {
      for (const [name, info] of Object.entries(asset.meta.segments)) {
        const obj = segments[name];
        if (!obj) continue;
        obj.position.set(info.restPosition[0], info.restPosition[1], info.restPosition[2]);
        obj.quaternion.set(
          info.restQuaternionXYZW[0],
          info.restQuaternionXYZW[1],
          info.restQuaternionXYZW[2],
          info.restQuaternionXYZW[3]
        );
        obj.scale.set(1, 1, 1);
      }
    },
    setDebugAxes(visible: boolean) {
      for (const a of axesHelpers) a.visible = visible;
    },
    updateConfig(nextCfg: Grapple3DConfig) {
      const np = nextCfg.players[playerIndex];
      sharedUniforms.uKitMode.value = kitModeToFloat(nextCfg.kitStyle);
      sharedUniforms.uSkinColor.value.set(np.skin);
      sharedUniforms.uHairColor.value.set(np.hair);
      sharedUniforms.uBeardStrength.value = np.beardStrength;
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
        } else if (slot === 'mat_skin' || slot === 'mat_arm_lower' || slot === 'mat_leg_lower') {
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
      microTex.dispose();
    },
  };
}
